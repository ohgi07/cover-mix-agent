"""Render one lead vocal over one stereo backing track from a declarative JSON config.

Built for covers: a finished (often already mastered) stereo backing track plus
a separately recorded vocal. Every setting lives in one JSON file with bounded
values, so an agent edits settings, never audio. Each render goes to a new
numbered folder (runs/NNN-<config hash>) with the resolved config, the master,
post-fader stems, a masking map and delivery checks, so any version can be
compared or restored.

Signal flow:
  vocal:   offset -> trim to -20 LUFS -> high-pass -> EQ -> compressor ->
           de-esser (self-keyed dynamic bell) -> rider -> automation -> fader
  sends:   reverb and delay returns fed from the post-fader vocal
  backing: trim to -20 LUFS -> EQ -> fader -> duck (vocal-keyed dynamic bell)
  master:  sum -> EQ -> optional glue -> loudness gain -> true-peak limiter

Input trims make thresholds and fader values mean the same thing for any
recording level; they are measured and reported, never hidden. A mono vocal is
centre-panned at constant power. Paths in the config are relative to it.

  python tools/cover_mix.py cover.json [--output-dir DIR] [--print-defaults]

Technical checks never replace listening: every report says listening pending.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import subprocess
import sys
from math import gcd
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy import ndimage
from scipy.signal import butter, resample_poly, sosfilt

from _dsp import brickwall_limit, linked_gain, worst_channel_true_peak_dbfs
from apply_dynamic_eq import _control
from apply_eq import filter_signal
from cover_masking import _as_mix_stereo, _frame_levels_db, _k_weighted, masking_map

REFERENCE_LUFS = -20.0
SEND_TAIL_S = 3.0
EQ_TYPES = ("peak", "lowshelf", "highshelf", "highpass", "lowpass")

# --------------------------------------------------------------------------- schema
# Leaves: ("num", default, lo, hi). Sections: dicts. Processors that are off by
# default appear in OPTIONAL (their defaults apply once the user enables them).


def _num(default, lo, hi):
    return ("num", default, lo, hi)


SCHEMA = {
    "schema_version": ("const", 1),
    "inputs": {"vocal": ("path",), "backing": ("path",), "vocal_offset_ms": _num(0.0, -2000, 2000)},
    "vocal": {
        "gain_db": _num(0.0, -24, 12),
        "highpass_hz": ("nullable", _num(80.0, 20, 400)),
        "eq": ("eq",),
        "compressor": {"threshold_db": _num(-20.0, -50, 0), "ratio": _num(2.5, 1, 10),
                       "attack_ms": _num(10.0, 0.1, 100), "release_ms": _num(120.0, 10, 1000),
                       "makeup_db": _num(0.0, 0, 12)},
        "deesser": {"frequency_hz": _num(6500.0, 3000, 12000), "q": _num(1.2, 0.3, 6),
                    "max_cut_db": _num(4.0, 0, 12), "threshold_db": _num(-40.0, -70, 0),
                    "range_db": _num(10.0, 1, 30), "attack_ms": _num(2.0, 0.1, 50),
                    "release_ms": _num(60.0, 5, 500)},
        "rider": {"amount": _num(0.7, 0, 1), "max_boost_db": _num(4.0, 0, 10),
                  "max_cut_db": _num(4.0, 0, 10), "offset_db": _num(0.0, -6, 6),
                  "window_ms": _num(400.0, 100, 3000), "smoothing_ms": _num(400.0, 50, 3000)},
        "automation": ("points",),
    },
    "sends": {
        "reverb": {"level_db": _num(-20.0, -60, 0), "room_size": _num(0.45, 0, 1),
                   "damping": _num(0.5, 0, 1), "width": _num(1.0, 0, 1),
                   "predelay_ms": _num(30.0, 0, 250), "highpass_hz": _num(250.0, 20, 2000),
                   "lowpass_hz": _num(8000.0, 1000, 20000)},
        "delay": {"level_db": _num(-26.0, -60, 0), "time_ms": _num(375.0, 20, 2000),
                  "feedback": _num(0.25, 0, 0.9), "highpass_hz": _num(300.0, 20, 2000),
                  "lowpass_hz": _num(6000.0, 1000, 20000)},
    },
    "backing": {
        "gain_db": _num(0.0, -24, 12),
        "eq": ("eq",),
        "duck": {"frequency_hz": _num(2500.0, 200, 8000), "q": _num(1.0, 0.3, 6),
                 "max_cut_db": _num(2.0, 0, 6), "threshold_db": _num(-40.0, -70, 0),
                 "range_db": _num(12.0, 1, 30), "attack_ms": _num(10.0, 0.5, 100),
                 "release_ms": _num(150.0, 10, 1000)},
    },
    "master": {
        "target_lufs": _num(-14.0, -24, -8),
        "tp_ceiling_dbtp": _num(-1.0, -6, -0.1),
        "eq": ("eq",),
        "glue": {"threshold_db": _num(-12.0, -40, 0), "ratio": _num(1.5, 1, 4),
                 "attack_ms": _num(30.0, 1, 100), "release_ms": _num(250.0, 20, 1000)},
    },
    "output": {"sample_rate": ("choice", 48000, (44100, 48000)),
               "bit_depth": ("choice", 24, (16, 24))},
}
OPTIONAL = {"sends.delay", "master.glue"}            # off unless configured
EQ_BOUNDS = {"hz": (20, 20000), "db": (-12, 12), "q": (0.1, 10), "slope": (0.1, 2),
             "order": (1, 8)}


def _check_num(value, lo, hi, where):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{where}: expected a finite number, got {value!r}")
    if not lo <= value <= hi:
        raise ValueError(f"{where}: {value} outside [{lo}, {hi}]")
    return float(value)


def _resolve_eq(items, where):
    if items is None:
        return []
    if not isinstance(items, list):
        raise ValueError(f"{where}: expected a list of filters")
    out = []
    for i, item in enumerate(items):
        w = f"{where}[{i}]"
        if not isinstance(item, dict) or item.get("type") not in EQ_TYPES:
            raise ValueError(f"{w}.type: expected one of {EQ_TYPES}")
        allowed = {"type", "hz"} | ({"db", "q"} if item["type"] == "peak" else set()) \
            | ({"db", "slope"} if item["type"].endswith("shelf") else set()) \
            | ({"order"} if item["type"] in ("highpass", "lowpass") else set())
        for key in item:
            if key not in allowed:
                raise ValueError(f"{w}.{key}: unknown setting for {item['type']}")
        spec = {"type": item["type"]}
        for key in sorted(allowed - {"type"}):
            if key in item:
                spec[key] = _check_num(item[key], *EQ_BOUNDS[key], f"{w}.{key}")
            elif key in ("hz", "db"):
                raise ValueError(f"{w}.{key}: required")
        out.append(spec)
    return out


def _resolve_points(points, where):
    if points is None:
        return []
    if not isinstance(points, list):
        raise ValueError(f"{where}: expected [[time_s, gain_db], ...]")
    out = []
    for i, p in enumerate(points):
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise ValueError(f"{where}[{i}]: expected [time_s, gain_db]")
        t = _check_num(p[0], 0, 36000, f"{where}[{i}].time_s")
        g = _check_num(p[1], -24, 12, f"{where}[{i}].gain_db")
        if out and t <= out[-1][0]:
            raise ValueError(f"{where}[{i}]: times must increase")
        out.append([t, g])
    return out


def _resolve(schema, value, where, base_dir):
    if isinstance(schema, dict):
        if value is None:
            value = {}
        if not isinstance(value, dict):
            raise ValueError(f"{where or 'config'}: expected an object")
        for key in value:
            if key not in schema:
                raise ValueError(f"{where + '.' if where else ''}{key}: unknown setting")
        out = {}
        for key, sub in schema.items():
            path = f"{where}.{key}" if where else key
            bypassable = isinstance(sub, dict) or sub[0] == "nullable"
            if bypassable and key in value and value[key] is None:
                out[key] = None                              # explicit null = bypass
            elif isinstance(sub, dict) and path in OPTIONAL and key not in value:
                out[key] = None
            else:
                out[key] = _resolve(sub, value.get(key), path, base_dir)
        return out
    kind = schema[0]
    if kind == "num":
        return schema[1] if value is None else _check_num(value, schema[2], schema[3], where)
    if kind == "nullable":                                   # missing -> default
        return _resolve(schema[1], value, where, base_dir)
    if kind == "const":
        if value is not None and value != schema[1]:
            raise ValueError(f"{where}: must be {schema[1]}")
        return schema[1]
    if kind == "choice":
        if value is None:
            return schema[1]
        if value not in schema[2]:
            raise ValueError(f"{where}: expected one of {schema[2]}")
        return int(value)
    if kind == "eq":
        return _resolve_eq(value, where)
    if kind == "points":
        return _resolve_points(value, where)
    if kind == "path":
        if not isinstance(value, str) or not value:
            raise ValueError(f"{where}: required file path")
        path = (base_dir / value).resolve()
        if not path.is_file():
            raise ValueError(f"{where}: file not found: {path}")
        return value
    raise AssertionError(kind)


def load_config(path: Path) -> dict:
    """Read, validate and fill a config. Raises ValueError naming the bad setting."""
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("config: expected a JSON object")
    return _resolve(SCHEMA, raw, "", path.parent)


def default_config() -> dict:
    """Every setting at its default, optional processors shown enabled for reference."""
    def fill(schema, where):
        if isinstance(schema, dict):
            return {k: fill(v, f"{where}.{k}" if where else k) for k, v in schema.items()}
        kind = schema[0]
        return {"num": lambda: schema[1], "nullable": lambda: schema[1][1],
                "const": lambda: schema[1], "choice": lambda: schema[1],
                "eq": lambda: [], "points": lambda: [], "path": lambda: "<file>.wav"}[kind]()
    return fill(SCHEMA, "")


# --------------------------------------------------------------------------- processors

def _db(x):
    return 10 ** (x / 20.0)


def _apply_eq(x: np.ndarray, sr: int, filters: list) -> np.ndarray:
    for spec in filters:
        x = filter_signal(x, sr, spec, axis=0)
    return x


def _compress(x: np.ndarray, sr: int, p: dict) -> tuple[np.ndarray, dict]:
    from pedalboard import Compressor

    comp = Compressor(threshold_db=p["threshold_db"], ratio=p["ratio"],
                      attack_ms=p["attack_ms"], release_ms=p["release_ms"])
    gain = linked_gain(x.T, comp, sr)
    gr = -20 * np.log10(np.maximum(gain, 1e-12))
    return x * gain[:, None] * _db(p["makeup_db"]), {
        "max_gain_reduction_db": round(float(gr.max()), 2),
        "mean_gain_reduction_when_active_db": round(float(gr[gr > 0.1].mean()), 2)
        if (gr > 0.1).any() else 0.0,
        "active_fraction": round(float(np.mean(gr > 0.1)), 4)}


def _dynamic_bell(x: np.ndarray, detector: np.ndarray, sr: int, frequency_hz: float, q: float,
                  max_cut_db: float, threshold_db: float, range_db: float, attack_ms: float,
                  release_ms: float, det_low: float, det_high: float) -> tuple[np.ndarray, dict]:
    det = sosfilt(butter(2, [det_low, det_high], btype="bandpass", fs=sr, output="sos"),
                  detector, axis=0)
    weight = _control(det, sr, threshold_db, attack_ms, release_ms, range_db).astype(np.float64)
    filtered = filter_signal(x, sr, {"type": "peak", "hz": frequency_hz, "db": -max_cut_db, "q": q},
                             axis=0)
    out = x + weight[:, None] * (filtered - x)
    cut = -20 * np.log10(np.maximum(1 - weight + weight * _db(-max_cut_db), 1e-12))
    return out, {"active_fraction": round(float(np.mean(cut > 0.1)), 4),
                 "max_cut_db": round(float(cut.max()), 2),
                 "mean_cut_when_active_db": round(float(cut[cut > 0.1].mean()), 2)
                 if (cut > 0.1).any() else 0.0}


def deess(x: np.ndarray, sr: int, p: dict) -> tuple[np.ndarray, dict]:
    f = p["frequency_hz"]
    return _dynamic_bell(x, x, sr, f, p["q"], p["max_cut_db"], p["threshold_db"], p["range_db"],
                         p["attack_ms"], p["release_ms"], f / 1.4, min(f * 1.4, 0.45 * sr))


def duck_backing(backing: np.ndarray, vocal: np.ndarray, sr: int, *, frequency_hz: float,
                 q: float, max_cut_db: float, threshold_db: float, range_db: float,
                 attack_ms: float, release_ms: float) -> tuple[np.ndarray, dict]:
    """Cut one backing band only while the vocal sings (vocal-keyed dynamic bell)."""
    b = np.asarray(backing, dtype=np.float64)
    v = _as_mix_stereo(vocal, "vocal")
    if len(v) != len(b):
        raise ValueError("Vocal key and backing must have the same length")
    return _dynamic_bell(b, v, sr, frequency_hz, q, max_cut_db, threshold_db, range_db,
                         attack_ms, release_ms, 80.0, min(5000.0, 0.45 * sr))


def vocal_rider(vocal: np.ndarray, backing: np.ndarray, sr: int, *, amount: float = 0.7,
                max_boost_db: float = 4.0, max_cut_db: float = 4.0, offset_db: float = 0.0,
                window_ms: float = 400.0, smoothing_ms: float = 400.0,
                active_range_db: float = 30.0, hop_ms: float = 50.0) -> tuple[np.ndarray, dict]:
    """Per-sample gain (dB) that keeps vocal-minus-backing near its median.

    The target is the median K-weighted vocal-minus-backing level over sung
    frames plus offset_db, so the rider evens out phrases without moving the
    overall balance (the vocal fader does that). Gaps hold interpolated gain;
    smoothing is zero-phase so rides start before the phrase, as an engineer
    riding a fader would.
    """
    v = _as_mix_stereo(vocal, "vocal")
    b = _as_mix_stereo(backing, "backing")
    n = len(v)
    b = np.pad(b, ((0, max(0, n - len(b))), (0, 0)))[:n]
    frame = int(round(window_ms * sr / 1000))
    hop = int(round(hop_ms * sr / 1000))
    noop = {"target_db": None, "spread_before_db": None, "spread_after_db": None,
            "median_change_db": 0.0, "min_gain_db": 0.0, "max_gain_db": 0.0}
    if n < frame:
        return np.zeros(n), noop
    n_frames = 1 + (n - frame) // hop
    vl = _frame_levels_db(_k_weighted(v, sr), frame, hop, n_frames)
    bl = _frame_levels_db(_k_weighted(b, sr), frame, hop, n_frames)
    active = vl >= max(-70.0, float(np.percentile(vl, 95)) - active_range_db)
    if active.sum() < 2:
        return np.zeros(n), noop
    diff = vl - bl
    target = float(np.median(diff[active])) + offset_db
    raw = np.clip(amount * (target - diff), -max_cut_db, max_boost_db)
    idx = np.flatnonzero(active)
    g = np.interp(np.arange(n_frames), idx, raw[idx])
    size = max(1, int(round(smoothing_ms / hop_ms)))
    g = ndimage.uniform_filter1d(g, size=size, mode="nearest")
    centers = np.arange(n_frames) * hop + frame / 2
    gain_db = np.interp(np.arange(n), centers, g)
    after = diff[active] + g[active]

    def spread(d):
        return round(float(np.percentile(d, 90) - np.percentile(d, 10)), 2)
    return gain_db, {"target_db": round(target, 2),
                     "spread_before_db": spread(diff[active]), "spread_after_db": spread(after),
                     "median_change_db": round(float(np.median(after) - np.median(diff[active])), 2),
                     "min_gain_db": round(float(gain_db.min()), 2),
                     "max_gain_db": round(float(gain_db.max()), 2)}


def _automation(n: int, sr: int, points: list) -> np.ndarray:
    if not points:
        return np.zeros(n)
    t = np.arange(n) / sr
    return np.interp(t, [p[0] for p in points], [p[1] for p in points])


def _reverb_send(v: np.ndarray, sr: int, p: dict, n_out: int) -> np.ndarray:
    from pedalboard import Reverb

    pre = int(round(p["predelay_ms"] * sr / 1000))
    x = np.pad(v, ((pre, n_out - len(v) - pre), (0, 0)))[:n_out]
    rev = Reverb(room_size=p["room_size"], damping=p["damping"], wet_level=1.0, dry_level=0.0,
                 width=p["width"])
    wet = rev(x.T.astype(np.float32), sr).T.astype(np.float64)
    wet = filter_signal(wet, sr, {"type": "highpass", "hz": p["highpass_hz"]}, axis=0)
    wet = filter_signal(wet, sr, {"type": "lowpass", "hz": min(p["lowpass_hz"], 0.45 * sr)}, axis=0)
    return wet * _db(p["level_db"])


def _delay_send(v: np.ndarray, sr: int, p: dict, n_out: int) -> np.ndarray:
    d = int(round(p["time_ms"] * sr / 1000))
    x = np.pad(v, ((0, n_out - len(v)), (0, 0)))
    wet = np.zeros_like(x)
    k, level = 1, 1.0
    while k * d < n_out and level > 1e-3:
        wet[k * d:] += level * x[: n_out - k * d]
        level *= p["feedback"]
        k += 1
    wet = filter_signal(wet, sr, {"type": "highpass", "hz": p["highpass_hz"]}, axis=0)
    wet = filter_signal(wet, sr, {"type": "lowpass", "hz": min(p["lowpass_hz"], 0.45 * sr)}, axis=0)
    return wet * _db(p["level_db"])


# --------------------------------------------------------------------------- render

def _load(path: Path, sr: int) -> tuple[np.ndarray, dict]:
    data, file_sr = sf.read(path, always_2d=True, dtype="float64")
    if not data.size or data.shape[1] not in (1, 2) or not np.isfinite(data).all():
        raise ValueError(f"{path}: expected finite nonempty mono or stereo audio")
    info = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "sample_rate": file_sr, "channels": data.shape[1],
            "duration_s": round(len(data) / file_sr, 3)}
    if file_sr != sr:
        g = gcd(sr, file_sr)
        data = resample_poly(data, sr // g, file_sr // g, axis=0)
        info["resampled_to"] = sr
    return _as_mix_stereo(data, path.name), info


def _trim(x: np.ndarray, sr: int, info: dict) -> np.ndarray:
    loudness = pyln.Meter(sr).integrated_loudness(x)
    if not np.isfinite(loudness):
        raise ValueError(f"{info['path']}: too quiet or short to measure loudness")
    info["loudness_lufs"] = round(float(loudness), 2)
    info["trim_db"] = round(REFERENCE_LUFS - float(loudness), 2)
    return x * _db(REFERENCE_LUFS - float(loudness))


def _master(mix: np.ndarray, sr: int, p: dict) -> tuple[np.ndarray, dict]:
    """Loudness gain into a true-peak limiter.

    If limiting leaves the master short of the target, the pre-limiter gain is
    raised by the shortfall (at most +2 dB in total, reported) instead of adding
    another loudness stage. Peaks are verified at 4x here; write_master checks
    the exported file once at 8x.
    """
    stats = {}
    ceiling = p["tp_ceiling_dbtp"]
    x = _apply_eq(mix, sr, p["eq"])
    if p["glue"]:
        g = p["glue"]
        x, stats["glue"] = _compress(x, sr, {**g, "makeup_db": 0.0})
    meter = pyln.Meter(sr)
    pre = float(meter.integrated_loudness(x))
    gain = p["target_lufs"] - pre
    extra = 0.0
    for _ in range(4):
        out, trim = brickwall_limit((x * _db(gain + extra)).T, sr, ceiling, oversample=4)
        out = out.T
        reached = float(meter.integrated_loudness(out))
        shortfall = p["target_lufs"] - reached
        if shortfall <= 0.1 or extra >= 2.0:
            break
        extra = min(2.0, extra + shortfall)
    limited =20 * np.log10(np.maximum(np.abs(x * _db(gain + extra)).max(axis=1), 1e-12)) \
        - 20 * np.log10(np.maximum(np.abs(out).max(axis=1), 1e-12))
    stats.update({"pre_limiter_lufs": round(pre, 2),
                  "loudness_gain_db": round(gain + extra, 2),
                  "limiter_extra_gain_db": round(extra, 2),
                  "limiter_safety_trim_db": round(float(trim), 3),
                  "limiter_max_reduction_db": round(float(limited.max()), 2),
                  "limited_fraction_over_1db": round(float(np.mean(limited > 1.0)), 4)})
    return out, stats


def render(config: dict, base_dir: Path) -> dict:
    """Render in memory. Returns audio buffers plus a report (no files written)."""
    sr = config["output"]["sample_rate"]
    vocal, v_info = _load((base_dir / config["inputs"]["vocal"]).resolve(), sr)
    backing, b_info = _load((base_dir / config["inputs"]["backing"]).resolve(), sr)
    offset = int(round(config["inputs"]["vocal_offset_ms"] * sr / 1000))
    vocal = np.pad(vocal, ((offset, 0), (0, 0))) if offset >= 0 else vocal[-offset:]
    vocal, backing = _trim(vocal, sr, v_info), _trim(backing, sr, b_info)

    vc, report = config["vocal"], {"vocal_chain": {}, "backing_chain": {}, "sends": {}}
    if vc["highpass_hz"]:
        vocal = filter_signal(vocal, sr, {"type": "highpass", "hz": vc["highpass_hz"]}, axis=0)
    vocal = _apply_eq(vocal, sr, vc["eq"])
    if vc["compressor"]:
        vocal, report["vocal_chain"]["compressor"] = _compress(vocal, sr, vc["compressor"])
    if vc["deesser"]:
        vocal, report["vocal_chain"]["deesser"] = deess(vocal, sr, vc["deesser"])

    bc = config["backing"]
    backing = _apply_eq(backing, sr, bc["eq"]) * _db(bc["gain_db"])
    n = max(len(vocal), len(backing))
    vocal = np.pad(vocal, ((0, n - len(vocal)), (0, 0)))
    backing = np.pad(backing, ((0, n - len(backing)), (0, 0)))

    if vc["rider"]:
        ride, report["vocal_chain"]["rider"] = vocal_rider(vocal * _db(vc["gain_db"]), backing,
                                                           sr, **vc["rider"])
    else:
        ride = np.zeros(n)
    vocal = vocal * _db(ride + _automation(n, sr, vc["automation"]) + vc["gain_db"])[:, None]
    if bc["duck"]:
        backing, report["backing_chain"]["duck"] = duck_backing(backing, vocal, sr, **bc["duck"])

    sends = config["sends"]
    tail = int(SEND_TAIL_S * sr) if (sends["reverb"] or sends["delay"]) else 0
    n_out = n + tail
    vocal_out = np.pad(vocal, ((0, tail), (0, 0)))
    backing_out = np.pad(backing, ((0, tail), (0, 0)))
    wet = np.zeros_like(vocal_out)
    if sends["reverb"]:
        wet += _reverb_send(vocal, sr, sends["reverb"], n_out)
        report["sends"]["reverb"] = "on"
    if sends["delay"]:
        wet += _delay_send(vocal, sr, sends["delay"], n_out)
        report["sends"]["delay"] = "on"

    master, report["master"] = _master(vocal_out + wet + backing_out, sr, config["master"])
    report["masking"] = masking_map(vocal, backing, sr)
    report["inputs"] = {"vocal": v_info, "backing": b_info}
    return {"sample_rate": sr, "master": master, "vocal_post_fader": vocal_out + wet,
            "backing_post_fader": backing_out, "report": report,
            "backing_duration_s": b_info["duration_s"]}


# --------------------------------------------------------------------------- delivery

def write_master(path: Path, audio: np.ndarray, sr: int, subtype: str, ceiling_dbtp: float) -> dict:
    """Write the master, measure the exported file at 8x and trim it if it overshoots.

    The limiter verifies at 4x; this is the single 8x measurement of the exact
    file. A static trim (reported) fixes any residual overshoot.
    """
    trim_db = 0.0
    for _ in range(3):
        sf.write(path, audio * _db(trim_db), sr, subtype=subtype)
        written, _ = sf.read(path, always_2d=True, dtype="float64")
        tp = worst_channel_true_peak_dbfs(written, 8)
        if tp <= ceiling_dbtp:
            return {"trim_db": round(trim_db, 3), "true_peak_dbtp": tp}
        trim_db += (ceiling_dbtp - 0.01) - tp
    raise ValueError(f"Could not bring the master under {ceiling_dbtp} dBTP")


def delivery_checks(path: Path, config: dict, backing_duration_s: float,
                    true_peak_dbtp: float | None = None) -> dict:
    """Checks on the exported file. Pass true_peak_dbtp when write_master just measured it."""
    data, sr = sf.read(path, always_2d=True, dtype="float64")
    target, ceiling = config["master"]["target_lufs"], config["master"]["tp_ceiling_dbtp"]
    finite = bool(np.isfinite(data).all())
    lufs = float(pyln.Meter(sr).integrated_loudness(data)) if finite else float("nan")
    if not finite:
        tp = float("nan")
    elif true_peak_dbtp is None:
        tp = worst_channel_true_peak_dbfs(data, 8)
    else:
        tp = float(true_peak_dbtp)
    checks = {
        "sample_rate": {"value": sr, "ok": sr == config["output"]["sample_rate"]},
        "channels": {"value": data.shape[1], "ok": data.shape[1] == 2},
        "finite_samples": {"value": finite, "ok": finite},
        "true_peak_dbtp": {"value": round(tp, 2), "limit": ceiling, "ok": tp <= ceiling},
        "integrated_lufs": {"value": round(lufs, 2), "target": target,
                            "ok": abs(lufs - target) <= 1.0},
        "duration_s": {"value": round(len(data) / sr, 3), "minimum": backing_duration_s,
                       "ok": len(data) / sr >= backing_duration_s - 0.01},
    }
    return {"passed": all(c["ok"] for c in checks.values()), "checks": checks,
            "note": "Technical checks only; codec round trip and listening are separate."}


def _git_commit() -> str | None:
    proc = subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
                          capture_output=True, text=True)
    return proc.stdout.strip() or None


def _next_run_dir(root: Path, digest: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    taken = [int(p.name[:3]) for p in root.iterdir() if p.is_dir() and p.name[:3].isdigit()]
    path = root / f"{max(taken, default=0) + 1:03d}-{digest[:8]}"
    path.mkdir()
    return path


def _text_summary(report: dict, run_dir: Path) -> str:
    m, d = report["master"], report["delivery"]
    lines = [f"Run {run_dir.name}  (listening review: {report['listening_review']})",
             f"Delivery {'PASSED' if d['passed'] else 'FAILED'}: " + ", ".join(
                 f"{k}={v['value']}{'' if v['ok'] else ' (!)'}" for k, v in d["checks"].items()),
             f"Master: pre-limiter {m['pre_limiter_lufs']} LUFS, gain {m['loudness_gain_db']:+.2f} dB, "
             f"limiter max {m['limiter_max_reduction_db']} dB "
             f"({m['limited_fraction_over_1db'] * 100:.1f}% of samples > 1 dB)"]
    for name, stats in report["vocal_chain"].items():
        lines.append(f"Vocal {name}: " + ", ".join(f"{k}={v}" for k, v in stats.items()))
    for name, stats in report["backing_chain"].items():
        lines.append(f"Backing {name}: " + ", ".join(f"{k}={v}" for k, v in stats.items()))
    mk = report["masking"]
    lines.append(f"Masking: {mk['event_count']} event(s); vocal-backing median "
                 f"{mk['vocal_minus_backing_db']['median']} dB; largest band "
                 f"{mk['largest_masking_band_hz']} Hz")
    for e in mk["events"][:5]:
        lines.append(f"  {e['start_s']:.1f}-{e['end_s']:.1f} s  {e['band_low_hz']:.0f}-"
                     f"{e['band_high_hz']:.0f} Hz  gap mean {e['mean_gap_db']:+.1f} dB")
    return "\n".join(lines) + "\n"


def run(config_path: Path, output_dir: Path | None = None) -> Path:
    """Validate, render and write one numbered run folder. Returns its path."""
    config_path = Path(config_path).resolve()
    config = load_config(config_path)
    canonical = json.dumps(config, sort_keys=True).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    result = render(config, config_path.parent)
    run_dir = _next_run_dir(Path(output_dir) if output_dir else config_path.parent / "runs", digest)
    sr = result["sample_rate"]
    subtype = "PCM_24" if config["output"]["bit_depth"] == 24 else "PCM_16"
    written = write_master(run_dir / "mix.wav", result["master"], sr, subtype,
                           config["master"]["tp_ceiling_dbtp"])
    result["report"]["master"]["export_trim_db"] = written["trim_db"]
    sf.write(run_dir / "vocal_post_fader.wav", result["vocal_post_fader"], sr, subtype="FLOAT")
    sf.write(run_dir / "backing_post_fader.wav", result["backing_post_fader"], sr, subtype="FLOAT")
    resolved = copy.deepcopy(config)
    (run_dir / "config.json").write_text(json.dumps(resolved, indent=2), encoding="utf-8")
    report = {"schema": "cover_mix_report/1", "config_sha256": digest,
              "config_source": str(config_path), "git_commit": _git_commit(),
              **result["report"],
              "delivery": delivery_checks(run_dir / "mix.wav", config, result["backing_duration_s"],
                                          true_peak_dbtp=written["true_peak_dbtp"]),
              "listening_review": "pending",
              "mix_sha256": hashlib.sha256((run_dir / "mix.wav").read_bytes()).hexdigest()}
    (run_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (run_dir / "report.txt").write_text(_text_summary(report, run_dir), encoding="utf-8")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path, nargs="?", help="Cover mix config JSON")
    parser.add_argument("--output-dir", type=Path, help="Runs folder (default: <config dir>/runs)")
    parser.add_argument("--print-defaults", action="store_true",
                        help="Print every setting with its default value and exit")
    args = parser.parse_args()
    if args.print_defaults:
        print(json.dumps(default_config(), indent=2))
        return
    if args.config is None:
        parser.error("config is required")
    try:
        run_dir = run(args.config, args.output_dir)
    except ValueError as exc:
        print(f"cover_mix: error: {exc}", file=sys.stderr)
        raise SystemExit(2)
    print((run_dir / "report.txt").read_text(encoding="utf-8"), end="")
    print(f"Wrote {run_dir}")
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    raise SystemExit(0 if report["delivery"]["passed"] else 1)


if __name__ == "__main__":
    main()
