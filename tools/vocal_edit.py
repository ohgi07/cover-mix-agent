"""Note-level pitch edits of one mono vocal take from an edits.json, rendered with Praat and spliced
into the dry take; the input file is never changed.

Inputs: the vocal WAV, its vocal_notes notes.json (schema 2, frames.json beside it) and an edits.json
(vocal_reference's proposal, or a copy edited by hand). The edits must name that notes.json by hash
and the vocal must match the notes' content hash.

Target curve (steady.vibrato_keep 0.5 with the other defaults reproduces the stage-1 round-3
baseline, see docs/superpowers/specs/2026-12-07-vocal-editing-review-and-plan.md 2-6/2-7/2-10; the
default keeps the whole vibrato, the user's choice of 2026-12-10):
  - a note with status "edit" moves by its shift_c; other notes stay at 0;
  - a note shorter than 0.15 s that touches (gap <= 20 ms) a note of 0.3 s or more moves with that
    neighbour (tail notes);
  - between notes the shift steps; gaps of up to 200 ms are bridged linearly; then a 30 ms moving
    average (edits.json "transitions" can lengthen it at one boundary);
  - curve.hold_ms (off by default) keeps a note's shift that long into the silence before and after
    it (unbridged gaps only), so the moving average no longer starts the note at half its shift;
  - notes of 0.5 s or more with status edit or in_tune keep drift_keep of their slow deviation from
    the median and vibrato_keep of the fast part, ramped in over 80 ms at both ends. The slow part is
    a moving average over two vibrato periods (vocal_notes' vibrato detector gives the period; the
    note is continued by its first and last period so the ends stay accurate); a note without a
    periodic vibrato is all slow. protect_glides leaves onset scoops and end falls of up to 150 ms
    (the note's ends 50 cents or more away from its median) unchanged.
Render: each edited region (with 0.2 s of context) goes through Praat's overlap-add resynthesis
with the pitch tier multiplied by the curve; the analysis range is fitted to the region's pitch. An
edited note under 1.1 x that floor (it came out at a harmonic or unshifted) gets a second render
with a floor under it, used only around it (not a note vocal_notes flags praat_unvoiced: no pitch
to lock onto); an unedited Praat render gives each render's lag (+-2 ms).
Splice (round 3): only RMVPE-voiced audio (dilated 15 ms) inside the edit (dilated 20 ms) is
replaced; each replaced stretch is moved by up to 3 ms to line up with the dry waveform at both
ends; 5 ms stretches where the processed audio is more than 6 dB above the dry take fall back to
dry; 10 ms crossfade. Where two replaced stretches lie closer than the crossfade and alignment
need, the reads at their two lags are mixed by their crossfade weights, so neither overwrites the
other's end (until 2026-12-16 the later one did, a waveform step). Pop countermeasures (off by default): splice.level_match_ms scales the
processed audio to the dry level per 5 ms around each junction and hands over to its own level
over the same length; splice.crossfade_ms lengthens the crossfade.
Note gains: gain_db on a note row (+-6 dB, explicit edits only) applies to the note and the
consonant, breath and voice segments attached to it, with a 15 ms centred ramp, after the splice.

Report: regions, splice actions, the pop indicator (5 ms level steps over 4 dB that the dry take does
not have), loud bursts, crossfade dips below -3 dB, a harmonic-envelope difference per edited note
(dB RMS of the harmonic amplitudes along log frequency, level removed; a pointer for listening,
not a verdict) and, with --model, how closely RMVPE on the output follows the target.

Outputs (in --output-dir): edited.wav (32-bit float, the full take), report.json, report.txt.

Usage:
  python tools/vocal_edit.py vocal.wav notes.json edits.json --output-dir DIR [--start S --end S]
      [--model rmvpe.onnx]
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import distance_transform_edt, maximum_filter1d

import vocal_notes
from _recall import content_hash

HOP_S = 0.01
MAX_SHIFT_C = 200.0
MAX_GAIN_DB = 6.0
GLIDE_MAX_FRAMES = 15               # vocal_notes: glides are parts shorter than 150 ms
GLIDE_THRESHOLD_C = 50.0
GLIDE_RAMP_FRAMES = 3
STEP_DB = 4.0
STEP_FRAME_S = 0.005
AUDIBLE_RMS = 1e-3
ENVELOPE_FFT = 2048
ENVELOPE_MAX_HZ = 8000.0
ENVELOPE_RANGE_DB = 40.0
LOW_NOTE_MARGIN = 1.1              # an edited note under 1.1 x the region's Praat floor gets its own render

DEFAULTS = {
    "attach": {"max_s": 0.15, "neighbour_s": 0.3, "gap_s": 0.02},
    "steady": {"min_s": 0.5, "drift_keep": 0.5, "vibrato_keep": 1.0, "ramp_ms": 80.0, "protect_glides": False},
    "curve": {"transition_ms": 30.0, "link_gap_ms": 200.0, "hold_ms": 0.0},
    "splice": {"voiced_pad_ms": 15.0, "curve_pad_ms": 20.0, "align_ms": 3.0, "align_window_ms": 10.0,
               "burst_db": 6.0, "crossfade_ms": 10.0, "level_match_ms": 0.0},
    "render": {"pad_s": 0.2, "join_s": 0.5},
    "gain": {"ramp_ms": 15.0},
}
RANGES = {("steady", "drift_keep"): (0, 1), ("steady", "vibrato_keep"): (0, 1),
          ("curve", "transition_ms"): (5, 200), ("curve", "hold_ms"): (0, 100), ("splice", "crossfade_ms"): (1, 50),
          ("splice", "level_match_ms"): (0, 100), ("gain", "ramp_ms"): (5, 50)}


def merge_settings(overrides: dict | None, base: dict | None = None) -> dict:
    """DEFAULTS (or base) with overrides applied; unknown sections or keys are refused."""
    out = copy.deepcopy(DEFAULTS if base is None else base)
    for section, values in (overrides or {}).items():
        if section not in out or not isinstance(values, dict):
            raise ValueError(f"settings: unknown section {section!r}")
        for key, value in values.items():
            if key not in out[section]:
                raise ValueError(f"settings: unknown key {section}.{key}")
            lo_hi = RANGES.get((section, key))
            if lo_hi and not lo_hi[0] <= float(value) <= lo_hi[1]:
                raise ValueError(f"settings: {section}.{key} = {value} outside {lo_hi}")
            out[section][key] = value
    return out


def _cents(hz: np.ndarray) -> np.ndarray:
    hz = np.asarray(hz, dtype=float)
    return np.where(hz > 0, 1200 * np.log2(np.maximum(hz, 1e-9) / 440) + 6900, np.nan)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    idx = np.flatnonzero(np.diff(np.concatenate(([0], np.asarray(mask, dtype=int), [0]))))
    return list(zip(idx[::2].tolist(), idx[1::2].tolist()))


def _dilate(mask: np.ndarray, n: int) -> np.ndarray:
    if n <= 0:
        return np.asarray(mask, dtype=bool)
    return maximum_filter1d(np.asarray(mask, dtype=np.uint8), size=2 * n + 1, mode="constant", cval=0) > 0


# ---------------------------------------------------------------------------
# Target curve
# ---------------------------------------------------------------------------

def attach_tails(notes: list[dict], rows: dict, sr: int, attach: dict) -> dict:
    """{id: attached-to id} for short notes that touch a long neighbour (round 3's rule)."""
    ordered = sorted(notes, key=lambda q: q["start"])
    out = {}
    for i, q in enumerate(ordered):
        if (q["end"] - q["start"]) / sr >= attach["max_s"]:
            continue
        cands = []
        for j in (i - 1, i + 1):
            if 0 <= j < len(ordered):
                nb = ordered[j]
                gap = (q["start"] - nb["end"]) if j < i else (nb["start"] - q["end"])
                if gap <= attach["gap_s"] * sr and (nb["end"] - nb["start"]) / sr >= attach["neighbour_s"]:
                    cands.append((gap, -(nb["end"] - nb["start"]), nb["id"]))
        if cands:
            out[q["id"]] = min(cands)[2]
    return out


def _box(period: float) -> np.ndarray:
    """A moving average exactly one period wide (fractional ends)."""
    h = period / 2
    j = np.arange(-int(np.ceil(h + 0.5)), int(np.ceil(h + 0.5)) + 1)
    w = np.clip(h + 0.5 - np.abs(j), 0, 1)
    return w / w.sum()


def _continue_left(x: np.ndarray, n_pad: int, period: int) -> np.ndarray:
    """x continued to the left: its first period repeated, each copy moved by the change of the mean
    from the first period to the second (the local trend)."""
    step = float(np.mean(x[period:2 * period]) - np.mean(x[:period]))
    blocks, k = [], 1
    while sum(len(b) for b in blocks) < n_pad:
        blocks.insert(0, x[:period] - k * step)
        k += 1
    return np.concatenate(blocks)[-n_pad:]


def split_deviation(dev: np.ndarray, period_frames: float | None) -> tuple[np.ndarray, np.ndarray]:
    """(slow, fast) parts of a deviation curve: slow is a moving average over two vibrato periods
    (one-period box applied twice), fast is the rest. Without a vibrato period everything is slow."""
    dev = np.asarray(dev, dtype=float)
    if period_frames is None:
        return dev.copy(), np.zeros_like(dev)
    k = _box(period_frames)
    k = np.convolve(k, k)
    pad = len(k)
    p = max(1, int(round(period_frames)))
    if len(dev) >= 2 * p:
        left, right = _continue_left(dev, pad, p), _continue_left(dev[::-1], pad, p)[::-1]
    else:                                           # too short for a period: point reflection
        m = min(pad, len(dev) - 1)
        left = np.concatenate([np.full(pad - m, 2 * dev[0] - dev[m]), 2 * dev[0] - dev[1:m + 1][::-1]])
        right = np.concatenate([2 * dev[-1] - dev[-m - 1:-1][::-1], np.full(pad - m, 2 * dev[-1] - dev[-m - 1])])
    slow = np.convolve(np.concatenate([left, dev, right]), k, mode="same")[pad:pad + len(dev)]
    return slow, dev - slow


def glide_weight(seg: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """1 where the steadying applies, 0 over an onset scoop or end fall (the note's first or last
    frames 50 cents or more from its median, up to where the pitch first comes within 25 cents,
    at most 150 ms), with a 30 ms ramp. Returns the weight and the protected frame counts."""
    n = len(seg)
    w = np.ones(n)
    centre = float(np.median(seg))
    spans = []
    for x in (seg, seg[::-1]):
        end = 0
        if abs(float(np.median(x[:3])) - centre) >= GLIDE_THRESHOLD_C:
            near = np.flatnonzero(np.abs(x[:GLIDE_MAX_FRAMES + 1] - centre) <= GLIDE_THRESHOLD_C / 2)
            end = int(near[0]) if len(near) else GLIDE_MAX_FRAMES
        spans.append(end)
    head, tail = spans
    ramp = np.arange(GLIDE_RAMP_FRAMES + 1) / GLIDE_RAMP_FRAMES
    if head:
        w[:head] = 0
        w[head:head + len(ramp)] = np.minimum(w[head:head + len(ramp)], ramp[:max(0, min(len(ramp), n - head))])
    if tail:
        w[n - tail:] = 0
        lo = max(0, n - tail - len(ramp))
        w[lo:n - tail] = np.minimum(w[lo:n - tail], ramp[::-1][len(ramp) - (n - tail - lo):])
    return w, [head, tail]


class Curve:
    """The target shift in cents: a 1 ms grid (shifts, bridges, transitions) plus a 10 ms frame term
    (steadying), read per sample as round 3 did."""

    def __init__(self, ms: np.ndarray, term: np.ndarray, sr: int, hop: int):
        self.ms, self.term, self.sr, self.hop = ms, term, sr, hop

    def samples(self, lo: int, hi: int) -> np.ndarray:
        i = np.arange(lo, hi)
        return (np.interp(i / (self.sr / 1000), np.arange(len(self.ms)), self.ms)
                + np.interp(i / self.hop, np.arange(len(self.term)), self.term))

    def frames(self, n_frames: int) -> np.ndarray:
        return self.samples(0, n_frames * self.hop)[::self.hop]


def build_curve(n_samples: int, sr: int, notes: list[dict], rows: dict, f0_hz: np.ndarray,
                settings: dict | None = None, transitions=()) -> tuple[Curve, dict]:
    """notes: [{id, start, end}] in samples; rows: {id: {status, shift_c}}; f0_hz: 10 ms frames from
    sample 0. Returns the curve and what the rules did."""
    s = merge_settings(settings)
    hop = int(round(sr * HOP_S))
    attached = attach_tails(notes, rows, sr, s["attach"])

    def own(i):
        r = rows.get(i, {})
        return float(r.get("shift_c", 0.0)) if r.get("status") == "edit" else 0.0

    shift = {q["id"]: own(attached.get(q["id"], q["id"])) for q in notes}
    to_ms = lambda smp: int(smp * 1000 // sr)                         # noqa: E731
    ms = np.zeros(int(np.ceil(n_samples * 1000 / sr)) + 1)
    ordered = sorted(notes, key=lambda q: q["start"])
    for q in ordered:
        ms[to_ms(q["start"]):to_ms(q["end"])] = shift[q["id"]]
    link = s["curve"]["link_gap_ms"]
    for left, right in zip(ordered, ordered[1:]):
        g0, g1 = to_ms(left["end"]), to_ms(right["start"])
        if 0 < g1 - g0 <= link:
            ms[g0:g1] = np.linspace(shift[left["id"]], shift[right["id"]], g1 - g0)
    hold = int(round(s["curve"]["hold_ms"]))
    if hold:
        # a note next to silence (an unbridged gap) keeps its shift `hold` ms into the silence, so the
        # transition ramp lies there and not on its first and last voiced sound
        held = ms.copy()
        for i, q in enumerate(ordered):
            a, b = to_ms(q["start"]), to_ms(q["end"])
            prev_end = to_ms(ordered[i - 1]["end"]) if i else None
            next_start = to_ms(ordered[i + 1]["start"]) if i + 1 < len(ordered) else None
            if prev_end is None or a - prev_end > link:
                lo = max(0, a - hold) if prev_end is None else max(a - hold, (prev_end + a + 1) // 2)
                held[lo:a] = shift[q["id"]]
            if next_start is None or next_start - b > link:
                hi = min(len(ms), b + hold) if next_start is None else min(b + hold, (b + next_start) // 2)
                held[b:hi] = shift[q["id"]]
        ms = held
    raw = ms
    width = int(round(s["curve"]["transition_ms"]))
    ms = np.convolve(raw, np.ones(width) / width, mode="same")
    applied_transitions = []
    for time_s, length_ms in transitions:
        t = time_s * sr
        cands = [(abs((l["end"] + r["start"]) / 2 - t), l, r) for l, r in zip(ordered, ordered[1:])]
        if not cands or min(cands, key=lambda c: c[0])[0] > 0.05 * sr:
            raise ValueError(f"transitions: no note boundary within 50 ms of {time_s} s")
        _, left, right = min(cands, key=lambda c: c[0])
        w = int(round(length_ms))
        lo, hi = max(0, to_ms(left["end"]) - w), min(len(ms), to_ms(right["start"]) + w)
        ms[lo:hi] = np.convolve(raw, np.ones(w) / w, mode="same")[lo:hi]
        applied_transitions.append({"left": left["id"], "right": right["id"], "ms": length_ms})

    c = _cents(f0_hz)
    n_frames = len(c)
    term = np.zeros(n_frames)
    st = s["steady"]
    steadied, per_note = [], {}
    ramp = max(1, int(round(st["ramp_ms"] / 1000 / HOP_S)))
    status = {q["id"]: ("attached" if q["id"] in attached else rows.get(q["id"], {}).get("status")) for q in notes}
    for q in notes:
        if (q["end"] - q["start"]) / sr < st["min_s"] or status[q["id"]] not in ("edit", "in_tune"):
            continue
        fa, fb = q["start"] // hop, min(n_frames, q["end"] // hop)
        seg = c[fa:fb]
        ok = ~np.isnan(seg)
        if ok.sum() < 10:
            continue
        seg = np.interp(np.arange(len(seg)), np.flatnonzero(ok), seg[ok])
        k = np.arange(len(seg))
        taper = np.clip(np.minimum(k, len(seg) - 1 - k) / ramp, 0, 1)
        dev = seg - np.median(seg)
        rate = vocal_notes._vibrato(seg)[0] if ok.mean() >= 0.9 else None
        info = {"vibrato_rate_hz": rate, "glide_frames": [0, 0]}
        if st["drift_keep"] == st["vibrato_keep"] and not st["protect_glides"]:
            term[fa:fb] = -(1 - st["drift_keep"]) * dev * taper
        else:
            slow, fast = split_deviation(dev, None if rate is None else 1 / (rate * HOP_S))
            w = np.ones(len(seg))
            if st["protect_glides"]:
                w, info["glide_frames"] = glide_weight(seg)
            term[fa:fb] = -((1 - st["drift_keep"]) * slow + (1 - st["vibrato_keep"]) * fast) * taper * w
        steadied.append(q["id"])
        per_note[q["id"]] = info
    return Curve(ms, term, sr, hop), {"attached": attached, "steadied": steadied, "notes": per_note,
                                      "shift": shift, "transitions": applied_transitions}


def target_curve(n_samples: int, sr: int, notes: list[dict], rows, f0_hz: np.ndarray,
                 settings: dict | None = None, transitions=()) -> tuple[np.ndarray, dict]:
    """Per-sample target shift in cents for samples [0, n_samples) and what the rules did."""
    if isinstance(rows, list):
        rows = {r["id"]: r for r in rows}
    curve, info = build_curve(n_samples, sr, notes, rows, f0_hz, settings, transitions)
    return curve.samples(0, n_samples), info


# ---------------------------------------------------------------------------
# Render and splice
# ---------------------------------------------------------------------------

def _corr(a: np.ndarray, b: np.ndarray) -> float:
    d = np.sqrt(np.dot(a, a) * np.dot(b, b))
    return float(np.dot(a, b) / d) if d > 0 else 0.0


def _window(y: np.ndarray, sl: slice, lag: int) -> np.ndarray:
    a, b = sl.start + lag, sl.stop + lag
    out = np.zeros(sl.stop - sl.start)
    lo, hi = max(a, 0), min(b, len(y))
    if hi > lo:
        out[lo - a:hi - a] = y[lo:hi]
    return out


def _frame_rms(y: np.ndarray, f: int) -> np.ndarray:
    k = len(y) // f
    return np.sqrt((y[:k * f].reshape(k, f) ** 2).mean(1) + 1e-12)


def _level_match(dry: np.ndarray, wet: np.ndarray, m: np.ndarray, sr: int, ms: float) -> np.ndarray:
    """wet scaled to the dry level (per 5 ms, clipped to +-12 dB) within ms of a junction (the
    crossfade), handing over to its own level over the next ms."""
    f = int(round(STEP_FRAME_S * sr))
    k = len(dry) // f
    if k < 2:
        return wet
    ratio = np.clip(20 * np.log10(_frame_rms(dry, f) / _frame_rms(wet, f)), -12, 12)
    ratio_s = np.interp(np.arange(len(dry)), (np.arange(k) + 0.5) * f, ratio)
    full = m >= 1.0
    dist = distance_transform_edt(full) if full.any() and not full.all() else np.zeros(len(m))
    n = ms / 1000 * sr
    weight = np.clip(2 - dist / n, 0, 1)
    weight[(m > 0) & ~full] = 1.0
    return wet * 10 ** (weight * ratio_s / 20)


def splice(dry: np.ndarray, wet: np.ndarray, curve: np.ndarray, voiced_frames: np.ndarray, sr: int,
           settings: dict | None = None) -> tuple[np.ndarray, dict]:
    """The processed audio put into the dry take (round 3's gated splice, plus the optional pop
    countermeasures). voiced_frames: 10 ms frames from sample 0."""
    s = merge_settings({"splice": settings or {}})["splice"]
    n = len(dry)
    hop = int(round(sr * HOP_S))
    win = int(round(s["align_window_ms"] / 1000 * sr))
    max_lag = int(round(s["align_ms"] / 1000 * sr))
    vs = np.asarray(voiced_frames, bool)[np.minimum(np.round(np.arange(n) / hop).astype(int), len(voiced_frames) - 1)]
    edit = _dilate(np.abs(curve) > 0.5, int(s["curve_pad_ms"] / 1000 * sr))
    mb = _dilate(vs, int(s["voiced_pad_ms"] / 1000 * sr)) & edit
    fade = np.hanning(int(round(s["crossfade_ms"] / 1000 * sr)))
    fade = fade / fade.sum()
    # Each stretch is read at its own lag. share: the crossfade weight of the stretches read so far; a
    # neighbour may not overwrite samples that carry weight, the two reads are mixed by their weights.
    out_wet, share, lags = wet.copy(), np.zeros(n), []
    pad = max(2 * win, len(fade))
    for a, b in _runs(mb):
        wins = [slice(max(0, a - win), min(n, a + win)), slice(max(0, b - win), min(n, b + win))]
        best = max(range(-max_lag, max_lag + 1), key=lambda L: sum(_corr(dry[w], _window(wet, w, L)) for w in wins))
        lo, hi = max(0, a - pad), min(n, b + pad)
        read = _window(wet, slice(lo, hi), best)
        inside = np.zeros(b - a + 2 * pad)
        inside[pad:pad + b - a] = 1.0
        weight = np.convolve(inside, fade, mode="same")[lo - (a - pad):hi - (a - pad)]
        before, total = share[lo:hi].copy(), share[lo:hi] + weight
        mixed = (out_wet[lo:hi] * before + read * weight) / np.where(total > 0, total, 1.0)
        out_wet[lo:hi] = np.where(before > 0, mixed, read)
        share[lo:hi] = total
        lags.append(int(best))
    if s["level_match_ms"] > 0:
        m0 = np.clip(np.convolve(mb.astype(float), fade, mode="same"), 0, 1)
        out_wet = _level_match(dry, out_wet, m0, sr, s["level_match_ms"])
    f = int(round(STEP_FRAME_S * sr))
    k = n // f
    rw, rd = _frame_rms(out_wet, f), _frame_rms(dry, f)
    burst = (rw > rd * 10 ** (s["burst_db"] / 20)) & (rw > AUDIBLE_RMS)
    bs = np.zeros(n, bool)
    bs[:k * f] = np.repeat(burst, f)
    final = mb & ~_dilate(bs, f)
    m = np.clip(np.convolve(final.astype(float), fade, mode="same"), 0, 1)
    left_dry = int(np.sum(edit & ~mb))
    burst_frames = int(np.sum(burst & (np.add.reduceat(mb[:k * f], np.arange(0, k * f, f)) > 0))) if k else 0
    return dry * (1 - m) + out_wet * m, {"region_lags": lags, "burst_frames_5ms": burst_frames,
                                         "unvoiced_left_dry_ms": round(left_dry / sr * 1000, 0)}


def _praat_render(x: np.ndarray, sr: int, curve: np.ndarray | None, f0_hz: np.ndarray, tmp: Path,
                  low_hz: float | None = None):
    """Praat overlap-add resynthesis; the analysis floor is 0.75 x the region's 2nd pitch percentile,
    or 0.75 x low_hz when that is lower (the second render for low notes)."""
    import parselmouth
    from parselmouth.praat import call

    from apply_pitch_correct import _read_tier, _write_tier
    v = f0_hz[f0_hz > 0]
    lowest = float(np.percentile(v, 2))
    if low_hz:
        lowest = min(lowest, float(low_hz))
    floor = max(50, round(0.75 * lowest))
    ceil = min(1500, round(1.4 * float(np.percentile(v, 98))))
    manip = call(parselmouth.Sound(x, sampling_frequency=sr), "To Manipulation", 0.01, floor, ceil)
    if curve is not None:
        xmin, xmax, t, val = _read_tier(call(manip, "Extract pitch tier"), tmp)
        k = np.clip(np.round(t * sr).astype(int), 0, len(curve) - 1)
        call([_write_tier(tmp, xmin, xmax, t, val * 2 ** (curve[k] / 1200)), manip], "Replace pitch tier")
    return call(manip, "Get resynthesis (overlap-add)").values[0].astype(np.float64), floor, ceil


def _lag_of(y: np.ndarray, ref: np.ndarray, search: int) -> int:
    yp = np.concatenate((np.zeros(search), y, np.zeros(search)))
    cc = np.correlate(yp[:len(ref) + 2 * search], ref[search:len(ref) - search], mode="valid")
    return int(np.argmax(cc)) - 2 * search


def _align(y: np.ndarray, lag: int, n: int) -> np.ndarray:
    out = y[lag:lag + n] if lag >= 0 else np.concatenate((np.zeros(-lag), y[:n + lag]))
    return np.pad(out, (0, n - len(out)))


# ---------------------------------------------------------------------------
# Gains and diagnostics
# ---------------------------------------------------------------------------

def gain_curve(n_samples: int, sr: int, spans, ramp_ms: float = 15.0) -> np.ndarray:
    """Linear gain for [(start, end, dB)] spans in samples, with a centred Hann ramp of ramp_ms."""
    db = np.zeros(n_samples)
    for a, b, g in spans:
        db[max(0, a):min(n_samples, b)] = g
    w = np.hanning(max(3, int(round(ramp_ms / 1000 * sr))))
    return 10 ** (np.convolve(db, w / w.sum(), mode="same") / 20)


def level_steps(y: np.ndarray, dry: np.ndarray, sr: int, step_db: float = STEP_DB) -> list[float]:
    """Times (s) where the 5 ms level of y steps by more than step_db beyond the dry take's step
    there, while audible (the round-3 pop indicator). Adjacent frames count once."""
    f = int(round(STEP_FRAME_S * sr))
    ry, rd = _frame_rms(y, f), _frame_rms(dry, f)
    if len(ry) < 2:
        return []
    dy, dd = np.diff(20 * np.log10(ry)), np.diff(20 * np.log10(rd))
    audible = (np.maximum(ry[:-1], ry[1:]) > AUDIBLE_RMS) & (np.maximum(rd[:-1], rd[1:]) > AUDIBLE_RMS)
    hit = np.flatnonzero((np.abs(dy - dd) > step_db) & audible)
    if not len(hit):
        return []
    first = hit[np.insert(np.diff(hit) > 1, 0, True)]
    return [round(float((k + 1) * f / sr), 3) for k in first]


def loud_bursts(y: np.ndarray, dry: np.ndarray, sr: int) -> int:
    """5 ms frames where y is more than 6 dB above the dry take while audible."""
    f = int(round(STEP_FRAME_S * sr))
    ry, rd = _frame_rms(y, f), _frame_rms(dry, f)
    return int(np.sum((ry > rd * 2) & (ry > AUDIBLE_RMS)))


def boundary_dips(y: np.ndarray, dry: np.ndarray, sr: int) -> np.ndarray:
    """Lowest level ratio (dB, y vs dry) within 15 ms of each place where y starts or stops
    differing from the dry take, where the dry take is at least -40 dBFS (round 3's dip count)."""
    f = int(round(STEP_FRAME_S * sr))
    ry, rd = _frame_rms(y, f), _frame_rms(dry, f)
    k = len(ry)
    edges = np.flatnonzero(np.diff((np.abs(y - dry) > 0).astype(np.int8)) != 0) // f
    out = []
    for e in np.unique(edges):
        a, b = max(0, e - 3), min(k, e + 4)
        if a < b and rd[a:b].max() >= 0.01:
            out.append(float(20 * np.log10(np.min(ry[a:b] / rd[a:b]))))
    return np.array(out)


def _harmonics_db(x: np.ndarray, centre: int, f0: float, sr: int) -> np.ndarray | None:
    half = ENVELOPE_FFT // 2
    if centre - half < 0 or centre + half > len(x) or f0 <= 0:
        return None
    spec = np.abs(np.fft.rfft(x[centre - half:centre + half] * np.hanning(ENVELOPE_FFT)))
    hz = sr / ENVELOPE_FFT
    h = np.arange(1, int(ENVELOPE_MAX_HZ // f0) + 1)
    if len(h) < 2:
        return None
    bins = np.round(h * f0 / hz).astype(int)
    amp = np.array([spec[max(0, b - 1):b + 2].max() for b in bins])
    db = 20 * np.log10(amp + 1e-12)
    ok = db >= db.max() - ENVELOPE_RANGE_DB
    stop = int(np.argmin(ok)) if not ok.all() else len(ok)       # contiguous from the first harmonic
    return db[:stop] if stop >= 2 else None


def harmonic_envelope_diff(dry: np.ndarray, out: np.ndarray, sr: int, f0_hz: np.ndarray, shift_c: np.ndarray,
                           a: int, b: int) -> float | None:
    """Median over frames [a, b) of the RMS difference (dB) between the dry and edited harmonic
    amplitude envelopes, compared along log frequency (12 points per octave) with the level
    difference removed. The edited harmonics are read at f0 * 2^(shift/1200)."""
    hop = int(round(sr * HOP_S))
    vals = []
    for k in range(a, b):
        f0 = float(f0_hz[k]) if k < len(f0_hz) else 0.0
        if f0 <= 0:
            continue
        f1 = f0 * 2 ** (float(shift_c[k]) / 1200)
        d0, d1 = _harmonics_db(dry, k * hop, f0, sr), _harmonics_db(out, k * hop, f1, sr)
        if d0 is None or d1 is None:
            continue
        lo = np.log2(max(f0, f1))
        hi = np.log2(min(len(d0) * f0, len(d1) * f1))
        if hi - lo < 1 / 12:
            continue
        grid = np.arange(lo, hi + 1e-9, 1 / 12)
        e0 = np.interp(grid, np.log2(f0 * np.arange(1, len(d0) + 1)), d0)
        e1 = np.interp(grid, np.log2(f1 * np.arange(1, len(d1) + 1)), d1)
        diff = e1 - e0
        vals.append(float(np.sqrt(np.mean((diff - diff.mean()) ** 2))))
    return float(np.median(vals)) if len(vals) >= 3 else None


# ---------------------------------------------------------------------------
# The tool
# ---------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load(vocal: Path, notes_path: Path, edits_path: Path):
    report = json.loads(Path(notes_path).read_text(encoding="utf-8"))
    if report.get("tool") != "vocal_notes" or report.get("schema_version", 0) < 2:
        raise ValueError(f"{notes_path}: needs a vocal_notes notes.json with segments (schema 2)")
    frames_path = Path(notes_path).parent / "frames.json"
    if not frames_path.is_file() or _sha256(frames_path) != report["frames_file"]["sha256"]:
        raise ValueError(f"{frames_path}: missing or not the frames.json recorded in {Path(notes_path).name}")
    if content_hash(vocal) != report["input"]["content_hash"]:
        raise ValueError(f"{vocal}: this vocal is not the audio {Path(notes_path).name} was made from")
    edits = json.loads(Path(edits_path).read_text(encoding="utf-8"))
    if edits.get("tool") != "vocal_reference" and edits.get("kind") != "edit":
        raise ValueError(f"{edits_path}: not a vocal_reference proposal or an edit file (kind 'edit')")
    if edits.get("source", {}).get("cover_notes_sha256") != _sha256(notes_path):
        raise ValueError(f"{edits_path}: made for another notes.json (cover_notes_sha256 differs)")
    by_id = {q["id"]: q for q in report["notes"]}
    rows = {}
    for r in edits["notes"]:
        q = by_id.get(r["id"])
        if q is None or abs(q["start_s"] - r["start_s"]) > 1e-6 or abs(q["end_s"] - r["end_s"]) > 1e-6:
            raise ValueError(f"{edits_path}: note {r['id']} does not match notes.json")
        if r.get("status") == "edit" and abs(float(r.get("shift_c", 0))) > MAX_SHIFT_C:
            raise ValueError(f"{edits_path}: note {r['id']} shift_c {r['shift_c']} beyond +-{MAX_SHIFT_C:.0f} cents")
        if abs(float(r.get("gain_db", 0))) > MAX_GAIN_DB:
            raise ValueError(f"{edits_path}: note {r['id']} gain_db {r['gain_db']} beyond +-{MAX_GAIN_DB:.0f} dB")
        rows[r["id"]] = r
    frames = json.loads(frames_path.read_text(encoding="utf-8"))
    return report, frames, edits, rows


def _pitch_follow(out_r, dry_c, curve_f, notes, session, sr, lo_frame):
    co = _cents(vocal_notes.rmvpe_pitch(out_r, sr, session)[0])
    centre, frame = [], []
    for q in notes:
        fa, fb = q["start"] // (sr // 100) - lo_frame, q["end"] // (sr // 100) - lo_frame
        fa, fb = max(0, fa), min(len(co), len(dry_c), len(curve_f), fb)
        if fb - fa < 3 or np.max(np.abs(curve_f[fa:fb]), initial=0) <= 0.5:
            continue
        m0, m1 = int(fa + 0.2 * (fb - fa)), int(fb - 0.2 * (fb - fa))
        both = ~np.isnan(dry_c[m0:m1]) & ~np.isnan(co[m0:m1])
        if both.sum() >= 3:
            centre.append((q["id"], float(np.median((co[m0:m1] - dry_c[m0:m1])[both]) - np.median(curve_f[m0:m1][both]))))
        b2 = ~np.isnan(dry_c[fa:fb]) & ~np.isnan(co[fa:fb])
        frame.extend(((co[fa:fb] - dry_c[fa:fb]) - curve_f[fa:fb])[b2].tolist())
    return centre, frame


def vocal_edit(vocal: Path, notes_path: Path, edits_path: Path, output_dir: Path, start_s: float | None = None,
               end_s: float | None = None, model_path: Path | None = None) -> dict:
    t_start = time.perf_counter()
    report, frames, edits, rows = _load(Path(vocal), Path(notes_path), Path(edits_path))
    settings = merge_settings(edits.get("settings"))
    x, sr = sf.read(vocal, always_2d=True)
    if x.shape[1] != 1:
        raise ValueError(f"{vocal}: vocal_edit edits mono vocals ({x.shape[1]} channels)")
    x = x[:, 0]
    n = len(x)
    hop = int(round(sr * HOP_S))
    pad0 = int(round(float(frames["start_s"]) / HOP_S))
    f0 = np.concatenate([np.zeros(pad0), np.asarray(frames["f0_hz"], dtype=float)])
    f0 = np.pad(f0, (0, max(0, n // hop + 2 - len(f0))))
    notes = [{"id": q["id"], "start": int(round(q["start_s"] * sr)), "end": int(round(q["end_s"] * sr))}
             for q in report["notes"]]
    if start_s is not None or end_s is not None:
        lo_s, hi_s = start_s or 0.0, end_s if end_s is not None else n / sr
        inside = {q["id"] for q in report["notes"] if q["start_s"] >= lo_s - 1e-6 and q["end_s"] <= hi_s + 1e-6}
        rows = {i: (r if i in inside else {**r, "status": "outside_range"}) for i, r in rows.items()}
    transitions = [(float(t["time_s"]), float(t["ms"])) for t in edits.get("transitions", [])]
    for _, ms in transitions:
        if not RANGES[("curve", "transition_ms")][0] <= ms <= RANGES[("curve", "transition_ms")][1]:
            raise ValueError(f"transitions: {ms} ms outside {RANGES[('curve', 'transition_ms')]}")
    curve, info = build_curve(n, sr, notes, rows, f0, edits.get("settings"), transitions)

    # regions: frames where the curve moves, padded and joined
    n_frames = n // hop + 1
    cf = curve.frames(n_frames)
    active = np.abs(cf) > 0.5
    if start_s is not None or end_s is not None:
        a = int(round((lo_s - settings["render"]["pad_s"]) / HOP_S))
        b = int(round((hi_s + settings["render"]["pad_s"]) / HOP_S))
        regions = [(max(0, a), min(n_frames - 1, b))] if active[max(0, a):b].any() else []
    else:
        regions = []
        pad = int(round(settings["render"]["pad_s"] / HOP_S)) + 5
        for a, b in _runs(active):
            a, b = max(0, a - pad), min(n_frames - 1, b + pad)
            if regions and a - regions[-1][1] < settings["render"]["join_s"] / HOP_S:
                regions[-1] = (regions[-1][0], b)
            else:
                regions.append((a, b))
    praat_unvoiced = {q["id"] for q in report["notes"] if "praat_unvoiced" in (q.get("flags") or [])}
    out = x.copy()
    region_info, splice_info = [], {"region_lags": [], "burst_frames_5ms": 0, "unvoiced_left_dry_ms": 0.0}
    session = vocal_notes.load_rmvpe(Path(model_path)) if model_path else None
    centre_err, frame_err = [], []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for a, b in regions:
            lo, hi = a * hop, min(n, b * hop)
            xr = x[lo:hi]
            fr = f0[a:a + (hi - lo) // hop + 1]
            if not (fr > 0).any():
                continue
            cr = curve.samples(lo, hi)
            t0 = time.perf_counter()
            ident, floor, ceil = _praat_render(xr, sr, None, fr, tmp)
            lag = _lag_of(ident, xr, int(round(0.002 * sr)))
            wet = _align(_praat_render(xr, sr, cr, fr, tmp)[0], lag, len(xr))
            # notes the curve moves whose median pitch is under LOW_NOTE_MARGIN x the region's floor:
            # a second render with a floor under them, used only around them (lowering the whole
            # region's floor changes the other notes' render). Notes Praat hears as unvoiced
            # (vocal_notes' praat_unvoiced flag) have no pitch to come out at a harmonic.
            low = []
            for q in notes:
                qa, qb = q["start"] // hop, q["end"] // hop + 1
                fq = f0[qa:qb]
                if (q["start"] < hi and q["end"] > lo and active[qa:qb].any() and (fq > 0).any()
                        and q["id"] not in praat_unvoiced):
                    med = float(np.median(fq[fq > 0]))
                    if med < LOW_NOTE_MARGIN * floor:
                        low.append((q, med))
            low_info = {}
            if low:
                ident2, floor2, _ = _praat_render(xr, sr, None, fr, tmp, min(m for _, m in low))
                lag2 = _lag_of(ident2, xr, int(round(0.002 * sr)))
                wet2 = _align(_praat_render(xr, sr, cr, fr, tmp, min(m for _, m in low))[0], lag2, len(xr))
                pad = int(round((settings["splice"]["curve_pad_ms"] + settings["splice"]["crossfade_ms"]) / 1000 * sr))
                m2 = np.zeros(len(xr))
                for q, _ in low:
                    m2[max(0, q["start"] - lo - pad):max(0, min(len(xr), q["end"] - lo + pad))] = 1.0
                ramp = max(1, int(round(settings["splice"]["crossfade_ms"] / 1000 * sr)))
                m2 = np.clip(np.convolve(m2, np.ones(ramp) / ramp, mode="same"), 0, 1)
                wet = wet * (1 - m2) + wet2 * m2
                low_info = {"low_floor_hz": floor2, "low_floor_notes": sorted(q["id"] for q, _ in low)}
            spliced, si = splice(xr, wet, cr, fr > 0, sr, settings["splice"])
            out[lo:hi] = spliced
            splice_info["region_lags"] += si["region_lags"]
            splice_info["burst_frames_5ms"] += si["burst_frames_5ms"]
            splice_info["unvoiced_left_dry_ms"] += si["unvoiced_left_dry_ms"]
            region_info.append({"start_s": round(lo / sr, 3), "end_s": round(hi / sr, 3), "praat_floor_hz": floor,
                                "praat_ceiling_hz": ceil, "engine_lag_samples": lag, **low_info,
                                "render_s": round(time.perf_counter() - t0, 2)})
            if session is not None:
                ce, fe = _pitch_follow(spliced, _cents(fr), cr[::hop], [q for q in notes if lo <= q["start"] < hi],
                                       session, sr, a)
                centre_err += ce
                frame_err += fe

    # note gains: the note and its attached sounds
    gains = {i: float(r["gain_db"]) for i, r in rows.items() if r.get("gain_db") and r.get("status") != "outside_range"}
    spans = []
    for q in report["notes"]:
        if q["id"] in gains:
            spans.append((int(round(q["start_s"] * sr)), int(round(q["end_s"] * sr)), gains[q["id"]]))
    for seg in report.get("segments", []):
        if seg.get("note_id") in gains and seg["kind"] != "silence":
            spans.append((int(round(seg["start_s"] * sr)), int(round(seg["end_s"] * sr)), gains[seg["note_id"]]))
    ramp = settings["gain"]["ramp_ms"]
    margin = int(round(ramp / 1000 * sr)) + 1
    for a, b, g in spans:
        lo, hi = max(0, a - margin), min(n, b + margin)
        local = [(sa - lo, sb - lo, gg) for sa, sb, gg in spans if sb > lo and sa < hi]
        out[lo:hi] = x_gain = out[lo:hi] * gain_curve(hi - lo, sr, local, ramp)
        del x_gain

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    wav = output_dir / "edited.wav"
    sf.write(wav, out.astype(np.float32), sr, subtype="FLOAT")
    out = sf.read(wav)[0]                                  # measure what was written

    edited_notes = sorted(i for i, v in info["shift"].items() if v != 0.0)
    envelope = []
    for q in notes:
        if q["id"] not in edited_notes and q["id"] not in info["steadied"]:
            continue
        fa, fb = q["start"] // hop, q["end"] // hop
        m0, m1 = int(fa + 0.2 * (fb - fa)), int(fb - 0.2 * (fb - fa))
        v = harmonic_envelope_diff(x, out, sr, f0, cf, m0, m1)
        if v is not None:
            envelope.append({"id": q["id"], "start_s": round(q["start"] / sr, 3), "diff_db": round(v, 2)})
    dips = boundary_dips(out, x, sr)
    steps = level_steps(out, x, sr)
    metrics = {"level_steps_4db": len(steps), "level_step_times_s": steps, "loud_bursts_5ms": loud_bursts(out, x, sr),
               "dips_below_3db": int(np.sum(dips < -3)), "worst_dip_db": round(float(dips.min()), 1) if len(dips) else None}
    if session is not None and centre_err:
        ce, fe = np.abs(np.array([e for _, e in centre_err])), np.abs(np.array(frame_err))
        worst = sorted(centre_err, key=lambda e: -abs(e[1]))[:10]
        metrics["pitch_follow"] = {"notes": len(ce), "centre_error_median_c": round(float(np.median(ce)), 1),
                                   "centre_error_max_c": round(float(np.max(ce)), 1),
                                   "frame_error_p95_c": round(float(np.percentile(fe, 95)), 1),
                                   "worst": [{"id": i, "centre_error_c": round(e, 1)} for i, e in worst]}
    result = {
        "schema_version": 1, "tool": "vocal_edit",
        "inputs": {"vocal": str(Path(vocal).resolve()), "vocal_content_hash": report["input"]["content_hash"],
                   "notes": str(Path(notes_path).resolve()), "notes_sha256": _sha256(notes_path),
                   "edits": str(Path(edits_path).resolve()), "edits_sha256": _sha256(edits_path),
                   "range_s": None if start_s is None and end_s is None else [start_s, end_s]},
        "settings": settings, "transitions": info["transitions"],
        "notes": {"edited": edited_notes, "attached": {str(k): v for k, v in sorted(info["attached"].items())},
                  "steadied": sorted(info["steadied"]), "gain": {str(k): v for k, v in sorted(gains.items())},
                  "steady_detail": {str(k): v for k, v in sorted(info["notes"].items())}},
        "regions": region_info, "splice": splice_info, "metrics": metrics,
        "harmonic_envelope": {"note": "dB RMS difference of the harmonic envelopes, level removed; a pointer "
                                      "for listening, not a verdict", "top": sorted(envelope, key=lambda e: -e["diff_db"])[:10],
                              "notes": envelope},
        "output": {"path": str(wav.resolve()), "sha256": _sha256(wav), "content_hash": content_hash(wav), "sample_rate": sr,
                   "samples": n, "subtype": "FLOAT"},
        "timing_s": round(time.perf_counter() - t_start, 1),
    }
    (output_dir / "report.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    (output_dir / "report.txt").write_text(_table(result), encoding="utf-8")
    return result


def _table(r: dict) -> str:
    m = r["metrics"]
    lines = [f"vocal_edit: {r['inputs']['vocal']}",
             f"notes edited {len(r['notes']['edited'])}, attached {len(r['notes']['attached'])}, "
             f"steadied {len(r['notes']['steadied'])}, gains {len(r['notes']['gain'])}",
             f"regions {len(r['regions'])}, render {sum(g['render_s'] for g in r['regions']):.1f} s, "
             f"burst fallbacks {r['splice']['burst_frames_5ms']} x 5 ms, unvoiced left dry {r['splice']['unvoiced_left_dry_ms']:.0f} ms",
             f"level steps > 4 dB {m['level_steps_4db']}, loud bursts {m['loud_bursts_5ms']}, "
             f"dips below -3 dB {m['dips_below_3db']} (worst {m['worst_dip_db']})"]
    if "pitch_follow" in m:
        p = m["pitch_follow"]
        lines.append(f"pitch follow: centre error median {p['centre_error_median_c']} c, max {p['centre_error_max_c']} c, "
                     f"frame error p95 {p['frame_error_p95_c']} c ({p['notes']} notes)")
    lines.append("harmonic-envelope difference, top notes (a pointer for listening):")
    lines += [f"  note {e['id']:4d} at {e['start_s']:8.3f} s  {e['diff_db']:5.2f} dB" for e in r["harmonic_envelope"]["top"]]
    lines.append(f"output: {r['output']['path']}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("vocal", type=Path, help="The mono vocal WAV the notes were made from")
    parser.add_argument("notes", type=Path, help="vocal_notes notes.json (frames.json beside it)")
    parser.add_argument("edits", type=Path, help="edits.json (vocal_reference proposal or an edit file)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--start", type=float, default=None, help="Edit only notes inside [start, end] s")
    parser.add_argument("--end", type=float, default=None)
    parser.add_argument("--model", type=Path, default=None, help="RMVPE ONNX: also measure how the output follows the target")
    args = parser.parse_args()
    r = vocal_edit(args.vocal, args.notes, args.edits, args.output_dir, args.start, args.end, args.model)
    print(_table(r), end="")


if __name__ == "__main__":
    main()
