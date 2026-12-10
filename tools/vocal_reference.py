"""Align a cover vocal to the original song's vocal and propose per-note pitch targets
(analysis only; no audio is read or changed).

Inputs are two vocal_notes outputs (notes.json with segments, schema 2, and its frames.json):
the cover take and the original's separated vocal stem.

Steps:
  1. Reference quality: an original frame is reliable when RMVPE voices it and Praat agrees within
     50 cents. A note's reference quality is the reliable share of the original frames its target
     is read from; the summary gives the share per 10 s window.
  2. Global offset: cross-correlation of the two voicing masks (cover time = original time + offset).
  3. Band DTW: frame-by-frame alignment within +-band-ms of the global offset (cost: voicing
     mismatch 1, both voiced: octave-folded pitch distance up to 2 semitones, scaled to 0.5; a
     step that holds one side pays 0.05). The DTW path only pairs notes.
  4. Voiced-onset anchors: each cover note that starts after a gap (onset_kind other than
     pitch_change) is paired with the original's gap-onset note within 200 ms of its DTW position
     that overlaps its mapped span most. The time map runs straight through the paired voiced
     onsets (linear in between, a constant offset outside).
  5. Residual comparison: per pair, the onset lag minus the local trend (median DTW offset over
     5 s), measured once at the voiced onsets and once at the energy onsets (the attached
     consonant's start) of the same pair. Whichever leaves the smaller median |residual| is the
     steadier timing anchor for this song (the plan's hypothesis: voiced).
  6. Per-note targets (the stage-1 rules): cover centre = median of the note's middle 60 %; the
     original is read over the mapped middle, searched +-40 ms for its most stable stretch (lowest
     IQR, needing 70 % voiced frames; the stretch nearest the map within 5 c of that IQR wins);
     shift = octave-folded difference. Status: short (< 0.1 s),
     unstable (cover IQR > 80 c), no_reference, unclear_reference (reference IQR > 50 c or quality
     < 0.5), in_tune (|shift| < 10 c), too_far (> 120 c), edit.

Outputs (in --output-dir): reference.json (provenance, offset, quality, pairs, residual
comparison), edits.json (the per-note proposal for the editor; shifts apply only to "edit"
notes, onset_lag_ms is a measurement and is not applied) and reference.txt (a table).
Targets come from a separated stem and a heuristic alignment: listen before applying them.

Usage:
  python tools/vocal_reference.py cover/notes.json original/notes.json --output-dir DIR
      [--band-ms 500] [--max-offset-s 10]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

import vocal_notes

HOP_S = 0.01
BAND_MS = 500.0
MAX_OFFSET_S = 10.0
PAIR_TOL_MS = 200.0
TREND_S = 5.0
REF_SEARCH_MS = 40.0
IQR_SLACK_C = 5.0          # the nearest stretch within this many cents of the steadiest one wins
STEP_PENALTY = 0.05
PITCH_CAP_C, PITCH_WEIGHT = 200.0, 0.5
AGREEMENT_CENTS = vocal_notes.AGREEMENT_CENTS
MIN_SHIFT_C, MAX_SHIFT_C, MIN_NOTE_S, MAX_IQR_C, MAX_REF_IQR_C = 10.0, 120.0, 0.10, 80.0, 50.0
MIN_REF_VOICED, MIN_REF_QUALITY = 0.7, 0.5
QUALITY_WINDOW_S = 10.0
_BIG = 1e9


@dataclass
class Track:
    """Frame arrays on an absolute 10 ms grid (frame k at k * HOP_S) and notes with [a, b) frames."""
    start_s: float
    cents: np.ndarray          # RMVPE pitch, NaN = unvoiced
    praat: np.ndarray          # Praat pitch, NaN = unvoiced
    salience: np.ndarray
    notes: list[dict]          # id, a, b, centre_c, iqr_c, onset_kind, energy_a, flags


def _fold(d):
    return (np.asarray(d, dtype=float) + 600.0) % 1200.0 - 600.0


def make_track(start_s: float, cents, salience, praat_cents, parts, onset_kinds=None, energy_frames=None) -> Track:
    """Track from frame arrays starting at start_s and note frame ranges relative to them."""
    pad = int(round(start_s / HOP_S))
    c = np.concatenate([np.full(pad, np.nan), np.asarray(cents, dtype=float)])
    p = np.concatenate([np.full(pad, np.nan), np.asarray(praat_cents, dtype=float)])
    s = np.concatenate([np.zeros(pad), np.asarray(salience, dtype=float)])
    notes = []
    for i, (a, b) in enumerate(parts):
        d = vocal_notes.describe_note(c, s, p, a + pad, b + pad)
        notes.append({"id": i + 1, "a": a + pad, "b": b + pad, "centre_c": d["centre_midi"] * 100,
                      "iqr_c": d["iqr_c"], "flags": d["flags"],
                      "onset_kind": onset_kinds[i] if onset_kinds else
                      ("pitch_change" if i and parts[i - 1][1] == a else "after_silence"),
                      "energy_a": (energy_frames[i] if energy_frames else a) + pad})
    return Track(start_s, c, p, s, notes)


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_track(notes_path: Path) -> tuple[Track, dict]:
    """A Track from a vocal_notes notes.json (schema 2) and the frames.json beside it."""
    notes_path = Path(notes_path)
    report = json.loads(notes_path.read_text(encoding="utf-8"))
    if report.get("tool") != "vocal_notes" or report.get("schema_version", 0) < 2:
        raise ValueError(f"{notes_path}: needs a vocal_notes notes.json with segments (schema 2); "
                         f"got schema {report.get('schema_version')}: re-run tools/vocal_notes.py")
    frames_path = notes_path.parent / "frames.json"
    if not frames_path.is_file():
        raise ValueError(f"{notes_path}: frames.json not found beside it")
    if _sha256(frames_path) != report["frames_file"]["sha256"]:
        raise ValueError(f"{frames_path}: frames.json does not match the hash recorded in {notes_path.name}")
    frames = json.loads(frames_path.read_text(encoding="utf-8"))
    start = float(frames["start_s"])
    pad = int(round(start / HOP_S))

    def cents(hz):
        hz = np.asarray(hz, dtype=float)
        return np.concatenate([np.full(pad, np.nan), vocal_notes.to_cents(hz)])

    track = Track(start, cents(frames["f0_hz"]), cents(frames["praat_hz"]),
                  np.concatenate([np.zeros(pad), np.asarray(frames["salience"], dtype=float)]), [])
    for q in report["notes"]:
        track.notes.append({"id": q["id"], "a": int(round(q["start_s"] / HOP_S)), "b": int(round(q["end_s"] / HOP_S)),
                            "centre_c": q["centre_midi"] * 100, "iqr_c": q["iqr_c"], "flags": q.get("flags", []),
                            "onset_kind": q["onset_kind"], "energy_a": int(round(q["energy_onset_s"] / HOP_S))})
    provenance = {"notes_path": str(notes_path.resolve()), "notes_sha256": _sha256(notes_path),
                  "frames_sha256": report["frames_file"]["sha256"],
                  "audio": report["input"].get("path"), "audio_content_hash": report["input"].get("content_hash")}
    return track, provenance


# ---------------------------------------------------------------------------
# Reference quality
# ---------------------------------------------------------------------------

def reference_quality(original: Track) -> tuple[np.ndarray, dict]:
    voiced = np.isfinite(original.cents)
    both = voiced & np.isfinite(original.praat)
    reliable = np.zeros(len(voiced), bool)
    reliable[both] = np.abs(original.praat[both] - original.cents[both]) <= AGREEMENT_CENTS
    w = int(round(QUALITY_WINDOW_S / HOP_S))
    windows = []
    for a in range(0, len(voiced), w):
        v = int(voiced[a:a + w].sum())
        if v:
            windows.append({"start_s": round(a * HOP_S, 2), "end_s": round(min(a + w, len(voiced)) * HOP_S, 2),
                            "voiced_pct": round(100 * v / len(voiced[a:a + w]), 1),
                            "reliable_pct_of_voiced": round(100 * reliable[a:a + w].sum() / v, 1)})
    summary = {"voiced_frames": int(voiced.sum()),
               "reliable_pct_of_voiced": round(100 * reliable.sum() / voiced.sum(), 1) if voiced.any() else None,
               "windows": windows}
    return reliable, summary


# ---------------------------------------------------------------------------
# Alignment
# ---------------------------------------------------------------------------

def global_offset(cover: Track, original: Track, max_offset_s: float = MAX_OFFSET_S) -> dict:
    """Lag (frames) maximising the correlation of the voicing masks: cover frame i ~ original i - lag."""
    c = np.isfinite(cover.cents).astype(float)
    o = np.isfinite(original.cents).astype(float)
    c, o = c - c.mean(), o - o.mean()
    n = 1 << int(np.ceil(np.log2(len(c) + len(o))))
    xc = np.fft.irfft(np.fft.rfft(c, n) * np.conj(np.fft.rfft(o, n)), n)
    lags = np.where(np.arange(n) < n // 2, np.arange(n), np.arange(n) - n)
    ok = np.abs(lags) <= int(round(max_offset_s / HOP_S))
    best = int(np.argmax(np.where(ok, xc, -np.inf)))
    lag = int(lags[best])
    norm = np.sqrt(np.sum(c ** 2) * np.sum(o ** 2)) or 1.0
    away = ok & (np.abs(lags - lag) > 20)
    second = float(np.max(xc[away])) if away.any() else 0.0
    return {"frames": lag, "offset_s": round(lag * HOP_S, 3), "correlation": round(float(xc[best] / norm), 3),
            "next_best_ratio": round(second / float(xc[best]), 3) if xc[best] > 0 else None}


def band_dtw(cover: Track, original: Track, lag: int, band: int) -> np.ndarray:
    """Original frame matched to every cover frame, within +-band frames of i - lag (frames before
    or after the original count as unvoiced)."""
    n_c, n_o = len(cover.cents), len(original.cents)
    k = np.arange(-band, band + 1)
    width = len(k)
    acc = np.empty(width)
    choice = np.zeros((n_c, width), np.int8)
    cv_all = np.isfinite(cover.cents)
    ov_all = np.isfinite(original.cents)

    def cost(rows: np.ndarray) -> np.ndarray:
        j = rows[:, None] - lag + k[None, :]
        inside = (j >= 0) & (j < n_o)
        jc = np.clip(j, 0, n_o - 1)
        cv = cv_all[rows][:, None]
        ov = ov_all[jc] & inside
        with np.errstate(invalid="ignore"):
            d = np.abs(_fold(original.cents[jc] - cover.cents[rows][:, None]))
        pitch = np.minimum(np.nan_to_num(d, nan=0.0), PITCH_CAP_C) / PITCH_CAP_C * PITCH_WEIGHT
        return np.where(cv & ov, pitch, np.where(cv ^ ov, 1.0, 0.0))   # outside the original: unvoiced

    block = 2000
    first = True
    for r0 in range(0, n_c, block):
        rows = np.arange(r0, min(n_c, r0 + block))
        cst = cost(rows)
        for t, i in enumerate(rows):
            if first:
                acc = cst[t].copy()
                first = False
                continue
            vert = np.r_[acc[1:], _BIG] + STEP_PENALTY        # original frame held
            skip = np.r_[_BIG, acc[:-1]] + STEP_PENALTY       # original frame skipped
            best = np.minimum(np.minimum(acc, vert), skip)
            choice[i] = np.where(best == acc, 0, np.where(best == vert, 1, 2))
            acc = cst[t] + best
    path = np.empty(n_c, int)
    kk = int(np.argmin(acc))
    for i in range(n_c - 1, -1, -1):
        path[i] = kk
        if i:
            kk += (0, 1, -1)[choice[i, kk]]
    return np.arange(n_c) - lag + k[path]


def _trend(jmap: np.ndarray, voiced: np.ndarray, frame: int) -> float:
    half = int(round(TREND_S / 2 / HOP_S))
    lo, hi = max(0, frame - half), min(len(jmap), frame + half + 1)
    idx = np.arange(lo, hi)[voiced[lo:hi]]
    if not len(idx):
        idx = np.arange(lo, hi)
    return float(np.median(idx - jmap[idx]))


def pair_onsets(cover: Track, original: Track, jmap: np.ndarray) -> list[dict]:
    """Cover gap-onset notes paired with the original's (monotonic, one to one)."""
    tol = int(round(PAIR_TOL_MS / 1000 / HOP_S))
    candidates = [p for p in original.notes if p["onset_kind"] != "pitch_change"]
    voiced = np.isfinite(cover.cents)
    pairs, last = [], -1
    for q in cover.notes:
        if q["onset_kind"] == "pitch_change" or q["a"] >= len(jmap):
            continue
        at = jmap[q["a"]]
        span = jmap[q["a"]:min(q["b"], len(jmap))]
        lo, hi = int(span.min()), int(span.max()) + 1
        best = None
        for p in candidates:
            if p["a"] <= last or abs(p["a"] - at) > tol:
                continue
            overlap = min(hi, p["b"]) - max(lo, p["a"])
            if overlap <= 0:
                continue
            key = (overlap, -abs(p["a"] - at))
            if best is None or key > best[0]:
                best = (key, p)
        if best is None:
            continue
        p = best[1]
        last = p["a"]
        trend = _trend(jmap, voiced, q["a"])
        pairs.append({"cover_id": q["id"], "original_id": p["id"],
                      "cover_voiced_s": round(q["a"] * HOP_S, 3), "original_voiced_s": round(p["a"] * HOP_S, 3),
                      "cover_energy_s": round(q["energy_a"] * HOP_S, 3),
                      "original_energy_s": round(p["energy_a"] * HOP_S, 3),
                      "trend_s": round(trend * HOP_S, 3),
                      "residual_voiced_ms": round((q["a"] - p["a"] - trend) * HOP_S * 1000, 1),
                      "residual_energy_ms": round((q["energy_a"] - p["energy_a"] - trend) * HOP_S * 1000, 1),
                      "consonant": bool(q["energy_a"] != q["a"] or p["energy_a"] != p["a"]),
                      "_a": q["a"], "_oa": p["a"]})
    return pairs


def _spread(values: list[float]) -> dict | None:
    if not values:
        return None
    v = np.abs(np.asarray(values))
    return {"median_abs_ms": round(float(np.median(v)), 1), "p90_abs_ms": round(float(np.percentile(v, 90)), 1),
            "mean_ms": round(float(np.mean(values)), 1)}


def onset_residuals(pairs: list[dict]) -> dict:
    def compare(subset):
        voiced = _spread([p["residual_voiced_ms"] for p in subset])
        energy = _spread([p["residual_energy_ms"] for p in subset])
        if voiced is None:
            smaller = None
        elif voiced["median_abs_ms"] < energy["median_abs_ms"]:
            smaller = "voiced"
        elif voiced["median_abs_ms"] > energy["median_abs_ms"]:
            smaller = "energy"
        else:
            smaller = "equal"
        return {"pairs": len(subset), "voiced": voiced, "energy": energy, "smaller": smaller}

    result = compare(pairs)
    result["with_consonant"] = compare([p for p in pairs if p["consonant"]])
    result["trend"] = f"median DTW offset over {TREND_S:g} s around the cover onset"
    return result


def time_map(pairs: list[dict], lag: int) -> Callable[[float], float]:
    """Cover frame -> original frame: straight through the paired voiced onsets."""
    if not pairs:
        return lambda i: float(i) - lag
    xs = np.array([p["_a"] for p in pairs], dtype=float)
    ys = np.array([p["_oa"] for p in pairs], dtype=float)

    def f(i: float) -> float:
        if i <= xs[0]:
            return float(i - (xs[0] - ys[0]))
        if i >= xs[-1]:
            return float(i - (xs[-1] - ys[-1]))
        return float(np.interp(i, xs, ys))
    return f


def align(cover: Track, original: Track, band_ms: float = BAND_MS, max_offset_s: float = MAX_OFFSET_S) -> dict:
    offset = global_offset(cover, original, max_offset_s)
    jmap = band_dtw(cover, original, offset["frames"], int(round(band_ms / 1000 / HOP_S)))
    pairs = pair_onsets(cover, original, jmap)
    return {"offset": offset, "jmap": jmap, "pairs": pairs, "onset_residuals": onset_residuals(pairs),
            "time_map": time_map(pairs, offset["frames"])}


# ---------------------------------------------------------------------------
# Per-note targets
# ---------------------------------------------------------------------------

def reference_targets(cover: Track, original: Track, alignment: dict | None = None) -> dict:
    al = alignment or align(cover, original)
    tmap, lag = al["time_map"], al["offset"]["frames"]
    reliable, quality = reference_quality(original)
    paired = {p["cover_id"]: p for p in al["pairs"]}
    search = int(round(REF_SEARCH_MS / 1000 / HOP_S))
    n_o = len(original.cents)
    rows = []
    for q in cover.notes:
        a, b = q["a"], q["b"]
        n = b - a
        m0, m1 = a + int(round(0.2 * n)), a + int(round(0.8 * n))
        m1 = max(m1, m0 + 1)
        row = {"id": q["id"], "start_s": round(a * HOP_S, 3), "end_s": round(b * HOP_S, 3),
               "dur_s": round(n * HOP_S, 3), "onset_kind": q["onset_kind"],
               "cover_midi": round(q["centre_c"] / 100, 3), "cover_iqr_c": q["iqr_c"], "shift_c": 0.0,
               "ref_start_s": round(tmap(a) * HOP_S, 3)}
        if q["id"] in paired:
            p = paired[q["id"]]
            row["onset_lag_ms"] = round((p["_a"] - p["_oa"] - lag) * HOP_S * 1000, 1)
            row["anchor_original_id"] = p["original_id"]
        mid = cover.cents[m0:m1]
        if n * HOP_S < MIN_NOTE_S or np.isfinite(mid).sum() < 3:
            rows.append({**row, "status": "short"})
            continue
        if q["iqr_c"] > MAX_IQR_C:
            rows.append({**row, "status": "unstable"})
            continue
        base = np.round([tmap(i) for i in range(m0, m1)]).astype(int)
        found, best_voiced = [], 0.0
        for s in range(-search, search + 1):
            j = base + s
            if j.min() < 0 or j.max() >= n_o:
                continue
            o = original.cents[j]
            ok = np.isfinite(o)
            best_voiced = max(best_voiced, float(ok.mean()))
            if ok.mean() < MIN_REF_VOICED:
                continue
            found.append((float(np.subtract(*np.percentile(o[ok], [75, 25]))), s, float(np.median(o[ok])),
                          float(reliable[j].mean()), float(ok.mean())))
        if not found:
            rows.append({**row, "status": "no_reference", "ref_voiced": round(best_voiced, 2)})
            continue
        steadiest = min(f[0] for f in found)
        ref_iqr, s, ref_c, ref_q, ref_v = min((f for f in found if f[0] <= steadiest + IQR_SLACK_C),
                                              key=lambda f: (abs(f[1]), f[0]))
        row.update(ref_iqr_c=round(ref_iqr, 1), ref_quality=round(ref_q, 2), ref_voiced=round(ref_v, 2),
                   ref_search_ms=round(s * HOP_S * 1000))
        if ref_iqr > MAX_REF_IQR_C or ref_q < MIN_REF_QUALITY:
            rows.append({**row, "status": "unclear_reference"})
            continue
        shift = float(_fold(ref_c - q["centre_c"]))
        row["target_midi"] = round((q["centre_c"] + shift) / 100, 3)
        if abs(shift) < MIN_SHIFT_C:
            rows.append({**row, "status": "in_tune", "shift_c_unapplied": round(shift, 1)})
        elif abs(shift) > MAX_SHIFT_C:
            rows.append({**row, "status": "too_far", "shift_c_unapplied": round(shift, 1)})
        else:
            rows.append({**row, "status": "edit", "shift_c": round(shift, 1)})
    return {"notes": rows, "reference_quality": quality}


# ---------------------------------------------------------------------------
# Tool
# ---------------------------------------------------------------------------

def _settings(band_ms: float, max_offset_s: float) -> dict:
    return {"band_ms": band_ms, "max_offset_s": max_offset_s, "pair_tolerance_ms": PAIR_TOL_MS,
            "trend_s": TREND_S, "ref_search_ms": REF_SEARCH_MS, "iqr_slack_c": IQR_SLACK_C, "step_penalty": STEP_PENALTY,
            "pitch_cap_c": PITCH_CAP_C, "pitch_weight": PITCH_WEIGHT, "agreement_cents": AGREEMENT_CENTS,
            "min_shift_c": MIN_SHIFT_C, "max_shift_c": MAX_SHIFT_C, "min_note_s": MIN_NOTE_S,
            "max_iqr_c": MAX_IQR_C, "max_ref_iqr_c": MAX_REF_IQR_C, "min_ref_voiced": MIN_REF_VOICED,
            "min_ref_quality": MIN_REF_QUALITY}


def vocal_reference(cover_notes: Path, original_notes: Path, output_dir: Path, band_ms: float = BAND_MS,
                    max_offset_s: float = MAX_OFFSET_S) -> dict:
    t_start = time.perf_counter()
    if not band_ms > 0 or not max_offset_s > 0:
        raise ValueError("band_ms and max_offset_s must be positive")
    cover, cover_src = load_track(cover_notes)
    original, original_src = load_track(original_notes)
    al = align(cover, original, band_ms, max_offset_s)
    targets = reference_targets(cover, original, al)
    rows = targets["notes"]
    statuses = {}
    for r in rows:
        statuses[r["status"]] = statuses.get(r["status"], 0) + 1
    pairs = [{k: v for k, v in p.items() if not k.startswith("_")} for p in al["pairs"]]
    shifts = [r["shift_c"] for r in rows if r["status"] == "edit"]
    report = {
        "schema_version": 1,
        "tool": "vocal_reference",
        "inputs": {"cover": cover_src, "original": original_src},
        "settings": _settings(band_ms, max_offset_s),
        "global_offset": {**al["offset"], "meaning": "cover time = original time + offset_s"},
        "reference_quality": targets["reference_quality"],
        "alignment": {"cover_gap_onsets": sum(q["onset_kind"] != "pitch_change" for q in cover.notes),
                      "pairs": len(pairs), "onset_residuals": al["onset_residuals"], "anchors": pairs},
        "summary": {"notes": len(rows), "statuses": statuses,
                    "edit_median_abs_shift_c": (round(float(np.median(np.abs(shifts))), 1) if shifts else None)},
        "timing_s": {"total": round(time.perf_counter() - t_start, 1)},
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ref_path = output_dir / "reference.json"
    ref_path.write_text(json.dumps(report, indent=1, allow_nan=False), encoding="utf-8")
    edits = {
        "schema_version": 1,
        "tool": "vocal_reference",
        "kind": "proposal",
        "source": {"cover_notes": cover_src["notes_path"], "cover_notes_sha256": cover_src["notes_sha256"],
                   "reference_json_sha256": _sha256(ref_path)},
        "rules": {k: report["settings"][k] for k in ("min_shift_c", "max_shift_c", "min_note_s", "max_iqr_c",
                                                     "max_ref_iqr_c", "min_ref_voiced", "min_ref_quality")},
        "note": "shift_c applies to status 'edit' only; onset_lag_ms (cover voiced onset minus the original's, "
                "after the global offset) is a measurement, not an edit.",
        "notes": rows,
    }
    (output_dir / "edits.json").write_text(json.dumps(edits, indent=1, allow_nan=False), encoding="utf-8")
    (output_dir / "reference.txt").write_text(_table(report, rows), encoding="utf-8")
    res = al["onset_residuals"]
    print(f"vocal_reference: offset {al['offset']['offset_s']:+.2f} s, {len(pairs)} onset pairs, "
          f"residual |median| voiced {res['voiced'] and res['voiced']['median_abs_ms']} ms / energy "
          f"{res['energy'] and res['energy']['median_abs_ms']} ms, statuses {statuses} -> {output_dir}")
    return report


def _table(report: dict, rows: list[dict]) -> str:
    off, res = report["global_offset"], report["alignment"]["onset_residuals"]
    q = report["reference_quality"]

    def spread(s):
        return "-" if s is None else f"median |r| {s['median_abs_ms']} ms, p90 {s['p90_abs_ms']} ms"
    lines = [f"vocal_reference: {report['inputs']['cover']['notes_path']}",
             f"  against {report['inputs']['original']['notes_path']}",
             f"global offset {off['offset_s']:+.3f} s (cover later when positive), correlation {off['correlation']}",
             f"reference quality: {q['reliable_pct_of_voiced']} % of the original's voiced frames confirmed by Praat",
             f"onset pairs {res['pairs']}: voiced {spread(res['voiced'])}; energy {spread(res['energy'])}; "
             f"smaller: {res['smaller']}",
             f"  pairs with a consonant {res['with_consonant']['pairs']}: voiced {spread(res['with_consonant']['voiced'])}; "
             f"energy {spread(res['with_consonant']['energy'])}",
             f"statuses: {report['summary']['statuses']}",
             f"{'id':>4} {'start_s':>9} {'dur_s':>6} {'onset':>15} {'cover':>7} {'target':>7} {'shift':>7} "
             f"{'ref_iqr':>7} {'qual':>5} {'lag_ms':>7}  status"]
    for r in rows:
        def opt(key, fmt):
            v = r.get(key)
            return format(v, fmt) if v is not None else "-"
        shift = r["shift_c"] if r["status"] == "edit" else r.get("shift_c_unapplied")
        lines.append(f"{r['id']:>4} {r['start_s']:>9.3f} {r['dur_s']:>6.3f} {r['onset_kind']:>15} "
                     f"{r['cover_midi']:>7.2f} {opt('target_midi', '.2f'):>7} "
                     f"{format(shift, '+.1f') if shift is not None else '-':>7} {opt('ref_iqr_c', '.1f'):>7} "
                     f"{opt('ref_quality', '.2f'):>5} {opt('onset_lag_ms', '+.0f'):>7}  {r['status']}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Align a cover vocal to the original's vocal (vocal_notes outputs) "
                                                 "and propose per-note pitch targets -> reference.json, edits.json.")
    parser.add_argument("cover_notes", type=Path, help="vocal_notes notes.json of the cover take")
    parser.add_argument("original_notes", type=Path, help="vocal_notes notes.json of the original's vocal stem")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--band-ms", type=float, default=BAND_MS,
                        help="DTW band around the global offset (default 500)")
    parser.add_argument("--max-offset-s", type=float, default=MAX_OFFSET_S,
                        help="Largest global offset searched (default 10)")
    args = parser.parse_args()
    try:
        vocal_reference(args.cover_notes, args.original_notes, args.output_dir, band_ms=args.band_ms,
                        max_offset_s=args.max_offset_s)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
