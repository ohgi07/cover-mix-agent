"""Align a cover vocal to the original song's vocal and propose per-note pitch targets
(analysis only; no audio is changed; the backing is read only for --backing).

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

Semitone targets (--backing, stage 6 of the vocal-editing plan, rules from its listening rounds):
every note goes to a semitone of the A440 grid, which edits.json alone does not do.
  - A steady note (0.1 s or more, IQR 80 c or less) goes to the semitone nearest its centre. When
    step 6 paired it with an original note (status edit, in_tune or too_far, within 2 semitones)
    on another semitone, it goes there instead if the original's pitch or that semitone is within
    120 c and the backing's pitch content over the note supports that semitone at least as much as
    the nearest one (the singer sang the wrong semitone). Within a run sung off the original (60 %
    or more of the paired steady notes within 2 s, at least 4, are the same number of semitones
    from the original's), the original's semitone wins without the backing check: the singer sang
    that passage's line off, and a per-note check would leave a mixed line.
  - A note without such a pairing that lies more than 25 c from a semitone goes to the nearest
    semitone the original sings within 4 s of it (pitch classes with 5 % or more of the original's
    sung time; 8 s when that gives fewer than 3), within 100 c; otherwise to the nearest semitone.
  - A steady note without such a pairing moves to the neighbouring semitone the original leans to
    (the semitone holding 40 % or more of the original's voiced frames over the note, mapped by the
    alignment, at least half voiced) when the backing all but rejects the semitone chosen so far
    (support under 0.5) and strongly supports the other (2 or more), within 120 c.
  - A short or unsteady note within 25 c of a semitone is treated the same way on its own; farther
    off it takes the shift of the nearest steady note within 0.3 s (else it stays).
  - Shifts under 10 c are not made.
  Backing support: power spectrum 80 Hz-2 kHz over the note folded onto 1200 cents (Gaussian 8 c),
  mean 1; a semitone's support is the mean within +-20 c. The backing and the original's stem are
  taken to share one timeline: backing time = cover time - offset (--backing-offset-s, default
  the global offset).
  --second-opinion adds an independent alignment that pairs whole notes in order instead of frames,
  may leave notes out on either side, and abstains when the evidence is weak (note_level_opinions).
  Where it commits, its semitone is the target; elsewhere the rules above decide. Each row of
  edits_snap.json then holds both answers (frame_level: what the rules above give alone; note_level)
  and review: true when the two name different semitones, or the note-level method abstains on a
  steady note. Its weights are heuristics that were only checked on synthetic covers.
  --expect checks listening expectations against a reviewed edit file: "keep" (notes in a span
  heard as fine keep that file's targets) and "change" (a span heard as wrong gets at least
  min_notes different targets). Spans are heard times: seconds on the backing's timeline (the
  mix's), cover time - offset. Results go into edits_snap.json; they do not stop the run.

Outputs (in --output-dir): reference.json (provenance, offset, quality, pairs, residual
comparison), edits.json (the per-note proposal for the editor; shifts apply only to "edit"
notes, onset_lag_ms is a measurement and is not applied), reference.txt (a table) and, with
--backing, edits_snap.json (semitone targets for vocal_edit, kind "edit", with its settings).
Targets come from a separated stem and a heuristic alignment: listen before applying them.

Usage:
  python tools/vocal_reference.py cover/notes.json original/notes.json --output-dir DIR
      [--band-ms 500] [--max-offset-s 10]
      [--backing mr.wav [--backing-offset-s S] [--second-opinion] [--expect FILE]]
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
SNAP = {"min_steady_s": 0.1, "max_steady_iqr_c": 80.0, "min_shift_c": 10.0, "near_c": 25.0, "follow_s": 0.3,
        "max_original_c": 120.0, "run_window_s": 2.0, "run_share": 0.6, "run_min_notes": 4,
        "set_window_s": 4.0, "set_wide_s": 8.0, "set_share": 0.05, "set_min_classes": 3,
        "set_max_c": 100.0, "clash_low": 0.5, "clash_high": 2.0, "clash_share": 0.4, "clash_min_voiced": 0.5,
        "chroma_hz": [80.0, 2000.0], "chroma_sigma_c": 8.0, "support_band_c": 20}
# the note-level second opinion: pair rewards (log duration ratio, semitones, log onset-interval
# ratios), the lag vote, the local clock, and the support a move to another semitone needs
NOTE_LEVEL = {"pair_reward": 2.0, "duration_cap": 2.0, "pitch_weight": 0.4, "pitch_cap_semitones": 3.0,
              "interval_weight": 0.65, "interval_par": 0.35, "interval_cap": 0.85, "first_pass_cost": 0.32,
              "lag_bonus": 0.75, "lag_width_s": 0.35, "lag_bin_s": 0.025, "lag_smooth_bins": 4,
              "clock_pairs": 11, "clock_reward": 0.65, "clock_scale_s": 0.15, "clock_cap": 4.0,
              "fragment_pitch_c": 40.0, "fragment_gap_s": 0.05, "full_margin": 1.25, "context_notes": 4,
              "context_weight": 2.25, "pitch_spread_limit": 1.55, "grid_weight": 2.6, "backing_weight": 0.22,
              "min_support": 0.65, "min_spread_factor": 0.25, "max_shift_semitones": 2.0,
              "backing_hz": [90.0, 1500.0], "backing_hop_s": 0.1}
# vocal_edit settings for semitone edits: no steadying, every note its own target, full shift from
# the first sound after silence (the stage-6 choices)
SNAP_EDIT_SETTINGS = {"steady": {"drift_keep": 1.0, "vibrato_keep": 1.0}, "attach": {"max_s": 0.0},
                      "curve": {"hold_ms": 30.0}}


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
# Second opinion: note-level alignment
# ---------------------------------------------------------------------------
# Written from the method of an independently developed aligner (the Codex R&D task of 2026-12-16,
# docs/superpowers/specs/2026-12-16-codex-collaboration.md section 4): it shares the inputs with the
# frame-level steps above, not their path, pairs or targets, so the two fail in different places.

def _note_arrays(track: Track) -> dict:
    """Starts, ends, lengths (s), centres (semitones) and how far each note is from one held pitch."""
    start = np.array([round(q["a"] * HOP_S, 3) for q in track.notes], dtype=float)
    end = np.array([round(q["b"] * HOP_S, 3) for q in track.notes], dtype=float)
    centre = np.array([round(q["centre_c"] / 100, 3) for q in track.notes], dtype=float)
    spread = np.full(len(start), 2.0)                    # no usable frames: as doubtful as a wide note
    for i, q in enumerate(track.notes):
        x = track.cents[q["a"]:q["b"]] / 100
        x = x[np.isfinite(x)]
        if len(x) >= 2:
            q1, median, q3 = np.percentile(x, [25, 50, 75])
            spread[i] = max(q3 - q1, abs(median - centre[i]))
    return {"start": start, "end": end, "len": np.maximum(end - start, HOP_S), "centre": centre, "spread": spread}


def _prefix_scores(w: np.ndarray) -> np.ndarray:
    """Best score of an ordered one-to-one pairing for every pair of prefixes (unpaired notes score 0)."""
    f = np.zeros((w.shape[0] + 1, w.shape[1] + 1))
    for i, row in enumerate(w):
        np.maximum.accumulate(np.maximum(f[i, 1:], f[i, :-1] + row), out=f[i + 1, 1:])
    return f


def _ordered_pairs(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The original note paired with each cover note (-1: none) and the prefix scores."""
    f = _prefix_scores(w)
    i, j = w.shape
    hit = np.full(i, -1, int)
    while i and j:
        if f[i, j] == f[i - 1, j]:
            i -= 1
        elif f[i, j] == f[i, j - 1]:
            j -= 1
        else:
            i, j = i - 1, j - 1
            hit[i] = j
    return hit, f


def _clock(c: dict, o: dict, hit: np.ndarray) -> np.ndarray:
    """Original minus cover time at every cover onset: running median over the paired notes."""
    paired = np.flatnonzero(hit >= 0)
    if not len(paired):
        return np.zeros(len(hit))
    n = NOTE_LEVEL["clock_pairs"]
    delta = np.pad(o["start"][hit[paired]] - c["start"][paired], n // 2, mode="edge")
    smooth = np.median(np.lib.stride_tricks.sliding_window_view(delta, n), axis=1)
    return np.interp(c["start"], c["start"][paired], smooth)


def _pair_notes(c: dict, o: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(hit, margin, clock): the pairing, how much worse the best path without each pair is, and
    the local time difference. Two passes: the second replaces the lag vote by the first's clock."""
    k = NOTE_LEVEL
    reward = k["pair_reward"] - np.minimum(k["duration_cap"], np.abs(np.log(c["len"][:, None] / o["len"])))
    apart = np.abs((c["centre"][:, None] - o["centre"] + 6) % 12 - 6)
    reward -= k["pitch_weight"] * np.minimum(apart, k["pitch_cap_semitones"])
    for side in (-1, 1):                                 # the intervals to the next and the previous onset
        x = np.abs(np.roll(c["start"], side) - c["start"])
        y = np.abs(np.roll(o["start"], side) - o["start"])
        mismatch = np.abs(np.log((x[:, None] + 0.01) / (y + 0.01)))
        edge = 0 if side == 1 else -1
        mismatch[edge, :] = mismatch[:, edge] = k["interval_par"]
        reward += k["interval_weight"] * (k["interval_par"] - np.minimum(mismatch, k["interval_cap"]))

    first = reward - k["first_pass_cost"]
    lags = o["start"] - c["start"][:, None]
    bins = np.rint(lags * round(1 / k["lag_bin_s"])).astype(int)
    votes = np.bincount((bins - bins.min()).ravel(), weights=np.maximum(0.0, first).ravel())
    w = 3 * k["lag_smooth_bins"]
    smooth = np.convolve(votes, np.exp(-0.5 * (np.arange(-w, w + 1) / k["lag_smooth_bins"]) ** 2))
    lag = (np.argmax(smooth) - w + bins.min()) / round(1 / k["lag_bin_s"])
    hit, _ = _ordered_pairs(first + k["lag_bonus"] * np.exp(-0.5 * ((lags - lag) / k["lag_width_s"]) ** 2))

    mid_c, mid_o = (c["end"] + c["start"]) * 0.5, (o["end"] + o["start"]) * 0.5
    late = np.abs((mid_c + _clock(c, o, hit))[:, None] - mid_o)
    reward = reward + k["clock_reward"] - np.minimum(late / k["clock_scale_s"], k["clock_cap"])
    hit, f = _ordered_pairs(reward)
    suffix = _prefix_scores(reward[::-1, ::-1])[::-1, ::-1]
    through = f[:-1, :-1] + reward + suffix[1:, 1:]      # best path through each pair
    paired = np.flatnonzero(hit >= 0)
    through[paired, hit[paired]] = -np.inf
    without = (f[:-1, :] + suffix[1:, :]).max(axis=1)    # best path that leaves the cover note out
    margin = np.maximum(0, f[-1, -1] - np.maximum(without, through.max(axis=1)))
    return hit, margin, _clock(c, o, hit)


def _join_fragments(c: dict, o: dict, hit: np.ndarray, margin: np.ndarray, clock: np.ndarray) -> np.ndarray:
    """Give an unpaired piece of a held note its neighbour's original note when the two pieces
    together fit it better (updates hit and margin). Returns the original onset per cover note."""
    k = NOTE_LEVEL
    onset = np.full(len(hit), np.nan)
    good = hit >= 0
    onset[good] = o["start"][hit[good]]
    used = set()
    for i in np.flatnonzero(~good):
        for n in (i - 1, i + 1):
            if not (0 <= n < len(hit) and good[n]) or n in used:
                continue
            j, (a, b) = hit[n], sorted((i, n))
            if (abs(c["centre"][a] - c["centre"][b]) > k["fragment_pitch_c"] / 100
                    or abs(c["start"][b] - c["end"][a]) > k["fragment_gap_s"]):
                continue
            span = c["end"][b] - c["start"][a]
            misfit = abs(span - o["len"][j]) + abs(c["start"][a] + clock[a] - o["start"][j])
            if misfit >= abs(c["len"][n] - o["len"][j]):
                continue
            hit[i] = j
            onset[a] = o["start"][j]
            onset[b] = o["start"][j] + o["len"][j] * (c["start"][b] - c["start"][a]) / span
            margin[a] = margin[b] = max(margin[n], 1.0 - misfit / o["len"][j])
            used.add(n)
            break
    return onset


def backing_classes(x: np.ndarray, sr: int, spans: list[tuple[float, float]]) -> np.ndarray:
    """The backing's spectral peaks per pitch class (strongest = 1 in each 200 ms frame), averaged
    over each span of backing seconds; zeros outside the file."""
    lo_hz, hi_hz = NOTE_LEVEL["backing_hz"]
    hop = max(1, round(sr * NOTE_LEVEL["backing_hop_s"]))
    size = 1 << (2 * hop - 1).bit_length()
    window = np.hanning(2 * hop).astype("f")
    freq = np.fft.rfftfreq(size, 1.0 / sr)
    bins = np.flatnonzero((freq >= lo_hz) & (freq < hi_hz) & (freq < sr / 2))
    midi = 69 + 12 * np.log2(freq[bins] / 440)
    classes = np.rint(midi).astype(int) % 12
    weight = np.maximum(0, 1 - 2 * np.abs(midi - np.rint(midi)))
    frames = np.zeros((len(x) // hop + 2, 12))           # frame k is centred on k * hop
    for k, a in enumerate(range(0, max(len(x) - hop, 1), hop), 1):
        block = x[a:a + 2 * hop]
        y = np.abs(np.fft.rfft(np.pad(block, (0, 2 * hop - len(block))) * window, n=size))
        peak = (y[bins] > y[bins - 1]) & (y[bins] >= y[bins + 1])
        frames[k] = np.bincount(classes[peak], weights=weight[peak] * y[bins[peak]], minlength=12)
    frames /= np.maximum(frames.max(axis=1, keepdims=True), 1e-6)
    step = hop / sr
    out = np.zeros((len(spans), 12))
    for i, (t0, t1) in enumerate(spans):
        a, b = int(np.ceil(t0 / step)), int(np.ceil(t1 / step))
        if a == b:
            a = round((t1 + t0) * 0.5 / step)
            b = a + 1
        if 0 <= a < len(frames):
            out[i] = frames[a:b].mean(axis=0)
    return out


def note_level_opinions(cover: Track, original: Track, classes: np.ndarray | None = None) -> dict[int, dict]:
    """{cover note id: {semitone (None = abstains), reason, ref_start_s}} from pairing whole notes.
    classes: backing_classes over the original's notes; it can only count against a semitone."""
    k = NOTE_LEVEL
    c, o = _note_arrays(cover), _note_arrays(original)
    if not len(c["start"]) or not len(o["start"]):
        return {q["id"]: {"semitone": None, "reason": "no counterpart", "ref_start_s": None} for q in cover.notes}
    hit, margin, clock = _pair_notes(c, o)
    onset = _join_fragments(c, o, hit, margin, clock)
    ref = np.rint(o["centre"])
    off = np.full(len(hit), np.nan)                      # sung minus the original's semitone, octave-folded
    paired = np.flatnonzero(hit >= 0)
    off[paired] = (c["centre"][paired] - ref[hit[paired]] + 6) % 12 - 6
    out = {}
    for i, (q, j) in enumerate(zip(cover.notes, hit)):
        if j < 0:
            out[q["id"]] = {"semitone": None, "reason": "no counterpart", "ref_start_s": None}
            continue
        sung = float(c["centre"][i])
        semitone = int(round(sung - off[i]))
        # a neighbourhood with large, uneven differences sings another melody; an even one is sung off
        near = off[max(0, i - k["context_notes"]):i + k["context_notes"] + 1]
        uneven = np.clip(np.abs(near - np.median(near[np.isfinite(near)])) * 2, 0.0, 1.0)
        other = np.mean(np.nan_to_num(np.clip(np.abs(near) - 1.0, 0.0, 1.0) * uneven, nan=0.5))
        factors = {
            "competing alignment": min(1.0, margin[i] / k["full_margin"]),
            "different local melody": max(0.0, 1 - k["context_weight"] * other),
            "mixed or unstable pitch": np.clip(k["pitch_spread_limit"] - max(c["spread"][i], o["spread"][j]), 0.0, 1.0),
            "original between semitones": min(1.0, k["grid_weight"] * (0.5 - abs(o["centre"][j] - ref[j])))}
        backing = 0.0 if classes is None else min(0.0, classes[j, semitone % 12] - classes[j, round(sung) % 12])
        evidence = np.prod(list(factors.values())) ** 0.5
        support = evidence + k["backing_weight"] * backing
        same = semitone == round(sung)
        reason = None
        if abs(semitone - sung) > k["max_shift_semitones"]:
            reason = f"more than {k['max_shift_semitones']:g} semitones off"
        elif not same and support < k["min_support"]:
            reason = "backing favours the sung pitch" if evidence >= k["min_support"] else min(factors, key=factors.get)
        elif same and factors["mixed or unstable pitch"] < k["min_spread_factor"]:
            reason = "mixed or unstable pitch"
        out[q["id"]] = {"semitone": None if reason else semitone, "reason": reason or "matched",
                        "ref_start_s": round(float(onset[i]), 3)}
    return out


# ---------------------------------------------------------------------------
# Semitone targets with the backing
# ---------------------------------------------------------------------------

def backing_chroma(x: np.ndarray, sr: int) -> Callable[[float, float], np.ndarray]:
    """chroma_of(t0, t1): the backing's pitch content over [t0, t1) s folded onto 1200 cents, mean 1."""
    lo_hz, hi_hz = SNAP["chroma_hz"]
    k = np.exp(-0.5 * (np.arange(-30, 31) / SNAP["chroma_sigma_c"]) ** 2)

    def chroma_of(t0: float, t1: float) -> np.ndarray:
        seg = x[max(0, int(t0 * sr)):max(0, int(t1 * sr))]
        if len(seg) < 16:
            return np.ones(1200)
        n = 1 << int(np.ceil(np.log2(max(len(seg), 8192))))
        p = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n)) ** 2
        f = np.fft.rfftfreq(n, 1 / sr)
        m = (f > lo_hz) & (f < hi_hz)
        c = (1200 * np.log2(f[m] / 440.0) + 6900) % 1200
        h = np.bincount(np.round(c).astype(int) % 1200, weights=p[m], minlength=1200)
        h = np.convolve(np.r_[h[-30:], h, h[:30]], k, "same")[30:-30]
        return h / h.mean() if h.mean() > 0 else np.ones(1200)
    return chroma_of


def semitone_shares(track: Track) -> Callable[[float, float], dict | None]:
    """shares(t0, t1): {semitone: share of the track's voiced frames} over [t0, t1) s, or None when
    less than clash_min_voiced of the frames are voiced."""
    def shares(t0: float, t1: float) -> dict | None:
        a, b = max(0, int(round(t0 / HOP_S))), min(len(track.cents), int(round(t1 / HOP_S)))
        if b <= a:
            return None
        c = track.cents[a:b]
        ok = np.isfinite(c)
        if ok.mean() < SNAP["clash_min_voiced"]:
            return None
        semis, counts = np.unique(np.round(c[ok] / 100).astype(int), return_counts=True)
        return {int(m): float(n / counts.sum()) for m, n in zip(semis, counts)}
    return shares


def snap_targets(rows: list[dict], original_notes: list[dict], chroma_of: Callable[[float, float], np.ndarray],
                 offset_s: float, settings: dict | None = None,
                 original_shares: Callable[[float, float], dict | None] | None = None,
                 opinions: dict[int, dict] | None = None) -> list[dict]:
    """Semitone targets for reference_targets rows (cover timeline). original_notes: start_s, end_s,
    centre_midi, flags on the original's timeline, shared with the backing; backing time = cover
    time - offset_s. original_shares(t0, t1): {semitone: share of the original's voiced frames} over
    original seconds [t0, t1), or None when too little is voiced; a row is read there through its
    ref_start_s (the alignment), else through offset_s. Returns rows for vocal_edit: status edit
    (shift_c) or unshifted. opinions (note_level_opinions): its semitone wins where it has one; the
    rows then also hold frame_level (the answer without it), note_level, review and review_reason."""
    s = {**SNAP, **(settings or {})}
    onotes = [q for q in original_notes if "unstable" not in (q.get("flags") or [])]
    band = np.arange(-s["support_band_c"], s["support_band_c"] + 1)
    cache: dict = {}

    def support(r, midi):
        if r["id"] not in cache:
            cache[r["id"]] = chroma_of(r["start_s"] - offset_s, r["end_s"] - offset_s)
        return float(cache[r["id"]][(band + int(round(midi * 100))) % 1200].mean())

    def steady(r):
        return r["dur_s"] >= s["min_steady_s"] and r["cover_iqr_c"] <= s["max_steady_iqr_c"]

    def paired(r):
        return (r.get("target_midi") is not None and r["status"] in ("edit", "in_tune", "too_far")
                and abs(r["target_midi"] - r["cover_midi"]) <= 2)

    pairs = [r for r in rows if steady(r) and paired(r)]
    off = {r["id"]: round(r["target_midi"]) - round(r["cover_midi"]) for r in pairs}

    def in_run(r):
        w = s["run_window_s"]
        near = [q for q in pairs if q["end_s"] > r["start_s"] - w and q["start_s"] < r["end_s"] + w]
        same = sum(off[q["id"]] == off[r["id"]] for q in near)
        return len(near) >= s["run_min_notes"] and same / len(near) >= s["run_share"]

    def note_set(r):
        t0, t1 = r["start_s"] - offset_s, r["end_s"] - offset_s
        for w in (s["set_window_s"], s["set_wide_s"]):
            share = np.zeros(12)
            for q in onotes:
                ov = min(q["end_s"], t1 + w) - max(q["start_s"], t0 - w)
                if ov > 0:
                    share[int(round(q["centre_midi"])) % 12] += ov
            if share.sum() and (share / share.sum() >= s["set_share"]).sum() >= s["set_min_classes"]:
                return {int(i) for i in np.flatnonzero(share / share.sum() >= s["set_share"])}
        return None

    def leans(r):
        """The semitone the original holds most over the note, when it holds clash_share or more."""
        if original_shares is None:
            return None
        lag = r["start_s"] - r["ref_start_s"] if r.get("ref_start_s") is not None else offset_s
        shares = original_shares(r["start_s"] - lag, r["end_s"] - lag)
        if not shares:
            return None
        semi, share = max(shares.items(), key=lambda kv: kv[1])
        return int(semi) if share >= s["clash_share"] else None

    def choose(r):
        c = r["cover_midi"]
        semitone, why = round(c), "nearest"
        if paired(r):
            orig = round(r["target_midi"])
            dist = min(abs(orig - c), abs(r["target_midi"] - c)) * 100
            if orig != semitone and dist <= s["max_original_c"]:
                if r["id"] in off and in_run(r):
                    semitone, why = orig, "original, in a run sung off it"
                elif support(r, orig) >= support(r, semitone):
                    semitone, why = orig, "original, backed by the backing"
        elif abs(c - semitone) * 100 > s["near_c"]:
            pcs = note_set(r)
            if pcs and semitone % 12 not in pcs:
                cands = [m for m in range(int(np.floor(c)) - 1, int(np.ceil(c)) + 2)
                         if m % 12 in pcs and abs(m - c) * 100 <= s["set_max_c"]]
                if cands:
                    semitone, why = min(cands, key=lambda m: abs(m - c)), "nearest the original sings nearby"
        if not paired(r) and steady(r):
            lean = leans(r)
            if (lean is not None and abs(lean - semitone) == 1 and abs(lean - c) * 100 <= s["max_original_c"]
                    and support(r, semitone) < s["clash_low"] and support(r, lean) >= s["clash_high"]):
                semitone, why = lean, "the original leans there, the backing rejects the other"
        return shift_to(r, semitone, why)

    def shift_to(r, semitone, why):
        shift = (semitone - r["cover_midi"]) * 100
        return (shift, why) if abs(shift) >= s["min_shift_c"] else (0.0, why + ", under 10 c")

    anchors = [r for r in rows if steady(r)]

    def settle(decided):
        """{id: (shift, rule)} for every row; decided: the notes already settled."""
        rule = {**{r["id"]: choose(r) for r in anchors if r["id"] not in decided}, **decided}
        for r in rows:
            if r["id"] in rule:
                continue
            if abs(r["cover_midi"] - round(r["cover_midi"])) * 100 <= s["near_c"]:
                shift, why = choose(r)
                rule[r["id"]] = (shift, "short/unsteady, " + why)
                continue
            gaps = [(min(abs(q["start_s"] - r["end_s"]), abs(r["start_s"] - q["end_s"])), q) for q in anchors]
            gap, near = min(gaps, key=lambda g: g[0]) if gaps else (None, None)
            rule[r["id"]] = ((rule[near["id"]][0], f"follows note {near['id']}")
                             if gap is not None and gap <= s["follow_s"]
                             else (0.0, "short/unsteady, no steady note within 0.3 s"))
        return rule

    def out_row(r, rule):
        shift, why = rule[r["id"]]
        shift = round(shift, 1)
        return {**{k: r[k] for k in ("id", "start_s", "end_s", "dur_s", "cover_midi")},
                "proposal_status": r["status"], "status": "edit" if shift else "unshifted",
                "shift_c": shift, "snap_rule": why}

    frame_rule = settle({})
    if opinions is None:
        return [out_row(r, frame_rule) for r in rows]
    rule = settle({r["id"]: shift_to(r, opinions[r["id"]]["semitone"], "note-level alignment") for r in rows
                   if opinions[r["id"]]["semitone"] is not None})
    out = []
    for r in rows:
        alone, opinion = out_row(r, frame_rule), opinions[r["id"]]
        semitone = round(r["cover_midi"] + alone["shift_c"] / 100)
        if opinion["semitone"] is None:
            reason = "no note-level answer" if steady(r) else None
        else:
            reason = "disagree" if opinion["semitone"] != semitone else None
        out.append({**out_row(r, rule), "review": reason is not None, "review_reason": reason,
                    "frame_level": {"semitone": semitone, "shift_c": alone["shift_c"], "snap_rule": alone["snap_rule"]},
                    "note_level": dict(opinion)})
    return out


def _target(n: dict) -> float:
    return n["cover_midi"] + (n.get("shift_c", 0.0) if n.get("status") == "edit" else 0.0) / 100


def check_expectations(rows: list[dict], path: Path, cover_sha256: str, offset_s: float) -> dict:
    """Listening expectations (keep / change over a span of heard seconds on the backing's timeline,
    cover time - offset_s) against reviewed edit files."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    new = {r["id"]: _target(r) for r in rows}
    results = []
    for e in data.get("expectations", []):
        if e.get("kind") not in ("keep", "change"):
            raise ValueError(f"expectations: kind must be keep or change, got {e.get('kind')!r}")
        src = Path(e["from"]) if Path(e["from"]).is_absolute() else path.parent / e["from"]
        prev = json.loads(src.read_text(encoding="utf-8"))
        if prev.get("source", {}).get("cover_notes_sha256") != cover_sha256:
            raise ValueError(f"expectations: {e['from']} was made for another take (cover notes hash differs)")
        before = {n["id"]: _target(n) for n in prev.get("notes", [])}
        a, b = e["span_s"]
        ids = [r["id"] for r in rows if a <= r["start_s"] - offset_s < b and r["id"] in before]
        changed = [i for i in ids if abs(new[i] - before[i]) * 100 >= 1.0]
        passed = not changed if e["kind"] == "keep" else len(changed) >= int(e.get("min_notes", 1))
        results.append({**e, "notes": len(ids), "changed_notes": changed, "passed": passed})
    return {"file": str(path.resolve()), "sha256": _sha256(path), "span_timeline": "backing seconds (cover - offset)",
            "results": results,
            "passed": sum(r["passed"] for r in results), "failed": sum(not r["passed"] for r in results)}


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
                    max_offset_s: float = MAX_OFFSET_S, backing: Path | None = None,
                    backing_offset_s: float | None = None, expect: Path | None = None,
                    second_opinion: bool = False) -> dict:
    t_start = time.perf_counter()
    if not band_ms > 0 or not max_offset_s > 0:
        raise ValueError("band_ms and max_offset_s must be positive")
    if (backing_offset_s is not None or expect is not None or second_opinion) and backing is None:
        raise ValueError("--backing-offset-s, --second-opinion and --expect need --backing")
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
    if backing is not None:
        import soundfile as sf
        x, sr = sf.read(str(backing), dtype="float32", always_2d=True)
        offset = float(al["offset"]["offset_s"] if backing_offset_s is None else backing_offset_s)
        onotes = [{"start_s": q["a"] * HOP_S, "end_s": q["b"] * HOP_S, "centre_midi": q["centre_c"] / 100,
                   "flags": q["flags"]} for q in original.notes]
        x = x.mean(axis=1)
        opinions = None
        if second_opinion:
            lead = al["offset"]["offset_s"] - offset      # backing time = original time + this
            opinions = note_level_opinions(cover, original, backing_classes(x, sr, [
                (round(q["start_s"], 3) + lead, round(q["end_s"], 3) + lead) for q in onotes]))
        snap = snap_targets(rows, onotes, backing_chroma(x, sr), offset,
                            original_shares=semitone_shares(original), opinions=opinions)
        counts: dict = {}
        for n in snap:
            key = "follows" if n["snap_rule"].startswith("follows") else n["snap_rule"].split(",")[0]
            counts[key] = counts.get(key, 0) + 1
        snap_doc = {
            "schema_version": 1, "tool": "vocal_reference", "kind": "edit",
            "source": {**edits["source"], "proposal_sha256": _sha256(output_dir / "edits.json"),
                       "original_notes_sha256": original_src["notes_sha256"], "backing": str(Path(backing).resolve()),
                       "backing_sha256": _sha256(Path(backing)), "backing_offset_s": offset,
                       "backing_offset_from": "global offset" if backing_offset_s is None else "--backing-offset-s"},
            "rules": SNAP, "settings": SNAP_EDIT_SETTINGS,
            "note": "semitone targets: status 'edit' notes move by shift_c; settings are vocal_edit's.",
            "summary": {"notes": len(snap), "moved": sum(n["status"] == "edit" for n in snap), "rules": counts},
            "notes": snap,
        }
        if second_opinion:
            reasons = [n["review_reason"] for n in snap]
            committed = sum(n["note_level"]["semitone"] is not None for n in snap)
            summary = {"committed": committed, "abstained": len(snap) - committed,
                       "disagree": reasons.count("disagree"),
                       "abstained_on_steady": reasons.count("no note-level answer"),
                       "review": sum(n["review"] for n in snap)}
            snap_doc["second_opinion"] = {"rules": NOTE_LEVEL, "summary": summary}
        if expect is not None:
            snap_doc["expectations"] = check_expectations(snap, expect, cover_src["notes_sha256"], offset)
        (output_dir / "edits_snap.json").write_text(json.dumps(snap_doc, indent=1, allow_nan=False, ensure_ascii=False),
                                                    encoding="utf-8")
        print(f"semitone targets: {snap_doc['summary']['moved']} of {len(snap)} notes moved, backing offset "
              f"{offset:+.3f} s, rules {counts}")
        if second_opinion:
            print(f"second opinion: decided {summary['committed']} notes, abstained on {summary['abstained']}; to review "
                  f"{summary['review']} ({summary['disagree']} disagree, {summary['abstained_on_steady']} steady notes "
                  f"without its answer)")
        if expect is not None:
            ex = snap_doc["expectations"]
            print(f"expectations: {ex['passed']} passed, {ex['failed']} failed")
            for r in ex["results"]:
                if not r["passed"]:
                    print(f"  FAILED {r['kind']} {r['span_s']} ({r.get('label', '')}): changed notes {r['changed_notes']}")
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
    parser.add_argument("--backing", type=Path, help="The backing (MR) audio: also write semitone targets, edits_snap.json")
    parser.add_argument("--backing-offset-s", type=float,
                        help="Cover time = backing time + this (default: the global offset to the original)")
    parser.add_argument("--second-opinion", action="store_true",
                        help="Let an independent note-level alignment decide the semitone where it commits, and flag "
                             "the notes to review (with --backing; default off)")
    parser.add_argument("--expect", type=Path, help="Listening expectations JSON to check the semitone targets against")
    args = parser.parse_args()
    try:
        vocal_reference(args.cover_notes, args.original_notes, args.output_dir, band_ms=args.band_ms,
                        max_offset_s=args.max_offset_s, backing=args.backing, backing_offset_s=args.backing_offset_s,
                        expect=args.expect, second_opinion=args.second_opinion)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
