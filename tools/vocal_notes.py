"""Note analysis of one monophonic vocal take (analysis only; the audio is not changed).

Pitch:
  RMVPE (ONNX, CPU) gives the pitch and a salience every 10 ms. The front end and the decoder
  follow RVC's infer/rmvpe.py (MIT): 16 kHz, n_fft = window = 1024, hop 160, 128 HTK mel bands
  30-8000 Hz, log(max(mel, 1e-5)), frames padded to a multiple of 32, weighted average of the 9
  bins around the salience peak, voiced where the peak exceeds 0.03. Long files run in chunks of
  2000 frames with 100 frames of context on each side. The model file is not part of the
  repository: pass --model or set CMA_RMVPE_ONNX. Its SHA-256 is recorded and compared with the
  published RVC release (lj1995/VoiceConversionWebUI, rmvpe.onnx, MIT).
  Praat (autocorrelation, 10 ms, range fitted to the RMVPE pitch) runs on the same audio as a
  cross-check; it never changes the RMVPE pitch.

Notes (default settings):
  - unvoiced gaps of up to 20 ms inside a voiced stretch are bridged; voiced stretches shorter
    than one note are dropped;
  - the pitch is median-filtered over 150 ms (about one vibrato cycle) and split where the
    filtered pitch changes level (least squares with a penalty: a step of --threshold-cents
    between two notes of --min-note-ms pays for itself);
  - neighbouring parts are merged again when their levels differ by less than --threshold-cents
    or the filtered pitch does not step by that much across their boundary (drift);
  - a short part that moves by --threshold-cents or more from its first half to its second is a
    glide and joins the note it moves toward;
  - short parts that swing back and forth around one level (each under 150 ms, every other one
    within half the threshold, swings under three thresholds) are vibrato and are merged.
  Frame k is centred at start + k * 10 ms; a note covering frames [a, b) is reported from a * 10 ms
  to b * 10 ms.

Per note: centre (median of the middle 60 %, in MIDI), the interquartile spread there, drift
(least-squares slope over the note), vibrato rate and extent (only for a periodic 3.5-9 Hz
oscillation with two whole cycles in the note's middle; irregular wobble shows in the spread
instead), mean salience, Praat's pitch agreement within 50 cents on frames both trackers call
voiced, the share of RMVPE-voiced frames Praat also calls voiced, and flags for review (short
< 0.1 s, unstable spread > 80 cents, tracker_disagreement < 80 % pitch agreement, praat_unvoiced
when Praat voices under half of the note). Flags are prompts to listen, not verdicts.

Unvoiced gaps (segments): every frame outside the notes is classified from its level and its share
of power above 4 kHz (20 ms window): silence (below a threshold 6 dB over the gap noise floor,
kept 30-60 dB under the notes' loud level), consonant (s-like noise, or any noise under 100 ms),
breath (noise of 100 ms or more), or voice (low-frequency energy without a tracked pitch: a fading
vowel, a soft voiced consonant). Each sound belongs to the note it touches ("before" it: an onset
consonant; "after" it: a tail or coda); a sound touching neither goes to the nearer note, and a
breath in a pause to the next note. Per note, onset_kind says what precedes it (pitch_change when
the previous note runs straight into it, else after_consonant / after_breath / after_voice /
after_silence) and energy_onset_s where its attached consonant or voice starts (the voiced onset
when there is none). The classes are heuristics to be checked by listening.

Outputs (in --output-dir): notes.json (settings, provenance, summary, notes, segments), frames.json
(per-frame RMVPE pitch, salience and Praat pitch) and notes.txt (a table).

Usage:
  python tools/vocal_notes.py vocal.wav --output-dir DIR [--model rmvpe.onnx] [--start S] [--end S]
      [--threshold-cents 50] [--min-note-ms 60]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter, uniform_filter1d

from _recall import content_hash, file_hash

HOP_S = 0.01
RMVPE_SR = 16000
RMVPE_HOP = 160
VOICING_THRESHOLD = 0.03
PUBLISHED_RMVPE_ONNX_SHA256 = "5370e71ac80af8b4b7c793d27efd51fd8bf962de3a7ede0766dac0befa3660fd"
MODEL_ENV = "CMA_RMVPE_ONNX"

THRESHOLD_CENTS = 50.0
MIN_NOTE_MS = 60.0
SMOOTH_MS = 150.0
BRIDGE_FRAMES = 2
SHORT_PART_FRAMES = 15          # glides and vibrato swings are shorter than 150 ms
STEP_FRAMES = 10
AGREEMENT_CENTS = 50.0
VIBRATO_MIN_FRAMES = 30
VIBRATO_MIN_LAG, VIBRATO_MAX_LAG = 11, 29    # 9.1 to 3.4 Hz
VIBRATO_MIN_CORR = 0.5
SHORT_NOTE_S, UNSTABLE_IQR_C, MIN_AGREEMENT, MIN_PRAAT_VOICED = 0.1, 80.0, 0.8, 0.5
# unvoiced gaps (classify_gaps)
FEATURE_WINDOW_S = 0.02
HF_SPLIT_HZ = 4000.0
DIGITAL_SILENCE_DB = -100.0
SILENCE_MARGIN_DB = 6.0
SILENCE_RANGE_DB = (30.0, 60.0)     # the silence threshold stays 30-60 dB below the notes' loud level
VOICE_HF, HISS_HF = 0.08, 0.5        # high-frequency share: vowel-like below, s-like at or above
BREATH_MIN_FRAMES = 10              # noise of 100 ms or more is breath, shorter is a consonant
MIN_SOUND_FRAMES = 2                # shorter sounds are silence (the frame after a note overlaps it)
MIN_PIECE_FRAMES = 3

_CENTS_MAPPING = np.pad(20 * np.arange(360) + 1997.3794084376191, (4, 4))
_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_MEL_BASIS = None


# ---------------------------------------------------------------------------
# RMVPE
# ---------------------------------------------------------------------------

def log_mel(y16: np.ndarray) -> np.ndarray:
    """[1, 128, frames] log mel of 16 kHz audio, as RVC computes it."""
    global _MEL_BASIS
    import librosa
    if _MEL_BASIS is None:
        _MEL_BASIS = librosa.filters.mel(sr=RMVPE_SR, n_fft=1024, n_mels=128, fmin=30, fmax=8000, htk=True)
    spec = librosa.stft(y16.astype(np.float32), n_fft=1024, hop_length=RMVPE_HOP, win_length=1024,
                        window="hann", center=True, pad_mode="reflect")
    return np.log(np.maximum(_MEL_BASIS @ np.abs(spec), 1e-5)).astype(np.float32)[None]


def _run_padded(net, mel: np.ndarray) -> np.ndarray:
    n = mel.shape[-1]
    pad = 32 * ((n - 1) // 32 + 1) - n
    if pad:
        mel = np.pad(mel, ((0, 0), (0, 0), (0, pad)))
    return np.asarray(net(mel))[0, :n]


def infer_salience(net, mel: np.ndarray, chunk: int = 2000, context: int = 100) -> np.ndarray:
    """[frames, 360] salience; long input in chunks with `context` frames on each side."""
    n = mel.shape[-1]
    if n <= chunk + 2 * context:
        return _run_padded(net, mel)
    out = []
    for s in range(0, n, chunk):
        lo, hi = max(0, s - context), min(n, s + chunk + context)
        out.append(_run_padded(net, mel[:, :, lo:hi])[s - lo:s - lo + min(chunk, n - s)])
    return np.concatenate(out)


def decode_salience(hidden: np.ndarray, threshold: float = VOICING_THRESHOLD):
    """(f0 in Hz, 0 where unvoiced; peak salience) per frame."""
    center = np.argmax(hidden, axis=1) + 4
    sal = np.pad(hidden, ((0, 0), (4, 4)))
    idx = center[:, None] + np.arange(-4, 5)[None]
    w = np.take_along_axis(sal, idx, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cents = (w * _CENTS_MAPPING[idx]).sum(1) / w.sum(1)
    peak = sal.max(axis=1)
    cents[~(peak > threshold) | ~np.isfinite(cents)] = 0
    f0 = 10 * 2 ** (cents / 1200)
    f0[cents == 0] = 0
    return f0, peak


def load_rmvpe(model_path: Path):
    """ONNX session with basic graph optimisation: the full level took 16 s to load the model on the
    development laptop with no faster inference (2026-12-09)."""
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    return ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])


def rmvpe_pitch(mono: np.ndarray, sr: int, session):
    import librosa
    iname, oname = session.get_inputs()[0].name, session.get_outputs()[0].name
    y16 = librosa.resample(mono, orig_sr=sr, target_sr=RMVPE_SR, res_type="soxr_hq") if sr != RMVPE_SR else mono
    hidden = infer_salience(lambda m: session.run([oname], {iname: m})[0], log_mel(y16))
    return decode_salience(hidden)


def praat_pitch(mono: np.ndarray, sr: int, n_frames: int, floor_hz: float, ceiling_hz: float) -> np.ndarray:
    """Praat To Pitch (autocorrelation, 10 ms) read at the RMVPE frame times; 0 where unvoiced."""
    import parselmouth
    from parselmouth.praat import call
    pitch = call(parselmouth.Sound(mono, sampling_frequency=sr), "To Pitch", HOP_S, floor_hz, ceiling_hz)
    times, hz = pitch.xs(), pitch.selected_array["frequency"]
    out = np.zeros(n_frames)
    if len(times):
        k = np.round((np.arange(n_frames) * HOP_S - times[0]) / HOP_S).astype(int)
        ok = (k >= 0) & (k < len(hz))
        out[ok] = hz[k[ok]]
    return out


def to_cents(hz: np.ndarray) -> np.ndarray:
    hz = np.asarray(hz, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(hz > 0, 1200 * np.log2(np.maximum(hz, 1e-9) / 440) + 6900, np.nan)


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------

def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    idx = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(int), [0]))))
    return list(zip(idx[::2].tolist(), idx[1::2].tolist()))


def _level_changes(s: np.ndarray, penalty: float, min_len: int) -> list[list[int]]:
    """Optimal piecewise-constant partition (squared error + penalty per part, parts >= min_len)."""
    n = len(s)
    cs = np.concatenate(([0.0], np.cumsum(s)))
    cs2 = np.concatenate(([0.0], np.cumsum(s * s)))
    best = np.full(n + 1, np.inf)
    best[0] = -penalty
    last = np.zeros(n + 1, dtype=int)
    for t in range(min_len, n + 1):
        js = np.arange(0, t - min_len + 1)
        js = js[np.isfinite(best[js])]
        if not len(js):
            continue
        length = t - js
        cost = best[js] + (cs2[t] - cs2[js]) - (cs[t] - cs[js]) ** 2 / length + penalty
        k = int(np.argmin(cost))
        best[t], last[t] = cost[k], js[k]
    if not np.isfinite(best[n]):
        return [[0, n]]
    parts, t = [], n
    while t > 0:
        parts.append([int(last[t]), t])
        t = int(last[t])
    return parts[::-1]


def _level(c: np.ndarray, part: list[int]) -> float:
    return float(np.median(c[part[0]:part[1]]))


def _step(s: np.ndarray, left: list[int], right: list[int]) -> float:
    """Level change of the smoothed pitch across the boundary (up to 100 ms on each side)."""
    w = min(STEP_FRAMES, left[1] - left[0], right[1] - right[0])
    b = left[1]
    return abs(float(np.median(s[b:b + w])) - float(np.median(s[b - w:b])))


def _merge_close(c: np.ndarray, s: np.ndarray, parts: list[list[int]], threshold: float) -> list[list[int]]:
    """Merge neighbouring parts, closest first, while their levels differ by less than threshold or
    the smoothed pitch does not step by threshold across their boundary (drift)."""
    parts = [list(p) for p in parts]
    while len(parts) > 1:
        levels = [_level(c, p) for p in parts]
        score = [min(abs(levels[i + 1] - levels[i]), _step(s, parts[i], parts[i + 1]))
                 for i in range(len(parts) - 1)]
        i = int(np.argmin(score))
        if score[i] >= threshold:
            break
        parts[i][1] = parts[i + 1][1]
        del parts[i + 1]
    return parts


def _absorb_glides(c: np.ndarray, parts: list[list[int]], threshold: float) -> list[list[int]]:
    """A short part whose second half sits threshold or more away from its first half is a glide:
    it joins the neighbour it moves toward (the following note when it leads into one)."""
    parts = [list(p) for p in parts]
    i = 0
    while len(parts) > 1 and i < len(parts):
        a, b = parts[i]
        x = c[a:b]
        half = (b - a) // 2
        head, tail = float(np.median(x[:half or 1])), float(np.median(x[half:]))
        if b - a >= SHORT_PART_FRAMES or abs(tail - head) < threshold:
            i += 1
            continue
        nxt = _level(c, parts[i + 1]) if i + 1 < len(parts) else None
        if nxt is not None and (i == 0 or abs(tail - nxt) < abs(head - nxt)):
            parts[i + 1][0] = a
        else:
            parts[i - 1][1] = b
        del parts[i]
        i = max(0, i - 1)
    return parts


def _merge_swings(c: np.ndarray, parts: list[list[int]], threshold: float) -> list[list[int]]:
    """Merge chains of short parts that swing back and forth around one level (vibrato)."""
    if len(parts) < 3:
        return parts
    levels = [_level(c, p) for p in parts]
    join = [False] * (len(parts) - 1)           # join[i]: parts i and i+1 belong together
    for i in range(1, len(parts) - 1):
        if (parts[i][1] - parts[i][0] < SHORT_PART_FRAMES
                and abs(levels[i - 1] - levels[i + 1]) < threshold / 2
                and abs(levels[i] - (levels[i - 1] + levels[i + 1]) / 2) < 3 * threshold):
            join[i - 1] = join[i] = True
    out = [list(parts[0])]
    for i, p in enumerate(parts[1:]):
        if join[i]:
            out[-1][1] = p[1]
        else:
            out.append(list(p))
    return out


def segment_notes(cents: np.ndarray, threshold_cents: float = THRESHOLD_CENTS,
                  min_note_ms: float = MIN_NOTE_MS, smooth_ms: float = SMOOTH_MS) -> list[tuple[int, int]]:
    """Notes as (first frame, end frame) from a 10 ms pitch track in cents (NaN = unvoiced)."""
    c = np.array(cents, dtype=float)
    min_len = max(1, int(round(min_note_ms / 1000 / HOP_S)))
    smooth = max(1, int(round(smooth_ms / 1000 / HOP_S)))
    smooth += 1 - smooth % 2
    voiced = np.isfinite(c)
    for a, b in _runs(~voiced):
        if b - a <= BRIDGE_FRAMES and a > 0 and b < len(c):
            c[a:b] = np.linspace(c[a - 1], c[b], b - a + 2)[1:-1]
            voiced[a:b] = True
    notes = []
    penalty = min_len / 2 * threshold_cents ** 2
    for a, b in _runs(voiced):
        if b - a < min_len:
            continue
        x = c[a:b]
        if b - a < 2 * min_len:
            notes.append((a, b))
            continue
        s = median_filter(x, size=min(smooth, len(x) - 1 + len(x) % 2), mode="nearest")
        parts = _level_changes(s, penalty, min_len)
        parts = _merge_close(x, s, parts, threshold_cents)
        parts = _absorb_glides(x, parts, threshold_cents)
        parts = _merge_close(x, s, parts, threshold_cents)
        parts = _merge_swings(x, parts, threshold_cents)
        parts = _merge_close(x, s, parts, threshold_cents)
        notes += [(a + p, a + q) for p, q in parts]
    return notes


# ---------------------------------------------------------------------------
# Note description
# ---------------------------------------------------------------------------

def _period_corr(r: np.ndarray, lag: int) -> float:
    if lag < 1 or len(r) < 2 * lag:
        return float("nan")
    a, b = r[:-lag], r[lag:]
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _vibrato(x: np.ndarray) -> tuple[float | None, float | None]:
    """Rate and extent of a periodic 3.5-9 Hz pitch oscillation, or (None, None).

    The pitch minus its 250 ms running median is compared with itself one period later; the
    oscillation counts as vibrato when that correlation reaches VIBRATO_MIN_CORR at some period
    (two whole periods must fit in the note's middle). The extent is the amplitude of a sinusoid
    at that rate fitted after removing a one-period moving average. Edges (a sixth of the note,
    at least 50 ms) are left out, so onset scoops and end glides do not count."""
    n = len(x)
    if n < VIBRATO_MIN_FRAMES:
        return None, None
    trim = max(5, n // 6)
    r = (x - median_filter(x, size=min(25, n - 1 + n % 2), mode="nearest"))[trim:n - trim]
    corr = {lag: _period_corr(r, lag) for lag in range(VIBRATO_MIN_LAG, VIBRATO_MAX_LAG + 1)}
    corr = {lag: v for lag, v in corr.items() if np.isfinite(v)}
    if not corr:
        return None, None
    lag = max(corr, key=corr.get)
    if corr[lag] < VIBRATO_MIN_CORR:
        return None, None
    y0, y1, y2 = _period_corr(r, lag - 1), corr[lag], _period_corr(r, lag + 1)
    curv = y0 - 2 * y1 + y2
    period = lag + (0.5 * (y0 - y2) / curv if np.isfinite(curv) and curv < 0 else 0.0)
    r2 = (x - uniform_filter1d(x, size=lag, mode="nearest"))[trim:n - trim]
    t = np.arange(len(r2)) * HOP_S
    w = 2 * np.pi / (period * HOP_S)
    coef = np.linalg.lstsq(np.column_stack([np.sin(w * t), np.cos(w * t), np.ones_like(t)]), r2, rcond=None)[0]
    extent = float(np.hypot(coef[0], coef[1]))
    if extent < 10:
        return None, None
    return round(1 / (period * HOP_S), 2), round(extent, 1)


def describe_note(cents: np.ndarray, salience: np.ndarray, praat_cents: np.ndarray, a: int, b: int) -> dict:
    x = np.asarray(cents[a:b], dtype=float)
    ok = np.isfinite(x)
    n = b - a
    m0, m1 = int(round(0.2 * n)), int(round(0.8 * n))
    mid = x[m0:max(m1, m0 + 1)]
    mid = mid[np.isfinite(mid)]
    if len(mid) < 3:
        mid = x[ok]
    centre = float(np.median(mid))
    iqr = float(np.subtract(*np.percentile(mid, [75, 25])))
    xv = np.interp(np.arange(n), np.flatnonzero(ok), x[ok]) if ok.sum() >= 2 else x
    drift = None
    if ok.sum() >= 5:
        drift = round(float(np.polyfit(np.flatnonzero(ok), x[ok], 1)[0] * (n - 1)), 1)
    rate, extent = _vibrato(xv) if ok.mean() >= 0.9 else (None, None)
    p = np.asarray(praat_cents[a:b], dtype=float)
    both = ok & np.isfinite(p)
    praat_voiced = float(both.sum() / ok.sum()) if ok.any() else 0.0
    agree = float(np.mean(np.abs(p[both] - x[both]) <= AGREEMENT_CENTS)) if both.sum() >= 5 else None
    flags = []
    if n * HOP_S < SHORT_NOTE_S:
        flags.append("short")
    if iqr > UNSTABLE_IQR_C:
        flags.append("unstable")
    if agree is not None and agree < MIN_AGREEMENT:
        flags.append("tracker_disagreement")
    if praat_voiced < MIN_PRAAT_VOICED:
        flags.append("praat_unvoiced")
    return {"centre_midi": round(centre / 100, 3), "iqr_c": round(iqr, 1), "drift_c": drift,
            "vibrato_rate_hz": rate, "vibrato_extent_c": extent,
            "salience": round(float(np.mean(np.asarray(salience[a:b])[ok])), 3) if ok.any() else 0.0,
            "praat_agreement": None if agree is None else round(agree, 3),
            "praat_voiced": round(praat_voiced, 3), "flags": flags}


def note_name(midi: float) -> str:
    n = int(round(midi))
    return f"{_NAMES[n % 12]}{n // 12 - 1}{round((midi - n) * 100):+d}"


# ---------------------------------------------------------------------------
# Unvoiced gaps between notes: segments, onset kinds, energy onsets
# (shared with the editor, so analysis and editing use one rule)
# ---------------------------------------------------------------------------

def frame_features(mono: np.ndarray, sr: int, n_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Level (dBFS, RMS of a 20 ms Hann window) and the share of power at or above HF_SPLIT_HZ
    (of the power above 100 Hz), for frames centred at k * HOP_S like the pitch frames."""
    win = int(round(FEATURE_WINDOW_S * sr))
    w = np.hanning(win)
    padded = np.pad(np.asarray(mono, dtype=float), (win // 2, win))
    view = np.lib.stride_tricks.sliding_window_view(padded, win)
    freqs = np.fft.rfftfreq(win, 1 / sr)
    high, band = freqs >= HF_SPLIT_HZ, freqs >= 100.0
    level, hf = np.empty(n_frames), np.empty(n_frames)
    centres = np.round(np.arange(n_frames) * HOP_S * sr).astype(int)
    for s in range(0, n_frames, 2000):
        frames = view[np.minimum(centres[s:s + 2000], len(view) - 1)] * w
        power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
        level[s:s + 2000] = 10 * np.log10(np.mean(frames ** 2, axis=1) / np.mean(w ** 2) + 1e-20)
        hf[s:s + 2000] = power[:, high].sum(axis=1) / (power[:, band].sum(axis=1) + 1e-30)
    return level, hf


def silence_threshold(level_db: np.ndarray, in_note: np.ndarray) -> float:
    """Frames below this level (dBFS) are silence: SILENCE_MARGIN_DB above the noise floor (the
    20th percentile of gap frames that are not digital silence), kept between 60 and 30 dB below
    the loud level of the notes (95th percentile)."""
    loud = float(np.percentile(level_db[in_note] if in_note.any() else level_db, 95))
    gap = level_db[~in_note]
    gap = gap[gap > DIGITAL_SILENCE_DB]
    floor = float(np.percentile(gap, 20)) if len(gap) >= 10 else loud - SILENCE_RANGE_DB[1]
    return float(np.clip(floor + SILENCE_MARGIN_DB, loud - SILENCE_RANGE_DB[1], loud - SILENCE_RANGE_DB[0]))


def _hf_class(share: float) -> int:
    return 0 if share < VOICE_HF else (2 if share >= HISS_HF else 1)


def _piece_kind(cls: int, length: int) -> str:
    if cls == 0:
        return "voice"
    if cls == 2 or length < BREATH_MIN_FRAMES:
        return "consonant"
    return "breath"


def _pieces(cls: np.ndarray) -> list[list[int]]:
    """[first, end, class] runs of one class; a run shorter than MIN_PIECE_FRAMES joins its longer
    neighbour and takes that neighbour's class (shortest first)."""
    cuts = np.flatnonzero(np.diff(cls)) + 1
    pieces = [[int(a), int(b), int(cls[a])] for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(cls)])]
    while len(pieces) > 1:
        lengths = [b - a for a, b, _ in pieces]
        k = int(np.argmin(lengths))
        if lengths[k] >= MIN_PIECE_FRAMES:
            break
        if k == 0 or (k < len(pieces) - 1 and lengths[k + 1] > lengths[k - 1]):
            j = k + 1
        else:
            j = k - 1
        lo, hi = min(j, k), max(j, k)
        pieces[lo:hi + 1] = [[pieces[lo][0], pieces[hi][1], pieces[j][2]]]
    return pieces


def classify_gaps(parts: list[tuple[int, int]], level_db: np.ndarray, hf_share: np.ndarray,
                  threshold_db: float | None = None) -> tuple[list[dict], list[str]]:
    """Segments of every frame outside the notes, and each note's onset kind.

    A gap's sounds (frames at or above the silence threshold; holes up to 20 ms bridged, sounds
    under 20 ms dropped) are split where the median-filtered high-frequency share changes class
    (pieces under 30 ms join their longer neighbour):
    voice (< VOICE_HF: energy without a tracked pitch, such as a fading vowel or a soft voiced
    consonant), consonant (>= HISS_HF, or noise shorter than 100 ms: s, ch, h, a release burst),
    breath (noise of 100 ms or more). A sound touching the previous note (within 20 ms, the hole
    included) belongs to it ("after"); one touching the next note belongs to that one ("before"); one touching both
    gives its leading voice to the previous note and the rest to the next. A sound touching
    neither is classified as a whole: a breath goes to the next note (an inhale before singing),
    anything else to the nearer note (ties: the next). Everything else is silence (note None).
    Segment frames are [a, b); note is an index into parts.
    """
    n = len(level_db)
    parts = [(int(a), int(b)) for a, b in parts]
    in_note = np.zeros(n, bool)
    for a, b in parts:
        in_note[a:b] = True
    if threshold_db is None:
        threshold_db = silence_threshold(level_db, in_note)
    hf_smooth = median_filter(np.asarray(hf_share, dtype=float), size=3, mode="nearest")
    edges = [0] + [x for p in parts for x in p] + [n]
    segments: list[dict] = []
    for g, (g0, g1) in enumerate(zip(edges[::2], edges[1::2])):
        if g1 <= g0:
            continue
        prev = g - 1 if g > 0 else None
        nxt = g if g < len(parts) else None
        active = (level_db[g0:g1] >= threshold_db) & (level_db[g0:g1] > DIGITAL_SILENCE_DB)
        holes = _runs(~active)
        for a, b in holes:
            if 0 < a and b < len(active) and b - a <= BRIDGE_FRAMES:
                active[a:b] = True
        silence = ("silence", None, None)
        labelled = [silence] * (g1 - g0)
        for a, b in _runs(active):
            if b - a < MIN_SOUND_FRAMES:
                continue
            r0, r1 = g0 + a, g0 + b
            touch_prev = prev is not None and r0 - g0 <= BRIDGE_FRAMES
            touch_next = nxt is not None and g1 - r1 <= BRIDGE_FRAMES
            h = hf_smooth[r0:r1]
            pieces = _pieces(np.array([_hf_class(v) for v in h]))
            kinds = [_piece_kind(c, p1 - p0) for p0, p1, c in pieces]
            if not (touch_prev or touch_next):
                pieces = [[0, r1 - r0, _hf_class(float(np.median(h)))]]
                kinds = [_piece_kind(pieces[0][2], r1 - r0)]
                if prev is None and nxt is None:
                    owner = [(None, None)]
                elif nxt is not None and (prev is None or kinds[0] == "breath" or g1 - r1 <= r0 - g0):
                    owner = [(nxt, "before")]
                else:
                    owner = [(prev, "after")]
            elif touch_prev and touch_next:
                lead = 0
                while lead < len(kinds) and kinds[lead] == "voice":
                    lead += 1
                if lead == len(kinds):
                    owner = [(prev, "after")] * len(kinds)
                else:
                    owner = [(prev, "after")] * lead + [(nxt, "before")] * (len(kinds) - lead)
            elif touch_prev:
                owner = [(prev, "after")] * len(kinds)
            else:
                owner = [(nxt, "before")] * len(kinds)
            for (p0, p1, _), kind, (note, side) in zip(pieces, kinds, owner):
                labelled[a + p0:a + p1] = [(kind, note, side)] * (p1 - p0)
            if touch_prev:                                   # the hole up to the note joins the sound
                labelled[:a] = [labelled[a]] * a
            if touch_next:
                labelled[b:] = [labelled[b - 1]] * (len(labelled) - b)
        k = 0
        while k < len(labelled):
            lab = labelled[k]
            j = k + 1
            while j < len(labelled) and labelled[j] == lab:
                j += 1
            segments.append({"a": g0 + k, "b": g0 + j, "kind": lab[0], "note": lab[1], "side": lab[2]})
            k = j
    onsets = []
    by_end = {s["b"]: s for s in segments}
    for i, (a, _) in enumerate(parts):
        if i > 0 and parts[i - 1][1] == a:
            onsets.append("pitch_change")
        else:
            before = by_end.get(a)
            onsets.append(f"after_{before['kind']}" if before is not None else "after_silence")
    return segments, onsets


def energy_onsets(parts: list[tuple[int, int]], segments: list[dict]) -> list[int]:
    """Per note: the first frame of the consonant or voice attached in front of it (a chain of
    such segments ending at the note), else the note's own first (voiced) frame."""
    by_end = {s["b"]: s for s in segments}
    starts = []
    for i, (a, _) in enumerate(parts):
        k = a
        while (s := by_end.get(k)) is not None and s["note"] == i and s["side"] == "before" \
                and s["kind"] in ("consonant", "voice"):
            k = s["a"]
        starts.append(k)
    return starts


# ---------------------------------------------------------------------------
# Tool
# ---------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    return file_hash(path)


def vocal_notes(input_path: Path, output_dir: Path, model_path: Path | None = None,
                start_s: float | None = None, end_s: float | None = None,
                threshold_cents: float = THRESHOLD_CENTS, min_note_ms: float = MIN_NOTE_MS) -> dict:
    t_start = time.perf_counter()
    if model_path is None:
        env = os.environ.get(MODEL_ENV)
        if not env:
            raise ValueError(f"no RMVPE model: pass --model or set {MODEL_ENV}")
        model_path = Path(env)
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"RMVPE model not found: {model_path}")
    if not threshold_cents > 0 or not min_note_ms > 0:
        raise ValueError("threshold_cents and min_note_ms must be positive")
    info = sf.info(str(input_path))
    sr = info.samplerate
    a = int(round((start_s or 0.0) * sr))
    b = None if end_s is None else int(round(end_s * sr))
    if a < 0 or a >= info.frames or (b is not None and b <= a):
        raise ValueError(f"{input_path}: empty analysis range")
    data, _ = sf.read(str(input_path), start=a, stop=b, always_2d=True, dtype="float64")
    if not data.size or not np.isfinite(data).all():
        raise ValueError(f"{input_path}: expected finite, non-empty audio")
    mono = data.mean(axis=1)
    t0 = a / sr

    t = time.perf_counter()
    session = load_rmvpe(model_path)
    load_s = time.perf_counter() - t
    t = time.perf_counter()
    f0, salience = rmvpe_pitch(mono, sr, session)
    del session
    rmvpe_s = time.perf_counter() - t
    n = len(f0)
    cents = to_cents(f0)
    voiced = f0 > 0
    floor_hz = ceiling_hz = None
    praat_hz = np.zeros(n)
    t = time.perf_counter()
    if voiced.any():
        p2, p98 = np.percentile(f0[voiced], [2, 98])
        floor_hz = float(max(50.0, round(0.75 * p2)))
        ceiling_hz = float(min(1500.0, round(1.4 * p98)))
        praat_hz = praat_pitch(mono, sr, n, floor_hz, ceiling_hz)
    praat_s = time.perf_counter() - t
    praat_cents = to_cents(praat_hz)

    parts = segment_notes(cents, threshold_cents, min_note_ms)
    level_db, hf_share = frame_features(mono, sr, n)
    in_note = np.zeros(n, bool)
    for fa, fb in parts:
        in_note[fa:fb] = True
    silence_db = silence_threshold(level_db, in_note)
    gaps, onset_kinds = classify_gaps(parts, level_db, hf_share, silence_db)
    energy = energy_onsets(parts, gaps)
    notes = []
    for i, (fa, fb) in enumerate(parts):
        notes.append({"id": i + 1, "start_s": round(t0 + fa * HOP_S, 3), "end_s": round(t0 + fb * HOP_S, 3),
                      "dur_s": round((fb - fa) * HOP_S, 3), "onset_kind": onset_kinds[i],
                      "energy_onset_s": round(t0 + energy[i] * HOP_S, 3),
                      **describe_note(cents, salience, praat_cents, fa, fb)})
    segments = [{"start_s": round(t0 + g["a"] * HOP_S, 3), "end_s": round(t0 + g["b"] * HOP_S, 3),
                 "kind": g["kind"], "note_id": None if g["note"] is None else g["note"] + 1, "side": g["side"],
                 "level_db": round(float(np.median(level_db[g["a"]:g["b"]])), 1),
                 "hf_share": round(float(np.median(hf_share[g["a"]:g["b"]])), 3)} for g in gaps]

    output_dir.mkdir(parents=True, exist_ok=True)
    frames = {"start_s": round(t0, 6), "hop_s": HOP_S, "frame_time": "start_s + k * hop_s (frame centre)",
              "f0_hz": [round(float(v), 2) for v in f0], "salience": [round(float(v), 3) for v in salience],
              "praat_hz": [round(float(v), 2) for v in praat_hz]}
    frames_path = output_dir / "frames.json"
    frames_path.write_text(json.dumps(frames, separators=(",", ":")), encoding="utf-8")

    both = voiced & (praat_hz > 0)
    agree = np.abs(cents[both] - praat_cents[both]) <= AGREEMENT_CENTS
    model_sha = _sha256(model_path)
    flag_counts = {}
    for note in notes:
        for f in note["flags"]:
            flag_counts[f] = flag_counts.get(f, 0) + 1
    report = {
        "schema_version": 2,
        "tool": "vocal_notes",
        "input": {"path": str(Path(input_path).resolve()), "content_hash": content_hash(input_path),
                  "sample_rate": sr, "channels": info.channels, "duration_s": round(info.frames / sr, 3),
                  "channel_policy": "mono" if info.channels == 1 else "average of channels"},
        "analysis": {"start_s": round(t0, 3), "end_s": round(t0 + len(mono) / sr, 3), "hop_s": HOP_S,
                     "frames": n, "voiced_frames": int(voiced.sum()),
                     "voiced_pct": round(100 * float(voiced.mean()), 1) if n else 0.0},
        "model": {"path": str(model_path.resolve()), "sha256": model_sha,
                  "matches_published_rmvpe_onnx": model_sha == PUBLISHED_RMVPE_ONNX_SHA256},
        "settings": {"threshold_cents": threshold_cents, "min_note_ms": min_note_ms, "smooth_ms": SMOOTH_MS,
                     "voicing_threshold": VOICING_THRESHOLD, "agreement_cents": AGREEMENT_CENTS,
                     "praat_floor_hz": floor_hz, "praat_ceiling_hz": ceiling_hz,
                     "segments": {"window_s": FEATURE_WINDOW_S, "hf_split_hz": HF_SPLIT_HZ,
                                  "silence_threshold_db": round(silence_db, 1), "voice_hf": VOICE_HF,
                                  "hiss_hf": HISS_HF, "breath_min_ms": BREATH_MIN_FRAMES * HOP_S * 1000}},
        "engine": _engine_versions(),
        "summary": {
            "notes": len(notes), "flagged": flag_counts,
            "range_hz": ({"p2": round(float(np.percentile(f0[voiced], 2)), 1),
                          "p98": round(float(np.percentile(f0[voiced], 98)), 1)} if voiced.any() else None),
            "praat_agreement_pct": round(100 * float(agree.mean()), 1) if both.any() else None,
            "rmvpe_voiced_praat_unvoiced_pct": (round(100 * float((voiced & ~(praat_hz > 0)).sum() / voiced.sum()), 1)
                                                if voiced.any() else None),
            "onset_kinds": {k: onset_kinds.count(k) for k in sorted(set(onset_kinds))},
            "segment_kinds": {k: sum(g["kind"] == k for g in gaps)
                              for k in ("consonant", "breath", "voice", "silence")},
        },
        "timing_s": {"model_load": round(load_s, 1), "rmvpe": round(rmvpe_s, 1), "praat": round(praat_s, 1),
                     "total": round(time.perf_counter() - t_start, 1)},
        "frames_file": {"path": str(frames_path.resolve()), "sha256": _sha256(frames_path)},
        "notes": notes,
        "segments": segments,
    }
    (output_dir / "notes.json").write_text(json.dumps(report, indent=1, allow_nan=False), encoding="utf-8")
    (output_dir / "notes.txt").write_text(_table(report), encoding="utf-8")
    s = report["summary"]
    print(f"vocal_notes: {len(notes)} notes, voiced {report['analysis']['voiced_pct']} %, "
          f"Praat agreement {s['praat_agreement_pct']} %, flagged {flag_counts or 'none'}; "
          f"RMVPE {report['timing_s']['rmvpe']} s -> {output_dir}")
    return report


def _engine_versions() -> dict:
    import librosa
    import onnxruntime
    import parselmouth
    return {"onnxruntime": onnxruntime.__version__, "parselmouth": parselmouth.__version__,
            "praat": getattr(parselmouth, "PRAAT_VERSION", None), "librosa": librosa.__version__,
            "tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def _table(report: dict) -> str:
    an, s = report["analysis"], report["summary"]
    lines = [f"vocal_notes: {report['input']['path']}",
             f"analysed {an['start_s']:.2f}-{an['end_s']:.2f} s, voiced {an['voiced_pct']} %, {s['notes']} notes, "
             f"RMVPE-Praat agreement {s['praat_agreement_pct']} %",
             f"{'id':>4} {'start_s':>9} {'end_s':>9} {'dur_s':>6} {'midi':>7} {'note':>8} {'iqr_c':>6} {'drift_c':>7} "
             f"{'vib_hz':>6} {'vib_c':>6} {'agree':>5} {'p_vcd':>5} {'onset':>15}  flags"]
    for q in report["notes"]:
        def opt(v, fmt):
            return format(v, fmt) if v is not None else "-"
        lines.append(f"{q['id']:>4} {q['start_s']:>9.3f} {q['end_s']:>9.3f} {q['dur_s']:>6.3f} "
                     f"{q['centre_midi']:>7.2f} {note_name(q['centre_midi']):>8} {q['iqr_c']:>6.1f} "
                     f"{opt(q['drift_c'], '>7.1f'):>7} {opt(q['vibrato_rate_hz'], '.1f'):>6} "
                     f"{opt(q['vibrato_extent_c'], '.0f'):>6} {opt(q['praat_agreement'], '.2f'):>5} "
                     f"{q['praat_voiced']:>5.2f} {q['onset_kind']:>15}  {' '.join(q['flags'])}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Note analysis of a monophonic vocal: RMVPE pitch (ONNX) "
                                                 "with a Praat cross-check -> notes.json, frames.json, notes.txt.")
    parser.add_argument("input", type=Path, help="Vocal WAV (stereo is analysed as the channel average)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=None, help=f"RMVPE ONNX model (default: ${MODEL_ENV})")
    parser.add_argument("--start", type=float, default=None, help="Analyse from this time (s); times stay absolute")
    parser.add_argument("--end", type=float, default=None, help="Analyse up to this time (s)")
    parser.add_argument("--threshold-cents", type=float, default=THRESHOLD_CENTS,
                        help="Pitch change that starts a new note (default 50)")
    parser.add_argument("--min-note-ms", type=float, default=MIN_NOTE_MS,
                        help="Shortest note and shortest voiced stretch kept (default 60)")
    args = parser.parse_args()
    try:
        vocal_notes(args.input, args.output_dir, model_path=args.model, start_s=args.start, end_s=args.end,
                    threshold_cents=args.threshold_cents, min_note_ms=args.min_note_ms)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
