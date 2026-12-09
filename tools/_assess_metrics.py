"""cover_assess metrics: per-section values against the original, direction rules, findings.

The original song is the centre of a tolerance range, not a target. Being better
than the original (less masked, more present) is never a finding; tone counts only
the shift that processing caused relative to the raw take; over-processing needs
both the original and the raw take as references. Values are measurements to
audition, not verdicts.

Frames
------
Activity frames are K-weighted 100 ms windows at a 50 ms hop (``_assess_phrases``);
the K-weighted levels here come from the same helper (``k_block_power``).
- Phrases longer than 4 s are stored as equal pieces (``split_long``). Pieces that
  overlap the section are paired one-to-one, greedy by overlap (``pair_phrases``);
  the pair count (MIN_PAIRS, ``pairing.pairs``) is the number of piece pairs.
- Cover side: active frames (``pm.cover_active``) inside the cover pieces that
  overlap the section, frame centre inside the section (the same union as the
  unsplit phrases).
- Original side: active frames (``pm.original_active``) inside the WHOLE parent
  phrases of the paired original pieces (``pm.original_parents``,
  ``parent_phrases``), frame centre inside the section. A piece that one-to-one
  pairing of unequal splits left over still counts when its phrase is paired; a
  phrase none of whose pieces is paired stays out (an original-only line).
- Phrase ends (tail) are those of the unsplit phrases; a piece boundary is no end.
- A Model II frame t (centre ``(t*576 + 512)/44100`` s) is selected when the
  activity frame whose centre is nearest to it (within 25 ms) is selected.
Levels are floored at -120 dB. Every per-body array (frame levels, band levels,
Model II, L2PM) is computed once and cached in the ``psycho`` dict passed to
``section_metrics``; pass one empty dict per run and reuse it for its sections
(``precompute`` fills it up front and releases the signals).

Metrics (statistic, signals: cover side | original side)
- balance_db: median over frames of K-weighted vocal - backing level;
  cover_vocal - cover_backing | original_vocal - original_backing.
- dry_balance_db (guard): the same with cover_lead_dry; no original.
- presence_balance_db: the same on 2-5 kHz band power (Hann-windowed FFT band
  sum, ``cover_masking._band_powers_db``, the same filter on both sides; not
  K-weighted).
- masking_msr: median and p90 over Model II frames of
  ``cross_masking(e_vocal, mt_backing)`` after ``common_gain_pair`` and
  ``to_psycho_mono``; NaN frames (no vocal band above the threshold in quiet)
  are left out. ``cover_present_fraction``/``original_present_fraction``: mean
  over the selected Model II frames of the fraction of the 32 bands whose vocal
  energy exceeds the threshold in quiet (the bands that can be scored).
- tone_shift_db: long-term 1/3-octave spectrum (energy mean over frames,
  100 Hz-16 kHz) per signal; per-band differences to the original, minus their
  median (level match), averaged inside each region. cover = processed dry lead
  minus original, raw = raw take minus original, original = 0. Without original
  frames: cover = processed minus raw (report only).
- tail_ratio_db: per phrase end t inside the section, level(t+0.15..t+0.45 s) -
  level(t-0.3..t) of cover_vocal at ``pm.cover_ends`` | original_vocal at
  ``pm.original_ends``; median over ends.
- dynamics_spread_db: P95 - P10 of active frame levels (dry lead, raw take on
  cover frames | original).
- sibilance_db: median over frames of 5-9 kHz minus 1-4 kHz band level (dry
  lead, raw take | original).
- mix_clarity_l2pm (guard): median L2PM score of the complete 10 s windows (from
  0) that lie at least half inside the section; cover_mix | original vocal +
  backing, each mono 44.1 kHz at -23 LUFS.

MetricValue
-----------
A dict: ``cover``, ``original``, ``raw`` (float or None), ``unit`` ("dB", or
"masking score" for masking_msr: a sum of band ratios / 20 dB, not a level),
``statistic``, ``n`` (cover-side frames, Model II frames, phrase ends or windows
used), ``n_original`` (the same on the original side, frames of the whole paired
parent phrases; None without an original), ``comparable`` and ``reason`` (None
when comparable). masking_msr adds ``cover_p90``/``original_p90`` and
``cover_present_fraction``/``original_present_fraction`` (None when not computed);
tone_shift_db adds ``bands`` ({region: MetricValue}) and its own top-level
cover/original/raw are None, its ``comparable`` true only when every band is.
A cover value is kept whenever it can be measured, comparable or not.

Comparability
-------------
A cell is not comparable (``comparable`` False, ``reason`` lists every cause,
joined by "; ") when the metric is excluded in assess.json, the dry lead is
missing (dry-lead metrics), a value cannot be measured, or, for the metrics that
compare with the original: there is no original, ``original_extra_vocals`` is set
(balance, presence, masking, tail, tone), the original is active for < 20 % of
the section, there are < 3 paired pieces, or the original vocal stem leaks
backing (``leakage_estimate`` > -30 dB). The dry_balance_db guard compares a
render with a baseline render, so only exclusion, the dry lead and measurability
apply to it. mix_clarity_l2pm is comparable only with a defined (finite) original
score as well ("no original" without original stems); it stays report-only.
"""

from __future__ import annotations

import math

import numpy as np
import pyloudnorm as pyln

from _assess_phrases import (FRAME_BLOCKS, FRAME_S, HOP_S, Phrase, PhraseMap, block_levels_db,
                             k_block_power, kw_db, pair_phrases, parent_phrases)
from _assess_signals import METRIC_IDS, PSYCHO_SR, Signals, common_gain_pair, to_psycho_mono
from _l2pm import l2pm_scores
from _psycho2 import FFT_N as PSYCHO_FFT_N
from _psycho2 import HOP as PSYCHO_HOP
from _psycho2 import analyze, cross_masking
from cover_masking import _band_powers_db

REGIONS = {"body": (100, 400), "mid": (400, 2000), "presence": (2000, 5000), "air": (5000, 16000)}
PRESENCE = (2000, 5000)
SIBILANCE = ((5000, 9000), (1000, 4000))
TOLERANCES_VERSION = 2
# (minimum meaningful change, tolerance) in the metric's unit; None = report only.
# Version 2: calibrated on one song (신호등, stem-built variants, no listening, 2026-12-09;
# docs/knowledge/assessment.md). Δmin >= 2 x the section-shift noise of cover - original; masking
# 2 x noise (0.14) rounded up, tol 2 x Δmin; dynamics and sibilance raised to 2 x noise.
# Report only: tone_shift_db (a 5 kHz shelf moved body/mid +1.9 dB and presence the wrong
# way through the median level match), tail_ratio_db (never comparable there: <= 2 valid
# original phrase ends per section), mix_clarity_l2pm (rose with the vocal level, blind to
# a 6 dB hard clip). Heuristics from one song, not perceptual thresholds.
TOLERANCES: dict[str, tuple[float | None, float | None]] = {
    "balance_db": (0.7, 1.5),
    "masking_msr": (0.3, 0.6),
    "presence_balance_db": (1.5, 3.0),
    "mix_clarity_l2pm": (None, None),
    "tone_shift_db": (None, None),
    "tail_ratio_db": (None, None),
    "dynamics_spread_db": (1.9, 3.8),
    "sibilance_db": (1.6, 3.2),
    "dry_balance_db": (None, None),
}
DIRECTIONS = {
    "balance_db": "two_sided",
    "masking_msr": "not_above",
    "presence_balance_db": "not_below",
    "mix_clarity_l2pm": "guard",
    "tone_shift_db": "processing_shift",
    "tail_ratio_db": "two_sided",
    "dynamics_spread_db": "below_both",
    "sibilance_db": "sibilance",
    "dry_balance_db": "guard",
}
LEVERS = {
    "balance_db": ["vocal.automation", "vocal.gain_db", "vocal.rider"],
    "masking_msr": ["backing.duck", "vocal.eq"],
    "presence_balance_db": ["backing.duck", "vocal.eq"],
    "tone_shift_db": ["vocal.eq", "vocal.highpass_hz"],
    "tail_ratio_db": ["sends.reverb.level_db", "sends.reverb.room_size", "sends.delay.level_db"],
    "dynamics_spread_db": ["vocal.compressor"],
    "sibilance_db": ["vocal.deesser", "vocal.eq"],
}

ORIGINAL_METRICS = ("balance_db", "masking_msr", "presence_balance_db", "tone_shift_db",
                    "tail_ratio_db", "dynamics_spread_db", "sibilance_db")
EXTRA_VOCALS_METRICS = ("balance_db", "presence_balance_db", "masking_msr", "tail_ratio_db",
                        "tone_shift_db")
DRY_METRICS = ("tone_shift_db", "dynamics_spread_db", "sibilance_db", "dry_balance_db")
THIRD_OCTAVES_HZ = (100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000,
                    2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000)
LEVEL_FLOOR_DB = -120.0
MIN_ORIGINAL_ACTIVE = 0.2
MIN_PAIRS = 3
MIN_ENDS = 3
LEAKAGE_DB = -30.0
LEAKAGE_GAP_S = 1.0
LEAKAGE_MIN_FRAMES = 40       # 2 s of the section's own frames, else the whole body's
SILENT_BACKING_DB = -70.0     # leakage frames need a backing that can bleed
TAIL_AFTER_S = (0.15, 0.45)
TAIL_BEFORE_S = (-0.3, 0.0)
L2PM_WINDOW_S = 10.0
L2PM_LUFS = -23.0

NO_ORIGINAL = "no original"
NO_DRY_LEAD = "no dry lead stem; re-render"
EXCLUDED = "excluded in assess.json"
EXTRA_VOCALS = "original_extra_vocals"
LOW_ACTIVITY = "original active < 20% of section"
FEW_PAIRS = "fewer than 3 paired phrases"
NO_COVER = "no cover phrases in section"

_PRESENCE_ROW = len(THIRD_OCTAVES_HZ)
_SIB_HIGH_ROW, _SIB_LOW_ROW = _PRESENCE_ROW + 1, _PRESENCE_ROW + 2
_BAND_EDGES = [(c / 2 ** (1 / 6), c * 2 ** (1 / 6)) for c in THIRD_OCTAVES_HZ] + [PRESENCE, *SIBILANCE]
_TOP_HZ = max(hi for _, hi in REGIONS.values())
_REGION_ROWS = {name: np.array([i for i, c in enumerate(THIRD_OCTAVES_HZ)
                                if lo <= c < hi or c == hi == _TOP_HZ])
                for name, (lo, hi) in REGIONS.items()}


# --------------------------------------------------------------------------- per-body arrays

def _lufs(mean_square):
    """K-weighted mean square -> dB (the activity masks' formula), floored."""
    return np.maximum(kw_db(mean_square), LEVEL_FLOOR_DB)


def _blocks(sig: Signals, name: str, psycho: dict) -> np.ndarray | None:
    """K-weighted mean square per 50 ms block of one signal (shared helper, cached)."""
    key = f"blocks:{name}"
    if key not in psycho:
        x = getattr(sig, name)
        psycho[key] = None if x is None else k_block_power(x, sig.sr)
    return psycho[key]


def _levels(sig: Signals, name: str, psycho: dict) -> np.ndarray | None:
    """K-weighted 100 ms frame levels at a 50 ms hop, as the activity masks, floored."""
    key = f"level:{name}"
    if key not in psycho:
        blocks = _blocks(sig, name, psycho)
        psycho[key] = None if blocks is None else np.maximum(block_levels_db(blocks), LEVEL_FLOOR_DB)
    return psycho[key]


def _bands(sig: Signals, name: str, psycho: dict) -> np.ndarray | None:
    """(bands, frames) band levels in dB, floored, cached.

    Rows: the 1/3 octaves of THIRD_OCTAVES_HZ, then PRESENCE, then the two SIBILANCE
    bands; frames are the activity frames (100 ms at a 50 ms hop).
    """
    key = f"bands:{name}"
    if key not in psycho:
        x = getattr(sig, name)
        if x is None:
            psycho[key] = None
        else:
            frame, hop = int(round(FRAME_S * sig.sr)), int(round(HOP_S * sig.sr))
            n_frames = 1 + (len(x) - frame) // hop if len(x) >= frame else 0
            psycho[key] = np.maximum(_band_powers_db(x, sig.sr, frame, hop, n_frames, _BAND_EDGES),
                                     LEVEL_FLOOR_DB)
    return psycho[key]


def _msr(sig: Signals, side: str, psycho: dict) -> np.ndarray | None:
    """Per Model II frame masking of the vocal by the backing for one pair (cached)."""
    key = f"msr:{side}"
    if key not in psycho:
        vocal, backing = getattr(sig, f"{side}_vocal"), getattr(sig, f"{side}_backing")
        psycho[key] = None
        if vocal is not None and backing is not None:
            try:
                vocal, backing = common_gain_pair(vocal, backing, sig.sr)
            except ValueError:
                return None
            pv = analyze(to_psycho_mono(vocal, sig.sr).astype(np.float64))
            pb = analyze(to_psycho_mono(backing, sig.sr).astype(np.float64))
            psycho[f"{side}_vocal"], psycho[f"{side}_backing"] = pv, pb
            psycho[key] = cross_masking(pv.e, pb.mt, pv.qthr)
    return psycho[key]


def _l2pm(sig: Signals, side: str, psycho: dict) -> list[float | None] | None:
    """L2PM scores per 10 s window of the cover mix or the original stems' sum (cached)."""
    key = f"l2pm:{side}"
    if key not in psycho:
        mono = None
        if side == "cover":
            mono = to_psycho_mono(sig.cover_mix, sig.sr).astype(np.float64)
        elif sig.original_vocal is not None and sig.original_backing is not None:
            # (L+R)/2 and resampling are linear: mono(vocal) + mono(backing) = mono(vocal + backing)
            mono = to_psycho_mono(sig.original_vocal, sig.sr).astype(np.float64)
            mono += to_psycho_mono(sig.original_backing, sig.sr)
        psycho[key] = None
        if mono is not None:
            try:
                loudness = float(pyln.Meter(PSYCHO_SR).integrated_loudness(mono))
            except ValueError:                       # shorter than one 400 ms gating block
                loudness = -math.inf
            if math.isfinite(loudness):
                psycho[key] = l2pm_scores(mono * 10 ** ((L2PM_LUFS - loudness) / 20), PSYCHO_SR,
                                          L2PM_WINDOW_S)
    return psycho[key]


class Released:
    """Stands in for a signal whose per-body arrays are all cached, so its samples can be freed.

    It is not None, so "is this signal present" checks still hold; any use of its samples
    raises RuntimeError naming the signal.
    """
    __slots__ = ("name",)

    def __init__(self, name: str):
        self.name = name

    def _fail(self, *_args, **_kwargs):
        raise RuntimeError(f"signal {self.name} was released after its per-body arrays were cached")

    __array__ = __len__ = __getitem__ = __iter__ = _fail

    def __getattr__(self, attr):                 # shape, dtype, astype, ...
        self._fail()


_PER_SIGNAL = ("raw_lead", "cover_lead_dry", "cover_vocal", "cover_backing", "original_vocal",
               "original_backing")


def _release(sig: Signals, names: tuple[str, ...]) -> None:
    for name in names:
        if getattr(sig, name) is not None:
            setattr(sig, name, Released(name))


def precompute(sig: Signals, psycho: dict) -> None:
    """Fill `psycho` with every per-body array the metrics read, freeing each signal when done.

    The arrays are the ones section_metrics and leakage_estimate compute lazily (identical
    values); only the order differs, so a whole song never holds all seven signals while
    L2PM splits a mix (the peak of an assessment). Signals that are None stay None, the
    others become ``Released``. Call it after the phrase map is built (that reads raw_lead
    and original_vocal) and pass the same `psycho` to every section.
    """
    for name in _PER_SIGNAL:
        _blocks(sig, name, psycho)
        _levels(sig, name, psycho)
        _bands(sig, name, psycho)
    _msr(sig, "cover", psycho)
    _msr(sig, "original", psycho)
    _release(sig, ("raw_lead", "cover_lead_dry", "cover_vocal", "cover_backing"))
    _l2pm(sig, "original", psycho)
    _release(sig, ("original_vocal", "original_backing"))
    _l2pm(sig, "cover", psycho)
    _release(sig, ("cover_mix",))


# --------------------------------------------------------------------------- frame selection

def _centres(n: int) -> np.ndarray:
    return np.arange(n) * HOP_S + FRAME_S / 2


def _frame_mask(active: np.ndarray | None, phrases: list[Phrase], start_s: float, end_s: float,
                n: int) -> np.ndarray:
    """Active frames inside the phrases, frame centre in [start_s, end_s)."""
    mask = np.zeros(n, bool)
    if active is None:
        return mask
    m = min(n, len(active))
    centres = _centres(m)
    inside = np.zeros(m, bool)
    for p in phrases:
        inside |= (centres >= p.start_s) & (centres < p.end_s)
    mask[:m] = np.asarray(active[:m], bool) & inside & (centres >= start_s) & (centres < end_s)
    return mask


def _psycho_select(mask: np.ndarray, n_psycho: int) -> np.ndarray:
    """Model II frames whose centre lies in a selected activity frame's 50 ms cell."""
    centre = (np.arange(n_psycho) * PSYCHO_HOP + PSYCHO_FFT_N / 2) / PSYCHO_SR
    idx = np.floor((centre - FRAME_S / 2) / HOP_S + 0.5).astype(int)
    ok = (idx >= 0) & (idx < len(mask))
    out = np.zeros(n_psycho, bool)
    out[ok] = mask[idx[ok]]
    return out


def leakage_estimate(sig: Signals, pm: PhraseMap, section: dict, psycho: dict) -> float | None:
    """Median (original vocal - original backing level) where the original vocal is silent.

    Frames used: original-inactive frames starting >= 1.0 s after the previous active
    frame's window (or before the first active frame), where the backing is not silent
    (> -70 dB). The section's own frames when there are >= 40 (2 s), else the whole
    body's (a few frames at a section boundary gave unstable estimates); None when there
    are none (not measured).
    """
    if sig.original_vocal is None or sig.original_backing is None or pm.original_active is None:
        return None
    ov = _levels(sig, "original_vocal", psycho)
    ob = _levels(sig, "original_backing", psycho)
    key = "leakage:eligible"
    if key not in psycho:
        n = len(ov)
        act = np.zeros(n, bool)
        m = min(n, len(pm.original_active))
        act[:m] = pm.original_active[:m]
        idx = np.arange(n)
        last = np.maximum.accumulate(np.where(act, idx, -1))
        quiet_since = idx * HOP_S - (last * HOP_S + FRAME_S)
        psycho[key] = ~act & ((last < 0) | (quiet_since >= LEAKAGE_GAP_S - 1e-9)) & (ob > SILENT_BACKING_DB)
    eligible = psycho[key]
    centres = _centres(len(eligible))
    own = eligible & (centres >= section["start_s"]) & (centres < section["end_s"])
    use = own if own.sum() >= LEAKAGE_MIN_FRAMES else eligible
    if not use.any():
        return None
    return float(np.median(ov[use] - ob[use]))


# --------------------------------------------------------------------------- values

def _median_diff(a: np.ndarray | None, b: np.ndarray | None, mask: np.ndarray) -> float | None:
    if a is None or b is None or not mask[:len(a)].any():
        return None
    m = mask[:len(a)]
    return float(np.median(a[m] - b[m]))


def _spread(levels: np.ndarray | None, mask: np.ndarray) -> float | None:
    if levels is None or not mask[:len(levels)].any():
        return None
    v = levels[mask[:len(levels)]]
    return float(np.percentile(v, 95) - np.percentile(v, 10))


def _ltas(bands: np.ndarray | None, mask: np.ndarray) -> np.ndarray | None:
    """Long-term 1/3-octave spectrum (dB, energy mean over the selected frames)."""
    if bands is None or not mask[:bands.shape[1]].any():
        return None
    power = 10 ** (bands[:_PRESENCE_ROW, mask[:bands.shape[1]]] / 10)
    return 10 * np.log10(power.mean(axis=1))


def _region_means(diff: np.ndarray) -> dict[str, float]:
    matched = diff - np.median(diff)
    return {name: float(np.mean(matched[rows])) for name, rows in _REGION_ROWS.items()}


def _tail(blocks: np.ndarray | None, ends: list[float], start_s: float, end_s: float) -> list[float]:
    """level(t + 0.15..0.45 s) - level(t - 0.3..0 s) for each end t in [start_s, end_s)."""
    if blocks is None:
        return []
    out = []
    for t in ends:
        if not start_s <= t < end_s:
            continue
        a0, a1 = (round((t + s) / HOP_S) for s in TAIL_AFTER_S)
        b0, b1 = (round((t + s) / HOP_S) for s in TAIL_BEFORE_S)
        if b0 < 0 or a1 > len(blocks):
            continue
        out.append(float(_lufs(blocks[a0:a1].mean()) - _lufs(blocks[b0:b1].mean())))
    return out


def _value(cover, original, raw, *, unit: str, statistic: str, n: int, n_original: int | None,
           reasons: list[str], need: tuple[str, ...]) -> dict:
    """A MetricValue; comparable when there is no reason and every needed value exists."""
    values = {"cover": cover, "original": original, "raw": raw}
    reasons = list(reasons)
    if not reasons:
        missing = [k for k in need if values[k] is None]
        if missing:
            reasons.append(f"no {missing[0]} value")
    return {**values, "unit": unit, "statistic": statistic, "n": int(n),
            "n_original": n_original, "comparable": not reasons,
            "reason": "; ".join(dict.fromkeys(reasons)) if reasons else None}


def section_metrics(sig: Signals, pm: PhraseMap, section: dict, ref: dict | None,
                    psycho: dict) -> dict[str, dict]:
    """Every metric of METRIC_IDS for one section; `psycho` caches the per-body arrays."""
    start, end = float(section["start_s"]), float(section["end_s"])
    name = section.get("name")
    n = max(0, int(sig.body_n // round(HOP_S * sig.sr)) - (FRAME_BLOCKS - 1))
    centres = _centres(n)
    in_section = (centres >= start) & (centres < end)

    cover_phrases = [p for p in pm.cover_phrases if p.end_s > start and p.start_s < end]
    cover_mask = _frame_mask(pm.cover_active, cover_phrases, start, end, n)
    has_original = sig.original_vocal is not None and pm.original_active is not None
    pairs = pair_phrases(pm.cover_phrases, pm.original_phrases, start, end) if has_original else []
    # Pieces are paired for counting; the frames are those of their whole parent phrases, so a
    # piece left over by one-to-one pairing of unequal splits still counts (T9-M4).
    orig_mask = _frame_mask(pm.original_active,
                            parent_phrases(pm.original_phrases, pm.original_parents,
                                           [o for _, o in pairs]), start, end, n) \
        if has_original else np.zeros(n, bool)

    excluded = {m for item in (ref or {}).get("exclude", []) if item["section"] == name
                for m in item["metrics"]}
    against_original: list[str] = []
    if not has_original:
        against_original.append(NO_ORIGINAL)
    else:
        act = np.zeros(n, bool)
        m = min(n, len(pm.original_active))
        act[:m] = pm.original_active[:m]
        if not in_section.any() or act[in_section].mean() < MIN_ORIGINAL_ACTIVE:
            against_original.append(LOW_ACTIVITY)
        if len(pairs) < MIN_PAIRS:
            against_original.append(FEW_PAIRS)
        leak = leakage_estimate(sig, pm, section, psycho)
        if leak is not None and leak > LEAKAGE_DB:
            against_original.append(f"leakage: original vocal stem has backing bleed (estimate {leak:.1f} dB)")

    def reasons(metric: str, cover_needed: bool = True) -> list[str]:
        out = []
        if metric in DRY_METRICS and sig.cover_lead_dry is None:
            out.append(NO_DRY_LEAD)
        if metric in excluded:
            out.append(EXCLUDED)
        if cover_needed and not cover_mask.any():
            out.append(NO_COVER)
        if metric in ORIGINAL_METRICS:
            if has_original and section.get("original_extra_vocals") and metric in EXTRA_VOCALS_METRICS:
                out.append(EXTRA_VOCALS)
            out += against_original
        return out

    n_cover, n_orig = int(cover_mask.sum()), int(orig_mask.sum()) if has_original else None
    lv = {k: _levels(sig, k, psycho) for k in ("cover_vocal", "cover_backing", "cover_lead_dry",
                                               "raw_lead", "original_vocal", "original_backing")}
    bd = {k: _bands(sig, k, psycho) for k in ("cover_vocal", "cover_backing", "cover_lead_dry",
                                              "raw_lead", "original_vocal", "original_backing")}
    out: dict[str, dict] = {}
    pair_need = ("cover", "original")
    both_need = ("cover", "original", "raw")

    out["balance_db"] = _value(
        _median_diff(lv["cover_vocal"], lv["cover_backing"], cover_mask),
        _median_diff(lv["original_vocal"], lv["original_backing"], orig_mask), None,
        unit="dB", statistic="median over frames of K-weighted vocal - backing level",
        n=n_cover, n_original=n_orig, reasons=reasons("balance_db"), need=pair_need)

    out["masking_msr"] = _masking(sig, psycho, cover_mask, orig_mask, reasons("masking_msr"))

    def band(rows, key, row):
        return None if rows[key] is None else rows[key][row]
    out["presence_balance_db"] = _value(
        _median_diff(band(bd, "cover_vocal", _PRESENCE_ROW), band(bd, "cover_backing", _PRESENCE_ROW),
                     cover_mask),
        _median_diff(band(bd, "original_vocal", _PRESENCE_ROW), band(bd, "original_backing", _PRESENCE_ROW),
                     orig_mask), None,
        unit="dB", statistic="median over frames of 2-5 kHz vocal - backing band level",
        n=n_cover, n_original=n_orig, reasons=reasons("presence_balance_db"), need=pair_need)

    out["mix_clarity_l2pm"] = _clarity(sig, psycho, start, end, reasons("mix_clarity_l2pm",
                                                                       cover_needed=False))

    out["tone_shift_db"] = _tone(bd, cover_mask, orig_mask, n_cover, n_orig,
                                 reasons("tone_shift_db"))

    cover_tail = _tail(_blocks(sig, "cover_vocal", psycho), pm.cover_ends, start, end)
    orig_tail = _tail(_blocks(sig, "original_vocal", psycho), pm.original_ends, start, end) \
        if has_original else []
    tail_reasons = reasons("tail_ratio_db", cover_needed=False)
    if has_original and min(len(cover_tail), len(orig_tail)) < MIN_ENDS:
        tail_reasons.append(f"fewer than 3 phrase ends (cover {len(cover_tail)}, original {len(orig_tail)})")
    if not cover_tail:
        tail_reasons.append("no cover phrase end in section")
    out["tail_ratio_db"] = _value(
        float(np.median(cover_tail)) if cover_tail else None,
        float(np.median(orig_tail)) if orig_tail else None, None,
        unit="dB", statistic="median over phrase ends of level(+0.15..+0.45 s) - level(-0.3..0 s)",
        n=len(cover_tail), n_original=len(orig_tail) if has_original else None,
        reasons=tail_reasons, need=pair_need)

    out["dynamics_spread_db"] = _value(
        _spread(lv["cover_lead_dry"], cover_mask), _spread(lv["original_vocal"], orig_mask),
        _spread(lv["raw_lead"], cover_mask),
        unit="dB", statistic="P95 - P10 of active 100 ms K-weighted frame levels",
        n=n_cover, n_original=n_orig, reasons=reasons("dynamics_spread_db"), need=both_need)

    def sib(key, mask):
        return _median_diff(band(bd, key, _SIB_HIGH_ROW), band(bd, key, _SIB_LOW_ROW), mask)
    out["sibilance_db"] = _value(
        sib("cover_lead_dry", cover_mask), sib("original_vocal", orig_mask), sib("raw_lead", cover_mask),
        unit="dB", statistic="median over frames of 5-9 kHz - 1-4 kHz band level",
        n=n_cover, n_original=n_orig, reasons=reasons("sibilance_db"), need=both_need)

    out["dry_balance_db"] = _value(
        _median_diff(lv["cover_lead_dry"], lv["cover_backing"], cover_mask), None, None,
        unit="dB", statistic="median over frames of K-weighted dry lead - backing level",
        n=n_cover, n_original=None, reasons=reasons("dry_balance_db"), need=("cover",))
    return {metric: out[metric] for metric in METRIC_IDS}


def _masking(sig: Signals, psycho: dict, cover_mask: np.ndarray, orig_mask: np.ndarray,
             reasons: list[str]) -> dict:
    def stats(side: str, mask: np.ndarray) -> tuple[float | None, float | None, int, float | None]:
        """median, p90, frames used, mean fraction of the 32 bands that can be scored."""
        msr = _msr(sig, side, psycho)
        if msr is None or not mask.any():
            return None, None, 0, None
        sel = _psycho_select(mask, len(msr))
        if not sel.any():
            return None, None, 0, None
        vocal = psycho[f"{side}_vocal"]
        present = float((vocal.e[sel] > vocal.qthr).mean())          # mean over frames and bands
        v = msr[sel]
        v = v[~np.isnan(v)]
        if not v.size:
            return None, None, 0, present
        return float(np.median(v)), float(np.percentile(v, 90)), int(v.size), present

    cover, cover_p90, n_cover, cover_present = stats("cover", cover_mask)
    original, original_p90, n_orig, original_present = stats("original", orig_mask)
    reasons = list(reasons)
    if cover is None and cover_mask.any():
        reasons.append("no measurable Model II frame (vocal below the threshold in quiet, or a silent pair)")
    value = _value(cover, original, None, unit="masking score",
                   statistic="median (and p90) over Model II frames of cross-masking of the "
                             "vocal by the backing", n=n_cover,
                   n_original=n_orig if sig.original_vocal is not None else None,
                   reasons=reasons, need=("cover", "original"))
    return {**value, "cover_p90": cover_p90, "original_p90": original_p90,
            "cover_present_fraction": cover_present, "original_present_fraction": original_present}


def _tone(bd: dict, cover_mask: np.ndarray, orig_mask: np.ndarray, n_cover: int,
          n_orig: int | None, reasons: list[str]) -> dict:
    proc = _ltas(bd["cover_lead_dry"], cover_mask)
    raw = _ltas(bd["raw_lead"], cover_mask)
    orig = _ltas(bd["original_vocal"], orig_mask)
    if orig is not None:
        cover_r = _region_means(proc - orig) if proc is not None else None
        raw_r = _region_means(raw - orig) if raw is not None else None
        original = 0.0
        statistic = ("mean over the region's 1/3-octave bands of the level-matched long-term "
                     "spectrum difference to the original")
    else:
        cover_r = _region_means(proc - raw) if proc is not None and raw is not None else None
        raw_r, original = None, None
        statistic = ("mean over the region's 1/3-octave bands of the level-matched long-term "
                     "spectrum difference to the raw take (no original frames; report only)")
    bands = {name: _value(None if cover_r is None else cover_r[name], original,
                          None if raw_r is None else raw_r[name], unit="dB", statistic=statistic,
                          n=n_cover, n_original=n_orig, reasons=reasons,
                          need=("cover", "original", "raw"))
             for name in REGIONS}
    top = _value(None, None, None, unit="dB", statistic=statistic, n=n_cover, n_original=n_orig,
                 reasons=reasons, need=())
    top["comparable"] = all(b["comparable"] for b in bands.values())
    if not top["comparable"] and top["reason"] is None:
        top["reason"] = next(b["reason"] for b in bands.values() if b["reason"])
    return {**top, "bands": bands}


def _clarity(sig: Signals, psycho: dict, start: float, end: float, reasons: list[str]) -> dict:
    body_s = sig.body_n / sig.sr
    windows = [w for w in range(int(body_s // L2PM_WINDOW_S))
               if min(end, (w + 1) * L2PM_WINDOW_S) - max(start, w * L2PM_WINDOW_S)
               >= 0.5 * L2PM_WINDOW_S]

    def median(side: str) -> tuple[float | None, int]:
        if not windows:
            return None, 0
        scores = _l2pm(sig, side, psycho)
        if scores is None:
            return None, 0
        used = [scores[w] for w in windows if w < len(scores) and scores[w] is not None]
        return (float(np.median(used)), len(used)) if used else (None, 0)

    has_original = sig.original_vocal is not None
    cover, n_cover = median("cover")
    original, n_orig = median("original") if has_original else (None, 0)
    reasons = list(reasons)
    if not windows:
        reasons.append("no complete 10 s window at least half inside the section")
    if not has_original:
        reasons.append(NO_ORIGINAL)
    elif original is None and windows:
        reasons.append("no defined original L2PM score in the section's windows")
    # The cover value is kept either way; a comparison is claimed only with a finite original.
    return _value(cover, original, None, unit="dB",
                  statistic="median of L2PM scores of 10 s windows at least half inside the section",
                  n=n_cover, n_original=n_orig if has_original else None,
                  reasons=reasons, need=("cover", "original"))


# --------------------------------------------------------------------------- direction rules

def _signed(direction: str, c: float, o: float, r: float | None, tol: float) -> tuple[float, str | None]:
    """The unclipped rule value (> 0 = outside) and the kind its rule names."""
    if direction == "two_sided":
        return abs(c - o) - tol, None
    if direction == "not_above":
        return (c - o) - tol, None
    if direction == "not_below":
        return (o - c) - tol, None
    if direction == "processing_shift":
        return (abs(c - o) - abs(r - o)) - tol, None
    if direction == "below_both":
        return (min(o, r) - tol) - c, "over_processed"
    if direction == "sibilance":
        low = (min(o, r) - tol) - c
        # Harsh only when processing raised it above the original, further than the raw take was.
        harsh = (abs(c - o) - abs(r - o)) - tol if c > o else -math.inf
        return (low, "over_deessed") if low >= harsh else (harsh, "harsh")
    raise ValueError(f"unknown direction {direction!r}")


_NEEDS_RAW = ("processing_shift", "below_both", "sibilance")
_NA = {"status": "n/a", "distance": 0.0, "kind": None, "signed": None}


def classify(metric: str, mv: dict) -> dict:
    """{"status": "within"|"outside"|"n/a", "distance" (>= 0), "kind", "signed"} of one cell.

    signed is the unclipped rule value: two_sided |c-o|-tol, not_above (c-o)-tol,
    not_below (o-c)-tol, processing_shift (|c-o|-|raw-o|)-tol, below_both
    (min(o, raw)-tol)-c, sibilance the larger of below_both and the processing shift
    above the original. kind names the over-processing rule when outside.
    """
    if metric not in DIRECTIONS:
        raise ValueError(f"metric: unknown metric {metric!r} (allowed: {', '.join(METRIC_IDS)})")
    direction = DIRECTIONS[metric]
    dmin, tol = TOLERANCES[metric]
    if direction == "guard" or dmin is None or tol is None or not mv.get("comparable"):
        return dict(_NA)
    c, o, r = mv.get("cover"), mv.get("original"), mv.get("raw")
    if c is None or o is None or (direction in _NEEDS_RAW and r is None):
        return dict(_NA)
    signed, kind = _signed(direction, float(c), float(o), None if r is None else float(r), tol)
    outside = signed > 0
    return {"status": "outside" if outside else "within", "distance": max(0.0, signed),
            "kind": kind if outside else None, "signed": signed}


def _cell(metric: str, mv: dict, suffix: str) -> dict:
    if metric == "tone_shift_db":
        return (mv.get("bands") or {}).get(suffix) or {}
    if metric == "masking_msr" and suffix == "p90":
        return {**mv, "cover": mv.get("cover_p90"), "original": mv.get("original_p90"), "raw": None}
    return mv


def _suffixes(metric: str) -> tuple[str, ...]:
    if metric == "tone_shift_db":
        return tuple(REGIONS)
    if metric == "masking_msr":
        return ("median", "p90")
    return ("",)


def classify_cells(metric: str, mv: dict) -> dict[str, dict]:
    """classify() per cell: "" for scalars, the region for tone, "median"/"p90" for masking."""
    return {suffix: classify(metric, _cell(metric, mv, suffix)) for suffix in _suffixes(metric)}


def findings(sections: dict[str, dict[str, dict]], meta: dict[str, dict]) -> list[dict]:
    """Cells outside their direction rule, largest distance / Δmin first.

    Ties (scores rounded to 1e-6) go to key sections, then METRIC_IDS order. Guards
    and metrics whose Δmin is None never appear.
    """
    ranked = []
    for s_idx, (section, metrics) in enumerate(sections.items()):
        key = bool((meta.get(section) or {}).get("key", False))
        for m_idx, metric in enumerate(METRIC_IDS):
            dmin = TOLERANCES[metric][0]
            if metric not in metrics or DIRECTIONS[metric] == "guard" or dmin is None:
                continue
            for c_idx, (suffix, result) in enumerate(classify_cells(metric, metrics[metric]).items()):
                if result["status"] != "outside":
                    continue
                cell = _cell(metric, metrics[metric], suffix)
                score = round(result["distance"] / dmin, 6)
                ranked.append(((-score, not key, m_idx, s_idx, c_idx), {
                    "target": f"{metric}/{section}" + (f"/{suffix}" if suffix else ""),
                    "score": score, "distance": result["distance"], "metric": metric,
                    "section": section,
                    "band": suffix if metric == "tone_shift_db" else None,
                    "statistic": suffix if metric == "masking_msr" else None,
                    "cover": cell.get("cover"), "original": cell.get("original"),
                    "raw": cell.get("raw"), "kind": result["kind"],
                    "levers": list(LEVERS[metric])}))
    ranked.sort(key=lambda item: item[0])
    return [item for _, item in ranked]
