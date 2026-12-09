"""cover_assess: vocal activity, phrases, phrase pairing and a small JSON cache.

The activity/phrase map is computed once per song from the raw lead recording
(not from each render), so every candidate render is scored on the same
syllables. Activity uses the same rule as cover_masking.masking_map: K-weighted
100 ms frames at a 50 ms hop, active when the level is >= max(-70, p95 - 30 dB).

K-weighted levels come from one code path, ``k_block_power`` + ``kw_db``, which
the activity masks here and the metrics in ``_assess_metrics`` share.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
from scipy.signal import sosfilt, tf2sos

from _assess_signals import Signals

FRAME_S = 0.1
HOP_S = 0.05
FRAME_BLOCKS = round(FRAME_S / HOP_S)      # one frame = two 50 ms blocks
# Part of the assess_cache key (cover_assess._cache_parts). The key sees input digests, not code:
# bump this whenever the meaning of a cached phrase map or per-body feature changes.
# 2: long phrases paired in pieces; 3: original frames from the paired pieces' parent phrases.
ALGO_VERSION = "cover_assess/3"
_EPS = 1e-9
_LEVEL_EPS = 1e-20                         # as cover_masking._frame_levels_db
_PIECE_BLOCKS = 400                        # 20 s pieces at a 50 ms hop
PHRASE_MAX_S = 4.0                         # longer phrases are paired in pieces (split_long)
_ANTI_SUBNORMAL = 1e-20


@dataclass(frozen=True)
class Phrase:
    start_s: float
    end_s: float


@lru_cache(maxsize=4)
def _k_sos(sr: int) -> np.ndarray:
    """pyloudnorm's K-weighting stages as one SOS cascade, passband gain included.

    Same filters and gain as cover_masking._k_weighted (pyloudnorm's apply_filter
    returns passband_gain * lfilter(b, a, x)).
    """
    return np.vstack([tf2sos(stage.passband_gain * np.asarray(stage.b, dtype=np.float64), stage.a)
                      for stage in pyln.Meter(sr)._filters.values()])


def k_block_power(x: np.ndarray, sr: int) -> np.ndarray:
    """K-weighted mean square per HOP_S block, summed over channels (mono or (n, ch)).

    Filtered in 20 s pieces with the filter state carried over, so a whole song
    never needs a float64 copy of itself. A +-1e-20 alternation (about -396 dB)
    keeps the IIR state out of subnormal numbers in digital silence, which
    otherwise makes the filter 5-10x slower; it is far below every level used.
    """
    frame, hop = int(round(FRAME_S * sr)), int(round(HOP_S * sr))
    if frame != FRAME_BLOCKS * hop:
        raise ValueError(f"sample rate {sr} Hz: a {FRAME_S} s frame is not {FRAME_BLOCKS} whole "
                         f"{HOP_S} s hops")
    arr = np.asarray(x)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_blocks = len(arr) // hop
    sos = _k_sos(sr)
    step = hop * _PIECE_BLOCKS
    out = np.zeros(n_blocks)
    zi = np.zeros((sos.shape[0], 2, arr.shape[1]))
    for a in range(0, n_blocks * hop, step):
        seg = np.array(arr[a:min(a + step, n_blocks * hop)], dtype=np.float64)
        seg[0::2] += _ANTI_SUBNORMAL
        seg[1::2] -= _ANTI_SUBNORMAL
        y, zi = sosfilt(sos, seg, axis=0, zi=zi)
        out[a // hop:a // hop + len(seg) // hop] = np.square(y).sum(axis=1).reshape(-1, hop).mean(axis=1)
    return out


def kw_db(mean_square):
    """K-weighted mean square -> level in dB (BS.1770 offset, 1e-20 guard as cover_masking)."""
    return -0.691 + 10 * np.log10(np.asarray(mean_square, dtype=np.float64) + _LEVEL_EPS)


def block_levels_db(blocks: np.ndarray) -> np.ndarray:
    """Level of each FRAME_S frame (FRAME_BLOCKS consecutive blocks; frame i starts at block i)."""
    if len(blocks) < FRAME_BLOCKS:
        return np.empty(0)
    return kw_db(np.convolve(blocks, np.full(FRAME_BLOCKS, 1 / FRAME_BLOCKS), mode="valid"))


def _levels_db(x: np.ndarray, sr: int) -> np.ndarray:
    """K-weighted frame levels in dB (empty when x is shorter than one frame)."""
    return block_levels_db(k_block_power(x, sr))


def active_frames(x: np.ndarray, sr: int) -> np.ndarray:
    """Bool per frame (frame i starts at i * HOP_S): level >= max(-70, p95 - 30)."""
    level = _levels_db(x, sr)
    if not level.size:
        return np.zeros(0, bool)
    return level >= max(-70.0, float(np.percentile(level, 95)) - 30.0)


def find_phrases(active: np.ndarray, min_gap_s: float = 0.3,
                 min_len_s: float = 0.3) -> list[Phrase]:
    """Runs of active frames; a gap >= min_gap_s splits, short phrases are dropped.

    start_s is the start of the first active frame, end_s the end of the last
    active frame's window (start + FRAME_S).
    """
    act = np.asarray(active, dtype=bool)
    edges = np.diff(np.concatenate(([0], act.astype(np.int8), [0])))
    firsts, lasts = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1
    spans: list[list[float]] = []
    for first, last in zip(firsts, lasts):
        start, end = first * HOP_S, last * HOP_S + FRAME_S
        if spans and start - spans[-1][1] < min_gap_s - _EPS:
            spans[-1][1] = end
        else:
            spans.append([start, end])
    return [Phrase(float(a), float(b)) for a, b in spans if b - a >= min_len_s - _EPS]


def split_long_parents(phrases: list[Phrase],
                       max_len_s: float = PHRASE_MAX_S) -> tuple[list[Phrase], list[int]]:
    """split_long's pieces and, per piece, the index in `phrases` of the phrase it was cut from."""
    pieces: list[Phrase] = []
    parents: list[int] = []
    for k, p in enumerate(phrases):
        length = p.end_s - p.start_s
        n = max(1, math.ceil(length / max_len_s - _EPS))
        if n == 1:
            cut = [p]
        else:
            bounds = [p.start_s + i * length / n for i in range(n)] + [p.end_s]
            cut = [Phrase(float(a), float(b)) for a, b in zip(bounds, bounds[1:])]
        pieces += cut
        parents += [k] * len(cut)
    return pieces, parents


def split_long(phrases: list[Phrase], max_len_s: float = PHRASE_MAX_S) -> list[Phrase]:
    """Each phrase longer than max_len_s as the fewest equal abutting pieces no longer than it.

    A sung line with no 300 ms gap (breaths and the stem's reverb fill them) would
    otherwise be one phrase per section and never reach MIN_PAIRS. n = ceil(length /
    max_len_s); piece k spans start + k * length / n .. start + (k + 1) * length / n, the
    first one starting and the last one ending exactly at the phrase's own bounds.
    Shorter phrases and the order are kept.
    """
    return split_long_parents(phrases, max_len_s)[0]


def parent_phrases(pieces: list[Phrase], parents: list[int], chosen: list[Phrase]) -> list[Phrase]:
    """The whole phrases the chosen pieces were cut from, each once, in time order.

    A whole phrase spans its first piece's start to its last piece's end (the pieces
    of one phrase abut, so this is the phrase before split_long). Every chosen piece
    must be one of `pieces`.
    """
    index = {p: i for i, p in enumerate(pieces)}
    wanted = {parents[index[c]] for c in chosen}
    spans: dict[int, list[float]] = {}
    for p, k in zip(pieces, parents):
        if k in wanted:
            span = spans.setdefault(k, [p.start_s, p.end_s])
            span[0], span[1] = min(span[0], p.start_s), max(span[1], p.end_s)
    return [Phrase(a, b) for _, (a, b) in sorted(spans.items())]


def pair_phrases(cover: list[Phrase], original: list[Phrase], start_s: float,
                 end_s: float) -> list[tuple[Phrase, Phrase]]:
    """One-to-one pairs, greedy by largest overlap, for phrases overlapping the section."""
    def inside(p: Phrase) -> bool:
        return p.end_s > start_s and p.start_s < end_s

    cands = []
    for ci, c in enumerate(cover):
        if not inside(c):
            continue
        for oi, o in enumerate(original):
            overlap = min(c.end_s, o.end_s) - max(c.start_s, o.start_s)
            if inside(o) and overlap > 0:
                cands.append((overlap, ci, oi))
    cands.sort(key=lambda t: (-t[0], t[1], t[2]))
    used_c: set[int] = set()
    used_o: set[int] = set()
    pairs = []
    for _, ci, oi in cands:
        if ci not in used_c and oi not in used_o:
            used_c.add(ci)
            used_o.add(oi)
            pairs.append((ci, oi))
    return [(cover[ci], original[oi]) for ci, oi in sorted(pairs)]


def _next_start(phrases: list[Phrase], i: int) -> float:
    return phrases[i + 1].start_s if i + 1 < len(phrases) else float("inf")


def cover_phrase_ends(phrases: list[Phrase], guard_s: float = 0.6) -> list[float]:
    """Phrase ends whose next phrase starts at least guard_s later."""
    return [p.end_s for i, p in enumerate(phrases)
            if _next_start(phrases, i) >= p.end_s + guard_s - _EPS]


def valid_original_ends(x: np.ndarray, sr: int, phrases: list[Phrase],
                        guard_s: float = 0.6) -> list[float]:
    """Phrase ends of the original vocal whose tail can be measured.

    An end t is valid when the next phrase starts >= t + guard_s, no 100 ms frame
    in [t + 0.1, t + 0.6] is more than 3 dB above the previous frame (an echo or
    a new word), and the level stays above (10th percentile of all frames + 3 dB)
    until t + 0.45 (the tail is not gated away).
    """
    level = _levels_db(x, sr)
    if not level.size:
        return []
    floor = float(np.percentile(level, 10)) + 3.0
    last = len(level) - 1

    def idx(t: float) -> int:
        return min(max(int(round(t / HOP_S)), 0), last)

    ends = []
    for i, p in enumerate(phrases):
        t = p.end_s
        if _next_start(phrases, i) < t + guard_s - _EPS:
            continue
        ks = np.arange(max(idx(t + 0.1), 1), idx(t + 0.6) + 1)
        if ks.size and np.any(level[ks] - level[ks - 1] > 3.0):
            continue
        if np.any(level[idx(t):idx(t + 0.45) + 1] <= floor):
            continue
        ends.append(t)
    return ends


@dataclass
class PhraseMap:
    """Activity masks (bool per frame, frame i starts at i * HOP_S), phrases, ends.

    Phrases are split_long pieces (pairing and pair counts use them); ends are those
    of the unsplit phrases. original_parents[i] is the index of the unsplit original
    phrase that original_phrases[i] was cut from (``parent_phrases`` rebuilds the whole
    phrases; the original frame mask uses them).

    The original side is None / empty when the signals have no original vocal.
    """
    cover_active: np.ndarray
    original_active: np.ndarray | None
    cover_phrases: list[Phrase]
    original_phrases: list[Phrase]
    cover_ends: list[float]
    original_ends: list[float]
    original_parents: list[int]

    def __post_init__(self):
        if len(self.original_parents) != len(self.original_phrases):
            raise ValueError(f"original_parents: {len(self.original_parents)} entries for "
                             f"{len(self.original_phrases)} original phrase pieces")


def build_phrase_map(sig: Signals) -> PhraseMap:
    """Cover side from the raw lead recording, original side from the original vocal.

    The stored phrases are split_long pieces (pairing and pair counts use them), with
    the parent index of each original piece; the phrase ends come from the unsplit
    phrases, so a piece boundary is never an end.
    """
    cover_active = active_frames(sig.raw_lead, sig.sr)
    cover_phrases = find_phrases(cover_active)
    if sig.original_vocal is None:
        return PhraseMap(cover_active, None, split_long(cover_phrases), [],
                         cover_phrase_ends(cover_phrases), [], [])
    original_active = active_frames(sig.original_vocal, sig.sr)
    original_phrases = find_phrases(original_active)
    pieces, parents = split_long_parents(original_phrases)
    return PhraseMap(cover_active, original_active, split_long(cover_phrases), pieces,
                     cover_phrase_ends(cover_phrases),
                     valid_original_ends(sig.original_vocal, sig.sr, original_phrases), parents)


def cache_key(*parts: str) -> str:
    """sha256 of the parts joined with newlines."""
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def cache_get(cache_dir: Path, key: str) -> dict | None:
    """Payload stored under key, or None on a miss, unreadable or corrupt file."""
    try:
        data = json.loads((Path(cache_dir) / f"{key}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def cache_put(cache_dir: Path, key: str, payload: dict) -> None:
    """Write payload as UTF-8 JSON, one file per key, atomically (temp file + replace).

    JSON has no arrays: store numpy arrays with .tolist() and rebuild them after
    cache_get with np.asarray(value, dtype=bool) (activity masks) or
    np.asarray(value, dtype=float) (levels); Phrase objects as [start_s, end_s]
    lists rebuilt with Phrase(*pair).
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"{key}.json"
    tmp = cache_dir / f"{key}.json.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, target)
