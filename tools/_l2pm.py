"""Driedger harmonic/percussive/residual split and the L2PM mix-clarity score.

Reference
---------
Parker & Fenton, "Mix clarity" measure L2PM (arXiv 2103.12152, 2021), built on
the harmonic/percussive/residual split of Driedger, Mueller & Disch (ISMIR 2014)
and the MPEG-1 Model II masking of ``_psycho2``. The split and score below follow
that description as given in the cover-assess plan; they were not compared with
the authors' implementation.

Split (``driedger_split``)
--------------------------
STFT with a 2048-point Hann window, hop 1024 (scipy). Magnitude medians of
length 17: along time gives H (harmonic), along frequency gives P (percussive).
Binary masks: ``M_H = H/(P+1e-10) > 1.0``, ``M_P = P/(H+1e-10) >= 1.75``,
``M_R = ~(M_H | M_P)``. ``tss = istft((M_H | M_P) * X)`` (tonal + steady-state +
percussive), ``residual = istft(M_R * X)``. The masks are complementary, so
``tss + residual`` equals the input exactly (the residual is computed as
``x - tss``, which is the same as ``istft(M_R * X)`` up to round-off). Spectra are
float32. Input must be float (integer PCM is refused); empty input splits into two
empty arrays, and input shorter than one 2048-sample FFT is split zero-padded to one
FFT length, then cropped.

Score (``l2pm_scores``)
-----------------------
Input is mono, 44.1 kHz, already normalised to -23 LUFS. The whole input is split
and analysed once with Model II (576-sample hops); frame t belongs to window
``floor(t*576 / (window_s*sr))``. Per window,
``M_TSS = cross_masking(e_tss, mt_residual)`` (TSS masked by the residual) and
``M_R = cross_masking(e_residual, mt_tss)``;
``score = 10*log10(nanpercentile(M_TSS, tss_pct) / nanpercentile(M_R, res_pct))``
with ``tss_pct = res_pct = 95`` by default. Larger means less clear. ``None`` for a
window that is not complete, an all-nan or zero percentile, or a non-finite result.
When no window is complete the split is not run at all (``[None]``; ``[]`` for empty
input). The window must span at least one sample. A measurement, not a quality verdict.

Deviation from Parker & Fenton eq. 6
------------------------------------
The paper's score uses the 5th percentile of M_TSS (``tss_pct = 5``). In this
Model II port that is degenerate: M_TSS is exactly 0 in about 91 % of the frames of
a real mix (cover 신호등 run 001, 20-40 s) and in synthetic tones, clicks and
noise, so P5 is 0 and the paper's score is undefined (``None``). The default here
is therefore P95 for both, an "L2PM-style" variant. Its direction and noise must
be calibrated (Task 9) before it is used as a guard.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import istft, stft

from _psycho2 import HOP, PSYCHO_SR, analyze, cross_masking, require_float

SPLIT_NFFT = 2048
SPLIT_HOP = 1024
SPLIT_MEDIAN = 17
H_RATIO = 1.0
P_RATIO = 1.75
_EPS = 1e-10
TSS_PERCENTILE = 95.0
RES_PERCENTILE = 95.0


def driedger_split(x: np.ndarray, sr: int = PSYCHO_SR) -> tuple[np.ndarray, np.ndarray]:
    """Split mono float ``x`` into ``(tss, residual)``, each the length of ``x``.

    Empty input gives two empty arrays. Input shorter than one FFT (2048 samples) is
    split zero-padded to one FFT length and cropped back, so the window and hop stay
    those of the module note (scipy would otherwise shrink the segment and fail).
    """
    x = require_float(x, "driedger_split").astype(np.float64, copy=False)
    if x.ndim != 1:
        raise ValueError(f"driedger_split needs mono (1-D) audio, got shape {x.shape}")
    n = x.size
    if n == 0:
        return np.zeros(0), np.zeros(0)
    kw = dict(fs=sr, window="hann", nperseg=SPLIT_NFFT, noverlap=SPLIT_NFFT - SPLIT_HOP)
    padded = np.pad(x, (0, SPLIT_NFFT - n)) if n < SPLIT_NFFT else x
    # float32 spectra: the masks are binary decisions, and a 4-minute song stays small.
    _, _, spec = stft(padded.astype(np.float32), **kw)           # (freq, time) complex64
    del padded
    mag = np.abs(spec)
    harm = median_filter(mag, size=(1, SPLIT_MEDIAN), mode="reflect")
    perc = median_filter(mag, size=(SPLIT_MEDIAN, 1), mode="reflect")
    del mag
    keep = harm / (perc + _EPS) > H_RATIO
    keep |= perc / (harm + _EPS) >= P_RATIO
    del harm, perc
    spec *= keep
    del keep
    _, tss = istft(spec, **kw)
    del spec
    tss = _fit(tss, n)
    return tss, x - tss                                          # M_R part = the rest


def _fit(y: np.ndarray, n: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)[:n]
    return np.pad(y, (0, n - y.size)) if y.size < n else y


def l2pm_scores(x: np.ndarray, sr: int = PSYCHO_SR, window_s: float = 10.0, *,
                tss_pct: float = TSS_PERCENTILE, res_pct: float = RES_PERCENTILE) -> list[float | None]:
    """L2PM score per back-to-back ``window_s`` window of ``x`` (-23 LUFS mono).

    ``tss_pct``/``res_pct`` default to 95 and 95; the paper's ``tss_pct=5`` is
    degenerate here (see the module note). Empty input gives ``[]``; input with no
    complete window gives ``[None]`` without running the split. ValueError for
    integer samples, a rate other than Model II's, or a window shorter than one sample.
    """
    x = require_float(x, "l2pm_scores").astype(np.float64, copy=False)
    if x.ndim != 1:
        raise ValueError(f"l2pm_scores needs mono (1-D) audio, got shape {x.shape}")
    if sr != PSYCHO_SR:                                # also for a clip too short to analyse
        raise ValueError(f"l2pm_scores needs {PSYCHO_SR} Hz audio, got {sr} Hz")
    if not (window_s > 0 and math.isfinite(window_s)):
        raise ValueError(f"window_s must be a positive finite duration, got {window_s}")
    win = int(round(window_s * sr))
    if win < 1:
        raise ValueError(f"window_s {window_s} s is {win} samples at {sr} Hz; a window needs at least one")
    n_windows = -(-x.size // win)
    if x.size < win:                                   # no complete window: nothing to split
        return [None] * n_windows
    tss, res = driedger_split(x, sr)
    a_tss = analyze(tss, sr)
    a_res = analyze(res, sr)
    m_tss = cross_masking(a_tss.e, a_res.mt, a_tss.qthr)
    m_res = cross_masking(a_res.e, a_tss.mt, a_res.qthr)
    owner = (np.arange(m_tss.size) * HOP) // win
    out: list[float | None] = []
    for w in range(n_windows):
        if (w + 1) * win > x.size:
            out.append(None)
            continue
        sel = owner == w
        out.append(_score(m_tss[sel], m_res[sel], tss_pct, res_pct))
    return out


def _score(m_tss: np.ndarray, m_res: np.ndarray, tss_pct: float, res_pct: float) -> float | None:
    if np.isnan(m_tss).all() or np.isnan(m_res).all():
        return None
    num = np.nanpercentile(m_tss, tss_pct)
    den = np.nanpercentile(m_res, res_pct)
    if not (num > 0 and den > 0):
        return None
    score = 10.0 * np.log10(num / den)
    return float(score) if np.isfinite(score) else None
