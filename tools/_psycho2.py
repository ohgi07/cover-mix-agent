"""MPEG-1 Psychoacoustic Model II (ISO/IEC 11172-3 Annex D.2), Layer II style.

For each analysis frame: the energy E and the masking threshold MT of the 32
Layer II subbands, and the threshold in quiet on the same scale. The cover
assessment builds L2PM mix clarity and vocal/backing cross-masking on it.

Source
------
A port of the Model 2 path (steps b-n) of the Rust crate oxideav-mp2 0.0.11
(``src/psy.rs``, ``src/tables_model2.rs``; https://github.com/OxideAV/oxideav-mp2,
tag v0.0.11, read on docs.rs and GitHub, not downloaded or vendored). No TwoLAME
code was used. The tables below are that crate's 44.1 kHz Table D.3b (calculation
partitions), Table D.4b (threshold in quiet) and Table D.5 (coder partitions).
The crate's licence notice:

    MIT License

    Copyright (c) 2026 Karpelès Lab Inc.

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

Verification: property tests only (``tests/test_psycho2.py``, including a
frame-by-frame transcription of the crate's steps). The output was not compared
with a run of a reference implementation (no Rust toolchain on the development
machine).

Conventions
-----------
- Input: mono float at 44100 Hz, PCM full scale +-1. Integer arrays are refused
  (``require_float``): int16 PCM taken as is would move every level by about 90 dB.
- Hop: 576 samples, two threshold calculations per 1152-sample Layer II frame.
  Frame t is ``x[t*576 : t*576 + 1024]``, zero-padded at the end; there are
  ``ceil(len(x) / 576)`` frames. (The crate's encoder windows 448 carried plus
  576 new samples; only the time alignment differs.)
- Window (step b): ``h(i) = 0.5 - 0.5*cos(2*pi*(i + 0.5)/1024)``, i = 0..1023.
- FFT: unnormalised forward DFT (numpy ``rfft``), lines 0..512 (0 = DC). Line
  power ``r**2 = |X|**2`` in PCM-full-scale units: a full-scale sine centred on
  a line gives ``(1024/4)**2 = 65536`` on that line and a quarter of that on each
  neighbour.
- Prediction (step c) from the two previous frames:
  ``r_hat = 2*r(t-1) - r(t-2)``, ``f_hat = 2*f(t-1) - f(t-2)``; both are zero
  before the first frame. A line with ``r == 0`` has phase 0.
- Unpredictability (step d): ``c = |X - r_hat*exp(i*f_hat)| / (r + |r_hat|)``;
  0.3 where the denominator is 0.
- Steps e-k: 57 calculation partitions (Table D.3b), the Model 2 spreading
  function, ``tb = clip(-0.299 - 0.43*ln(cb), 0, 1)``,
  ``SNR = max(minval, tb*TMN + (1 - tb)*5.5 dB)``, the partition threshold
  spread evenly over its lines.
- Threshold in quiet (step l): Table D.4b in dB. Annex D anchors it: "A value
  of 0 dB represents a level in the absolute threshold calculation of 96 dB
  below the energy of a sine wave of amplitude +-32760." Here 0 dB is the peak
  line power of a sine of amplitude ``(32760/32768) * 10**(-96/20)`` (about
  0.519 LSB of 16 bit), ``((32760/32768) * 10**(-96/20) * 1024/4)**2``, about
  1.65e-5; a full-scale sine's line power is 96.0 dB above it. This follows the
  ISO text on purpose: the crate's code anchors on a +1 LSB sine instead
  (``model2_plus_one_lsb_reference_energy``), which puts every threshold
  5.69 dB higher, although its own table doc quotes the 96 dB anchor. Lines
  above the table (1-based 465..513) take its last value, 69.13 dB, about
  26.9 dB below the line power of a full-scale sine, so at programme levels the
  threshold in quiet governs the top bands. ``thr = max(nb, absthr)`` per line.
- Output bands (step n, Table D.5): band n covers 0-based FFT lines
  ``16n+1 .. 16n+16`` (689 Hz; the DC line belongs to no band). ``E`` is the sum
  of the line powers. ``MT`` of bands 0-11 ("wide", width_n = 0) is the smallest
  line threshold times 16; bands 12-31 ("narrow") sum the line thresholds.
  ``qthr`` aggregates the threshold in quiet the same way, so silence gives
  ``mt == qthr``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

PSYCHO_SR = 44100
FFT_N = 1024
HOP = 576
N_BANDS = 32

_N_LINES = FFT_N // 2 + 1        # 513 FFT lines, DC to Nyquist
_LINES_PER_BAND = 16
_N_WIDE_BANDS = 12               # Table D.5 width_n = 0 for coder partitions 1..12
_NMT_DB = 5.5
_CW_DEFAULT = 0.3
# Annex D anchor of the threshold in quiet: 0 dB is 96 dB below a sine of
# amplitude 32760/32768 of full scale (about 0.519 LSB of 16 bit).
_ABSTHR_REF_AMPLITUDE = (32760 / 32768) * 10.0 ** (-96.0 / 20.0)
_BLOCK_FRAMES = 1024             # frames per processing block (about 13 s)

# Table D.3b, 44.1 kHz: (first line, last line) 1-based inclusive, bval (Bark),
# minval (dB), TMN (dB).
_PARTITIONS: tuple[tuple[int, int, float, float, float], ...] = (
    (1, 1, 0.00, 0.0, 24.5), (2, 2, 0.43, 0.0, 24.5), (3, 3, 0.86, 0.0, 24.5),
    (4, 4, 1.29, 20.0, 24.5), (5, 5, 1.72, 20.0, 24.5), (6, 6, 2.15, 20.0, 24.5),
    (7, 7, 2.58, 20.0, 24.5), (8, 8, 3.01, 20.0, 24.5), (9, 9, 3.45, 20.0, 24.5),
    (10, 10, 3.88, 20.0, 24.5), (11, 11, 4.28, 20.0, 24.5), (12, 12, 4.67, 20.0, 24.5),
    (13, 13, 5.06, 20.0, 24.5), (14, 14, 5.42, 20.0, 24.5), (15, 15, 5.77, 20.0, 24.5),
    (16, 16, 6.11, 17.0, 24.5), (17, 19, 6.73, 17.0, 24.5), (20, 22, 7.61, 15.0, 24.5),
    (23, 25, 8.44, 10.0, 24.5), (26, 28, 9.21, 7.0, 24.5), (29, 31, 9.88, 7.0, 24.5),
    (32, 34, 10.51, 4.4, 25.0), (35, 37, 11.11, 4.5, 25.6), (38, 40, 11.65, 4.5, 26.2),
    (41, 44, 12.24, 4.5, 26.7), (45, 48, 12.85, 4.5, 27.4), (49, 52, 13.41, 4.5, 27.9),
    (53, 56, 13.94, 4.5, 28.4), (57, 60, 14.42, 4.5, 28.9), (61, 64, 14.86, 4.5, 29.4),
    (65, 69, 15.32, 4.5, 29.8), (70, 74, 15.79, 4.5, 30.3), (75, 80, 16.26, 4.5, 30.8),
    (81, 86, 16.73, 4.5, 31.2), (87, 93, 17.19, 4.5, 31.7), (94, 100, 17.62, 4.5, 32.1),
    (101, 108, 18.05, 4.5, 32.5), (109, 116, 18.45, 4.5, 32.9), (117, 124, 18.83, 4.5, 33.3),
    (125, 134, 19.21, 4.5, 33.7), (135, 144, 19.60, 4.5, 34.1), (145, 155, 20.00, 4.5, 34.5),
    (156, 166, 20.38, 4.5, 34.9), (167, 177, 20.74, 4.5, 35.2), (178, 192, 21.12, 4.5, 35.6),
    (193, 207, 21.48, 4.5, 36.0), (208, 222, 21.84, 4.5, 36.3), (223, 243, 22.20, 4.5, 36.7),
    (244, 264, 22.56, 4.5, 37.1), (265, 286, 22.91, 4.5, 37.4), (287, 314, 23.26, 4.5, 37.8),
    (315, 342, 23.60, 4.5, 38.1), (343, 371, 23.95, 4.5, 38.4), (372, 401, 24.30, 4.5, 38.8),
    (402, 431, 24.65, 4.5, 39.1), (432, 469, 25.00, 4.5, 39.5), (470, 513, 25.33, 3.5, 39.8),
)

# Table D.4b, 44.1 kHz, threshold in quiet (dB, anchored as above). Rows cover
# 1, 2, 4 and 8 lines from line 1, 49, 97 and 193 on (1-based), up to line 464.
_ABSTHR_ROW_WIDTHS = (1,) * 48 + (2,) * 24 + (4,) * 24 + (8,) * 34
_ABSTHR_DB = (
    45.05, 25.87, 18.70, 14.85, 12.41, 10.72, 9.47, 8.50, 7.73, 7.10,
    6.56, 6.11, 5.72, 5.37, 5.07, 4.79, 4.55, 4.32, 4.11, 3.92,
    3.74, 3.57, 3.40, 3.25, 3.10, 2.95, 2.81, 2.67, 2.53, 2.39,
    2.25, 2.11, 1.97, 1.83, 1.68, 1.53, 1.38, 1.23, 1.07, 0.90,
    0.74, 0.56, 0.39, 0.21, 0.02, -0.17, -0.36, -0.56, -0.96, -1.38,
    -1.79, -2.21, -2.63, -3.03, -3.41, -3.77, -4.09, -4.37, -4.60, -4.78,
    -4.91, -4.97, -4.98, -4.92, -4.81, -4.65, -4.43, -4.17, -3.87, -3.54,
    -3.19, -2.82, -2.06, -1.32, -0.64, -0.04, 0.47, 0.89, 1.23, 1.51,
    1.74, 1.93, 2.11, 2.28, 2.46, 2.63, 2.82, 3.03, 3.25, 3.49,
    3.74, 4.02, 4.32, 4.64, 4.98, 5.35, 6.15, 7.07, 8.10, 9.25,
    10.54, 11.97, 13.56, 15.30, 17.23, 19.33, 21.64, 24.15, 26.88, 29.84,
    33.04, 36.51, 40.24, 44.26, 48.58, 53.21, 58.17, 63.48, 69.13, 69.13,
    69.13, 69.13, 69.13, 69.13, 69.13, 69.13, 69.13, 69.13, 69.13, 69.13,
)


@dataclass(frozen=True)
class Psycho2:
    """Per-frame Model II output; all values are line power (see module doc)."""

    e: np.ndarray     # (frames, 32) band energy
    mt: np.ndarray    # (frames, 32) masking threshold
    qthr: np.ndarray  # (32,) threshold in quiet, same scale


def _spreading(bval_from: float, bval_into: float) -> float:
    """Step (f) spreading from a masker at ``bval_from`` into ``bval_into`` (Bark)."""
    tmpx = 1.05 * (bval_into - bval_from)
    x = 8.0 * min((tmpx - 0.5) ** 2 - 2.0 * (tmpx - 0.5), 0.0)
    tmpy = 15.811389 + 7.5 * (tmpx + 0.474) - 17.5 * math.sqrt(1.0 + (tmpx + 0.474) ** 2)
    return 0.0 if tmpy < -100.0 else 10.0 ** ((x + tmpy) / 10.0)


def _absthr_db_per_line() -> np.ndarray:
    """Table D.4b expanded to the 513 lines; lines past the table keep its last value."""
    out = np.full(_N_LINES, _ABSTHR_DB[-1])
    start = 0
    for width, db in zip(_ABSTHR_ROW_WIDTHS, _ABSTHR_DB, strict=True):
        out[start:start + width] = db
        start += width
    return out


def _band_energy(power: np.ndarray) -> np.ndarray:
    """(frames, 513) line power -> (frames, 32) band sums over lines 16n+1..16n+16."""
    return power[:, 1:].reshape(len(power), N_BANDS, _LINES_PER_BAND).sum(axis=2)


def _band_threshold(thr: np.ndarray) -> np.ndarray:
    """(frames, 513) line thresholds -> (frames, 32): minimum x 16 (wide), sum (narrow).

    The crate takes the minimum over positive thresholds only; every line
    threshold here is at least the (positive) threshold in quiet.
    """
    lines = thr[:, 1:].reshape(len(thr), N_BANDS, _LINES_PER_BAND)
    out = lines.sum(axis=2)
    out[:, :_N_WIDE_BANDS] = lines[:, :_N_WIDE_BANDS].min(axis=2) * _LINES_PER_BAND
    return out


def _reference_sine_power() -> float:
    """Peak line power of the Annex D reference sine on line 64: 0 dB of Table D.4b."""
    sine = _ABSTHR_REF_AMPLITUDE * np.sin(2.0 * np.pi * 64 * np.arange(FFT_N) / FFT_N)
    return float(np.max(np.abs(np.fft.rfft(sine * _WINDOW)) ** 2))


_WINDOW = 0.5 - 0.5 * np.cos(2.0 * np.pi * (np.arange(FFT_N) + 0.5) / FFT_N)
_PART_LO = np.array([lo - 1 for lo, *_ in _PARTITIONS])
_PART_COUNT = np.array([hi - lo + 1 for lo, hi, *_ in _PARTITIONS])
_BVAL = np.array([p[2] for p in _PARTITIONS])
_MINVAL = np.array([p[3] for p in _PARTITIONS])
_TMN = np.array([p[4] for p in _PARTITIONS])
_SPREAD = np.array([[_spreading(src, dst) for dst in _BVAL] for src in _BVAL])  # [source, target]
_RNORM = 1.0 / _SPREAD.sum(axis=0)
_ABSTHR_LINE = _reference_sine_power() * 10.0 ** (_absthr_db_per_line() / 10.0)
_QTHR = _band_threshold(_ABSTHR_LINE[None, :])[0]


def _block(spec: np.ndarray, prev_r: np.ndarray, prev_u: np.ndarray
           ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Steps c-n for consecutive frames ``spec`` (frames, 513) after the state of two frames.

    Returns (e, mt, r, u) where r, u are the last two frames' magnitude and unit phasor.
    """
    power = spec.real ** 2 + spec.imag ** 2
    r = np.sqrt(power)
    u = np.ones_like(spec)
    np.divide(spec, r, out=u, where=r > 0)
    r_all = np.concatenate([prev_r, r])
    u_all = np.concatenate([prev_u, u])
    # Step c: r_hat*exp(i*f_hat) with f_hat = 2f(t-1) - f(t-2), as unit phasors.
    r_hat = 2.0 * r_all[1:-1] - r_all[:-2]
    predicted = r_hat * (u_all[1:-1] ** 2 * np.conj(u_all[:-2]))
    # Step d: unpredictability.
    den = r + np.abs(r_hat)
    cw = np.full_like(r, _CW_DEFAULT)
    np.divide(np.abs(spec - predicted), den, out=cw, where=den > 0)
    # Step e: partition energy and energy-weighted unpredictability.
    e_b = np.add.reduceat(power, _PART_LO, axis=1)
    c_b = np.add.reduceat(power * cw, _PART_LO, axis=1)
    # Step f: spreading, unpredictability renormalisation, energy normalisation.
    ecb = e_b @ _SPREAD
    ct = c_b @ _SPREAD
    cb = np.zeros_like(ecb)
    np.divide(ct, ecb, out=cb, where=ecb > 0)
    # Steps g-k: tonality, required SNR, partition threshold spread over its lines.
    tb = np.ones_like(cb)
    tonal = cb > 0
    tb[tonal] = np.clip(-0.299 - 0.43 * np.log(cb[tonal]), 0.0, 1.0)
    snr = np.maximum(_MINVAL, tb * _TMN + (1.0 - tb) * _NMT_DB)
    nb_b = ecb * _RNORM * 10.0 ** (-snr / 10.0)
    nb = np.repeat(nb_b / _PART_COUNT, _PART_COUNT, axis=1)
    # Step l: threshold in quiet; step n: aggregation to the 32 bands.
    thr = np.maximum(nb, _ABSTHR_LINE)
    return _band_energy(power), _band_threshold(thr), r_all[-2:], u_all[-2:]


def require_float(x, what: str) -> np.ndarray:
    """``x`` as an array; ValueError unless its samples are floating point (full scale +-1).

    Integer PCM (int16 read without conversion) would put the threshold in quiet about
    90 dB off; the caller converts explicitly (for example ``x / 32768``).
    """
    arr = np.asarray(x)
    if not np.issubdtype(arr.dtype, np.floating):
        raise ValueError(f"{what} needs float samples at full scale +-1, got {arr.dtype}; "
                         "convert integer PCM explicitly (for example int16 / 32768)")
    return arr


def analyze(x: np.ndarray, sr: int = PSYCHO_SR) -> Psycho2:
    """Model II band energy and masking threshold of mono ``x`` (float, full scale +-1)."""
    if sr != PSYCHO_SR:
        raise ValueError(f"Model II analysis needs {PSYCHO_SR} Hz audio, got {sr} Hz")
    x = require_float(x, "Model II analysis")
    if x.ndim != 1:
        raise ValueError(f"Model II analysis needs mono (1-D) audio, got shape {x.shape}")
    n_frames = -(-x.size // HOP)
    e = np.empty((n_frames, N_BANDS))
    mt = np.empty((n_frames, N_BANDS))
    prev_r = np.zeros((2, _N_LINES))
    prev_u = np.ones((2, _N_LINES), dtype=complex)
    for t0 in range(0, n_frames, _BLOCK_FRAMES):
        t1 = min(t0 + _BLOCK_FRAMES, n_frames)
        span = (t1 - t0 - 1) * HOP + FFT_N
        seg = np.zeros(span)
        part = x[t0 * HOP:t0 * HOP + span]
        if not np.isfinite(part).all():
            raise ValueError("Model II analysis needs finite samples")
        seg[:part.size] = part
        frames = sliding_window_view(seg, FFT_N)[::HOP]
        spec = np.fft.rfft(frames * _WINDOW, axis=1)
        e[t0:t1], mt[t0:t1], prev_r, prev_u = _block(spec, prev_r, prev_u)
    return Psycho2(e=e, mt=mt, qthr=_QTHR.copy())


def cross_masking(e_target: np.ndarray, mt_masker: np.ndarray, qthr: np.ndarray,
                  tmax_db: float = 20.0) -> np.ndarray:
    """Per-frame masking of a target by a masker (Ronan et al.), shape (frames,).

    Sums ``10*log10(mt_masker/e_target)/tmax_db`` over bands where the target is
    present (``e_target > qthr``) and masked (``mt_masker > e_target``). A frame
    with no present band is ``nan``.
    """
    e = np.asarray(e_target, dtype=np.float64)
    mt = np.asarray(mt_masker, dtype=np.float64)
    q = np.asarray(qthr, dtype=np.float64)
    if e.ndim != 2 or e.shape != mt.shape:
        raise ValueError(f"e_target and mt_masker must be (frames, bands) arrays of one shape, "
                         f"got {e.shape} and {mt.shape}")
    if q.shape != (e.shape[1],) or (q < 0).any():
        raise ValueError(f"qthr must be {e.shape[1]} non-negative band thresholds, got shape {q.shape}")
    if not tmax_db > 0:
        raise ValueError(f"tmax_db must be positive, got {tmax_db}")
    present = e > q
    masked = present & (mt > e)
    ratio = np.ones_like(e)
    np.divide(mt, e, out=ratio, where=masked)
    out = np.log10(ratio).sum(axis=1) * (10.0 / tmax_db)
    out[~present.any(axis=1)] = np.nan
    return out
