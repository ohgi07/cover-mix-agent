"""MPEG-1 Psychoacoustic Model II (Layer II): band energy, masking threshold, cross-masking."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import butter, sosfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import _psycho2
from _psycho2 import FFT_N, HOP, N_BANDS, PSYCHO_SR, analyze, cross_masking

SR = PSYCHO_SR


def band_limited_noise(low, high, rms, seconds=1.0, seed=0):
    rng = np.random.default_rng(seed)
    x = sosfilt(butter(4, [low, high], btype="bandpass", fs=SR, output="sos"),
                rng.standard_normal(int(SR * seconds)))
    return x * rms / np.sqrt(np.mean(x ** 2))


def test_silence_gives_the_threshold_in_quiet():
    p = analyze(np.zeros(44100))
    assert p.e.shape == p.mt.shape == (77, 32)                   # ceil(44100/576)
    np.testing.assert_allclose(p.mt, np.broadcast_to(p.qthr, p.mt.shape))


def test_rejects_other_rates():
    with pytest.raises(ValueError, match="44100"):
        analyze(np.zeros(48000), sr=48000)


def test_tone_masks_its_neighbour_band_far_more_than_a_distant_band():
    # Measured against each band's own threshold in quiet: band 12's qthr is ~8 dB above
    # band 2's, and a -20 dBFS tone's spread stays below the threshold in quiet at the top
    # of band 2 (which sets a wide band's MT), so the raw MT ratio of a 0.1 tone is ~-3 dB.
    p = analyze(np.sin(2 * np.pi * 1000 * np.arange(44100) / 44100))    # full scale, band 1
    rise = 10 * np.log10(np.median(p.mt[5:-2], axis=0) / p.qthr)        # steady frames only
    assert rise[2] > 10                       # 1378-2067 Hz: masked well above quiet
    assert rise[12] < 0.1                     # 8269-8958 Hz: at its threshold in quiet


def test_noise_masks_more_than_a_tone_of_equal_energy():
    tone = 0.1 * np.sin(2 * np.pi * 1000 * np.arange(44100) / 44100)
    noise = band_limited_noise(700, 1300, rms=np.sqrt(np.mean(tone ** 2)))   # helper in the test file
    assert analyze(noise).mt[5:, 1].mean() > analyze(tone).mt[5:, 1].mean()


def test_cross_masking_counts_only_present_masked_bands():
    q = np.array([1e-6, 1e-6, 1e-6])
    e = np.array([[1.0, 1e-9, 1.0]]); mt = np.array([[10.0, 10.0, 0.1]])
    assert cross_masking(e, mt, q)[0] == pytest.approx(0.5)      # 10*log10(10)/20, band 0 only
    assert np.isnan(cross_masking(np.full((1, 3), 1e-9), mt, q)[0])


def test_frame_t_reads_hop_spaced_windows_zero_padded_at_the_end():
    x = np.zeros(2 * HOP + 1)                  # 3 frames: [0, 1024), [576, 1600), [1152, 2176)
    x[600] = 1.0                               # inside frames 0 and 1 only
    p = analyze(x)
    assert p.e.shape == (3, N_BANDS)
    assert (p.e[:2].sum(axis=1) > 0).all()
    assert not p.e[2].any()


def test_band_energy_is_unnormalised_hann_fft_power_at_full_scale():
    # A full-scale sine on FFT line 72 (0-based) leaks only into lines 71-73, all in
    # band 4 (lines 65-80): power (N/4)^2 * (1 + 2 * 1/4).
    x = np.sin(2 * np.pi * 72 * np.arange(20 * HOP) / FFT_N)
    e = analyze(x).e[:-2]                      # the last frames are zero-padded
    np.testing.assert_allclose(e[:, 4], 1.5 * (FFT_N / 4) ** 2, rtol=1e-9)
    assert e[:, np.arange(N_BANDS) != 4].max() < 1e-12 * e[:, 4].min()


def test_threshold_in_quiet_is_table_d4b_96_db_below_a_32760_sine():
    q = analyze(np.zeros(HOP)).qthr
    # Annex D: 0 dB is 96 dB below the energy of a sine of amplitude +-32760 (16 bit);
    # here the peak line power of that sine, as for every line power in this module.
    zero_db = ((32760 / 32768) * 10 ** (-96 / 20) * FFT_N / 4) ** 2
    full_scale_sine = (FFT_N / 4) ** 2
    assert 10 * np.log10(full_scale_sine / zero_db) == pytest.approx(96.0, abs=0.01)
    # band 0 (lines 2-17, 1-based) is wide: minimum (line 17, 4.55 dB) times 16 lines
    assert q[0] == pytest.approx(16 * zero_db * 10 ** (4.55 / 10), rel=1e-9)
    # band 31 (lines 498-513) is narrow: sum of 16 lines at the 69.13 dB ceiling
    assert q[31] == pytest.approx(16 * zero_db * 10 ** (69.13 / 10), rel=1e-9)


def test_block_boundaries_do_not_change_results(monkeypatch):
    rng = np.random.default_rng(1)
    t = np.arange(int(0.5 * SR)) / SR
    x = 0.05 * rng.standard_normal(t.size) + 0.2 * np.sin(2 * np.pi * 440 * t)
    x[: 3 * HOP] = 0.0                         # digital silence before the signal starts
    whole = analyze(x)
    monkeypatch.setattr(_psycho2, "_BLOCK_FRAMES", 5)
    blocked = analyze(x)
    np.testing.assert_allclose(blocked.e, whole.e, rtol=1e-9, atol=0)
    np.testing.assert_allclose(blocked.mt, whole.mt, rtol=1e-9, atol=0)


def _direct_model2(x):
    """Frame-by-frame transcription of oxideav-mp2's Model 2 steps (b)-(n), for comparison."""
    parts = _psycho2._PARTITIONS
    h = 0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(FFT_N) + 0.5) / FFT_N)
    absthr = _psycho2._ABSTHR_LINE
    n_frames = -(-len(x) // HOP)
    xp = np.concatenate([x, np.zeros(n_frames * HOP + FFT_N - len(x))])
    r1 = f1 = r2 = f2 = np.zeros(FFT_N // 2 + 1)
    e_out, mt_out = [], []
    for t in range(n_frames):
        spec = np.fft.rfft(xp[t * HOP:t * HOP + FFT_N] * h)
        r, f = np.abs(spec), np.arctan2(spec.imag, spec.real)
        r_hat, f_hat = 2 * r1 - r2, 2 * f1 - f2
        r2, f2, r1, f1 = r1, f1, r, f
        cw = np.empty_like(r)
        for k in range(r.size):
            den = r[k] + abs(r_hat[k])
            if den == 0:
                cw[k] = 0.3
            else:
                dx = r[k] * np.cos(f[k]) - r_hat[k] * np.cos(f_hat[k])
                dy = r[k] * np.sin(f[k]) - r_hat[k] * np.sin(f_hat[k])
                cw[k] = np.hypot(dx, dy) / den
        e_b = np.array([np.sum(r[lo - 1:hi] ** 2) for lo, hi, *_ in parts])
        c_b = np.array([np.sum(r[lo - 1:hi] ** 2 * cw[lo - 1:hi]) for lo, hi, *_ in parts])
        nb = np.empty_like(r)
        for b, (lo, hi, bval, minval, tmn) in enumerate(parts):
            sprd = np.array([_psycho2._spreading(p[2], bval) for p in parts])
            ecb, ct = float(e_b @ sprd), float(c_b @ sprd)
            cb = ct / ecb if ecb > 0 else 0.0
            tb = 1.0 if cb <= 0 else min(max(-0.299 - 0.43 * np.log(cb), 0.0), 1.0)
            snr = max(minval, tb * tmn + (1 - tb) * 5.5)
            nb[lo - 1:hi] = ecb / sprd.sum() * 10 ** (-snr / 10) / (hi - lo + 1)
        thr = np.maximum(nb, absthr)
        e_sb, mt_sb = [], []
        for sb in range(N_BANDS):
            lines = slice(16 * sb + 1, 16 * sb + 17)
            e_sb.append(np.sum(r[lines] ** 2))
            mt_sb.append(np.min(thr[lines]) * 16 if sb < 12 else np.sum(thr[lines]))
        e_out.append(e_sb)
        mt_out.append(mt_sb)
    return np.array(e_out), np.array(mt_out)


def test_vectorised_model_matches_a_frame_by_frame_transcription():
    rng = np.random.default_rng(2)
    t = np.arange(12 * HOP) / SR
    x = 0.3 * np.sin(2 * np.pi * 1000 * t) * (t > 0.05) + 0.01 * rng.standard_normal(t.size)
    x[:2 * HOP] = 0.0
    p = analyze(x)
    e_ref, mt_ref = _direct_model2(x)
    np.testing.assert_allclose(p.e, e_ref, rtol=1e-9, atol=0)
    np.testing.assert_allclose(p.mt, mt_ref, rtol=1e-9, atol=0)


def test_rejects_non_mono_and_non_finite_input():
    with pytest.raises(ValueError, match="mono"):
        analyze(np.zeros((2, 1000)))
    bad = np.zeros(1000)
    bad[10] = np.nan
    with pytest.raises(ValueError, match="finite"):
        analyze(bad)


def test_empty_input_gives_no_frames():
    p = analyze(np.zeros(0))
    assert p.e.shape == p.mt.shape == (0, N_BANDS)
    assert p.qthr.shape == (N_BANDS,)


@pytest.mark.parametrize("dtype", [np.int16, bool])        # one issubdtype check; bool is the trap
def test_rejects_integer_samples(dtype):
    # int16 PCM read without conversion would sit ~90 dB above full scale +-1
    with pytest.raises(ValueError, match="float samples"):
        analyze(np.zeros(1000, dtype=dtype))
    with pytest.raises(ValueError, match="float samples"):
        analyze([0, 1, 0, -1] * 300)                      # a list of Python ints is integer too


def test_float32_samples_give_the_float64_result():
    x = 0.1 * np.sin(2 * np.pi * 1000 * np.arange(4 * HOP) / SR)
    np.testing.assert_allclose(analyze(x.astype(np.float32)).e,
                               analyze(x.astype(np.float32).astype(np.float64)).e, rtol=1e-12)


# Values of the Annex D step (f) spreading function, computed independently of this module
# (40-digit decimal arithmetic of the formula, 2026-12-09); into - from > 0 spreads upward.
@pytest.mark.parametrize("from_bark, into_bark, expected", [
    (5.0, 5.0, 9.999999875119e-1),       # -0.00000005 dB at the masker's own Bark value
    (0.0, 1.0, 7.874996037814e-2),       # 1 Bark upward: -11.04 dB
    (1.0, 0.0, 1.347700553021e-1),       # 1 Bark downward: -8.70 dB
    (0.0, 3.0, 5.249548496168e-3),       # -22.80 dB
    (8.0, 0.0, 0.0),                     # tmpy below -100 dB: no spreading
])
def test_spreading_function_pinned_in_both_directions(from_bark, into_bark, expected):
    assert _psycho2._spreading(from_bark, into_bark) == pytest.approx(expected, rel=1e-9, abs=0)


def test_spreading_matrix_is_indexed_source_then_target():
    # partitions 0 and 2 sit at 0.00 and 0.86 Bark (Table D.3b)
    assert _psycho2._SPREAD[0, 2] == pytest.approx(1.320879312750e-1, rel=1e-9)   # upward 0.86 Bark
    assert _psycho2._SPREAD[2, 0] == pytest.approx(2.265426932354e-1, rel=1e-9)   # downward
