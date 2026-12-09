"""Driedger harmonic/percussive/residual split and the L2PM mix-clarity score."""

import sys
import warnings
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import pytest
from scipy.ndimage import median_filter
from scipy.signal import istft, stft

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import _l2pm
from _l2pm import driedger_split, l2pm_scores

SR = 44100


def tones_and_clicks(seconds):
    n = int(SR * seconds)
    t = np.arange(n) / SR
    x = 0.1 * np.sin(2 * np.pi * 220 * t) + 0.07 * np.sin(2 * np.pi * 440 * t)
    clicks = np.zeros(n)
    clicks[:: SR // 4] = 0.8
    bed = np.random.default_rng(5).standard_normal(n) * 0.01   # faint room noise, so some TSS is masked
    return x + np.convolve(clicks, np.hanning(32), mode="same") * 0.3 + bed


def pink(seconds, dbfs, seed=1):
    n = int(SR * seconds)
    spec = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    f[0] = f[1]
    y = np.fft.irfft(spec / np.sqrt(f), n)
    return y * (10 ** (dbfs / 20) / np.sqrt(np.mean(y ** 2)))


def normalize_lufs(x, target):
    loud = pyln.Meter(SR).integrated_loudness(x)
    return x * 10 ** ((target - loud) / 20)


def test_residual_matches_an_independent_istft_of_the_residual_mask():
    # Rebuild istft(M_R * X) from the brief's recipe (float64 here, float32 in the tool).
    x = tones_and_clicks(10.0)
    tss, res = driedger_split(x)
    assert tss.shape == res.shape == x.shape
    kw = dict(fs=SR, window="hann", nperseg=2048, noverlap=1024)
    _, _, spec = stft(x, **kw)
    mag = np.abs(spec)
    harm = median_filter(mag, size=(1, 17), mode="reflect")
    perc = median_filter(mag, size=(17, 1), mode="reflect")
    keep = (harm / (perc + 1e-10) > 1.0) | (perc / (harm + 1e-10) >= 1.75)
    assert 0.05 < keep.mean() < 0.95          # both parts are non-trivial
    _, ref_res = istft(spec * ~keep, **kw)
    # Tolerance: float32 spectra move a few magnitudes across a mask threshold and add
    # ~1e-7 relative round-off; compare as error energy relative to the residual energy.
    a, b = res[4096:-4096], ref_res[4096:len(x) - 4096]
    assert np.sum((a - b) ** 2) / np.sum(b ** 2) < 1e-3


def test_tss_alone_is_not_the_input_and_adding_the_residual_restores_it():
    x = tones_and_clicks(10.0)
    tss, res = driedger_split(x)
    assert np.sum((x - tss) ** 2) > 1e-3 * np.sum(x ** 2)
    np.testing.assert_allclose(tss + res, x, atol=1e-9)


def test_sustained_tone_is_tss():
    x = 0.1 * np.sin(2 * np.pi * 440 * np.arange(441000) / 44100)
    tss, _ = driedger_split(x)
    assert np.sum(tss ** 2) / np.sum(x ** 2) > 0.95


def test_white_noise_splits_roughly_evenly():
    tss, res = driedger_split(np.random.default_rng(0).standard_normal(441000) * 0.05)
    frac = np.sum(res ** 2) / (np.sum(res ** 2) + np.sum(tss ** 2))
    assert 0.2 < frac < 0.8


def test_adding_pink_noise_raises_the_score():
    clean = normalize_lufs(tones_and_clicks(10.0), -23)
    noisy = normalize_lufs(clean + pink(10.0, dbfs=-24), -23)
    assert l2pm_scores(noisy)[0] > l2pm_scores(clean)[0]


def test_paper_p5_setting_is_undefined_in_this_port():
    # Documents the deviation from Parker & Fenton eq. 6: P5 of M_TSS is 0 here.
    clean = normalize_lufs(tones_and_clicks(10.0), -23)
    assert l2pm_scores(clean, tss_pct=5.0) == [None]


def test_a_short_last_window_is_none():
    scores = l2pm_scores(normalize_lufs(tones_and_clicks(15.0), -23))
    assert len(scores) == 2
    assert scores[1] is None


def test_silence_gives_none():
    assert l2pm_scores(np.zeros(SR * 10)) == [None]


@pytest.mark.parametrize("window_s", [1e-6, float("nan"), float("inf")])   # under a sample; > 0; finite
def test_a_window_must_span_at_least_one_sample(window_s):
    with pytest.raises(ValueError, match="window_s"):
        l2pm_scores(np.zeros(1000), window_s=window_s)


def test_input_shorter_than_one_window_is_none_without_splitting(monkeypatch):
    def no_split(*_args, **_kwargs):
        raise AssertionError("the split must not run without a complete window")
    monkeypatch.setattr(_l2pm, "driedger_split", no_split)
    assert l2pm_scores(0.1 * np.ones(512)) == [None]                 # 512 samples of a 10 s window
    assert l2pm_scores(0.1 * np.ones(SR * 25), window_s=30.0) == [None]
    assert l2pm_scores(np.zeros(0)) == []


def test_empty_and_sub_fft_inputs_split_without_error():
    tss, res = driedger_split(np.zeros(0))
    assert tss.shape == res.shape == (0,)
    x = 0.1 * np.random.default_rng(3).standard_normal(512)           # shorter than one 2048 FFT
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                # no scipy nperseg warning
        tss, res = driedger_split(x)
    assert tss.shape == res.shape == x.shape
    np.testing.assert_allclose(tss + res, x, atol=1e-12)


def test_short_windows_on_a_sub_fft_input():
    x = tones_and_clicks(1.0)[:1000]                                  # 441-sample windows: 2 full, 1 partial
    scores = l2pm_scores(x, window_s=0.01)
    assert len(scores) == 3 and scores[2] is None
    assert all(s is None or np.isfinite(s) for s in scores)


def test_complete_short_windows_score_and_the_partial_one_does_not():
    x = tones_and_clicks(1.0)[:int(0.35 * SR)]                        # 0.1 s windows: 3 full, 1 partial
    scores = l2pm_scores(x, window_s=0.1)
    assert len(scores) == 4 and scores[3] is None
    assert all(s is not None and np.isfinite(s) for s in scores[1:3])


def test_rate_is_checked_before_the_short_input_shortcut():
    for n in (512, 480_000):                                         # partial clip, a full 10 s at 48 kHz
        with pytest.raises(ValueError, match="44100 Hz"):
            l2pm_scores(0.1 * np.ones(n), sr=48000)


def test_rejects_integer_samples():
    with pytest.raises(ValueError, match="float samples"):
        l2pm_scores(np.zeros(SR * 10, dtype=np.int16))
    with pytest.raises(ValueError, match="float samples"):
        driedger_split(np.zeros(4096, dtype=np.int32))
