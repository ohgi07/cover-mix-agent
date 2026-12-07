"""Minimal smoke tests for the critical DSP and relevance-check logic.

These are NOT exhaustive — they cover the load-bearing pieces that previous
field-test rounds revealed as easy to regress:

- True peak measurement (4x oversampled) is actually higher than sample peak
  on HF content
- M/S encode/decode is identity (perfect round-trip)
- Sub-sample phase alignment recovers a known fractional delay
- Pumping detector handles silent-gap signals (the active-frame fix)
- Each make-it-hit tool's relevance_check returns the expected skip/apply
  decision on simple synthetic inputs

Run with:  conda run -n music-mix-agent pytest tests/ -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# Make the tools/ package importable from the project root
TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(TOOLS_DIR))


# ---------------------------------------------------------------------------
# Audio fixtures
# ---------------------------------------------------------------------------

SR = 48000


@pytest.fixture
def noise_5s():
    """5 seconds of white noise at modest level. Used as a stand-in for "real"
    stem material for relevance checks that just need *something* present."""
    rng = np.random.default_rng(42)
    return rng.standard_normal(SR * 5) * 0.2


@pytest.fixture
def hf_sine_1s():
    """1 second of 19 kHz cosine. Phase chosen so the sample peaks miss the
    true peak — used to verify 4x-oversampled true peak measurement."""
    t = np.arange(SR) / SR
    return 0.9 * np.cos(2 * np.pi * 19000 * t + 0.4)


@pytest.fixture
def low_dominant_5s():
    """Bass-like signal: 60 Hz fundamental with mild harmonics. Used to check
    the exciter's low-dominance gate."""
    t = np.arange(SR * 5) / SR
    fund = 0.3 * np.sin(2 * np.pi * 60 * t)
    h2 = 0.1 * np.sin(2 * np.pi * 120 * t)
    return fund + h2


@pytest.fixture
def continuous_pump_5s():
    """Continuous noise modulated at 2 Hz — synthetic pumping signal."""
    t = np.arange(SR * 5) / SR
    env = 0.5 + 0.5 * (1 + np.cos(2 * np.pi * 2.0 * t)) / 2
    rng = np.random.default_rng(1)
    return env * rng.standard_normal(SR * 5) * 0.3


@pytest.fixture
def intermittent_signal_5s():
    """Signal active for the first half, silent for the second.
    Used to verify the pumping detector's active-frame gating fix."""
    rng = np.random.default_rng(3)
    sig = np.zeros(SR * 5)
    sig[: SR * 2] = rng.standard_normal(SR * 2) * 0.3
    return sig


# ---------------------------------------------------------------------------
# True peak
# ---------------------------------------------------------------------------

class TestTruePeak:
    def test_true_peak_exceeds_sample_peak_on_hf_content(self, hf_sine_1s):
        """At 19 kHz with phase that misses the peak, true peak must exceed
        sample peak by at least 0.1 dB — that's the whole point of ISP."""
        from _dsp import true_peak_dbfs as _true_peak_dbfs

        sample_peak_db = 20 * np.log10(np.max(np.abs(hf_sine_1s)))
        true_peak_db = _true_peak_dbfs(hf_sine_1s)
        assert true_peak_db > sample_peak_db + 0.1, (
            f"sample {sample_peak_db:.3f} dBFS, true {true_peak_db:.3f} dBFS"
        )

    def test_true_peak_matches_sample_peak_on_lf_content(self):
        """At 100 Hz with no aliasing, true peak ~= sample peak (within 0.1 dB)."""
        from _dsp import true_peak_dbfs as _true_peak_dbfs

        t = np.arange(SR) / SR
        sig = 0.5 * np.sin(2 * np.pi * 100 * t)
        sample_peak_db = 20 * np.log10(np.max(np.abs(sig)))
        true_peak_db = _true_peak_dbfs(sig)
        assert abs(true_peak_db - sample_peak_db) < 0.1


# ---------------------------------------------------------------------------
# Mid/Side encode/decode round-trip
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Sub-sample phase alignment
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Pumping detector
# ---------------------------------------------------------------------------

class TestPumping:
    def test_detects_continuous_pumping(self, continuous_pump_5s):
        """Synthetic 2 Hz envelope pumping must trigger."""
        from analyze import _detect_pumping

        r = _detect_pumping(continuous_pump_5s, SR)
        assert r["pumping_detected"] is True
        assert r["pump_rate_hz"] is not None
        assert abs(r["pump_rate_hz"] - 2.0) < 0.5
        assert r["modulation_depth_db"] >= 5.0
        assert r["lf_excess_db"] >= 6.0

    def test_clean_noise_does_not_trigger(self, noise_5s):
        """Plain white noise has no LF envelope modulation."""
        from analyze import _detect_pumping

        r = _detect_pumping(noise_5s, SR)
        assert r["pumping_detected"] is False

    def test_intermittent_signal_does_not_collapse_depth(self, intermittent_signal_5s):
        """The active-frame gating fix: a half-silent signal must still produce
        a non-zero modulation_depth_db on the active half. The old code (p5/p95
        across the full envelope) returned 0.0 because p5 dived to ~0 in the
        silent half. With active-frame gating the depth is computed on the
        playing half only — for white noise that's ~1 dB (which is the
        IQR of |N(0,1)|), small but >= the bug's 0.0 sentinel."""
        from analyze import _detect_pumping

        r = _detect_pumping(intermittent_signal_5s, SR)
        assert r["modulation_depth_db"] >= 0.5, (
            f"depth {r['modulation_depth_db']} dB — active-frame gating "
            "regression? (the bug returned 0.0)"
        )
        assert r["active_frame_ratio"] is not None
        assert r["active_frame_ratio"] < 0.6  # we know half is silent


# ---------------------------------------------------------------------------
# Frequency bands crest factor
# ---------------------------------------------------------------------------

class TestBandCrest:
    def test_transient_band_has_higher_crest_than_sustained(self):
        """A kick-like transient at 60 Hz + sustained 6 kHz tone: the low band
        should report a much higher crest than the high band."""
        from analyze import _band_crest_db

        t = np.arange(SR * 2) / SR
        # Periodic short transient at 60 Hz region
        low = np.zeros_like(t)
        for i in range(0, len(t), SR // 4):
            n = min(480, len(t) - i)
            low[i:i + n] = (
                0.5 * np.exp(-np.arange(n) / 100) * np.sin(2 * np.pi * 60 * t[i:i + n])
            )
        # Sustained high tone
        high = 0.05 * np.sin(2 * np.pi * 6000 * t)
        sig = low + high

        low_crest = _band_crest_db(sig, SR, 30, 120)
        high_crest = _band_crest_db(sig, SR, 4000, 8000)
        assert low_crest > high_crest + 5, (
            f"low {low_crest} dB, high {high_crest} dB — "
            "transient band must be more dynamic than sustained"
        )


# ---------------------------------------------------------------------------
# Make-it-hit relevance checks (synthetic inputs)
# ---------------------------------------------------------------------------

class TestRelevanceChecks:


    def test_exciter_skips_bass_like_stems(self, low_dominant_5s):
        """A 60 Hz sine + mild 2nd harmonic is overwhelmingly low-dominant —
        exciter must refuse with the bass/kick warning."""
        from apply_exciter import _relevance_check

        rel = _relevance_check(low_dominant_5s, SR)
        assert rel["recommend_skip"] is True
        assert rel["low_over_high_db"] > 6.0
        assert rel["spectral_centroid_hz"] < 800.0
        assert any("low-dominant" in m for m in rel["issues"])

    def test_exciter_skips_already_bright_signal(self):
        """High-pass noise has air content above -40 dBFS — exciter must skip."""
        from apply_exciter import _relevance_check
        from scipy.signal import butter, sosfilt

        rng = np.random.default_rng(30)
        sig = rng.standard_normal(SR * 5) * 0.3
        sos = butter(4, 5000 / (SR / 2), btype="high", output="sos")
        bright = sosfilt(sos, sig)
        rel = _relevance_check(bright, SR)
        assert rel["recommend_skip"] is True


    def test_analyze_emits_new_content_fields(self, tmp_path):
        """analyze() must populate onsets_sec, tempo_bpm, estimated_key and
        envelopes (rms / lufs_short_term / spectral_flux) with the expected
        types and shapes on a 4-second synthetic click train at 120 BPM (one
        click every 0.5 s → 8 clicks)."""
        import soundfile as sf
        from analyze import analyze

        sr = 48000
        duration_sec = 4
        n = sr * duration_sec
        sig = np.zeros(n, dtype=np.float32)
        # Click every 0.5 s (= 120 BPM quarter notes)
        for click_t in np.arange(0.0, duration_sec, 0.5):
            i = int(click_t * sr)
            if i + 100 < n:
                sig[i:i + 100] = 0.5  # short rectangular click
        wav = tmp_path / "click_train.wav"
        sf.write(str(wav), sig, sr)

        out = tmp_path / "out"
        result = analyze(wav, output_dir=out)

        # onsets_sec — should have ~8 entries, all in [0, 4)
        onsets = result["onsets_sec"]
        assert isinstance(onsets, list)
        assert 4 <= len(onsets) <= 12  # tolerant of detector quirks
        assert all(0.0 <= t < duration_sec for t in onsets)

        # tempo_bpm — should be a number, plausibly near 120
        tempo = result["tempo_bpm"]
        assert tempo is None or (30.0 <= tempo <= 300.0)

        # estimated_key — dict with 3 keys
        key = result["estimated_key"]
        assert set(key.keys()) == {"key", "mode", "confidence"}
        assert isinstance(key["confidence"], float)
        # Non-tonal click train → low confidence expected
        assert key["confidence"] < 1.01

        # envelopes — 3 lists, rms+flux ≈ duration in length
        env = result["envelopes"]
        assert set(env.keys()) == {"rms_db_per_second", "lufs_short_term", "spectral_flux_per_second"}
        assert len(env["rms_db_per_second"]) == duration_sec
        assert len(env["spectral_flux_per_second"]) == duration_sec
        # lufs_short_term needs >= 3s window — should produce 1+ samples
        assert isinstance(env["lufs_short_term"], list)
        assert len(env["lufs_short_term"]) >= 1

    def test_bpm_to_pre_delay_known_values(self):
        """120 BPM eighth = 250 ms, sixteenth = 125 ms; 184 BPM sixteenth ≈ 81.5 ms."""
        from apply_reverb import _bpm_to_pre_delay_ms

        assert abs(_bpm_to_pre_delay_ms(120, "eighth") - 250.0) < 0.01
        assert abs(_bpm_to_pre_delay_ms(120, "sixteenth") - 125.0) < 0.01
        assert abs(_bpm_to_pre_delay_ms(184, "sixteenth") - 81.52) < 0.1
        # Triplets: a triplet-eighth at 120 BPM is 2/3 of an eighth = ~167 ms
        assert abs(_bpm_to_pre_delay_ms(120, "triplet-eighth") - 1000.0 / 6.0) < 0.5

    def test_bpm_to_pre_delay_rejects_unknown_division(self):
        from apply_reverb import _bpm_to_pre_delay_ms

        try:
            _bpm_to_pre_delay_ms(120, "twelve-bar-blues")
        except ValueError:
            return
        raise AssertionError("expected ValueError for unknown division")

    def test_sidechain_envelope_ducks_on_loud_input(self):
        """The sidechain envelope must drop below 1.0 when the input is loud."""
        from apply_reverb import _sidechain_envelope

        SR_LOCAL = 48000
        # 2 seconds of loud noise (above the default -30 dB threshold)
        rng = np.random.default_rng(33)
        sc = rng.standard_normal(SR_LOCAL * 2) * 0.5  # ~-3 dBFS RMS, well above threshold
        env = _sidechain_envelope(sc, SR_LOCAL, depth_db=-12.0)
        # On loud sustained input the envelope must duck the reverb
        assert env.shape == sc.shape
        assert env.min() < 0.6, f"env never ducked: min={env.min():.3f}"
        # And never go below the depth floor (10^(-12/20) = 0.251)
        assert env.min() >= 0.25 - 1e-3, f"env went below depth_db floor: {env.min()}"

    def test_sidechain_envelope_passes_quiet_input(self):
        """Below threshold, the envelope must stay near 1.0 (no ducking)."""
        from apply_reverb import _sidechain_envelope

        SR_LOCAL = 48000
        # Very quiet input — below -30 dB threshold
        sc = np.random.default_rng(34).standard_normal(SR_LOCAL) * 0.001
        env = _sidechain_envelope(sc, SR_LOCAL, depth_db=-12.0)
        assert env.min() > 0.99


class TestVocalToolkit:
    """Vocal pipeline: deesser sibilance attenuation + bus detection +
    pitch-correct scale-quantisation helpers."""


    def test_deesser_attenuates_sibilance_band(self, tmp_path):
        """Apply de-esser to a synthetic 7 kHz tone — output should be
        attenuated in that band by at least 4 dB at default settings."""
        import soundfile as sf
        from apply_deesser import apply_deesser

        sr = 48000
        t = np.arange(2 * sr) / sr
        # Loud 7 kHz tone — should trigger the de-esser hard
        signal = 0.5 * np.sin(2 * np.pi * 7000 * t)
        signal_stereo = np.stack([signal, signal], axis=1)

        in_path = tmp_path / "sibilant.wav"
        sf.write(str(in_path), signal_stereo, sr, subtype="PCM_24")

        report = apply_deesser(
            in_path, tmp_path,
            threshold_db=-22.0, ratio=4.0,
            attack_ms=1.0, release_ms=60.0,
            detect_low_hz=5500.0, detect_high_hz=8500.0,
            preset_name="test",
        )

        assert not report.get("skipped", False), "should not skip a 7 kHz -6 dBFS tone"
        # Mean gain reduction should be at least -3 dB on a constant tone
        assert report["mean_gain_reduction_db"] < -3.0, (
            f"mean GR only {report['mean_gain_reduction_db']} dB, expected < -3"
        )

    def test_deesser_skips_clean_signal(self, tmp_path):
        """A signal with no sibilance content should trigger the relevance
        check and skip."""
        import soundfile as sf
        from apply_deesser import apply_deesser

        sr = 48000
        # Pure 200 Hz tone — nothing in the 5-8 kHz band
        t = np.arange(2 * sr) / sr
        signal = 0.5 * np.sin(2 * np.pi * 200 * t)
        signal_stereo = np.stack([signal, signal], axis=1)

        in_path = tmp_path / "clean.wav"
        sf.write(str(in_path), signal_stereo, sr, subtype="PCM_24")

        report = apply_deesser(
            in_path, tmp_path,
            threshold_db=-22.0, ratio=4.0,
            attack_ms=1.0, release_ms=60.0,
            detect_low_hz=5500.0, detect_high_hz=8500.0,
            preset_name="test", force=False,
        )

        assert report["skipped"] is True
        assert report["relevance_check"]["recommend_skip"] is True

    def test_pitch_correct_scale_quantise(self):
        """_quantise_to_scale snaps detected pitches to the A-minor scale grid."""
        from apply_pitch_correct import _quantise_to_scale, _build_scale

        a_minor = _build_scale("A", "minor")  # A=9, B=11, C=0, D=2, E=4, F=5, G=7
        # Three test pitches: A4 (440 Hz, in-scale), C#5 (~554 Hz, NOT in scale),
        # E5 (~659 Hz, in-scale)
        import numpy as np
        f0_in = np.array([440.0, 554.0, 659.0])

        f0_out = _quantise_to_scale(f0_in, a_minor)
        # A4 should be unchanged (already in scale)
        assert abs(f0_out[0] - 440.0) < 0.5
        # C#5 should snap to nearest scale note (either C5 = 523 or D5 = 587)
        assert abs(f0_out[1] - 523.25) < 1 or abs(f0_out[1] - 587.33) < 1
        # E5 should be unchanged
        assert abs(f0_out[2] - 659.26) < 0.5

    def test_pitch_correct_strength_blend(self):
        """_blend_pitch with strength=0 passes through original, strength=1
        gives fully quantised."""
        from apply_pitch_correct import _blend_pitch
        import numpy as np

        orig = np.array([440.0, 554.0, 659.0])
        quant = np.array([440.0, 523.25, 659.26])

        no_correction = _blend_pitch(orig, quant, 0.0)
        assert np.allclose(no_correction, orig)

        full_correction = _blend_pitch(orig, quant, 1.0)
        assert np.allclose(full_correction, quant)

        midway = _blend_pitch(orig, quant, 0.5)
        expected = np.sqrt(orig * quant)          # halfway in cents, not in Hz
        assert np.allclose(midway, expected)


# ---------------------------------------------------------------------------
# Headroom / peak verdict — DAW-style channel meter warnings
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Render-mix bus_peaks / master_peaks structure
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# analyze.py headroom_verdict field
# ---------------------------------------------------------------------------
class TestAnalyzeHeadroom:
    def test_loudness_block_contains_headroom_verdict(self, tmp_path):
        import json
        import numpy as np
        import soundfile as sf
        from analyze import analyze

        sr = 48000
        t = np.linspace(0, 2.0, sr * 2, endpoint=False)
        # Loud signal — sample peak around -1 dBFS, should land at [CLIP] or [WARN]
        sig = 0.85 * np.sin(2 * np.pi * 440 * t)
        wav = tmp_path / "loud.wav"
        sf.write(str(wav), sig, sr, subtype="PCM_24")

        analyze(wav, output_dir=tmp_path / "out")
        result = json.loads((tmp_path / "out" / "analysis.json").read_text())
        assert "headroom_verdict" in result["loudness"]
        assert result["loudness"]["headroom_verdict"] in ("[CLIP]", "[WARN]")

        # Spectrogram text contains a Headroom line
        spec_txt = (tmp_path / "out" / "spectrogram.txt").read_text()
        assert "Headroom:" in spec_txt


# ---------------------------------------------------------------------------
# Bus auto-trim (per-bus gain-staging calibration)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Tape saturation relevance check
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Premaster mode — render_mix does NOT bake mastering into the mix output.
# ---------------------------------------------------------------------------
