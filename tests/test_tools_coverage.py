"""Coverage tests for previously-untested tools whose failures silently
produce a bad mix: parse_session, apply_compression, detect_masking,
compare_reference.

Same conventions as test_smoke.py — synthetic signals, imports inside tests,
tools/ on sys.path. The parse_session .als case is an integration test because
the gzip-XML parse is the riskiest input surface in the project.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# Make the tools/ package importable from the project root
TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(TOOLS_DIR))

SR = 48000


# ---------------------------------------------------------------------------
# parse_session
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# apply_compression
# ---------------------------------------------------------------------------

class TestApplyCompression:
    def test_auto_makeup_db(self):
        from apply_compression import _auto_makeup_db

        # -(-20) * (1 - 1/4) * 0.5 = 20 * 0.75 * 0.5 = 7.5
        assert _auto_makeup_db(-20.0, 4.0) == 7.5
        # ratio 1:1 -> no compression -> no makeup
        assert _auto_makeup_db(-20.0, 1.0) == 0.0

    def test_sidechain_envelope_ducks_on_loud_sc(self):
        from apply_compression import _sidechain_gain_envelope

        # Loud sidechain well above threshold -> some ducking (gain < 1)
        loud = np.ones(SR) * 0.9
        env = _sidechain_gain_envelope(loud, SR, threshold_db=-20.0, ratio=4.0,
                                       attack_ms=5.0, release_ms=100.0)
        assert env.min() < 0.95
        # Quiet sidechain below threshold -> essentially no ducking
        quiet = np.ones(SR) * 0.001
        env_q = _sidechain_gain_envelope(quiet, SR, threshold_db=-20.0, ratio=4.0,
                                         attack_ms=5.0, release_ms=100.0)
        assert env_q.min() > 0.99

    def test_sidechain_envelope_range(self):
        from apply_compression import _sidechain_gain_envelope

        rng = np.random.default_rng(0)
        sc = rng.standard_normal(SR) * 0.5
        env = _sidechain_gain_envelope(sc, SR, threshold_db=-30.0, ratio=8.0,
                                       attack_ms=1.0, release_ms=50.0)
        assert env.min() >= 0.0
        assert env.max() <= 1.0 + 1e-9
        assert len(env) == SR

    def test_sc_filter_highpass_removes_dc(self):
        from apply_compression import _sc_filter

        sig = (np.ones(SR) + 0.1 * np.sin(2 * np.pi * 5000 * np.arange(SR) / SR))
        out = _sc_filter(sig[:, None], SR, hp_hz=200.0, lp_hz=None).squeeze()
        # HP removes the DC/constant offset -> output mean near zero
        assert abs(out[SR // 2:].mean()) < abs(sig.mean()) * 0.1

    def test_compression_reduces_section_level_gap(self, tmp_path):
        import soundfile as sf
        from apply_compression import apply_compression

        # Sustained loud section (~-9 dBFS RMS) followed by a quiet one
        # (~-34 dBFS RMS). With threshold between them, only the loud part is
        # pulled down, so the loud-vs-quiet level gap must shrink.
        t = np.arange(SR) / SR
        loud = 0.5 * np.sin(2 * np.pi * 200 * t)
        quiet = 0.02 * np.sin(2 * np.pi * 200 * t)
        sig = np.concatenate([loud, quiet])
        in_path = tmp_path / "sections.wav"
        sf.write(str(in_path), sig, SR, subtype="PCM_24")

        def _rms_db(x):
            return 20 * np.log10(max(np.sqrt(np.mean(x ** 2)), 1e-12))

        gap_in = _rms_db(sig[:SR]) - _rms_db(sig[SR:])

        report = apply_compression(
            in_path, tmp_path, threshold_db=-20.0, ratio=6.0,
            attack_ms=5.0, release_ms=80.0, makeup_db=0.0,
        )
        out_path = Path(report["output"])
        assert out_path.exists()
        out, _ = sf.read(str(out_path))
        # Ignore the attack-settling edge of each section
        gap_out = _rms_db(out[SR // 4:SR]) - _rms_db(out[SR + SR // 4:])
        assert gap_out < gap_in - 2.0   # dynamic range meaningfully reduced


# ---------------------------------------------------------------------------
# detect_masking
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# compare_reference
# ---------------------------------------------------------------------------

class TestCompareReference:
    def test_crest_factor_sine(self):
        from compare_reference import _crest_factor_db

        t = np.arange(SR) / SR
        sine = np.sin(2 * np.pi * 1000 * t)
        # peak/rms for a sine = sqrt(2) -> 3.01 dB
        assert _crest_factor_db(sine) == pytest.approx(3.01, abs=0.1)

    def test_crest_factor_silence(self):
        from compare_reference import _crest_factor_db

        assert _crest_factor_db(np.zeros(SR)) == 0.0

    def test_filters_from_delta_inverse_sign(self):
        from compare_reference import _filters_from_delta

        delta = [{"hz": 2000.0, "delta_db": 4.0}]
        filters = _filters_from_delta(delta, threshold_db=1.0)
        assert len(filters) == 1
        assert filters[0]["type"] == "peak"
        assert filters[0]["hz"] == 2000.0
        assert filters[0]["db"] == -4.0   # inverse of the +4 dB excess

    def test_filters_from_delta_caps_gain(self):
        from compare_reference import _filters_from_delta

        delta = [{"hz": 500.0, "delta_db": 20.0}]
        filters = _filters_from_delta(delta, threshold_db=1.0)
        assert filters[0]["db"] == -6.0   # clamped to ±6 dB

    def test_filters_from_delta_respects_threshold(self):
        from compare_reference import _filters_from_delta

        delta = [{"hz": 500.0, "delta_db": 0.5}]
        assert _filters_from_delta(delta, threshold_db=2.0) == []

    def test_filters_from_delta_max_count_and_order(self):
        from compare_reference import _filters_from_delta

        # Alternating signs: adjacent same-sign bands would merge into one filter
        delta = [{"hz": 100.0 * i, "delta_db": float(i) * (-1) ** i} for i in range(2, 12)]
        filters = _filters_from_delta(delta, threshold_db=1.0)
        assert len(filters) == 6  # capped at _APPLY_MAX_FILTERS
        # sorted by |delta| descending -> largest delta (11) first
        assert filters[0]["hz"] == 1100.0
