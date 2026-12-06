"""Regression tests for operation records (recall) and delivery review findings."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS_DIR))

SR = 48000


def _noise(path, seed, frames=SR, channels=2, scale=.02):
    shape = (frames, channels) if channels > 1 else frames
    sf.write(path, np.random.default_rng(seed).normal(0, scale, shape), SR, subtype="FLOAT")
    return path


def _eq_output(tmp_path):
    from apply_eq import apply_eq
    source = _noise(tmp_path / "source.wav", 1)
    report = apply_eq(source, tmp_path, [{"type": "highpass", "hz": 60}])
    return Path(report["output"])


# --- Finding 2: engine hashes are separate from data dependencies ---

def test_operation_separates_engine_from_data_dependencies(tmp_path):
    output = _eq_output(tmp_path)
    operation = json.loads(output.with_suffix(".operation.json").read_text())
    assert operation["schema_version"] == 2
    assert str(TOOLS_DIR / "apply_eq.py") in operation["engine"]
    assert not any(path.endswith(".py") for path in operation["dependencies"])
    assert str((tmp_path / "source.wav").resolve()) in operation["dependencies"]


# --- Finding 11: 32-bit float deliveries ---

def test_bit_depth_32_accepts_float_delivery(tmp_path):
    from review_delivery import review_delivery
    path = tmp_path / "mix.wav"
    sf.write(path, np.random.default_rng(9).normal(0, .05, (SR, 2)), SR, subtype="FLOAT")
    report = review_delivery(path, tmp_path / "review", tp_ceiling=-1, bit_depth=32)
    assert report["technical"]["checks"]["bit_depth"] is True


# --- Finding 12: str paths and NaN arguments ---

def test_string_paths_are_hashed_and_nan_is_named(tmp_path):
    from apply_eq import apply_eq
    source = _noise(tmp_path / "source.wav", 10)
    report = apply_eq(str(source), str(tmp_path), [{"type": "highpass", "hz": 60}])
    operation = json.loads(Path(report["output"]).with_suffix(".operation.json").read_text())
    assert str(source.resolve()) in operation["dependencies"]
    assert "input_path" in operation["args"]["path_keys"]
    with pytest.raises(ValueError, match="filters"):
        apply_eq(source, tmp_path, [{"type": "highpass", "hz": float("nan")}])
