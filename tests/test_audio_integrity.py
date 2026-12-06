"""Numerical regressions for rendering, delivery, and session preservation."""

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
SR = 48000


def test_true_peak_shortcut_cannot_hide_intersample_overload():
    from _dsp import worst_channel_true_peak_dbfs
    signal = np.tile([1., 1., -1., -1.], SR // 4) * 10 ** (-3.1 / 20)
    assert worst_channel_true_peak_dbfs(np.vstack([signal, signal])) > 0


def test_reverb_predelay_is_not_removed(tmp_path):
    from apply_reverb import apply_reverb
    source = tmp_path / "impulse.wav"
    signal = np.zeros((SR, 2)); signal[0] = .25
    sf.write(source, signal, SR, subtype="FLOAT")
    dry_delay = apply_reverb(source, tmp_path / "zero", pre_delay_ms=0, send_mode=True, wet=1)
    delayed = apply_reverb(source, tmp_path / "delayed", pre_delay_ms=50, send_mode=True, wet=1)
    a, _ = sf.read(dry_delay["output"]); b, _ = sf.read(delayed["output"])
    offset = int(.05 * SR)
    assert np.any(a)
    assert not np.any(b[:offset])
    assert np.allclose(b[offset:], a[:-offset], atol=1e-8)
