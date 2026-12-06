"""Declarative vocal + stereo backing renderer: bounds, rider, ducking, delivery."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import pytest
import soundfile as sf
from scipy.signal import butter, sosfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from _dsp import worst_channel_true_peak_dbfs
from cover_mix import duck_backing, load_config, run, vocal_rider, write_master

SR = 48000


def band_noise(seconds, low, high, rms_db, seed, sr=SR):
    rng = np.random.default_rng(seed)
    x = sosfilt(butter(4, [low, high], btype="bandpass", fs=sr, output="sos"),
                rng.standard_normal(int(sr * seconds)))
    return x * 10 ** (rms_db / 20) / np.sqrt(np.mean(x ** 2))


def place(total_s, parts, sr=SR):
    out = np.zeros(int(sr * total_s))
    for start_s, x in parts:
        i = int(sr * start_s)
        seg = x[: max(0, len(out) - i)]
        out[i:i + len(seg)] += seg
    return out


def center(mono):
    return np.column_stack((mono, mono)) / np.sqrt(2)


def write_inputs(folder, sr=SR, seconds=8):
    """Sung phrases (one quiet, one loud) over a loud, already-mastered-like backing."""
    vocal = place(seconds, [(0.5, band_noise(2.5, 200, 6000, -26, 1, sr)),
                            (4.0, band_noise(2.5, 200, 6000, -14, 2, sr))], sr)
    left = band_noise(seconds, 60, 12000, -12, 3, sr)
    right = band_noise(seconds, 60, 12000, -12, 4, sr)
    folder.mkdir(parents=True, exist_ok=True)
    sf.write(folder / "vocal.wav", vocal, sr, subtype="PCM_24")
    sf.write(folder / "mr.wav", np.column_stack((left, right)), sr, subtype="PCM_24")
    return folder / "vocal.wav", folder / "mr.wav"


def write_config(folder, **sections):
    config = {"schema_version": 1, "inputs": {"vocal": "vocal.wav", "backing": "mr.wav"}}
    config.update(sections)
    path = folder / "cover.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


# ---------------------------------------------------------------- config

def test_config_fills_youtube_defaults(tmp_path):
    write_inputs(tmp_path)
    config = load_config(write_config(tmp_path))
    assert config["master"]["target_lufs"] == -14.0
    assert config["master"]["tp_ceiling_dbtp"] == -1.0
    assert config["output"] == {"sample_rate": 48000, "bit_depth": 24}
    assert config["vocal"]["rider"]["amount"] > 0
    assert config["backing"]["duck"]["max_cut_db"] > 0


@pytest.mark.parametrize("section, values, message", [
    ("vocal", {"gain_db": 30}, "vocal.gain_db"),
    ("backing", {"duck": {"max_cut_db": 20}}, "backing.duck.max_cut_db"),
    ("master", {"tp_ceiling_dbtp": 0.5}, "master.tp_ceiling_dbtp"),
    ("vocal", {"eq": [{"type": "peak", "hz": 3000, "db": 15, "q": 1}]}, "vocal.eq[0].db"),
    ("vocal", {"colour": 1}, "vocal.colour"),
])
def test_config_rejects_out_of_bounds_or_unknown_settings(tmp_path, section, values, message):
    write_inputs(tmp_path)
    with pytest.raises(ValueError, match=message.replace("[", r"\[").replace("]", r"\]")):
        load_config(write_config(tmp_path, **{section: values}))


def test_null_bypasses_a_processor(tmp_path):
    write_inputs(tmp_path)
    config = load_config(write_config(tmp_path, vocal={"compressor": None, "rider": None}))
    assert config["vocal"]["compressor"] is None and config["vocal"]["rider"] is None


# ---------------------------------------------------------------- rider

def k_level(x, start_s, end_s):
    seg = x[int(start_s * SR):int(end_s * SR)]
    return pyln.Meter(SR, block_size=0.4).integrated_loudness(seg)


def test_rider_evens_out_phrase_levels_and_keeps_overall_balance():
    vocal = center(place(8, [(0.5, band_noise(2.5, 200, 6000, -26, 1)),
                             (4.0, band_noise(2.5, 200, 6000, -14, 2))]))
    backing = center(band_noise(8, 60, 12000, -20, 3))
    gain_db, stats = vocal_rider(vocal, backing, SR, amount=1.0, max_boost_db=8, max_cut_db=8)
    ridden = vocal * 10 ** (gain_db[:, None] / 20)
    before = k_level(vocal, 4.5, 6.0) - k_level(vocal, 1.0, 2.5)
    after = k_level(ridden, 4.5, 6.0) - k_level(ridden, 1.0, 2.5)
    assert before == pytest.approx(12, abs=0.5)
    assert after < 3.0
    assert stats["spread_after_db"] < stats["spread_before_db"]
    assert abs(stats["median_change_db"]) < 1.5


def test_rider_respects_boost_and_cut_caps():
    vocal = center(place(8, [(0.5, band_noise(2.5, 200, 6000, -30, 1)),
                             (4.0, band_noise(2.5, 200, 6000, -10, 2))]))
    backing = center(band_noise(8, 60, 12000, -20, 3))
    gain_db, _ = vocal_rider(vocal, backing, SR, amount=1.0, max_boost_db=2, max_cut_db=3)
    assert gain_db.max() <= 2.0 + 1e-6
    assert gain_db.min() >= -3.0 - 1e-6


# ---------------------------------------------------------------- ducking

def tone_amplitude(x, start_s, freq):
    seg = x[int(start_s * SR):int(start_s * SR) + SR // 4, 0]
    t = np.arange(len(seg)) / SR
    return abs(np.sum(seg * np.exp(-2j * np.pi * freq * t))) / len(seg)


def test_duck_cuts_backing_presence_only_while_the_vocal_sings():
    t = np.arange(4 * SR) / SR
    tones = 0.1 * np.sin(2 * np.pi * 2500 * t) + 0.1 * np.sin(2 * np.pi * 150 * t)
    backing = np.column_stack((tones, 0.5 * tones))
    vocal = center(place(4, [(2.0, band_noise(2, 300, 4000, -16, 1))]))
    out, stats = duck_backing(backing, vocal, SR, frequency_hz=2500, q=1.0, max_cut_db=3.0,
                              threshold_db=-40, range_db=6, attack_ms=5, release_ms=80)
    np.testing.assert_array_equal(out[: SR], backing[: SR])               # vocal silent: untouched
    cut = 20 * np.log10(tone_amplitude(out, 3.0, 2500) / tone_amplitude(backing, 3.0, 2500))
    low = 20 * np.log10(tone_amplitude(out, 3.0, 150) / tone_amplitude(backing, 3.0, 150))
    assert -3.2 < cut < -2.6
    assert abs(low) < 0.2
    np.testing.assert_allclose(out[:, 1], 0.5 * out[:, 0], atol=1e-7)       # stereo image kept
    assert 0.3 < stats["active_fraction"] < 0.6


# ---------------------------------------------------------------- render

def test_render_produces_a_youtube_ready_master_and_versioned_run(tmp_path):
    write_inputs(tmp_path)
    run_dir = run(write_config(tmp_path))
    assert run_dir.parent == tmp_path / "runs" and run_dir.name.startswith("001-")
    info = sf.info(run_dir / "mix.wav")
    assert (info.samplerate, info.channels, info.subtype) == (48000, 2, "PCM_24")
    audio, sr = sf.read(run_dir / "mix.wav", always_2d=True)
    assert pyln.Meter(sr).integrated_loudness(audio) == pytest.approx(-14.0, abs=0.5)
    assert worst_channel_true_peak_dbfs(audio, 8) <= -1.0
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    assert report["delivery"]["passed"] is True
    assert report["listening_review"] == "pending"
    assert "events" in report["masking"] and "timeline" in report["masking"]
    assert report["inputs"]["vocal"]["trim_db"] is not None
    saved = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert saved["master"]["target_lufs"] == -14.0
    for stem in ("vocal_post_fader.wav", "backing_post_fader.wav"):
        assert sf.info(run_dir / stem).frames == info.frames


def test_render_is_deterministic_and_each_run_gets_a_new_folder(tmp_path):
    write_inputs(tmp_path)
    config = write_config(tmp_path)
    first, second = run(config), run(config)
    assert second.name.startswith("002-") and first != second
    digest = [hashlib.sha256(sf.read(d / "mix.wav")[0].tobytes()).hexdigest() for d in (first, second)]
    assert digest[0] == digest[1]


def test_written_master_is_trimmed_when_its_8x_true_peak_exceeds_the_ceiling(tmp_path):
    # A sine at fs/4 sampled 45 degrees off its crest: samples sit 3 dB below
    # the waveform peak, so a sample-peak-safe buffer still overshoots in 8x.
    n = SR
    phase = np.pi / 4 + 2 * np.pi * 0.25 * np.arange(n)
    audio = np.column_stack((0.95 * np.sin(phase), 0.95 * np.sin(phase)))
    assert worst_channel_true_peak_dbfs(audio, 8) > -1.0
    path = tmp_path / "mix.wav"
    result = write_master(path, audio, SR, "PCM_24", ceiling_dbtp=-1.0)
    written, _ = sf.read(path, always_2d=True)
    assert result["trim_db"] < 0
    assert worst_channel_true_peak_dbfs(written, 8) <= -1.0
    assert result["true_peak_dbtp"] == pytest.approx(worst_channel_true_peak_dbfs(written, 8))


def test_written_master_is_untouched_when_already_under_the_ceiling(tmp_path):
    audio = center(band_noise(1, 200, 4000, -20, 9))
    path = tmp_path / "mix.wav"
    assert write_master(path, audio, SR, "PCM_24", ceiling_dbtp=-1.0)["trim_db"] == 0.0
    written, _ = sf.read(path, always_2d=True)
    np.testing.assert_allclose(written, audio, atol=2 ** -22)


def test_inputs_at_44k1_are_resampled_to_the_48k_delivery_rate(tmp_path):
    write_inputs(tmp_path, sr=44100, seconds=6)
    run_dir = run(write_config(tmp_path))
    info = sf.info(run_dir / "mix.wav")
    assert info.samplerate == 48000
    assert info.frames >= 6 * 48000
