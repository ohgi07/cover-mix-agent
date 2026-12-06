"""Time-local, post-fader masking map between one lead vocal and one stereo backing."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import butter, sosfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from cover_masking import analyze_files, masking_map

SR = 24000


def band_noise(seconds, low, high, rms_db, seed):
    rng = np.random.default_rng(seed)
    x = sosfilt(butter(4, [low, high], btype="bandpass", fs=SR, output="sos"),
                rng.standard_normal(int(SR * seconds)))
    return x * 10 ** (rms_db / 20) / np.sqrt(np.mean(x ** 2))


def place(total_s, parts):
    out = np.zeros(int(SR * total_s))
    for start_s, x in parts:
        i = int(SR * start_s)
        out[i:i + len(x)] += x
    return out


def center(mono):
    return np.column_stack((mono, mono)) / np.sqrt(2)


@pytest.fixture
def scene():
    """Vocal sings 0-2 s and 4-6 s. Backing buries it only at 4-6 s and is loud
    at 6.5-8 s while the vocal rests."""
    vocal = place(8, [(0, band_noise(2, 1600, 2500, -20, 1)),
                      (4, band_noise(2, 1600, 2500, -20, 2))])
    backing = place(8, [(0, band_noise(2, 1600, 2500, -45, 3)),
                        (4, band_noise(2, 1600, 2500, -11, 4)),
                        (6.5, band_noise(1.5, 1600, 2500, -10, 5))])
    return center(vocal), center(backing)


def overlaps(event, start_s, end_s):
    return event["start_s"] < end_s and event["end_s"] > start_s


def test_flags_only_the_passage_where_the_vocal_is_buried(scene):
    vocal, backing = scene
    report = masking_map(vocal, backing, SR)
    events = report["events"]
    assert events, "the buried passage must be reported"
    for event in events:
        assert overlaps(event, 4.0, 6.0)
        assert not overlaps(event, 0.2, 1.8)        # vocal clearly on top
        assert not overlaps(event, 6.6, 8.0)        # vocal silent: nothing to mask
        assert event["band_low_hz"] <= 2000 <= event["band_high_hz"]
        assert event["max_gap_db"] > report["gap_threshold_db"]
    covered = sum(e["duration_s"] for e in events)
    assert covered > 1.2


def test_uses_actual_levels_so_turning_the_backing_down_clears_it(scene):
    vocal, backing = scene
    report = masking_map(vocal, backing * 10 ** (-12 / 20), SR)
    assert report["events"] == []


def test_vocal_to_backing_balance_follows_the_vocal_fader(scene):
    vocal, backing = scene
    before = masking_map(vocal, backing, SR)["vocal_minus_backing_db"]["median"]
    after = masking_map(vocal * 2.0, backing, SR)["vocal_minus_backing_db"]["median"]
    assert after - before == pytest.approx(20 * np.log10(2.0), abs=0.3)


def test_timeline_reports_balance_only_where_the_vocal_sings(scene):
    vocal, backing = scene
    timeline = masking_map(vocal, backing, SR, window_s=2.0)["timeline"]
    by_start = {round(w["start_s"]): w for w in timeline}
    assert by_start[0]["vocal_minus_backing_db"] > by_start[4]["vocal_minus_backing_db"] + 15
    assert by_start[2]["vocal_minus_backing_db"] is None     # vocal rests 2-4 s
    assert by_start[4]["masked_fraction"] > 0.5
    assert by_start[0]["masked_fraction"] == 0


def test_mono_vocal_is_treated_as_center_panned(scene):
    vocal, backing = scene
    mono = vocal[:, 0] * np.sqrt(2)
    a = masking_map(mono, backing, SR)
    b = masking_map(vocal, backing, SR)
    assert a["vocal_minus_backing_db"]["median"] == pytest.approx(
        b["vocal_minus_backing_db"]["median"], abs=1e-6)
    assert len(a["events"]) == len(b["events"])


def test_analyze_files_applies_fader_offsets_and_writes_report(scene, tmp_path):
    vocal, backing = scene
    v, b = tmp_path / "vocal.wav", tmp_path / "mr.wav"
    sf.write(v, vocal[:, 0] * np.sqrt(2), SR, subtype="FLOAT")
    sf.write(b, backing[: -SR], SR, subtype="FLOAT")            # shorter file is padded
    report = analyze_files(v, b, tmp_path / "out", backing_gain_db=-12.0)
    assert report["events"] == []
    assert report["backing_gain_db"] == -12.0
    saved = json.loads((tmp_path / "out" / "cover_masking.json").read_text(encoding="utf-8"))
    assert saved["duration_s"] == pytest.approx(8.0, abs=0.01)
    assert (tmp_path / "out" / "cover_masking.txt").exists()


def test_plot_option_writes_an_image_for_multimodal_review(scene, tmp_path):
    vocal, backing = scene
    v, b = tmp_path / "vocal.wav", tmp_path / "mr.wav"
    sf.write(v, vocal, SR, subtype="FLOAT")
    sf.write(b, backing, SR, subtype="FLOAT")
    analyze_files(v, b, tmp_path / "out", plot=True)
    png = tmp_path / "out" / "cover_masking.png"
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_rejects_mismatched_sample_rates(scene, tmp_path):
    vocal, backing = scene
    v, b = tmp_path / "vocal.wav", tmp_path / "mr.wav"
    sf.write(v, vocal, SR, subtype="FLOAT")
    sf.write(b, backing, SR * 2, subtype="FLOAT")
    with pytest.raises(ValueError, match="sample rate"):
        analyze_files(v, b, tmp_path / "out")
