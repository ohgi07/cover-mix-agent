"""Compare two cover_mix runs: settings diff, metric deltas, matched-loudness excerpts."""

import json
import sys
from pathlib import Path

import pyloudnorm as pyln
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cover_compare import _changed, _comparable, _metrics, compare_runs
from cover_mix import run
from test_cover_mix import write_config, write_inputs


@pytest.fixture
def two_runs(tmp_path):
    write_inputs(tmp_path)
    before = run(write_config(tmp_path))
    after = run(write_config(tmp_path, vocal={"gain_db": 3.0}))
    return tmp_path, before, after


def test_lists_exactly_the_settings_that_changed(two_runs):
    tmp_path, before, after = two_runs
    result = compare_runs(before, after, tmp_path / "cmp", duration_s=4.0)
    assert result["changed_settings"] == {"vocal.gain_db": [0.0, 3.0]}


def test_reports_metric_deltas_between_runs(two_runs):
    tmp_path, before, after = two_runs
    result = compare_runs(before, after, tmp_path / "cmp", duration_s=4.0)
    delta = result["metrics"]["vocal_minus_backing_median_db"]
    assert delta["after"] - delta["before"] == pytest.approx(3.0, abs=0.5)
    assert set(result["metrics"]) >= {"masking_event_count", "integrated_lufs", "true_peak_dbtp",
                                      "limiter_max_reduction_db"}


def test_writes_matched_loudness_excerpts_and_a_pending_decision(two_runs):
    tmp_path, before, after = two_runs
    compare_runs(before, after, tmp_path / "cmp", duration_s=4.0,
                 hypothesis="vocal sits too low in the chorus")
    folder = tmp_path / "cmp"
    a, sr = sf.read(folder / "audition" / "before.wav")
    b, _ = sf.read(folder / "audition" / "after.wav")
    assert len(a) == len(b) == 4 * sr
    meter = pyln.Meter(sr)
    assert meter.integrated_loudness(a) == pytest.approx(meter.integrated_loudness(b), abs=0.2)
    saved = json.loads((folder / "compare.json").read_text(encoding="utf-8"))
    assert saved["hypothesis"] == "vocal sits too low in the chorus"
    assert saved["decision"] == "pending"
    assert saved["excerpt"]["duration_s"] == 4.0
    assert (folder / "compare.txt").exists()


def test_default_excerpt_starts_near_the_worst_masking_event_of_the_earlier_run(two_runs):
    tmp_path, before, after = two_runs
    events = json.loads((before / "report.json").read_text(encoding="utf-8"))["masking"]["events"]
    assert events, "fixture must contain masking events"
    result = compare_runs(before, after, tmp_path / "cmp", duration_s=4.0)
    assert result["excerpt"]["reason"].startswith("worst masking event")
    assert events[0]["start_s"] - 1.0 - 1e-6 <= result["excerpt"]["start_s"] <= events[0]["start_s"]


def test_default_excerpt_falls_back_to_the_most_sung_window_without_events(tmp_path):
    write_inputs(tmp_path)
    quiet_backing = {"gain_db": -20.0}
    before = run(write_config(tmp_path, backing=quiet_backing))
    after = run(write_config(tmp_path, backing=quiet_backing, vocal={"gain_db": 1.0}))
    report = json.loads((before / "report.json").read_text(encoding="utf-8"))
    assert report["masking"]["events"] == []
    result = compare_runs(before, after, tmp_path / "cmp", duration_s=4.0)
    assert result["excerpt"]["reason"].startswith("longest vocal-active window")
    sung = max(report["masking"]["timeline"], key=lambda w: w["vocal_active_s"])
    assert result["excerpt"]["start_s"] == pytest.approx(min(sung["start_s"], 8.0 + 3.0 - 4.0))


def test_explicit_excerpt_start_is_respected(two_runs):
    tmp_path, before, after = two_runs
    result = compare_runs(before, after, tmp_path / "cmp", start_s=1.0, duration_s=4.0)
    assert result["excerpt"] == {"start_s": 1.0, "duration_s": 4.0, "reason": "requested"}


# ---------------------------------------------------------------- several vocal tracks

def _multi():
    return {"inputs": {"backing": "mr.wav", "vocal_offset_ms": 0.0, "vocals": [
                {"name": "lead", "path": "lead.wav", "group": "lead", "pan": 0.0},
                {"name": "dbl_l", "path": "dbl_l.wav", "group": "doubles", "pan": 0.5}]},
            "vocal": {"gain_db": 0.0, "deesser": None},
            "vocal_groups": {"doubles": {"gain_db": -9.0}}}


def _diff(a, b):
    return _changed(_comparable(a), _comparable(b))


def test_track_change_is_reported_by_name():
    a, b = _multi(), _multi()
    b["inputs"]["vocals"][1]["pan"] = 0.7
    assert _diff(a, b) == {"inputs.vocals.dbl_l.pan": [0.5, 0.7]}


def test_added_group_and_track_are_reported_once():
    a, b = _multi(), _multi()
    b["vocal_groups"]["alto"] = {"gain_db": -6.0, "compressor": {"ratio": 2.0}}
    b["inputs"]["vocals"].append({"name": "alto1", "path": "alto.wav", "group": "alto", "pan": 0.0})
    assert set(_diff(a, b)) == {"vocal_groups.alto", "inputs.vocals.alto1", "inputs.vocals.(order)"}
    assert _diff(a, b)["vocal_groups.alto"][0] is None


def test_null_switch_is_reported_once():
    a, b = _multi(), _multi()
    b["vocal"]["deesser"] = {"frequency_hz": 6500.0}
    assert _diff(a, b) == {"vocal.deesser": [None, {"frequency_hz": 6500.0}]}


def test_reorder_and_rename_are_visible():
    a, b = _multi(), _multi()
    b["inputs"]["vocals"].reverse()
    assert set(_diff(a, b)) == {"inputs.vocals.(order)"}
    c = _multi()
    c["inputs"]["vocals"][1]["name"] = "dbl_x"
    assert set(_diff(a, c)) == {"inputs.vocals.dbl_l", "inputs.vocals.dbl_x", "inputs.vocals.(order)"}


def test_legacy_and_multi_configs_compare():
    legacy = {"inputs": {"vocal": "lead.wav", "backing": "mr.wav", "vocal_offset_ms": 0.0},
              "vocal": {"gain_db": 0.0, "deesser": None}}
    changed = _diff(legacy, _multi())
    assert {"inputs.vocal", "inputs.vocals", "vocal_groups"} <= set(changed)


def test_vocal_masking_events_are_a_metric():
    report = {"delivery": {"checks": {"integrated_lufs": {"value": -14.0},
                                      "true_peak_dbtp": {"value": -1.1}}},
              "vocal_chain": {}, "backing_chain": {}, "master": {"limiter_max_reduction_db": 1.0},
              "masking": {"vocal_minus_backing_db": {"median": 2.0}, "event_count": 1}}
    assert _metrics(report)["vocal_masking_event_count"] is None
    report["vocal_masking"] = {"event_count": 3}
    assert _metrics(report)["vocal_masking_event_count"] == 3
