"""Compare two cover_mix runs: settings diff, metric deltas, matched-loudness excerpts."""

import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pyloudnorm as pyln
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _assess_metrics
from cover_compare import (_changed, _comparable, _finite, _load_assessment, _metrics, _verdict_text,
                           assessment_verdict, compare_runs)
from cover_mix import run
from test_cover_mix import write_config, write_inputs


def test_lists_exactly_the_settings_that_changed(runs):
    tmp_path, before, after = runs
    result = compare_runs(before, after, tmp_path / "cmp", duration_s=4.0)
    assert result["changed_settings"] == {"vocal.gain_db": [0.0, 3.0]}


def test_reports_metric_deltas_between_runs(runs):
    tmp_path, before, after = runs
    result = compare_runs(before, after, tmp_path / "cmp", duration_s=4.0)
    delta = result["metrics"]["vocal_minus_backing_median_db"]
    assert delta["after"] - delta["before"] == pytest.approx(3.0, abs=0.5)
    assert set(result["metrics"]) >= {"masking_event_count", "integrated_lufs", "true_peak_dbtp",
                                      "limiter_max_reduction_db"}


def test_writes_matched_loudness_excerpts_and_a_pending_decision(runs):
    tmp_path, before, after = runs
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


def test_default_excerpt_starts_near_the_worst_masking_event_of_the_earlier_run(runs):
    tmp_path, before, after = runs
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


def test_explicit_excerpt_start_is_respected(runs):
    tmp_path, before, after = runs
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


# ---------------------------------------------------------------- assessment verdict

TARGET = "balance_db/chorus"


def _cell(signed, kind=None):
    if signed is None:
        return {"status": "n/a", "distance": 0.0, "kind": None, "signed": None}
    outside = signed > 0
    return {"status": "outside" if outside else "within", "distance": max(0.0, signed),
            "kind": kind if outside else None, "signed": signed}


def _hex(char):
    """A well-formed SHA-256 hex digest made of one character (fixtures only)."""
    return char * 64


INPUTS = {"original_vocal": _hex("a"), "original_backing": _hex("b"), "lead_input:lead": _hex("c"),
          "backing_input": _hex("d"), "assess.json": _hex("e"), "mix.wav": _hex("f"),
          "vocal_post_fader.wav": _hex("1"), "backing_post_fader.wav": _hex("2"), "stems/lead.wav": _hex("3")}


def _assessment(cells=None, *, key=("chorus",), dry=None, bal=None, algorithm="a1", version=None,
                sha=_hex("e"), sections=("verse", "chorus"), inputs=None):
    """cells: {"section": {"cell id": signed | (signed, kind)}}; dry / bal: {"section": cover value}.
    dry=None gives every section -3.0; dry=False gives none. inputs: digest overrides (None drops)."""
    if dry is None:
        dry = {name: -3.0 for name in sections}
    if version is None:
        version = _assess_metrics.TOLERANCES_VERSION
    digests = {k: v for k, v in {**INPUTS, **(inputs or {})}.items() if v is not None}
    out = {"schema": "cover_assessment/1", "algorithm": algorithm, "tolerances_version": version,
           "mix_sha256": digests.get("mix.wav"),
           "reference": {"path": "ref.wav", "sha256": sha, "original_delay_ms": 0.0},
           "inputs": digests, "sections": {}, "decision": "pending"}
    for i, name in enumerate(sections):
        classification = {}
        for cid, value in ((cells or {}).get(name) or {}).items():
            signed, kind = value if isinstance(value, tuple) else (value, None)
            classification[cid] = _cell(signed, kind)
        metrics = {}
        if dry and name in dry:
            metrics["dry_balance_db"] = {"cover": dry[name], "comparable": True}
        if bal and name in bal:
            metrics["balance_db"] = {"cover": bal[name], "comparable": True}
        out["sections"][name] = {"start_s": 10.0 * i, "end_s": 10.0 * i + 10, "key": name in key,
                                 "metrics": metrics, "classification": classification}
    return out


def _report(duck=None, limiter=1.0, fraction=0.01):
    return {"backing_chain": {"duck": None if duck is None else {"mean_cut_when_active_db": duck}},
            "master": {"limiter_max_reduction_db": limiter, "limited_fraction_over_1db": fraction}}


def _verdict(before, after, *, target=TARGET, baseline=None, declared=("vocal.gain_db",),
             changed=None, delivery=True, reports=None, baseline_given=None):
    reports = reports or {"before": _report(), "after": _report(), "baseline": _report()}
    changed = {"vocal.gain_db": [0.0, 3.0]} if changed is None else changed
    return assessment_verdict(before, after, target=target, baseline=baseline,
                              declared=None if declared is None else list(declared),
                              changed=changed, after_delivery_passed=delivery, reports=reports,
                              baseline_given=baseline is not None if baseline_given is None
                              else baseline_given)


def _cells(chorus, verse=None, extra=None):
    return {"chorus": {"balance_db": chorus, **(extra or {})},
            "verse": {"balance_db": 0.0 if verse is None else verse}}


def test_target_entering_tolerance_keeps_after():
    v = _verdict(_assessment(_cells(2.0)), _assessment(_cells(-0.5)))
    assert v["provisional_leader"] == "after" and not v["withheld"]
    assert "balance_db/chorus" in v["improved"]
    assert v["decision"] == "pending" and v["listening_review"] == "pending"


def test_key_section_leaving_tolerance_vetoes():
    before = _assessment({"chorus": {"balance_db": 2.0}, "verse": {"presence_balance_db": -0.5}})
    after = _assessment({"chorus": {"balance_db": -0.5}, "verse": {"presence_balance_db": 0.5}})
    before["sections"]["verse"]["key"] = after["sections"]["verse"]["key"] = True
    v = _verdict(before, after)
    assert v["provisional_leader"] == "before" and any("key" in r for r in v["reasons"])


def test_non_key_move_within_tolerance_is_listed_not_vetoed():
    v = _verdict(_assessment(_cells(2.0, verse=-1.0)), _assessment(_cells(-0.5, verse=-0.5)))
    assert v["provisional_leader"] == "after"
    assert "balance_db/verse" in v["changed"]


def test_any_cell_worse_by_twice_delta_min_vetoes():
    v = _verdict(_assessment(_cells(2.0, verse=-2.0)), _assessment(_cells(-0.5, verse=-0.5)))
    assert v["provisional_leader"] == "before"       # verse rose 1.5 >= 2 * 0.7
    assert "balance_db/verse" in v["regressed"]


def test_dry_balance_drop_against_baseline_vetoes():
    before = _assessment(_cells(2.0), dry={"chorus": -3.0})
    after = _assessment(_cells(-0.5), dry={"chorus": -3.5})
    baseline = _assessment(_cells(2.0), dry={"chorus": -1.8})            # drop 1.7 >= 1.5
    v = _verdict(before, after, baseline=baseline)
    assert v["provisional_leader"] == "before" and v["cumulative"]["dry_balance_db"]["tripped"]
    assert _verdict(before, after)["provisional_leader"] == "after"      # vs before: drop 0.5


def test_deeper_duck_against_baseline_vetoes():
    reports = {"before": _report(duck=2.0), "after": _report(duck=3.0), "baseline": _report(duck=1.0)}
    v = _verdict(_assessment(_cells(2.0)), _assessment(_cells(-0.5)), baseline=_assessment(_cells(2.0)),
                 reports=reports)
    assert v["provisional_leader"] == "before" and v["cumulative"]["duck_mean_cut_db"]["tripped"]
    reports["baseline"] = _report(duck=1.6)
    v = _verdict(_assessment(_cells(2.0)), _assessment(_cells(-0.5)), baseline=_assessment(_cells(2.0)),
                 reports=reports)
    assert v["provisional_leader"] == "after"


def test_new_over_compression_vetoes():
    before = _assessment({"chorus": {"balance_db": 2.0, "dynamics_spread_db": 1.0}, "verse": {}})
    after = _assessment({"chorus": {"balance_db": -0.5, "dynamics_spread_db": (1.0, "over_processed")},
                         "verse": {}})
    v = _verdict(before, after)
    assert v["provisional_leader"] == "before" and any("over_processed" in r for r in v["reasons"])


def test_withheld_when_algorithms_differ():
    v = _verdict(_assessment(_cells(2.0)), _assessment(_cells(-0.5), algorithm="a2"))
    assert v["withheld"] and v["provisional_leader"] == "before"
    v = _verdict(_assessment(_cells(2.0)), _assessment(_cells(-0.5), sha="other"))
    assert v["withheld"]
    v = _verdict(_assessment(_cells(2.0)), _assessment(_cells(-0.5), sections=("verse", "chorus", "x")))
    assert v["withheld"]


def test_withheld_when_an_undeclared_setting_changed():
    v = _verdict(_assessment(_cells(2.0)), _assessment(_cells(-0.5)),
                 changed={"vocal.gain_db": [0, 3], "backing.duck.max_cut_db": [3, 4]})
    assert v["withheld"] and v["provisional_leader"] == "before"
    assert any("backing.duck.max_cut_db" in r for r in v["reasons"])
    dyn = {"chorus": {"dynamics_spread_db": 2.0}}, {"chorus": {"dynamics_spread_db": -0.5}}
    ok = _verdict(_assessment(dyn[0]), _assessment(dyn[1]), target="dynamics_spread_db/chorus",
                  declared=["vocal.compressor"],
                  changed={"vocal.compressor.ratio": [2, 3], "vocal.compressor": [None, 1]})
    assert not ok["withheld"]
    assert _verdict(_assessment(_cells(2.0)), _assessment(_cells(-0.5)), declared=["vocal.gain"],
                    changed={"vocal.gain_db": [0, 3]})["withheld"]
    assert _verdict(_assessment(_cells(2.0)), _assessment(_cells(-0.5)), declared=None)["withheld"]


def test_withheld_when_delivery_failed():
    v = _verdict(_assessment(_cells(2.0)), _assessment(_cells(-0.5)), delivery=False)
    assert v["withheld"] and v["provisional_leader"] == "before"


def test_target_section_unmeasurable_after_is_not_achieved():
    v = _verdict(_assessment(_cells(2.0)), _assessment(_cells(None)))
    assert v["provisional_leader"] == "before" and not v["withheld"]
    assert _verdict(_assessment(_cells(2.0)), _assessment(_cells(-0.5)), target=None)[
        "provisional_leader"] == "before"


def test_without_assessments_compare_is_unchanged(runs):
    tmp_path, before, after = runs
    result = compare_runs(before, after, tmp_path / "cmp", duration_s=4.0, target=TARGET)
    assert "assessment" not in result


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _render_inputs(run_dir):
    """The cover input digests the render recorded, keyed as cover_assess stores them."""
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    records = report["inputs"]
    out = {"backing_input": records["backing"]["sha256"]}
    if "vocals" in config["inputs"]:
        for t in config["inputs"]["vocals"]:
            prefix = "lead_input:" if t["group"] == "lead" else "vocal_input:"
            out[prefix + t["name"]] = records["vocals"][t["name"]]["sha256"]
    else:
        out["lead_input:lead"] = records["vocal"]["sha256"]
    return out


def _bound(run_dir, signed, **fields):
    """Write an assessment of run_dir bound to the run's actual mix.wav, config.json and
    report.json and to the cover input digests its report records."""
    a = _assessment(_cells(signed), **fields)
    a["mix_sha256"] = _sha(run_dir / "mix.wav")
    a["inputs"].update({**_render_inputs(run_dir), "config.json": _sha(run_dir / "config.json"),
                        "report.json": _sha(run_dir / "report.json")})
    (run_dir / "assessment.json").write_text(json.dumps(a), encoding="utf-8")
    return a


def test_cli_flags_reach_the_verdict(runs):
    tmp_path, before, after = runs
    for run_dir, signed in ((before, 2.0), (after, -0.5)):
        _bound(run_dir, signed)
    out = tmp_path / "cli"
    done = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parents[1] / "tools" / "cover_compare.py"),
         str(before), str(after), "--output-dir", str(out), "--duration", "4", "--target", TARGET,
         "--baseline", str(before), "--declared-settings", "vocal.gain_db"],
        capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})
    assert done.returncode == 0, done.stderr
    verdict = json.loads((out / "compare.json").read_text(encoding="utf-8"))["assessment"]
    assert verdict["provisional_leader"] == "after" and not verdict["withheld"]
    assert "Assessment verdict" in (out / "compare.txt").read_text(encoding="utf-8")


# ---------------------------------------------------------------- fix round 1

def _reasons(v):
    return " | ".join(v["reasons"])


def test_baseline_given_without_assessment_or_report_is_withheld():
    a, b = _assessment(_cells(2.0)), _assessment(_cells(-0.5))
    v = _verdict(a, b, baseline=None, baseline_given=True)
    assert v["withheld"] and "withheld: baseline has no assessment.json" in v["reasons"]
    assert "no baseline given" not in _reasons(v)
    v = _verdict(a, b, baseline=_assessment(_cells(2.0)),
                 reports={"before": _report(), "after": _report(), "baseline": None})
    assert v["withheld"] and "withheld: baseline has no report.json" in v["reasons"]
    v = _verdict(a, b)
    assert "no baseline given; cumulative limits measured against before" in v["reasons"]


def test_dry_guard_that_measured_nothing_withholds():
    v = _verdict(_assessment(_cells(2.0), dry=False), _assessment(_cells(-0.5), dry=False))
    assert v["withheld"] and v["provisional_leader"] == "before"
    assert v["cumulative"]["dry_balance_db"]["skipped"] == "no section has dry_balance_db on both runs"
    assert ("withheld: dry-lead guard not evaluated (re-render the baseline with stems/lead.wav)"
            in v["reasons"])


def _wet(before_bal, after_bal, dry=-2.0):
    before = _assessment(_cells(2.0), dry={"chorus": dry}, bal={"chorus": before_bal})
    after = _assessment(_cells(-0.5), dry={"chorus": dry}, bal={"chorus": after_bal})
    return _verdict(before, after)


def test_wet_contribution_rise_vetoes_at_its_calibrated_limit():
    # Calibrated on 신호등 (2026-12-09): doubling the wet (+6 dB) raised it 0.48-0.64 dB per section, below
    # the balance Δmin of 0.7, so the limit is its own: 2 x the larger of the section-shift noise (0.135)
    # and a heavy compressor's side effect (0.12), rounded up.
    v = _wet(0.0, 0.3)                                  # wet 2.0 -> 2.3: exactly the limit
    assert v["provisional_leader"] == "before"
    assert v["cumulative"]["wet_contribution_db"]["limit"] == 0.3
    assert v["cumulative"]["wet_contribution_db"]["sections"]["chorus"]["tripped"]
    assert any("wet contribution rose" in r for r in v["reasons"])
    v = _wet(0.0, 0.29)
    assert v["provisional_leader"] == "after"
    assert not v["cumulative"]["wet_contribution_db"]["tripped"]


def test_changed_settings_must_be_levers_of_the_target_metric():
    v = _verdict(_assessment(_cells(2.0)), _assessment(_cells(-0.5)), declared=["vocal.compressor"],
                 changed={"vocal.compressor.ratio": [2, 3]})
    assert v["withheld"]
    assert "withheld: changed setting vocal.compressor.ratio is not a lever of balance_db" in v["reasons"]
    ok = _verdict(_assessment(_cells(2.0)), _assessment(_cells(-0.5)), declared=["vocal"],
                  changed={"vocal.rider.amount": [0.5, 0.7], "vocal.automation": [None, [1]]})
    assert not ok["withheld"]


def test_cell_worse_by_twice_delta_min_against_the_baseline_vetoes():
    baseline = _assessment(_cells(2.0, verse=-1.0))
    before = _assessment(_cells(2.0, verse=-0.4))
    after = _assessment(_cells(-0.5, verse=0.4))        # +0.8 vs before, +1.4 vs baseline = 2 x 0.7
    v = _verdict(before, after, baseline=baseline)
    assert v["provisional_leader"] == "before"
    assert any("against the baseline (>= 2 x" in r for r in v["reasons"])
    assert _verdict(before, after)["provisional_leader"] == "after"   # no baseline: no second pass


def test_limited_fraction_is_reported_without_a_limit():
    reports = {"before": _report(fraction=0.01), "after": _report(fraction=0.20),
               "baseline": _report(fraction=0.01)}
    v = _verdict(_assessment(_cells(2.0)), _assessment(_cells(-0.5)), baseline=_assessment(_cells(2.0)),
                 reports=reports)
    row = v["cumulative"]["limited_fraction_over_1db"]
    assert row["after"] == 0.20 and row["tripped"] is False and "limit" not in row
    assert v["provisional_leader"] == "after"


def test_limiter_rise_against_the_baseline_vetoes_at_the_limit():
    def run(after_limiter):
        reports = {"before": _report(limiter=1.0), "after": _report(limiter=after_limiter),
                   "baseline": _report(limiter=1.0)}
        return _verdict(_assessment(_cells(2.0)), _assessment(_cells(-0.5)),
                        baseline=_assessment(_cells(2.0)), reports=reports)
    assert run(2.0)["provisional_leader"] == "before"
    assert run(2.0)["cumulative"]["limiter_max_reduction_db"]["tripped"]
    assert run(1.99)["provisional_leader"] == "after"


def test_move_into_the_outside_smaller_than_delta_min_is_listed():
    v = _verdict(_assessment(_cells(2.0, verse=-0.1)), _assessment(_cells(-0.5, verse=0.2)))
    assert v["left_tolerance"] == ["balance_db/verse"]
    assert v["provisional_leader"] == "after"
    assert "balance_db/verse" in "\n".join(_verdict_text(v))


def test_unknown_target_cell_is_reported():
    v = _verdict(_assessment(_cells(2.0)), _assessment(_cells(-0.5)), target="balance_db/bridge")
    assert v["provisional_leader"] == "before"
    assert "target cell balance_db/bridge not found" in v["reasons"]


def test_target_already_within_is_not_achieved():
    v = _verdict(_assessment(_cells(-0.5)), _assessment(_cells(-1.5)))
    assert v["provisional_leader"] == "before"
    assert "target balance_db/chorus was already within tolerance" in v["reasons"]


def test_withheld_when_tolerances_version_is_not_the_current_one():
    current = _assess_metrics.TOLERANCES_VERSION
    v = _verdict(_assessment(_cells(2.0), version=current - 1), _assessment(_cells(-0.5), version=current - 1))
    assert v["withheld"]
    assert (f"withheld: tolerances_version {current - 1} differs from the current {current}; re-assess"
            in v["reasons"])


def test_withheld_when_sections_or_baseline_do_not_match():
    for field, value in (("key", False), ("start_s", 1.0), ("end_s", 99.0)):
        after = _assessment(_cells(-0.5))
        after["sections"]["chorus"][field] = value
        assert _verdict(_assessment(_cells(2.0)), after)["withheld"], field
    v = _verdict(_assessment(_cells(2.0)), _assessment(_cells(-0.5)),
                 baseline=_assessment(_cells(2.0), algorithm="other"))
    assert v["withheld"] and any("baseline/after" in r for r in v["reasons"])


def test_incompatible_assessments_still_report_every_cumulative_row():
    v = _verdict(_assessment(_cells(2.0)), _assessment(_cells(-0.5), algorithm="a2"))
    assert set(v["cumulative"]) == {"dry_balance_db", "wet_contribution_db", "duck_mean_cut_db",
                                    "limiter_max_reduction_db", "limited_fraction_over_1db",
                                    "mix_clarity_l2pm"}
    assert all(row == {"skipped": "assessments incompatible", "tripped": False}
               for row in v["cumulative"].values())


def test_exact_boundaries():
    assert _verdict(_assessment(_cells(2.0, verse=-2.0)), _assessment(_cells(-0.5, verse=-0.6))
                    )["provisional_leader"] == "before"          # rise 1.4 = 2 x 0.7
    assert _verdict(_assessment(_cells(2.0, verse=-2.0)), _assessment(_cells(-0.5, verse=-0.61))
                    )["provisional_leader"] == "after"           # rise 1.39
    base = _assessment(_cells(2.0), dry={"chorus": -1.8})
    assert _verdict(_assessment(_cells(2.0)), _assessment(_cells(-0.5), dry={"chorus": -3.3}),
                    baseline=base)["provisional_leader"] == "before"   # drop 1.5
    v = _verdict(_assessment(_cells(2.0)), _assessment(_cells(-0.5), dry={"chorus": -3.2996}),
                 baseline=base)                                  # drop 1.4996 is not rounded up
    assert v["provisional_leader"] == "after"


def test_over_kind_already_outside_with_the_same_kind_is_not_new():
    before = _assessment({"chorus": {"balance_db": 2.0, "dynamics_spread_db": (1.0, "over_processed")}})
    after = _assessment({"chorus": {"balance_db": -0.5, "dynamics_spread_db": (1.5, "over_processed")}})
    assert _verdict(before, after)["provisional_leader"] == "after"


# ---------------------------------------------------------------- fix round 2 (R3)

def test_crossing_into_tolerance_by_less_than_delta_min_is_not_counted():
    # 신호등, backing_presence_cut_noreport: balance_db/chorus2 0.115 outside, moved 0.18 dB
    v = _verdict(_assessment(_cells(0.115)), _assessment(_cells(-0.065)))
    assert v["provisional_leader"] == "before" and not v["target"]["achieved"]
    assert ("target balance_db/chorus entered tolerance by less than its minimum change (0.7): "
            "within measurement noise, not counted") in v["reasons"]


def test_improvement_by_delta_min_counts_whether_it_ends_within_or_outside():
    v = _verdict(_assessment(_cells(0.5)), _assessment(_cells(-0.2)))        # 0.7, ends within
    assert v["provisional_leader"] == "after" and v["target"]["achieved"]
    v = _verdict(_assessment(_cells(2.0)), _assessment(_cells(1.3)))         # 0.7, still outside
    assert v["provisional_leader"] == "after" and v["target"]["achieved"]
    v = _verdict(_assessment(_cells(0.5)), _assessment(_cells(-0.19)))       # 0.69, ends within
    assert v["provisional_leader"] == "before" and not v["target"]["achieved"]
    v = _verdict(_assessment(_cells(2.0)), _assessment(_cells(1.4)))         # 0.6, still outside
    assert v["provisional_leader"] == "before" and not v["withheld"] and not v["target"]["achieved"]


def test_report_only_target_cannot_be_achieved():
    before = _assessment({"chorus": {"tone_shift_db/air": 3.0}, "verse": {}})
    after = _assessment({"chorus": {"tone_shift_db/air": -1.0}, "verse": {}})
    v = _verdict(before, after, target="tone_shift_db/chorus/air", declared=["vocal.eq"],
                 changed={"vocal.eq": [None, [{"type": "highshelf"}]]})
    assert v["provisional_leader"] == "before" and not v["target"]["achieved"]
    assert "target tone_shift_db/chorus/air has no tolerance (report only)" in v["reasons"]


@pytest.mark.parametrize("setting, target", [("backing.eq", "presence_balance_db/chorus"),
                                             ("backing.gain_db", "masking_msr/chorus/p90")])
def test_backing_changes_other_than_the_duck_are_withheld_by_the_lever_rule(setting, target):
    metric, cid = target.split("/")[0], target.replace("/chorus", "")
    before = _assessment({"chorus": {"balance_db": 0.0, cid: 2.0}})
    after = _assessment({"chorus": {"balance_db": 0.0, cid: -0.5}})
    v = _verdict(before, after, target=target, declared=["backing"], changed={setting: [0, -3]})
    assert v["withheld"] and v["provisional_leader"] == "before"
    assert f"withheld: changed setting {setting} is not a lever of {metric}" in v["reasons"]
    duck = _verdict(before, after, target=target, declared=["backing"],
                    changed={"backing.duck.max_cut_db": [3, 4]})          # the duck is a lever ...
    assert not duck["withheld"] and duck["provisional_leader"] == "after"
    reports = {"before": _report(duck=2.0), "after": _report(duck=3.5), "baseline": _report(duck=2.0)}
    duck = _verdict(before, after, target=target, declared=["backing"], baseline=before,
                    changed={"backing.duck.max_cut_db": [3, 4]}, reports=reports)
    assert duck["provisional_leader"] == "before"                         # ... and its guard sees it
    assert duck["cumulative"]["duck_mean_cut_db"]["tripped"]


def test_compare_runs_input_checks_and_missing_assessments(runs):
    tmp_path, before, after = runs
    with pytest.raises(ValueError, match="nope"):
        compare_runs(before, after, tmp_path / "c1", duration_s=4.0, baseline=tmp_path / "nope")
    with pytest.raises(ValueError, match="target"):
        compare_runs(before, after, tmp_path / "c2", duration_s=4.0, target="balance_db")
    assert not (tmp_path / "c1").exists() and not (tmp_path / "c2").exists()
    _bound(before, 2.0)
    one = compare_runs(before, after, tmp_path / "c3", duration_s=4.0)["assessment"]
    assert one["withheld"] and "withheld: an assessment is missing" in one["reasons"]
    _bound(after, -0.5)
    empty = tmp_path / "empty"
    empty.mkdir()
    v = compare_runs(before, after, tmp_path / "c4", duration_s=4.0, baseline=empty, target=TARGET,
                     declared_settings=["vocal.gain_db"])["assessment"]
    assert v["withheld"] and "withheld: baseline has no assessment.json" in v["reasons"]


# ---------------------------------------------------------------- final fix wave (X)

IDENTITY_KEYS = ("original_vocal", "lead_input:lead")     # a fixed key and a prefix-derived key


@pytest.mark.parametrize("key", IDENTITY_KEYS)
def test_a_differing_input_digest_withholds_and_names_the_input(key):
    before, after = _assessment(_cells(2.0)), _assessment(_cells(-0.5), inputs={key: "changed"})
    v = _verdict(before, after)
    assert v["withheld"] and v["provisional_leader"] == "before"
    assert f"withheld: before/after: input {key} differs" in v["reasons"]
    assert all(r == {"skipped": "assessments incompatible", "tripped": False}
               for r in v["cumulative"].values())
    v = _verdict(_assessment(_cells(2.0)), _assessment(_cells(-0.5)),
                 baseline=_assessment(_cells(2.0), inputs={key: "changed"}))
    assert v["withheld"] and f"withheld: baseline/after: input {key} differs" in v["reasons"]


@pytest.mark.parametrize("key", IDENTITY_KEYS)
def test_a_digest_missing_on_one_side_is_unverifiable(key):
    v = _verdict(_assessment(_cells(2.0)), _assessment(_cells(-0.5), inputs={key: None}))
    assert v["withheld"] and v["provisional_leader"] == "before"
    assert f"withheld: before/after: input {key} unverifiable (no digest in the after assessment)" in v["reasons"]
    v = _verdict(_assessment(_cells(2.0)), _assessment(_cells(-0.5)),
                 baseline=_assessment(_cells(2.0), inputs={key: None}))
    assert (f"withheld: baseline/after: input {key} unverifiable (no digest in the baseline assessment)"
            in v["reasons"])


def test_cover_input_digests_missing_on_both_sides_are_unverifiable():
    v = _verdict(_assessment(_cells(2.0), inputs={"backing_input": None}),
                 _assessment(_cells(-0.5), inputs={"backing_input": None}))
    assert v["withheld"]
    assert "withheld: before/after: input backing_input unverifiable (no digest in either assessment)" in v["reasons"]
    v = _verdict(_assessment(_cells(2.0), inputs={"lead_input:lead": None}),
                 _assessment(_cells(-0.5), inputs={"lead_input:lead": None}))
    assert v["withheld"]
    assert any("before/after: input lead_input:* unverifiable" in r for r in v["reasons"])


def test_render_digests_do_not_withhold():
    render = {k: "other" for k in ("mix.wav", "vocal_post_fader.wav", "backing_post_fader.wav",
                                   "stems/lead.wav", "config.json", "report.json")}
    v = _verdict(_assessment(_cells(2.0)), _assessment(_cells(-0.5), inputs=render))
    assert not v["withheld"] and v["provisional_leader"] == "after"


NO_ORIGINALS = {"original_vocal": None, "original_backing": None}
UNSCORED = {"chorus": {"balance_db": None}, "verse": {"balance_db": None}}


def test_cover_only_assessments_without_original_digests_are_consistent():
    v = _verdict(_assessment(UNSCORED, inputs=NO_ORIGINALS), _assessment(UNSCORED, inputs=NO_ORIGINALS))
    assert not v["withheld"]
    assert not any("original_" in r for r in v["reasons"])
    assert "target balance_db/chorus not achieved (cell not measurable on both runs)" in v["reasons"]


def test_scored_cells_without_original_digests_are_unverifiable():
    for before_inputs in (NO_ORIGINALS, {}):
        v = _verdict(_assessment(_cells(2.0), inputs=before_inputs), _assessment(_cells(-0.5), inputs=NO_ORIGINALS))
        assert v["withheld"] and v["provisional_leader"] == "before"
    v = _verdict(_assessment(_cells(2.0), inputs=NO_ORIGINALS), _assessment(_cells(-0.5), inputs=NO_ORIGINALS))
    for key in ("original_vocal", "original_backing"):
        assert (f"withheld: before/after: input {key} unverifiable (no digest in either assessment, "
                "although cells are scored against an original)") in v["reasons"]
    v = _verdict(_assessment(_cells(2.0)), _assessment(_cells(-0.5)),
                 baseline=_assessment(_cells(2.0), inputs=NO_ORIGINALS))
    assert "withheld: baseline/after: input original_vocal unverifiable (no digest in the baseline assessment)" \
        in v["reasons"]


def test_other_vocal_track_digests_are_compared():
    dbl = "vocal_input:dbl"
    v = _verdict(_assessment(_cells(2.0), inputs={dbl: "a"}), _assessment(_cells(-0.5), inputs={dbl: "b"}))
    assert v["withheld"] and f"withheld: before/after: input {dbl} differs" in v["reasons"]
    v = _verdict(_assessment(_cells(2.0), inputs={dbl: "a"}), _assessment(_cells(-0.5)))
    assert f"withheld: before/after: input {dbl} unverifiable (no digest in the after assessment)" in v["reasons"]
    v = _verdict(_assessment(_cells(2.0), inputs={dbl: "a"}), _assessment(_cells(-0.5), inputs={dbl: "a"}))
    assert not v["withheld"] and v["provisional_leader"] == "after"


def test_baseline_regression_counts_when_the_before_cell_is_unmeasured():
    baseline =_assessment({"chorus": {"balance_db": 2.0, "masking_msr/p90": 0.0}, "verse": {"balance_db": 0.0}})
    before = _assessment({"chorus": {"balance_db": 2.0, "masking_msr/p90": None}, "verse": {"balance_db": 0.0}})
    after = _assessment({"chorus": {"balance_db": -0.5, "masking_msr/p90": 1.0}, "verse": {"balance_db": 0.0}})
    v = _verdict(before, after, baseline=baseline)
    assert v["target"]["achieved"] and not v["withheld"]
    assert v["provisional_leader"] == "before"
    assert ("cumulative: masking_msr/chorus/p90 got worse by 1.00 against the baseline (>= 2 x 0.3)"
            in v["vetoes"])
    after["sections"]["chorus"]["classification"]["masking_msr/p90"] = _cell(0.59)
    assert _verdict(before, after, baseline=baseline)["provisional_leader"] == "after"


def test_a_baseline_that_is_the_before_run_does_not_repeat_veto_lines():
    before = _assessment(_cells(2.0, verse=-2.0))
    after = _assessment(_cells(-0.5, verse=-0.5))                         # verse +1.5 >= 2 x 0.7
    for baseline in (before, copy.deepcopy(before)):
        v = _verdict(before, after, baseline=baseline)
        assert v["provisional_leader"] == "before"
        assert [r for r in v["vetoes"] if "balance_db/verse" in r] == [
            "balance_db/verse got worse by 1.50 (>= 2 x 0.7)"]
        assert len(v["reasons"]) == len(set(v["reasons"]))


def test_one_sided_assessment_reports_the_six_skipped_rows():
    for before, after in ((_assessment(_cells(2.0)), None), (None, _assessment(_cells(-0.5)))):
        v = _verdict(before, after)
        assert v["withheld"] and v["provisional_leader"] == "before"
        assert list(v["cumulative"]) == ["dry_balance_db", "wet_contribution_db", "duck_mean_cut_db",
                                         "limiter_max_reduction_db", "limited_fraction_over_1db",
                                         "mix_clarity_l2pm"]
        assert all(r == {"skipped": "an assessment is missing", "tripped": False}
                   for r in v["cumulative"].values())


# compare_runs on real (tiny) renders, rendered once and copied per test

@pytest.fixture(scope="module")
def rendered(tmp_path_factory):
    folder = tmp_path_factory.mktemp("rendered")
    write_inputs(folder)
    before = run(write_config(folder))
    after = run(write_config(folder, vocal={"gain_db": 3.0}))
    return folder, before.name, after.name


@pytest.fixture
def runs(rendered, tmp_path):
    folder, before, after = rendered
    song = tmp_path / "곡"
    shutil.copytree(folder, song)
    return song, song / "runs" / before, song / "runs" / after


def _compare(before, after, out, **kw):
    return compare_runs(before, after, out, duration_s=4.0, target=TARGET,
                        declared_settings=["vocal.gain_db"], **kw)["assessment"]


def test_local_mix_hash_uses_the_file_byte_convention(runs):
    import _assess_signals
    from cover_compare import _file_sha256
    _, before, _ = runs
    report = json.loads((before / "report.json").read_text(encoding="utf-8"))
    assert _file_sha256(before / "mix.wav") == _assess_signals.file_sha256(before / "mix.wav") \
        == report["mix_sha256"]


def test_each_assessment_must_belong_to_its_runs_mix(runs):
    song, before, after = runs
    _bound(before, 2.0)
    _bound(after, -0.5)
    v = _compare(before, after, song / "c0")
    assert v["provisional_leader"] == "after" and not v["withheld"]

    sibling = _bound(before, -0.5)                                        # a sibling's assessment ...
    (after / "assessment.json").write_text(json.dumps(sibling), encoding="utf-8")
    _bound(before, 2.0)
    v = _compare(before, after, song / "c1")                              # ... copied into this run
    assert v["withheld"] and v["provisional_leader"] == "before"
    assert any(after.name in r and "assessment.json does not match its mix.wav" in r for r in v["reasons"])

    _bound(after, -0.5)
    base = song / "runs" / "009-base"
    shutil.copytree(before, base)
    stale = {**_bound(base, 2.0), "mix_sha256": "0" * 64}
    (base / "assessment.json").write_text(json.dumps(stale), encoding="utf-8")
    v = _compare(before, after, song / "c2", baseline=base)
    assert v["withheld"] and any(base.name in r and "does not match its mix.wav" in r for r in v["reasons"])

    _bound(base, 2.0)
    (base / "mix.wav").unlink()
    v = _compare(before, after, song / "c3", baseline=base)
    assert v["withheld"] and any(base.name in r and "mix.wav is missing" in r for r in v["reasons"])


def test_a_master_replaced_after_its_render_report_withholds(runs):
    song, before, after = runs
    data, sr = sf.read(after / "mix.wav")
    sf.write(after / "mix.wav", data * 0.5, sr, subtype="PCM_24")       # report.json now describes another file
    _bound(before, 2.0)
    _bound(after, -0.5)                                                   # re-assessed on the new master
    v = _compare(before, after, song / "c0")
    assert v["withheld"] and v["provisional_leader"] == "before"
    assert any(after.name in r and "report.json does not describe its mix.wav" in r for r in v["reasons"])


@pytest.mark.parametrize("which", ["after", "baseline"])
def test_invalid_assessment_json_is_rejected_before_any_output(runs, which):
    song, before, after = runs
    _bound(before, 2.0)
    _bound(after, -0.5)
    base = None
    if which == "baseline":
        base = song / "runs" / "009-base"
        shutil.copytree(before, base)
    bad = (after if base is None else base) / "assessment.json"
    good = bad.read_text(encoding="utf-8")
    bad.write_text('{"sections": ', encoding="utf-8")
    out = song / "cmp"
    with pytest.raises(ValueError, match=re.escape(str(bad)) + ": invalid JSON"):
        _compare(before, after, out, baseline=base)
    assert not out.exists()
    bad.write_text(json.dumps({**json.loads(good), "sections": []}), encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(str(bad)) + r": sections: expected a JSON object"):
        _compare(before, after, out, baseline=base)
    assert not out.exists()
    bad.write_text(good, encoding="utf-8")
    v = _compare(before, after, out, baseline=base)
    assert v["provisional_leader"] == "after"                             # retried in the same folder


def test_invalid_baseline_report_is_rejected_before_any_output(runs):
    song, before, after = runs
    _bound(before, 2.0)
    _bound(after, -0.5)
    base = song / "runs" / "009-base"
    shutil.copytree(before, base)
    (base / "report.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(str(base / "report.json"))):
        _compare(before, after, song / "cmp", baseline=base)
    assert not (song / "cmp").exists()


@pytest.mark.parametrize("change, where", [
    (lambda a: a.update(sections={"chorus": []}), r"sections\.chorus: expected a JSON object"),
    (lambda a: a["sections"]["chorus"]["classification"].update({"balance_db": 2.0}),
     r"sections\.chorus\.classification\.balance_db"),
    (lambda a: a.update(inputs=["x"]), r"inputs: expected a JSON object"),
    (lambda a: a.update(reference="ref"), r"reference: expected a JSON object or null"),
    (lambda a: a.update(mix_sha256="abc"), r"mix_sha256: expected a SHA-256 hex digest"),
    (lambda a: a.clear(), r"sections: expected a JSON object"),
    (lambda a: a["sections"]["chorus"]["classification"]["balance_db"].update(signed="1.0"),
     r"sections\.chorus\.classification\.balance_db\.signed: expected a finite number \(status 'within'\)"),
    (lambda a: a["sections"]["chorus"]["classification"]["balance_db"].update(status="outside", signed=None),
     r"sections\.chorus\.classification\.balance_db\.signed: expected a finite number \(status 'outside'\)"),
    (lambda a: a["sections"]["chorus"]["classification"]["balance_db"].update(status="n/a"),
     r"sections\.chorus\.classification\.balance_db\.signed: expected null \(status 'n/a'\)"),
    (lambda a: a["sections"]["chorus"]["classification"]["balance_db"].pop("status"),
     r"sections\.chorus\.classification\.balance_db\.status: expected one of within, outside, n/a"),
    (lambda a: a["sections"]["chorus"].pop("classification"),
     r"sections\.chorus\.classification: expected a JSON object"),
    (lambda a: a["sections"]["chorus"].pop("key"), r"sections\.chorus\.key: expected true or false"),
    (lambda a: a["sections"]["chorus"].pop("start_s"), r"sections\.chorus\.start_s: expected a finite number"),
    (lambda a: a["inputs"].update(original_vocal=""), r"inputs\.original_vocal: expected a SHA-256 hex digest"),
    (lambda a: a["sections"]["chorus"]["classification"]["balance_db"].update(kind=[]),
     r"sections\.chorus\.classification\.balance_db\.kind: expected a string or null"),
    (lambda a: a["sections"]["chorus"]["metrics"]["dry_balance_db"].update(cover="x"),
     r"sections\.chorus\.metrics\.dry_balance_db\.cover: expected a finite number or null"),
    (lambda a: a.update(tolerances_version="2"), r"tolerances_version: expected an integer"),
    (lambda a: a.update(algorithm=3), r"algorithm: expected a string"),
    (lambda a: a["reference"].update(sha256=1), r"reference\.sha256: expected a SHA-256 hex digest or null"),
])
def test_malformed_assessment_structure_is_named(tmp_path, change, where):
    a = _assessment(_cells(-0.5))                # chorus balance_db within (signed -0.5)
    change(a)
    path = tmp_path / "assessment.json"
    path.write_text(json.dumps(a), encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(str(path)) + ": " + where):
        _load_assessment(path)


def test_finite_means_a_float_finite_number():
    assert all(_finite(v) for v in (0, -3, 1.5, 1e308))
    assert not any(_finite(v) for v in ("1.0", True, None, float("nan"), float("inf"), 10 ** 400, [1]))


@pytest.mark.parametrize("side, name, problem, message", [
    ("before", "mix.wav", "missing", "not found"),
    ("after", "mix.wav", "garbage", "unreadable audio"),
    ("before", "config.json", "missing", "not found"),
    ("after", "report.json", "garbage", "invalid JSON"),
])
def test_missing_or_unreadable_run_files_are_named_before_any_output(runs, side, name, problem, message):
    song, before, after = runs
    _bound(before, 2.0)
    _bound(after, -0.5)
    path = (before if side == "before" else after) / name
    if problem == "missing":
        path.unlink()
    else:
        path.write_bytes(b"\xff\xfe not a file of this kind")
    out = song / "cmp"
    with pytest.raises(ValueError, match=re.escape(str(path)) + ": " + message):
        _compare(before, after, out)
    assert not out.exists()


def test_cli_exits_2_naming_a_missing_master(runs):
    song, before, after = runs
    (before / "mix.wav").unlink()
    out = song / "cli"
    done = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parents[1] / "tools" / "cover_compare.py"),
         str(before), str(after), "--output-dir", str(out), "--duration", "4"],
        capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})
    assert done.returncode == 2, done.stderr
    assert str(before / "mix.wav") in done.stderr and "Traceback" not in done.stderr
    assert not out.exists()


# ---------------------------------------------------------------- fix wave 2 (Codex re-review)

@pytest.mark.parametrize("side, change, where", [
    ("after", lambda r: r["delivery"].update(passed="yes"), r"delivery\.passed: expected true or false"),
    ("after", lambda r: r["master"].pop("limiter_max_reduction_db"),
     r"master\.limiter_max_reduction_db: expected a finite number"),
    ("before", lambda r: r["backing_chain"]["duck"].pop("mean_cut_when_active_db"),
     r"backing_chain\.duck\.mean_cut_when_active_db: expected a finite number"),
    ("before", lambda r: r["masking"]["vocal_minus_backing_db"].update(median="x"),
     r"masking\.vocal_minus_backing_db\.median: expected a finite number or null"),
    ("before", lambda r: r["masking"].update(events=[], timeline=[{"start_s": "x", "vocal_active_s": 1.0}]),
     r"missing or malformed field \(ValueError"),
    ("before", lambda r: r["masking"].pop("events"), r"events"),
])
def test_malformed_report_fields_are_named_before_any_output(runs, side, change, where):
    song, before, after = runs
    _bound(before, 2.0)
    _bound(after, -0.5)
    path = (before if side == "before" else after) / "report.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    change(report)
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(str(path)) + ": .*" + where):
        _compare(before, after, song / "cmp")
    assert not (song / "cmp").exists()


def test_the_verdict_is_computed_before_any_output(runs, monkeypatch):
    import cover_compare
    song, before, after = runs
    _bound(before, 2.0)
    _bound(after, -0.5)

    def fail(*_args, **_kwargs):
        raise ValueError("verdict failed")
    monkeypatch.setattr(cover_compare, "assessment_verdict", fail)
    with pytest.raises(ValueError, match="verdict failed"):
        _compare(before, after, song / "cmp")
    assert not (song / "cmp").exists()
    monkeypatch.undo()
    assert _compare(before, after, song / "cmp")["provisional_leader"] == "after"   # retried in place


def _edit(path, change):
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_a_report_without_its_master_hash_withholds(runs):
    song, before, after = runs
    _edit(after / "report.json", lambda r: r.pop("mix_sha256"))
    _bound(before, 2.0)
    _bound(after, -0.5)
    v = _compare(before, after, song / "c0")
    assert v["withheld"] and v["provisional_leader"] == "before"
    assert any(after.name in r and "report.json records no mix_sha256" in r for r in v["reasons"])


def test_a_run_file_changed_after_its_assessment_withholds(runs):
    song, before, after = runs
    name = "config.json"                         # report.json goes through the same loop
    _bound(before, 2.0)
    _bound(after, -0.5)
    path = after / name
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")   # same content, other bytes
    v = _compare(before, after, song / "c0")
    assert v["withheld"] and v["provisional_leader"] == "before"
    assert any(after.name in r and f"{name} changed after the assessment" in r for r in v["reasons"])
    a = json.loads((after / "assessment.json").read_text(encoding="utf-8"))
    del a["inputs"][name]
    (after / "assessment.json").write_text(json.dumps(a), encoding="utf-8")
    v = _compare(before, after, song / "c1")
    assert any(after.name in r and f"assessment.json records no digest of {name}" in r for r in v["reasons"])


def test_a_baseline_file_changed_after_its_assessment_withholds(runs):
    song, before, after = runs
    _bound(before, 2.0)
    _bound(after, -0.5)
    base = song / "runs" / "009-base"
    shutil.copytree(before, base)
    _bound(base, 2.0)
    (base / "config.json").write_text((base / "config.json").read_text(encoding="utf-8") + "\n",
                                      encoding="utf-8")
    v = _compare(before, after, song / "c0", baseline=base)
    assert v["withheld"] and any(base.name in r and "config.json changed after the assessment" in r
                                 for r in v["reasons"])
    (base / "config.json").unlink()
    v = _compare(before, after, song / "c1", baseline=base)
    assert v["withheld"] and any(base.name in r and "config.json is missing" in r for r in v["reasons"])


def _second_track(run_dir, name, group, digest):
    """Turn a one-vocal run into a two-track run on record: config.json and report.json both list
    the lead and a second track (same file path, the given recorded digest)."""
    def config(c):
        lead = {"name": "lead", "path": c["inputs"].pop("vocal"), "group": "lead", "start_s": 0.0,
                "offset_ms": 0.0, "gain_db": 0.0, "pan": 0.0, "eq": []}
        c["inputs"]["vocals"] = [lead, {**lead, "name": name, "group": group}]

    def report(r):
        lead = r["inputs"]["vocal"]
        r["inputs"] = {"vocals": {"lead": lead, name: {**lead, "sha256": digest}},
                       "backing": r["inputs"]["backing"]}
    _edit(run_dir / "config.json", config)
    _edit(run_dir / "report.json", report)


def _drop_input(run_dir, key):
    _edit(run_dir / "assessment.json", lambda a: a["inputs"].pop(key))


def test_a_replaced_double_withholds_and_a_stale_copy_is_caught_by_the_runs_report(runs):
    song, before, after = runs
    _second_track(before, "dbl", "doubles", _hex("7"))
    _second_track(after, "dbl", "doubles", _hex("8"))                     # replaced between renders
    _bound(before, 2.0)
    _bound(after, -0.5)
    v = _compare(before, after, song / "c0")
    assert v["withheld"] and "withheld: before/after: input vocal_input:dbl differs" in v["reasons"]
    _edit(after / "assessment.json", lambda a: a["inputs"].update({"vocal_input:dbl": _hex("7")}))
    v = _compare(before, after, song / "c1")                              # the old digest copied in
    assert v["withheld"] and v["provisional_leader"] == "before"
    assert any(after.name in r and "vocal_input:dbl is not the digest report.json records" in r
               for r in v["reasons"])
    for run_dir in (before, after):
        _bound(run_dir, 2.0 if run_dir == before else -0.5)
        _drop_input(run_dir, "vocal_input:dbl")
    v = _compare(before, after, song / "c2")
    assert v["withheld"]
    for run_dir in (before, after):
        assert any(run_dir.name in r and "assessment.json has no digest of vocal track 'dbl'" in r
                   for r in v["reasons"])


def test_a_lead_take_missing_from_both_assessments_withholds(runs):
    song, before, after = runs
    _second_track(before, "lead2", "lead", _hex("7"))
    _second_track(after, "lead2", "lead", _hex("8"))
    for run_dir, signed in ((before, 2.0), (after, -0.5)):
        _bound(run_dir, signed)
        _drop_input(run_dir, "lead_input:lead2")                          # one lead digest still left
    v = _compare(before, after, song / "c0")
    assert v["withheld"] and v["provisional_leader"] == "before"
    assert any(after.name in r and "assessment.json has no digest of lead track 'lead2'" in r
               for r in v["reasons"])


# ---------------------------------------------------------------- fix wave 3 (Codex review of wave 2)

def test_assessments_with_different_classification_cells_withhold():
    before = _assessment({"chorus": {"balance_db": 2.0}, "verse": {"balance_db": 0.0, "masking_msr/p90": 0.0}})
    after = _assessment({"chorus": {"balance_db": -0.5}, "verse": {"balance_db": 0.0}})   # a guard cell dropped
    v = _verdict(before, after)
    assert v["withheld"] and v["provisional_leader"] == "before"
    assert "withheld: before/after: classification cells differ (only in before: masking_msr/verse/p90)" \
        in v["reasons"]
    v = _verdict(after, after, baseline=before)
    assert "withheld: baseline/after: classification cells differ (only in baseline: masking_msr/verse/p90)" \
        in v["reasons"]


def test_a_scored_cell_without_its_value_is_an_input_error_not_a_hidden_veto(runs):
    song, before, after = runs
    _bound(before, 2.0, key=("chorus", "verse"))
    a = _bound(after, -0.5, key=("chorus", "verse"))
    a["sections"]["verse"]["classification"]["balance_db"] = {"status": "outside", "distance": 5.0,
                                                              "kind": None, "signed": None}
    (after / "assessment.json").write_text(json.dumps(a), encoding="utf-8")
    with pytest.raises(ValueError, match=r"sections\.verse\.classification\.balance_db\.signed: "
                                         r"expected a finite number \(status 'outside'\)"):
        _compare(before, after, song / "c0")
    assert not (song / "c0").exists()
    a["sections"]["verse"]["classification"]["balance_db"]["signed"] = 5.0
    (after / "assessment.json").write_text(json.dumps(a), encoding="utf-8")
    v = _compare(before, after, song / "c0")
    assert v["target"]["achieved"] and v["provisional_leader"] == "before"
    assert "key section verse: balance_db/verse left tolerance" in v["vetoes"]


@pytest.mark.parametrize("which, change, where", [
    ("after", lambda c: c.update(inputs=["x"]), r"inputs: expected a JSON object"),
    ("after", lambda c: c["inputs"].update(vocal=3), r"inputs\.vocal: expected a string"),
    ("after", lambda c: c["inputs"].update(vocals=[{"path": "v.wav", "group": "lead"}]),
     r"inputs\.vocals\[0\]\.name: expected a string"),
    ("after", lambda c: c["inputs"].update(vocals=[{"name": "v", "path": "v.wav", "group": 3}]),
     r"inputs\.vocals\[0\]\.group: expected a string"),
    ("after", lambda c: c["inputs"].update(vocals={"v": {}}), r"inputs\.vocals: expected a list"),
    ("after", lambda c: c["inputs"].update(backing=None), r"inputs\.backing: expected a string"),
    ("baseline", lambda c: c.update(inputs=["x"]), r"inputs: expected a JSON object"),
])
def test_malformed_config_fields_are_named_before_any_output(runs, which, change, where):
    song, before, after = runs
    _bound(before, 2.0)
    _bound(after, -0.5)
    base = None
    if which == "baseline":
        base = song / "runs" / "009-base"
        shutil.copytree(before, base)
    path = (after if base is None else base) / "config.json"
    _edit(path, change)
    with pytest.raises(ValueError, match=re.escape(str(path)) + ": " + where):
        _compare(before, after, song / "cmp", baseline=base)
    assert not (song / "cmp").exists()


def test_an_invalid_excerpt_start_leaves_no_output_folder(runs):
    tmp_path, before, after = runs
    with pytest.raises(ValueError):
        compare_runs(before, after, tmp_path / "neg", start_s=-1.0, duration_s=4.0)
    assert not (tmp_path / "neg").exists()


def test_an_integer_past_the_digit_limit_names_the_file(tmp_path):
    from cover_compare import _json_object
    path = tmp_path / "assessment.json"
    path.write_text('{"a": ' + "1" * 5000 + "}", encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(str(path)) + ": invalid JSON"):
        _json_object(path)
