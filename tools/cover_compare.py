"""Compare two cover_mix runs before keeping or reverting a change.

Writes compare.json / compare.txt with (1) exactly which settings changed,
(2) before/after deltas of the key measurements and (3) matched-loudness
excerpts of both masters (via prepare_audition) for a listening A/B. Without
--start the excerpt begins 1 s before the earlier run's worst masking event,
or at its longest vocal-active window when nothing was flagged.

When the runs have an assessment.json (tools/cover_assess.py) compare.json also
carries a verdict: the provisional leader by the assessment cells (the --target
cell was outside its tolerance and improves by at least its minimum change,
whether or not it ends within; a smaller crossing is measurement noise and a
report-only metric cannot be a target; no veto, cumulative limits against
--baseline, default the earlier run). It is withheld (leader "before") when the
assessments are incompatible (algorithm, tolerances, reference manifest, section
map, or the digests of the original's stems or of the cover's raw inputs, lead
take(s), other vocal tracks and MR, differ or are unverifiable; the original's
stems recorded on neither side are unverifiable once a cell is scored against
an original), an assessment does not describe its own run as it stands (its
mix.wav, report.json's master hash, or the config.json and report.json it
recorded, or a vocal track outside the lead group without its digest), a
changed setting is not covered by --declared-settings or is not a lever of the
target metric, or delivery failed. An assessment's digests must be SHA-256 hex,
and each configured cover input (every lead take, every other vocal track, the
MR) must carry the digest its run's report.json recorded. When only one run has
an assessment.json the verdict block is withheld as well: leader "before",
every cumulative row skipped. The assessments (cells, sections, digests), the
configs' inputs and the report fields the verdict and the measurement table use
are checked first: a malformed one is an input error naming the file and field
(exit 2). The verdict is computed and the excerpt checked before any output is
written, so a fixed input can be retried into the same folder. A measurement,
never an approval.

The decision stays "pending": measurements describe the change, listening
decides it. To revert, copy the earlier run's config.json back over the
working config (input paths in it are relative to the working config).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
from pathlib import Path

import soundfile as sf

from prepare_audition import prepare_audition


def _flatten(value, prefix=""):
    if isinstance(value, dict):
        out = {}
        for key, sub in value.items():
            out.update(_flatten(sub, f"{prefix}.{key}" if prefix else key))
        return out
    return {prefix: value}


ORDER_KEY = "(order)"                                 # cannot be a track name


def _config_fields(path: Path, config: dict) -> None:
    """The inputs fields the comparison reads from a resolved config, checked with their types.
    A ValueError names the file, the field and the track index."""
    def fail(where: str, expected: str) -> None:
        raise ValueError(f"{path}: {where}: expected {expected}")

    inputs = config.get("inputs")
    if not isinstance(inputs, dict):
        fail("inputs", "a JSON object")
    if "vocals" in inputs:
        if not isinstance(inputs["vocals"], list):
            fail("inputs.vocals", "a list")
        for i, track in enumerate(inputs["vocals"]):
            where = f"inputs.vocals[{i}]"
            if not isinstance(track, dict):
                fail(where, "a JSON object")
            for key in ("name", "path"):
                if not isinstance(track.get(key), str):
                    fail(f"{where}.{key}", "a string")
            if not isinstance(track.get("group", "lead"), str):
                fail(f"{where}.group", "a string")
    elif not isinstance(inputs.get("vocal"), str):
        fail("inputs.vocal", "a string")
    if not isinstance(inputs.get("backing"), str):
        fail("inputs.backing", "a string")


def _comparable(config: dict) -> dict:
    """inputs.vocals keyed by track name, so one track's change reads as one path."""
    out = copy.deepcopy(config)
    vocals = out.get("inputs", {}).get("vocals")
    if isinstance(vocals, list):
        out["inputs"]["vocals"] = {ORDER_KEY: [t["name"] for t in vocals],
                                   **{t["name"]: {k: v for k, v in t.items() if k != "name"}
                                      for t in vocals}}
    return out


def _changed(before: dict, after: dict) -> dict:
    """Changed leaves; an added, removed or null<->on object is reported once, whole."""
    a, b = _flatten(before), _flatten(after)
    changed = {}
    for key in sorted(set(a) | set(b)):
        if key in a and key in b:
            if a[key] != b[key]:
                changed[key] = [a[key], b[key]]
            continue
        parts = key.split(".")
        for i in range(1, len(parts) + 1):
            path = ".".join(parts[:i])
            x, y = _get(before, path), _get(after, path)
            if not (isinstance(x, dict) and isinstance(y, dict)):
                changed[path] = [x, y]
                break
    return changed


def _get(config: dict, dotted: str):
    node = config
    for part in dotted.split("."):
        if not isinstance(node, dict):
            return None
        node = node.get(part)
    return node


def _metrics(report: dict) -> dict:
    checks = report["delivery"]["checks"]
    rider = report["vocal_chain"].get("rider") or {}
    duck = report["backing_chain"].get("duck") or {}
    fields = {
        "vocal_minus_backing_median_db": ("masking.vocal_minus_backing_db.median",
                                          report["masking"]["vocal_minus_backing_db"]["median"]),
        "masking_event_count": ("masking.event_count", report["masking"]["event_count"]),
        "integrated_lufs": ("delivery.checks.integrated_lufs.value", checks["integrated_lufs"]["value"]),
        "true_peak_dbtp": ("delivery.checks.true_peak_dbtp.value", checks["true_peak_dbtp"]["value"]),
        "limiter_max_reduction_db": ("master.limiter_max_reduction_db",
                                     report["master"]["limiter_max_reduction_db"]),
        "rider_spread_after_db": ("vocal_chain.rider.spread_after_db", rider.get("spread_after_db")),
        "duck_mean_cut_when_active_db": ("backing_chain.duck.mean_cut_when_active_db",
                                         duck.get("mean_cut_when_active_db")),
        "vocal_masking_event_count": ("vocal_masking.event_count",
                                      (report.get("vocal_masking") or {}).get("event_count")),
    }
    for where, value in fields.values():
        if value is not None and not _finite(value):
            raise ValueError(f"{where}: expected a finite number or null, got {value!r}")
    return {key: value for key, (_, value) in fields.items()}


def _excerpt(report: dict, start_s, duration_s: float, length_s: float) -> dict:
    if start_s is not None:
        return {"start_s": float(start_s), "duration_s": duration_s, "reason": "requested"}
    events = report["masking"]["events"]
    if events:
        e = events[0]
        start = max(0.0, e["start_s"] - 1.0)
        reason = (f"worst masking event in the earlier run: {e['start_s']:.1f}-{e['end_s']:.1f} s, "
                  f"{e['band_low_hz']:.0f}-{e['band_high_hz']:.0f} Hz")
    else:
        windows = [w for w in report["masking"]["timeline"] if w["vocal_active_s"]]
        best = max(windows, key=lambda w: w["vocal_active_s"]) if windows else {"start_s": 0.0}
        start = float(best["start_s"])
        reason = "longest vocal-active window (no masking events in the earlier run)"
    start = round(max(0.0, min(start, length_s - duration_s)), 3)
    return {"start_s": start, "duration_s": duration_s, "reason": reason}


def compare_runs(before: Path, after: Path, output_dir: Path, *, start_s: float | None = None,
                 duration_s: float = 15.0, hypothesis: str | None = None, target: str | None = None,
                 baseline: Path | None = None, declared_settings: list[str] | None = None) -> dict:
    before, after = Path(before), Path(after)
    if target:
        _parse_target(target)
    if baseline is not None and not Path(baseline).is_dir():
        raise ValueError(f"baseline: {baseline} is not a run folder")
    # Everything is read, checked and computed (the verdict included) before the first output,
    # so a corrected file can be retried into the same output folder.
    report_paths = [d / "report.json" for d in (before, after)]
    reports = [_json_object(path) for path in report_paths]
    configs = [_json_object(d / "config.json") for d in (before, after)]
    for d, config in zip((before, after), configs):
        _config_fields(d / "config.json", config)
    length_s = min(_mix_seconds(d / "mix.wav") for d in (before, after))
    assessments = [_load_assessment(d / "assessment.json") for d in (before, after)]
    base = base_report = base_config = None
    binding: list[str] = []
    if any(assessments):
        for path, report in zip(report_paths, reports):
            _report_fields(path, report, run=True)
    if any(assessments) and baseline is not None:
        baseline = Path(baseline)
        base = _load_assessment(baseline / "assessment.json")
        base_report = _optional_json(baseline / "report.json")
        if base_report is not None:
            _report_fields(baseline / "report.json", base_report, run=False)
        base_config = _optional_json(baseline / "config.json")
        if base_config is not None:
            _config_fields(baseline / "config.json", base_config)
    if all(assessments):
        digests: dict = {}
        binding = (_binding(before, assessments[0], reports[0], configs[0], "before", digests)
                   + _binding(after, assessments[1], reports[1], configs[1], "after", digests))
        if base is not None:
            binding += _binding(baseline, base, base_report, base_config, "baseline", digests)
    if duration_s > length_s:
        duration_s = float(length_s)
    m_before, m_after = (_from_report(path, _metrics, report) for path, report in zip(report_paths, reports))
    metrics = {}
    for key in m_before:
        b, a = m_before[key], m_after[key]
        delta = round(a - b, 2) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None
        metrics[key] = {"before": b, "after": a, "delta": delta}
    excerpt = _from_report(report_paths[0], _excerpt, reports[0], start_s, duration_s, length_s)
    changed = _changed(_comparable(configs[0]), _comparable(configs[1]))
    verdict = None
    if any(assessments):
        verdict = assessment_verdict(
            assessments[0], assessments[1], target=target, baseline=base, declared=declared_settings,
            changed=changed, after_delivery_passed=reports[1]["delivery"]["passed"],
            reports={"before": reports[0], "after": reports[1], "baseline": base_report},
            baseline_given=baseline is not None, binding=binding)
    # prepare_audition checks the excerpt before it creates output_dir/audition (and output_dir).
    audition = prepare_audition(before / "mix.wav", after / "mix.wav", output_dir / "audition",
                                start=excerpt["start_s"], duration=excerpt["duration_s"])
    result = {"before_run": str(before), "after_run": str(after), "changed_settings": changed,
              "metrics": metrics, "excerpt": excerpt, "audition": audition,
              "hypothesis": hypothesis, "decision": "pending", "listening_review": "pending"}
    if verdict is not None:
        result["assessment"] = verdict
    (output_dir / "compare.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (output_dir / "compare.txt").write_text(_text(result), encoding="utf-8")
    return result


def _text(result: dict) -> str:
    lines = [f"{Path(result['before_run']).name} -> {Path(result['after_run']).name}",
             f"Hypothesis: {result['hypothesis'] or '(not stated)'}",
             "Changed settings:"]
    lines += [f"  {k}: {v[0]} -> {v[1]}" for k, v in result["changed_settings"].items()] or ["  (none)"]
    lines.append("Measurements (before -> after):")
    for key, m in result["metrics"].items():
        d = "" if m["delta"] is None else f"  ({m['delta']:+})"
        lines.append(f"  {key}: {m['before']} -> {m['after']}{d}")
    e = result["excerpt"]
    lines.append(f"Matched-loudness A/B: {e['start_s']} s for {e['duration_s']} s ({e['reason']})")
    if result.get("assessment"):
        lines += _verdict_text(result["assessment"])
    lines.append("Decision: pending listening review")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ assessment verdict

CUM_DRY_BALANCE_DROP_DB = 1.5
CUM_DUCK_CUT_RISE_DB = 1.5
CUM_LIMITER_RISE_DB = 1.0
# Wet contribution = balance_db - dry_balance_db (vocal_post_fader vs stems/lead.wav, same frames).
# Calibrated on one song with a single lead vocal (신호등, stem-built variants, no listening,
# 2026-12-09; docs/knowledge/assessment.md): doubling the wet raised it 0.48-0.64 dB per section, under the
# balance Δmin, so it has its own limit: 2 x max(section-shift noise 0.135, largest rise from a
# variant that left the sends alone, compression's 0.12) = 0.27, rounded up to 0.3.
# Multi-group caveat: with several vocal groups vocal_post_fader also holds the other groups, so
# they count as wet and a lead-only change (fader, EQ, a rider they do not follow) moves this
# value; the limit is not calibrated for that case.
CUM_WET_RISE_DB = 0.3
OVER_KINDS = ("over_processed", "over_deessed", "harsh")
_EPS = 1e-9


def _cells(assessment: dict) -> dict[tuple[str, str], dict]:
    """{(section, cell id): classification cell} of one assessment."""
    return {(name, cid): cell for name, sec in (assessment.get("sections") or {}).items()
            for cid, cell in (sec.get("classification") or {}).items()}


def _cell_id(section: str, cid: str) -> str:
    metric, _, suffix = cid.partition("/")
    return f"{metric}/{section}" + (f"/{suffix}" if suffix else "")


def _parse_target(target: str) -> tuple[str, str]:
    """'metric/section[/suffix]' -> (section, classification cell id)."""
    parts = target.split("/")
    if len(parts) not in (2, 3) or not all(parts):
        raise ValueError(f"target {target!r}: expected metric/section or metric/section/suffix")
    return parts[1], parts[0] + (f"/{parts[2]}" if len(parts) == 3 else "")


def _am():
    """_assess_metrics, imported on first use so a compare without assessments never loads it."""
    import _assess_metrics
    return _assess_metrics


def _dmin(cid: str) -> float | None:
    return _am().TOLERANCES.get(cid.partition("/")[0], (None, None))[0]


def _measured(cell: dict | None) -> bool:
    return bool(cell) and cell.get("status") in ("within", "outside") and cell.get("signed") is not None


def _section_map(assessment: dict) -> dict:
    return {n: (s.get("start_s"), s.get("end_s"), bool(s.get("key")))
            for n, s in (assessment.get("sections") or {}).items()}


ORIGINAL_INPUTS = ("original_vocal", "original_backing")
BACKING_INPUT = "backing_input"
LEAD_INPUT_PREFIX = "lead_input:"
VOCAL_INPUT_PREFIX = "vocal_input:"                    # the other vocal groups' tracks
CELL_STATUSES = ("within", "outside", "n/a")


def _scored(assessment: dict) -> bool:
    """Whether any classification cell was measured: only an original makes a cell measurable."""
    return any(_measured(cell) for cell in _cells(assessment).values())


def _input_identity(a: dict, b: dict, label: str) -> list[str]:
    """The input digests two assessments must share: the original's stems and the cover's raw
    inputs (lead take(s), the other vocal tracks, MR).

    Render outputs (mix, stems) and config / report digests differ between runs by design
    and are not compared. A digest recorded on one side only is unverifiable and withholds;
    so does a cover input (lead take, MR) recorded on neither side. Neither side having the
    original's stems is consistent only for cover-only assessments: once a cell is scored
    against an original, its stems must be identified on both sides.
    """
    first, second = label.split("/")
    ia, ib = a.get("inputs") or {}, b.get("inputs") or {}
    leads = sorted({k for k in (*ia, *ib) if k.startswith(LEAD_INPUT_PREFIX)})
    others = sorted({k for k in (*ia, *ib) if k.startswith(VOCAL_INPUT_PREFIX)})
    scored = _scored(a) or _scored(b)
    reasons = []
    if not leads:
        reasons.append(f"{label}: input {LEAD_INPUT_PREFIX}* unverifiable "
                       "(no lead input digest in either assessment)")
    for key in (*ORIGINAL_INPUTS, *leads, *others, BACKING_INPUT):
        x, y = ia.get(key), ib.get(key)
        if x is None and y is None and key in ORIGINAL_INPUTS:
            if scored:
                reasons.append(f"{label}: input {key} unverifiable (no digest in either assessment, "
                               "although cells are scored against an original)")
            continue
        if x is None or y is None:
            where = ("either assessment" if x is None and y is None
                     else f"the {first if x is None else second} assessment")
            reasons.append(f"{label}: input {key} unverifiable (no digest in {where})")
        elif x != y:
            reasons.append(f"{label}: input {key} differs")
    return reasons


def _incompatible(a: dict, b: dict, label: str) -> list[str]:
    reasons = []
    for field in ("algorithm", "tolerances_version"):
        if a.get(field) != b.get(field):
            reasons.append(f"{label}: {field} differs ({a.get(field)!r} vs {b.get(field)!r})")
    if (a.get("reference") or {}).get("sha256") != (b.get("reference") or {}).get("sha256"):
        reasons.append(f"{label}: reference.sha256 differs")
    if _section_map(a) != _section_map(b):
        reasons.append(f"{label}: section maps differ")
    # One algorithm emits the same cells for every run: a missing cell is damage, and dropping a
    # guard cell must not drop its veto.
    ca, cb = set(_cells(a)), set(_cells(b))
    if ca != cb:
        first, second = label.split("/")
        parts = [f"only in {side}: " + ", ".join(sorted(_cell_id(*k) for k in keys))
                 for side, keys in ((first, ca - cb), (second, cb - ca)) if keys]
        reasons.append(f"{label}: classification cells differ ({'; '.join(parts)})")
    return reasons + _input_identity(a, b, label)


def _declared(path: str, declared: list[str]) -> bool:
    return any(path == d or path.startswith(d + ".") for d in declared)


def _cover_values(assessment: dict, metric: str) -> dict[str, float]:
    """{section: cover value} of one metric where the assessment has it."""
    out = {}
    for name, sec in (assessment.get("sections") or {}).items():
        value = ((sec.get("metrics") or {}).get(metric) or {}).get("cover")
        if isinstance(value, (int, float)):
            out[name] = float(value)
    return out


def _report_values(report: dict | None) -> tuple[float, float | None, float | None]:
    report = report or {}
    duck = (report.get("backing_chain") or {}).get("duck") or {}
    master = report.get("master") or {}
    # A bypassed duck (no duck record) cuts nothing; an active duck's reading is required
    # (_report_fields), so a missing one never reads as zero.
    return (float(duck["mean_cut_when_active_db"]) if duck else 0.0,
            master.get("limiter_max_reduction_db"), master.get("limited_fraction_over_1db"))


def _rows(base: dict[str, float], after: dict[str, float], limit: float, *, drop: bool = False) -> dict:
    """Per-section rows; tripped when the unrounded after-baseline change reaches the limit."""
    rows = {}
    for name in sorted(set(base) & set(after)):
        delta = after[name] - base[name]
        rows[name] = {"baseline": base[name], "after": after[name], "delta": round(delta, 3),
                      "tripped": (-delta if drop else delta) >= limit - _EPS}
    return rows


def _skipped(reason: str) -> dict:
    return {"skipped": reason, "tripped": False}


CUMULATIVE_ROWS = ("dry_balance_db", "wet_contribution_db", "duck_mean_cut_db",
                   "limiter_max_reduction_db", "limited_fraction_over_1db", "mix_clarity_l2pm")


def _cumulative(base: dict, after: dict, base_report: dict | None, after_report: dict | None) -> dict:
    out: dict = {}
    dry_b, dry_a = _cover_values(base, "dry_balance_db"), _cover_values(after, "dry_balance_db")
    rows = _rows(dry_b, dry_a, CUM_DRY_BALANCE_DROP_DB, drop=True)
    if rows:
        out["dry_balance_db"] = {"limit": CUM_DRY_BALANCE_DROP_DB, "sections": rows,
                                 "tripped": any(r["tripped"] for r in rows.values())}
    else:
        out["dry_balance_db"] = _skipped("no section has dry_balance_db on both runs")
    # What the sends add: balance (whole vocal) minus the dry lead, same frames.
    limit = CUM_WET_RISE_DB
    wet = []
    for side, dry in ((base, dry_b), (after, dry_a)):
        bal = _cover_values(side, "balance_db")
        wet.append({n: bal[n] - dry[n] for n in set(bal) & set(dry)})
    rows = _rows(wet[0], wet[1], limit)
    out["wet_contribution_db"] = ({"limit": limit, "sections": rows,
                                   "tripped": any(r["tripped"] for r in rows.values())}
                                  if rows else _skipped("no section has balance_db and dry_balance_db"))
    (b_duck, b_lim, b_frac), (a_duck, a_lim, a_frac) = (_report_values(base_report),
                                                         _report_values(after_report))
    out["duck_mean_cut_db"] = {"baseline": b_duck, "after": a_duck, "delta": round(a_duck - b_duck, 3),
                               "limit": CUM_DUCK_CUT_RISE_DB,
                               "tripped": a_duck - b_duck >= CUM_DUCK_CUT_RISE_DB - _EPS}
    if isinstance(b_lim, (int, float)) and isinstance(a_lim, (int, float)):
        out["limiter_max_reduction_db"] = {"baseline": b_lim, "after": a_lim,
                                           "delta": round(a_lim - b_lim, 3),
                                           "limit": CUM_LIMITER_RISE_DB,
                                           "tripped": a_lim - b_lim >= CUM_LIMITER_RISE_DB - _EPS}
    else:
        out["limiter_max_reduction_db"] = _skipped("not in report")
    if isinstance(b_frac, (int, float)) and isinstance(a_frac, (int, float)):
        out["limited_fraction_over_1db"] = {"baseline": b_frac, "after": a_frac,
                                            "delta": round(a_frac - b_frac, 4), "tripped": False,
                                            "note": "report-only: no limit in the spec"}
    else:
        out["limited_fraction_over_1db"] = _skipped("not in report")
    out["mix_clarity_l2pm"] = _skipped("report-only (no tolerance yet)")
    return out


def assessment_verdict(before: dict | None, after: dict | None, *, target: str | None,
                       baseline: dict | None, declared: list[str] | None, changed: dict,
                       after_delivery_passed: bool, reports: dict, baseline_given: bool = False,
                       binding: list[str] | None = None) -> dict:
    """Which run leads provisionally, by the assessment cells. Never an approval.

    binding: the caller's reasons why an assessment does not belong to its run's mix.wav
    (compare_runs checks the files); any reason withholds like an incompatible pair.
    """
    am = _am()
    declared = list(declared or [])
    reasons: list[str] = []
    result = {"provisional_leader": "before", "withheld": False, "reasons": reasons, "target": None,
              "improved": [], "regressed": [], "changed": [], "left_tolerance": [], "vetoes": [],
              "cumulative": {}, "decision": "pending", "listening_review": "pending"}
    if not before or not after:
        reasons.append("withheld: an assessment is missing")
        result["withheld"] = True
        result["cumulative"] = {k: _skipped("an assessment is missing") for k in CUMULATIVE_ROWS}
        return result
    if baseline is None and not baseline_given:
        reasons.append("no baseline given; cumulative limits measured against before")
    use_baseline = baseline is not None
    base = baseline if use_baseline else before
    base_report = reports.get("baseline") if use_baseline else reports.get("before")
    withhold = _incompatible(before, after, "before/after")
    if use_baseline:
        withhold += _incompatible(baseline, after, "baseline/after")
    withhold += list(binding or [])
    for version in sorted({before.get("tolerances_version"), after.get("tolerances_version")}, key=str):
        if version != am.TOLERANCES_VERSION:
            withhold.append(f"tolerances_version {version} differs from the current "
                            f"{am.TOLERANCES_VERSION}; re-assess")
    if baseline_given and not use_baseline:
        withhold.append("baseline has no assessment.json")
    elif use_baseline and not base_report:
        withhold.append("baseline has no report.json")
    mismatch = bool(withhold)
    withhold += [f"changed setting {p} has no declared prefix"
                 for p in sorted(changed) if not _declared(p, declared)]
    target_metric = target.split("/")[0] if target else None
    if target_metric:
        levers = am.LEVERS.get(target_metric, [])
        withhold += [f"changed setting {p} is not a lever of {target_metric}"
                     for p in sorted(changed) if not _declared(p, levers)]
    if not after_delivery_passed:
        withhold.append("after-delivery check failed")
    if mismatch:
        result["withheld"] = True
        reasons += [f"withheld: {r}" for r in dict.fromkeys(withhold)]
        result["cumulative"] = {k: _skipped("assessments incompatible") for k in CUMULATIVE_ROWS}
        return result

    cumulative = _cumulative(base, after, base_report, reports.get("after"))
    if "skipped" in cumulative["dry_balance_db"]:
        withhold.append("dry-lead guard not evaluated (re-render the baseline with stems/lead.wav)")
    result["withheld"] = bool(withhold)
    reasons += [f"withheld: {r}" for r in dict.fromkeys(withhold)]

    b_cells, a_cells = _cells(before), _cells(after)
    base_cells = _cells(base)
    improved, regressed, moved, left, vetoes = [], [], [], [], []
    keys = {n for n, s in after["sections"].items() if s.get("key")}
    for (section, cid), b in sorted(b_cells.items()):
        a = a_cells.get((section, cid))
        dmin = _dmin(cid)
        if dmin is None or not _measured(b) or not _measured(a):
            continue
        name = _cell_id(section, cid)
        rise = a["signed"] - b["signed"]
        if rise <= -dmin + _EPS:
            improved.append(name)
        elif rise >= dmin - _EPS:
            regressed.append(name)
        elif b["status"] == "within" and a["status"] == "outside":
            left.append(name)
        elif abs(rise) > _EPS and a["status"] == b["status"] == "within":
            moved.append(name)
        if section in keys and b["status"] == "within" and a["status"] == "outside":
            vetoes.append(f"key section {section}: {name} left tolerance")
        if rise >= 2 * dmin - _EPS:
            vetoes.append(f"{name} got worse by {rise:.2f} (>= 2 x {dmin})")
    if use_baseline and baseline != before:
        # Over the cells the baseline and after both measured, whether or not before did: a cell
        # the leader could not measure must not hide a regression against the baseline. A
        # baseline that is the before run adds nothing to the lines above.
        for (section, cid), a in sorted(a_cells.items()):
            c, dmin = base_cells.get((section, cid)), _dmin(cid)
            if dmin is None or not _measured(a) or not _measured(c):
                continue
            rise = a["signed"] - c["signed"]
            if rise >= 2 * dmin - _EPS:
                vetoes.append(f"cumulative: {_cell_id(section, cid)} got worse by {rise:.2f} "
                              f"against the baseline (>= 2 x {dmin})")
    for (section, cid), a in sorted(a_cells.items()):
        b = b_cells.get((section, cid)) or {}
        if a.get("status") == "outside" and a.get("kind") in OVER_KINDS and not (
                b.get("status") == "outside" and b.get("kind") == a["kind"]):
            vetoes.append(f"new {a['kind']} at {_cell_id(section, cid)}")
    labels = {"dry_balance_db": "dry-lead balance dropped", "wet_contribution_db": "wet contribution rose",
              "duck_mean_cut_db": "duck mean cut rose", "limiter_max_reduction_db": "limiter max reduction rose"}
    vetoes += [f"cumulative: {text} past the limit against the baseline"
               for key, text in labels.items() if cumulative[key].get("tripped")]
    vetoes = list(dict.fromkeys(vetoes))

    achieved, target_info = False, None
    if target:
        section, cid = _parse_target(target)
        b, a = b_cells.get((section, cid)), a_cells.get((section, cid))
        dmin = _dmin(cid)
        if b is None and a is None:
            reasons.append(f"target cell {target} not found")
        elif dmin is None:
            reasons.append(f"target {target} has no tolerance (report only)")
        elif _measured(b) and _measured(a):
            if b["status"] != "outside":
                reasons.append(f"target {target} was already within tolerance")
            else:
                # Only a change of at least the minimum change counts, also when it ends within
                # tolerance: a smaller crossing is within measurement noise.
                achieved = b["signed"] - a["signed"] >= dmin - _EPS
                if not achieved and a["status"] == "within":
                    reasons.append(f"target {target} entered tolerance by less than its minimum change "
                                   f"({dmin}): within measurement noise, not counted")
                elif not achieved:
                    reasons.append(f"target {target} not achieved")
        else:
            reasons.append(f"target {target} not achieved (cell not measurable on both runs)")
        target_info = {"id": target, "before": b, "after": a, "achieved": achieved}
    else:
        reasons.append("no target")
    reasons += vetoes
    leads = achieved and not vetoes and not result["withheld"]
    result.update(provisional_leader="after" if leads else "before", target=target_info,
                  improved=sorted(improved), regressed=sorted(regressed), changed=sorted(moved),
                  left_tolerance=sorted(left), vetoes=vetoes, cumulative=cumulative)
    return result


def _verdict_text(v: dict) -> list[str]:
    lines = ["Assessment verdict (provisional; measurements only, listening pending):",
             f"  provisional leader: {v['provisional_leader']}" + ("  (withheld)" if v["withheld"] else "")]
    t = v.get("target")
    if t:
        b, a = t["before"] or {}, t["after"] or {}
        lines.append(f"  target {t['id']}: signed {b.get('signed')} ({b.get('status')}) -> "
                     f"{a.get('signed')} ({a.get('status')}), achieved: {t['achieved']}")
    lines += [f"  reason: {r}" for r in v["reasons"]]
    lines += [f"  {key}: {', '.join(v[key])}" for key in
              ("improved", "regressed", "changed", "left_tolerance") if v.get(key)]
    return lines


def _json_object(path: Path) -> dict:
    """A JSON object read as UTF-8; a missing file, a syntax error or another type is a ValueError
    naming the file."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"{path}: not found") from None
    except OSError as exc:
        raise ValueError(f"{path}: cannot be read ({exc.strerror or exc})") from None
    except ValueError as exc:      # syntax, encoding, a duplicate key, an integer past Python's digit limit
        raise ValueError(f"{path}: invalid JSON ({exc})") from None
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return data


SHA256_HEX = re.compile(r"[0-9a-f]{64}")


def _finite(value) -> bool:
    """A JSON number that is a finite float; an integer too large for a float is not."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _digest(value) -> bool:
    return isinstance(value, str) and SHA256_HEX.fullmatch(value) is not None


def _load_assessment(path: Path) -> dict | None:
    """assessment.json checked for every field the verdict reads, with its type; None when the
    file is absent. A ValueError names the file and the field."""
    if not path.exists():
        return None
    data = _json_object(path)

    def fail(where: str, expected: str) -> None:
        raise ValueError(f"{path}: {where}: expected {expected}")

    def need_object(value, where: str, null: bool = False) -> None:
        if not (isinstance(value, dict) or (null and value is None)):
            fail(where, "a JSON object" + (" or null" if null else ""))

    def need_number(record: dict, key: str, where: str, null: bool = True) -> None:
        value = record.get(key)
        if not (_finite(value) or (null and value is None)):
            fail(f"{where}.{key}", "a finite number" + (" or null" if null else ""))

    def need_text(record: dict, key: str, where: str, null: bool = True) -> None:
        if key in record and not (isinstance(record[key], str) or (null and record[key] is None)):
            fail(f"{where}.{key}" if where else key, "a string" + (" or null" if null else ""))

    need_text(data, "algorithm", "", null=False)
    if "tolerances_version" in data and (isinstance(data["tolerances_version"], bool)
                                         or not isinstance(data["tolerances_version"], int)):
        fail("tolerances_version", "an integer")
    need_object(data.get("sections"), "sections")
    for name, section in data["sections"].items():
        where = f"sections.{name}"
        need_object(section, where)
        for key in ("start_s", "end_s"):
            need_number(section, key, where, null=False)
        if not isinstance(section.get("key"), bool):
            fail(f"{where}.key", "true or false")
        for part in ("classification", "metrics"):
            need_object(section.get(part), f"{where}.{part}")
            for cid, cell in section[part].items():
                at = f"{where}.{part}.{cid}"
                need_object(cell, at)
                if part == "metrics":
                    need_number(cell, "cover", at)
                    continue
                # The producer's cell: within/outside carry a finite signed value, n/a a null one.
                status = cell.get("status")
                if status not in CELL_STATUSES:
                    fail(f"{at}.status", "one of " + ", ".join(CELL_STATUSES))
                if status == "n/a":
                    if cell.get("signed") is not None:
                        fail(f"{at}.signed", "null (status 'n/a')")
                elif not _finite(cell.get("signed")):
                    fail(f"{at}.signed", f"a finite number (status {status!r})")
                need_text(cell, "kind", at)
    if "inputs" in data:
        need_object(data["inputs"], "inputs")
        for key, value in data["inputs"].items():
            if not _digest(value):
                fail(f"inputs.{key}", "a SHA-256 hex digest")
    if "reference" in data:
        need_object(data["reference"], "reference", null=True)
        sha = (data["reference"] or {}).get("sha256")
        if sha is not None and not _digest(sha):
            fail("reference.sha256", "a SHA-256 hex digest or null")
    if "mix_sha256" in data and not _digest(data["mix_sha256"]):
        fail("mix_sha256", "a SHA-256 hex digest")
    return data


def _optional_json(path: Path) -> dict | None:
    """A JSON object, or None when the file does not exist (a baseline's missing record)."""
    return _json_object(path) if path.exists() else None


def _report_fields(path: Path, report: dict, *, run: bool) -> None:
    """The report.json fields the verdict reads, checked with their types; run=False for the
    baseline, whose report only feeds the cumulative rows. A ValueError names file and field."""
    def fail(where: str, expected: str) -> None:
        raise ValueError(f"{path}: {where}: expected {expected}")

    def need_object(value, where: str) -> dict:
        if value is not None and not isinstance(value, dict):
            fail(where, "a JSON object or null")
        return value or {}

    def need_number(record: dict, key: str, where: str) -> None:
        if not _finite(record.get(key)):
            fail(f"{where}.{key}", "a finite number")

    # cover_mix writes no duck record when the duck is bypassed; an active duck always reports
    # its mean cut (0.0 when it never engaged).
    duck = need_object(need_object(report.get("backing_chain"), "backing_chain").get("duck"),
                       "backing_chain.duck")
    if duck:
        need_number(duck, "mean_cut_when_active_db", "backing_chain.duck")
    master = need_object(report.get("master"), "master")
    for key in ("limiter_max_reduction_db", "limited_fraction_over_1db"):
        need_number(master, key, "master")
    if "mix_sha256" in report and not isinstance(report["mix_sha256"], str):
        fail("mix_sha256", "a string")
    if run and not isinstance(need_object(report.get("delivery"), "delivery").get("passed"), bool):
        fail("delivery.passed", "true or false")


def _from_report(path: Path, read, report: dict, *args):
    """read(report, *args) with a missing or malformed report field named as an input error."""
    try:
        return read(report, *args)
    except (KeyError, TypeError, IndexError, AttributeError, ValueError) as exc:
        raise ValueError(f"{path}: missing or malformed field ({type(exc).__name__}: {exc})") from None


def _mix_seconds(path: Path) -> float:
    """Length of a run's master; a missing or unreadable file is a ValueError naming it.

    Both masters are needed for the audition, so this is an input error (exit 2), not a
    withheld verdict.
    """
    if not path.is_file():
        raise ValueError(f"{path}: not found (no master to audition)")
    try:
        return sf.info(str(path)).duration
    except RuntimeError as exc:                          # soundfile's LibsndfileError
        raise ValueError(f"{path}: unreadable audio ({exc})") from None


def _file_sha256(path: Path) -> str:
    """SHA-256 of the file's bytes, the convention cover_mix and cover_assess record."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _cover_inputs(config: dict, report: dict) -> list[tuple[str, str, object]]:
    """(assessment input key, label, digest report.json recorded or None) for every cover input
    of a resolved config (checked by _config_fields): each lead take, each other vocal track and
    the MR, keyed as cover_assess records them."""
    def recorded(record) -> object:
        return record.get("sha256") if isinstance(record, dict) else None

    inputs, records = config["inputs"], report.get("inputs")
    records = records if isinstance(records, dict) else {}
    out = []
    if "vocals" in inputs:
        tracks = records.get("vocals") if isinstance(records.get("vocals"), dict) else {}
        for t in inputs["vocals"]:
            lead = t.get("group", "lead") == "lead"
            out.append(((LEAD_INPUT_PREFIX if lead else VOCAL_INPUT_PREFIX) + t["name"],
                        f"{'lead' if lead else 'vocal'} track {t['name']!r}", recorded(tracks.get(t["name"]))))
    else:
        out.append((f"{LEAD_INPUT_PREFIX}lead", "lead track 'lead'", recorded(records.get("vocal"))))
    out.append((BACKING_INPUT, "the backing (MR)", recorded(records.get("backing"))))
    return out


def _binding(run: Path, assessment: dict, report: dict | None, config: dict | None, label: str,
             digests: dict) -> list[str]:
    """Reasons why an assessment does not describe its own run as the run stands now.

    Within one run: the assessment's mix_sha256 must be mix.wav's bytes, report.json must
    record the same master hash, the config.json and report.json digests the assessment
    recorded must be those files now, and every cover input in config.json (each lead take,
    each other vocal track, the MR) must have its digest in the assessment, equal to the one
    report.json recorded. Nothing here is compared between runs.
    digests caches the file hashes by resolved path, so a baseline that is the before run is
    hashed once.
    """
    def digest(path: Path) -> str:
        key = path.resolve()
        if key not in digests:
            digests[key] = _file_sha256(path)
        return digests[key]

    where = f"{label} run {run.name}"
    mix = run / "mix.wav"
    if not mix.is_file():
        return [f"{where}: mix.wav is missing, so its assessment cannot be checked"]
    actual = digest(mix)
    reasons = []
    if assessment.get("mix_sha256") != actual:
        reasons.append(f"{where}: assessment.json does not match its mix.wav "
                       "(mix_sha256 differs; re-assess the run)")
    if report is not None:
        recorded = report.get("mix_sha256")
        if recorded is None:
            reasons.append(f"{where}: report.json records no mix_sha256, so it cannot be tied to its "
                           "mix.wav (re-render the run)")
        elif recorded != actual:
            reasons.append(f"{where}: report.json does not describe its mix.wav "
                           "(mix_sha256 differs; the master was replaced after the render)")
    recorded_inputs = assessment.get("inputs") or {}
    for name in ("config.json", "report.json"):
        path = run / name
        if not path.is_file():
            reasons.append(f"{where}: {name} is missing, so its assessment cannot be checked")
        elif name not in recorded_inputs:
            reasons.append(f"{where}: assessment.json records no digest of {name} (re-assess the run)")
        elif recorded_inputs[name] != digest(path):
            reasons.append(f"{where}: {name} changed after the assessment (re-assess the run)")
    if config is not None and report is not None:
        for key, text, digest_in_report in _cover_inputs(config, report):
            if key not in recorded_inputs:
                reasons.append(f"{where}: assessment.json has no digest of {text} (re-assess the run)")
            elif not _digest(digest_in_report):
                reasons.append(f"{where}: report.json records no digest of {text} (re-render the run)")
            elif recorded_inputs[key] != digest_in_report:
                reasons.append(f"{where}: {key} is not the digest report.json records "
                               "(the assessment describes other inputs; re-assess the run)")
    return reasons


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("before", type=Path, help="Earlier run folder (runs/NNN-...)")
    parser.add_argument("after", type=Path, help="Later run folder")
    parser.add_argument("--output-dir", type=Path,
                        help="Default: <after>/compare-<before folder name>")
    parser.add_argument("--start", type=float, dest="start_s")
    parser.add_argument("--duration", type=float, default=15.0, dest="duration_s")
    parser.add_argument("--hypothesis", help="What the change was meant to fix")
    parser.add_argument("--target", help="Assessment cell the change aims at: "
                        "metric/section or metric/section/suffix (e.g. balance_db/chorus)")
    parser.add_argument("--baseline", type=Path,
                        help="Run folder for the cumulative limits (default: the earlier run)")
    parser.add_argument("--declared-settings", nargs="+", metavar="PATH", dest="declared_settings",
                        help="Dotted setting paths the change may touch (prefix match)")
    args = parser.parse_args()
    output_dir = args.output_dir or args.after / f"compare-{args.before.name}"
    try:
        result = compare_runs(args.before, args.after, output_dir, start_s=args.start_s,
                              duration_s=args.duration_s, hypothesis=args.hypothesis, target=args.target,
                              baseline=args.baseline, declared_settings=args.declared_settings)
    except ValueError as exc:
        parser.exit(2, f"error: {exc}\n")
    print(_text(result), end="")
    print(f"Wrote {output_dir}")


if __name__ == "__main__":
    main()
