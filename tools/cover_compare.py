"""Compare two cover_mix runs before keeping or reverting a change.

Writes compare.json / compare.txt with (1) exactly which settings changed,
(2) before/after deltas of the key measurements and (3) matched-loudness
excerpts of both masters (via prepare_audition) for a listening A/B. Without
--start the excerpt begins 1 s before the earlier run's worst masking event,
or at its longest vocal-active window when nothing was flagged.

The decision stays "pending": measurements describe the change, listening
decides it. To revert, copy the earlier run's config.json back over the
working config (input paths in it are relative to the working config).
"""

from __future__ import annotations

import argparse
import copy
import json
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
    return {
        "vocal_minus_backing_median_db": report["masking"]["vocal_minus_backing_db"]["median"],
        "masking_event_count": report["masking"]["event_count"],
        "integrated_lufs": checks["integrated_lufs"]["value"],
        "true_peak_dbtp": checks["true_peak_dbtp"]["value"],
        "limiter_max_reduction_db": report["master"]["limiter_max_reduction_db"],
        "rider_spread_after_db": rider.get("spread_after_db"),
        "duck_mean_cut_when_active_db": duck.get("mean_cut_when_active_db"),
        "vocal_masking_event_count": (report.get("vocal_masking") or {}).get("event_count"),
    }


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
                 duration_s: float = 15.0, hypothesis: str | None = None) -> dict:
    before, after = Path(before), Path(after)
    reports = [json.loads((d / "report.json").read_text(encoding="utf-8")) for d in (before, after)]
    configs = [json.loads((d / "config.json").read_text(encoding="utf-8")) for d in (before, after)]
    length_s = min(sf.info(d / "mix.wav").duration for d in (before, after))
    if duration_s > length_s:
        duration_s = float(length_s)
    m_before, m_after = _metrics(reports[0]), _metrics(reports[1])
    metrics = {}
    for key in m_before:
        b, a = m_before[key], m_after[key]
        delta = round(a - b, 2) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None
        metrics[key] = {"before": b, "after": a, "delta": delta}
    excerpt = _excerpt(reports[0], start_s, duration_s, length_s)
    output_dir.mkdir(parents=True, exist_ok=True)
    audition = prepare_audition(before / "mix.wav", after / "mix.wav", output_dir / "audition",
                                start=excerpt["start_s"], duration=excerpt["duration_s"])
    result = {"before_run": str(before), "after_run": str(after),
              "changed_settings": _changed(_comparable(configs[0]), _comparable(configs[1])),
              "metrics": metrics, "excerpt": excerpt, "audition": audition,
              "hypothesis": hypothesis, "decision": "pending", "listening_review": "pending"}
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
    lines.append("Decision: pending listening review")
    return "\n".join(lines) + "\n"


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
    args = parser.parse_args()
    output_dir = args.output_dir or args.after / f"compare-{args.before.name}"
    result = compare_runs(args.before, args.after, output_dir, start_s=args.start_s,
                          duration_s=args.duration_s, hypothesis=args.hypothesis)
    print(_text(result), end="")
    print(f"Wrote {output_dir}")


if __name__ == "__main__":
    main()
