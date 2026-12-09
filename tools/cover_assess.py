"""Measure one cover_mix run against the original song's stems (measurement only).

    python tools/cover_assess.py runs/NNN-xxxx [--reference assess.json] [--section-gain NAME=DB]

Writes assessment.json / assessment.txt into the run folder: per section of the
reference (or per 10 s window without one) the balance, masking, presence, tone,
tail, dynamics, sibilance and L2PM values of the cover next to the original's, which
cells fall outside their tolerance, and which settings could address them. The
original is the centre of a tolerance range, not a target. Every value is a
measurement to audition; the status stays "measurements only; listening pending".

The reference (assess.json) is --reference, else the one next to the render's
config_source, else the one in the song folder the run folder sits in, else none
(cover values only, no findings). A reference with sections but no original stems
also gives cover values only. Original-side work (phrase map, level, band and
auditory-model arrays) is cached per song in <song>/assess_cache/, keyed by the file
hashes, assess.json and the algorithm version, so later runs analyse only the cover.
assessment.json records the cache key (null without an original) and the SHA-256 of
every file read: the run's stems, mix.wav, config.json and report.json, the lead
input(s), the backing input, the original stems and assess.json; for each vocal track
outside the lead group it records the digest the render recorded (vocal_input:<name>),
without reading that take. A cache that cannot be written leaves a note; the values
are complete either way.

--section-gain NAME=DB (repeatable, each section at most once, no two sections whose
ramped intervals overlap) prints the
vocal.automation points for cover.json with each named reference section replaced by
a plateau at DB: the run's points inside the section and its 0.3 s ramps are dropped,
DB is the absolute automation gain there (not added to the points it replaces), and
points outside are kept. |DB| <= 3 and every point within +-6 dB. It writes nothing.

Exit 2 names the problem for invalid input (a reference, report.json or config.json
that is not valid, a song duration that is not a finite positive number of seconds up to
86400, a JSON number too large for a float, a changed or missing input, unreadable audio, a --section-gain request that cannot be applied);
other errors are
not caught, so a defect in the tool stays visible.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from _assess_metrics import (DIRECTIONS, TOLERANCES, TOLERANCES_VERSION, classify_cells, findings,
                             leakage_estimate, precompute, section_metrics)
from _assess_phrases import (ALGO_VERSION, FRAME_S, HOP_S, Phrase, PhraseMap, build_phrase_map,
                             cache_get, cache_key, cache_put, pair_phrases)
from _assess_signals import Signals, file_sha256, load_assess, load_signals, read_json
from _psycho2 import Psycho2

SCHEMA = "cover_assessment/1"
STATUS = "measurements only; listening pending"
WINDOW_S = 10.0
MIN_LAST_WINDOW_S = 5.0
SECTION_GAIN_LIMIT_DB = 3.0
POINT_LIMIT_DB = 6.0
RAMP_S = 0.3
CACHE_DIRNAME = "assess_cache"
EXIT_ERROR = 2
LEAD_LABEL = ("dynamics_spread_db", "sibilance_db")
TABLE_METRICS = (("balance", "balance_db"), ("presence", "presence_balance_db"), ("tail", "tail_ratio_db"),
                 ("dynamics", "dynamics_spread_db"), ("sibilance", "sibilance_db"),
                 ("masking", "masking_msr"), ("dry balance", "dry_balance_db"))
# Stored unit -> (label in assessment.txt, decimals). The masking score is not a level.
UNIT_LABELS = {"dB": ("dB", 1), "masking score": ("score", 2)}
NOT_COMPARABLE_LIMIT = 6


# --------------------------------------------------------------------------- locks and automation

def _is_locked(levers: list[str], locked: list[str]) -> bool:
    """True when every lever starts with a locked path (dotted-prefix: 'vocal' locks 'vocal.eq')."""
    if not levers or not locked:
        return False
    return all(any(lever == path or lever.startswith(path + ".") for path in locked) for lever in levers)


def section_automation(points: list, section: dict, gain_db: float, ramp_s: float = RAMP_S) -> list:
    """Replace the automation points of one section by a ramped plateau at gain_db.

    gain_db is the absolute automation gain on the plateau, not added to the points it
    replaces. Points inside [start - ramp/2, end + ramp/2] are dropped. Added: the existing
    curve's value at the left edge (0 for an empty curve), the plateau start and end,
    and the existing curve's value at the right edge. Left-edge times are clamped at 0.
    Raises ValueError when |gain_db| > 3, the section is not longer than the ramp, or any
    resulting point lies outside +-6 dB.
    """
    start, end = float(section["start_s"]), float(section["end_s"])
    if not math.isfinite(gain_db) or abs(gain_db) > SECTION_GAIN_LIMIT_DB:
        raise ValueError(f"section gain {gain_db} dB: outside the +-{SECTION_GAIN_LIMIT_DB:g} dB limit per section")
    if end - start <= ramp_s:
        raise ValueError(f"section {start}-{end} s is not longer than the {ramp_s} s ramp")
    old = sorted((float(t), float(v)) for t, v in points)
    xs, ys = [p[0] for p in old], [p[1] for p in old]
    half = ramp_s / 2
    lo, hi = start - half, end + half

    def curve(t: float) -> float:
        return float(np.interp(t, xs, ys)) if old else 0.0

    kept = [p for p in old if not lo <= p[0] <= hi]
    added = [(max(lo, 0.0), curve(max(lo, 0.0))), (start + half, gain_db),
             (end - half, gain_db), (hi, curve(hi))]
    out = sorted(kept + [(round(t, 6), round(v, 6)) for t, v in added])
    for (t0, _), (t1, _) in zip(out, out[1:]):
        if t1 <= t0:
            raise ValueError(f"automation times must increase (two points at {t1} s)")
    for t, v in out:
        if abs(v) > POINT_LIMIT_DB:
            raise ValueError(f"automation point [{t}, {v}] is outside +-{POINT_LIMIT_DB:g} dB")
    return [[t, v] for t, v in out]


# --------------------------------------------------------------------------- reference and sections

def _read_object(path: Path) -> dict:
    """A run's JSON file as an object (read_json); ValueError naming the file when it is not one."""
    data = read_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object, got {type(data).__name__}")
    return data


def _find_reference(run_dir: Path, report: dict, ref_path: Path | None) -> Path | None:
    """--reference, else assess.json next to config_source, else in the song folder of the run."""
    if ref_path is not None:
        path = Path(ref_path)
        if not path.is_file():
            raise ValueError(f"reference: {path} not found")
        return path
    candidates = []
    source = report.get("config_source")
    if isinstance(source, str) and source:
        candidates.append(Path(source).parent / "assess.json")
    candidates.append(run_dir.resolve().parent.parent / "assess.json")
    return next((c for c in candidates if c.is_file()), None)


def _windows(body_s: float) -> list[dict]:
    """Back-to-back 10 s windows from 0; a last partial one only when it is >= 5 s."""
    out, start = [], 0.0
    while start < body_s - 1e-9:
        end = min(start + WINDOW_S, body_s)
        if end - start >= WINDOW_S - 1e-9 or end - start >= MIN_LAST_WINDOW_S:
            out.append({"name": f"w{len(out):03d}", "start_s": start, "end_s": round(end, 3),
                        "key": False, "original_extra_vocals": False})
        start = end
    return out


# --------------------------------------------------------------------------- JSON helpers

def _plain(value):
    """JSON-safe copy: numpy scalars become Python numbers, NaN and inf become null."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _pack(value) -> dict | None:
    """One cacheable per-body value as a JSON object (None: not worth caching)."""
    if value is None:
        return {"t": "none"}
    if isinstance(value, np.ndarray):
        return {"t": "nd", "dtype": str(value.dtype), "shape": list(value.shape), "v": value.tolist()}
    if isinstance(value, Psycho2):
        return {"t": "p2", "e": _pack(value.e), "qthr": _pack(value.qthr)}
    if isinstance(value, list):
        return {"t": "list", "v": value}
    return None


def _unpack(item: dict):
    kind = item["t"]
    if kind == "none":
        return None
    if kind == "nd":
        return np.asarray(item["v"], dtype=item["dtype"]).reshape(item["shape"])
    if kind == "p2":
        e = _unpack(item["e"])
        return Psycho2(e=e, mt=np.zeros((0, e.shape[1])), qthr=_unpack(item["qthr"]))
    if kind == "list":
        return item["v"]
    raise ValueError(f"unknown cache entry type {kind!r}")


def _is_original_side(key: str) -> bool:
    return "original" in key or key == "leakage:eligible"


def _phrase_map_json(pm: PhraseMap) -> dict:
    mask = lambda m: None if m is None else m.tolist()          # noqa: E731
    pairs = lambda ps: [[p.start_s, p.end_s] for p in ps]       # noqa: E731
    return {"cover_active": mask(pm.cover_active), "original_active": mask(pm.original_active),
            "cover_phrases": pairs(pm.cover_phrases), "original_phrases": pairs(pm.original_phrases),
            "cover_ends": list(pm.cover_ends), "original_ends": list(pm.original_ends),
            "original_parents": list(pm.original_parents)}


def _phrase_map_from(data: dict) -> PhraseMap:
    """The cached map; KeyError / ValueError for a map without valid parent indices (a miss)."""
    mask = lambda m: None if m is None else np.asarray(m, dtype=bool)   # noqa: E731
    parents = data["original_parents"]
    if not isinstance(parents, list) or not all(isinstance(k, int) and not isinstance(k, bool)
                                                for k in parents):
        raise ValueError("original_parents: expected a list of phrase indices")
    return PhraseMap(mask(data["cover_active"]), mask(data["original_active"]),
                     [Phrase(*p) for p in data["cover_phrases"]],
                     [Phrase(*p) for p in data["original_phrases"]],
                     [float(t) for t in data["cover_ends"]], [float(t) for t in data["original_ends"]],
                     list(parents))


def _cache_parts(sig: Signals, ref_sha: str) -> list[str]:
    # The key sees input digests and ALGO_VERSION, never the code: any change to what the cached
    # phrase map or per-body features mean (activity, phrases, pieces, parents, ends, levels, bands,
    # Model II, L2PM, leakage eligibility) must bump ALGO_VERSION, or old cache files are reused.
    leads = ",".join(f"{k}={v}" for k, v in sorted(sig.hashes.items()) if k.startswith("lead_input:"))
    return [sig.hashes["original_vocal"], sig.hashes["original_backing"], leads, ref_sha, ALGO_VERSION]


def _load_cache(cache_dir: Path, key: str, body_n: int, raw_sha: str) -> tuple[PhraseMap, dict] | None:
    """(phrase map, original-side psycho entries) of a valid cache file, else None (a miss)."""
    payload = cache_get(cache_dir, key)
    if payload is None or payload.get("body_n") != body_n or payload.get("raw_lead_sha256") != raw_sha:
        return None
    try:
        return (_phrase_map_from(payload["phrase_map"]),
                {k: _unpack(v) for k, v in payload["psycho"].items()})
    except (KeyError, TypeError, ValueError, IndexError):
        return None


def _store_cache(cache_dir: Path, key: str, sig: Signals, raw_sha: str, pm: PhraseMap, psycho: dict) -> None:
    entries = {}
    for k, v in psycho.items():
        if _is_original_side(k) and k != "original_backing":     # only the vocal's Model II output is read
            packed = _pack(v)
            if packed is not None:
                entries[k] = packed
    cache_put(cache_dir, key, {"algorithm": ALGO_VERSION, "body_n": sig.body_n, "raw_lead_sha256": raw_sha,
                               "phrase_map": _phrase_map_json(pm), "psycho": entries})


# --------------------------------------------------------------------------- per-section records

def _pairing(pm: PhraseMap, section: dict) -> dict:
    """Pair count, active time on each side and the one-side-only fractions inside the section."""
    start, end = float(section["start_s"]), float(section["end_s"])
    cover = np.asarray(pm.cover_active, dtype=bool)

    def inside(n: int) -> np.ndarray:
        centres = np.arange(n) * HOP_S + FRAME_S / 2
        return (centres >= start) & (centres < end)

    cover_in = inside(len(cover))
    record = {"pairs": None, "cover_active_s": round(float(cover[cover_in].sum()) * HOP_S, 3),
              "original_active_s": None, "cover_only_fraction": None, "original_only_fraction": None}
    if pm.original_active is None:
        return record
    orig = np.asarray(pm.original_active, dtype=bool)
    n = min(len(cover), len(orig))
    both_in = inside(n)
    c, o = cover[:n][both_in], orig[:n][both_in]
    union = int((c | o).sum())
    record["pairs"] = len(pair_phrases(pm.cover_phrases, pm.original_phrases, start, end))
    record["original_active_s"] = round(float(orig[inside(len(orig))].sum()) * HOP_S, 3)
    if union:
        record["cover_only_fraction"] = round(float((c & ~o).sum()) / union, 4)
        record["original_only_fraction"] = round(float((o & ~c).sum()) / union, 4)
    return record


def _classification(metrics: dict) -> dict:
    out = {}
    for metric, value in metrics.items():
        for suffix, result in classify_cells(metric, value).items():
            out[f"{metric}/{suffix}" if suffix else metric] = result
    return out


def _not_comparable(sections: dict) -> list[dict]:
    return [{"section": name, "metric": metric, "reason": value["reason"]}
            for name, record in sections.items() for metric, value in record["metrics"].items()
            if not value["comparable"]]


def _processing(report: dict) -> dict:
    master = report.get("master") or {}
    return {"vocal_chain": report.get("vocal_chain"),
            "backing_chain": {"duck": (report.get("backing_chain") or {}).get("duck")},
            "master": {"limiter_max_reduction_db": master.get("limiter_max_reduction_db"),
                       "limited_fraction_over_1db": master.get("limited_fraction_over_1db")}}


# --------------------------------------------------------------------------- the assessment

def assess_run(run_dir: Path, ref_path: Path | None = None) -> dict:
    """Assess one run; writes assessment.json / assessment.txt into run_dir and returns the dict."""
    started = time.perf_counter()
    run_dir = Path(run_dir)
    report = _read_object(run_dir / "report.json")
    _read_object(run_dir / "config.json")
    ref_path = _find_reference(run_dir, report, ref_path)
    ref = load_assess(ref_path) if ref_path is not None else None
    sig = load_signals(run_dir, ref, ref_path)
    inputs = {**sig.hashes, "config.json": file_sha256(run_dir / "config.json"),
              "report.json": file_sha256(run_dir / "report.json")}
    body_s = sig.body_n / sig.sr
    has_original = sig.original_vocal is not None
    notes = list(sig.notes)

    sections_in = ref["sections"] if ref and ref["sections"] else _windows(body_s)
    if not sections_in:
        notes.append(f"main body ({body_s:.1f} s) is shorter than {MIN_LAST_WINDOW_S:g} s: no section to assess")

    cache = "none"
    pm, psycho, key, raw_sha = None, {}, None, None
    if has_original:
        cache_dir = sig.song_dir / CACHE_DIRNAME
        key = cache_key(*_cache_parts(sig, sig.hashes["assess.json"]))
        raw_sha = hashlib.sha256(sig.raw_lead).hexdigest()
        cached = _load_cache(cache_dir, key, sig.body_n, raw_sha)
        if cached is not None:
            (pm, psycho), cache = cached, "hit"
        else:
            cache = "built"
    if pm is None:
        pm = build_phrase_map(sig)
    precompute(sig, psycho)            # every per-body array, freeing each signal when done

    sections: dict[str, dict] = {}
    for section in sections_in:
        metrics = _plain(section_metrics(sig, pm, section, ref, psycho))
        leak = leakage_estimate(sig, pm, section, psycho)
        sections[section["name"]] = {
            "start_s": section["start_s"], "end_s": section["end_s"], "key": bool(section.get("key", False)),
            "metrics": metrics, "classification": _plain(_classification(metrics)),
            "leakage_db": None if leak is None or not math.isfinite(leak) else float(leak),
            "pairing": _pairing(pm, section)}
    if cache == "built":
        try:
            _store_cache(sig.song_dir / CACHE_DIRNAME, key, sig, raw_sha, pm, psycho)
        except OSError as error:                  # read-only song folder, full disk, ...
            notes.append(f"cache not written ({error}); the values are complete, the next run "
                         "analyses the original again")

    locked = ref["locked_settings"] if ref else []
    meta = {name: {"key": record["key"]} for name, record in sections.items()}
    found = [{**f, "locked": _is_locked(f["levers"], locked)}
             for f in findings({n: r["metrics"] for n, r in sections.items()}, meta)]
    result = {
        "schema": SCHEMA, "run": run_dir.name, "mix_sha256": sig.hashes["mix.wav"],
        "algorithm": ALGO_VERSION, "tolerances_version": TOLERANCES_VERSION,
        "reference": None if ref_path is None else {
            "path": str(Path(ref_path).resolve()), "sha256": sig.hashes["assess.json"],
            "original_delay_ms": ref["original_delay_ms"]},
        "inputs": inputs, "body_s": round(body_s, 3),
        "sections": sections, "processing": _plain(_processing(sig.report)),
        "findings": _plain(found), "not_comparable": _not_comparable(sections), "notes": notes,
        "cache": cache, "cache_key": key, "elapsed_s": 0.0, "status": STATUS}
    del sig, psycho
    result["elapsed_s"] = round(time.perf_counter() - started, 2)
    (run_dir / "assessment.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    (run_dir / "assessment.txt").write_text(_text(result), encoding="utf-8")
    return result


# --------------------------------------------------------------------------- text

def _num(value, digits: int = 1) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _unit(value: dict | None) -> tuple[str, int]:
    """(label, decimals) of a MetricValue's stored unit."""
    unit = (value or {}).get("unit") or ""
    return UNIT_LABELS.get(unit, (unit, 1))


def _finding_line(f: dict, unit: tuple[str, int]) -> str:
    metric, tol = f["metric"], TOLERANCES[f["metric"]][1]
    label, digits = unit
    name = "lead" if metric in LEAD_LABEL else "cover"
    parts = [f"{name} {_num(f['cover'], digits)}"]
    if f["raw"] is not None:
        parts.append(f"raw {_num(f['raw'], digits)}")
    parts.append(f"original {_num(f['original'], digits)}")
    sign = "±" if DIRECTIONS[metric] == "two_sided" else "tol "
    line = (f"  {f['score']:4.1f}  {f['target']:<30} {'  '.join(parts)} ({sign}{tol:g} {label})"
            f"  -> {', '.join(f['levers'])}")
    return line + ("  locked: report only" if f["locked"] else "")


def _not_comparable_lines(cells: list[dict]) -> list[str]:
    by_reason: dict[str, dict[str, list[str]]] = {}
    for cell in cells:
        for reason in cell["reason"].split("; "):
            by_reason.setdefault(reason, {}).setdefault(cell["section"], []).append(cell["metric"])
    lines = []
    for reason, sections in by_reason.items():
        shown = [f"{name}[{', '.join(metrics)}]" for name, metrics in list(sections.items())[:NOT_COMPARABLE_LIMIT]]
        more = len(sections) - NOT_COMPARABLE_LIMIT
        lines.append(f"  {reason}: {' '.join(shown)}" + (f" (+{more} more sections)" if more > 0 else ""))
    return lines


def _text(result: dict) -> str:
    ref = result["reference"]
    n = len(result["sections"])
    if ref and "original_vocal" in result["inputs"]:
        head = (f"Assessment of {result['run']} against the original ({Path(ref['path']).name}, "
                f"{n} sections, cache {result['cache']})")
    elif ref:
        head = (f"Assessment of {result['run']} ({Path(ref['path']).name} has no original stems: "
                f"cover values only, {n} sections)")
    else:
        head = f"Assessment of {result['run']} (no reference: cover values only, {n} windows)"
    lines = [head, f"Status: {STATUS}"]
    master = result["processing"]["master"]
    if master["limiter_max_reduction_db"] is not None:
        lines.append(f"Limiter max reduction {master['limiter_max_reduction_db']} dB "
                     f"({(master['limited_fraction_over_1db'] or 0) * 100:.1f}% of samples > 1 dB)")
    lines.append("Findings (largest first, distance beyond tolerance / minimum change):"
                 if result["findings"] else "Findings: none")
    lines += [_finding_line(f, _unit(result["sections"][f["section"]]["metrics"][f["metric"]]))
              for f in result["findings"]]
    lines.append("Sections (cover|original in each metric's unit; - = not measured; * = key section):")
    for name, record in result["sections"].items():
        cells = []
        for label, metric in TABLE_METRICS:
            value = record["metrics"][metric]
            unit, digits = _unit(value)
            cells.append(f"{label} {_num(value['cover'], digits)} {unit}" if metric == "dry_balance_db"
                         else f"{label} {_num(value['cover'], digits)}|{_num(value['original'], digits)} {unit}")
        lines.append(f"  {name}{'*' if record['key'] else ''} {record['start_s']:g}-{record['end_s']:g} s  "
                     + "  ".join(cells))
    if result["not_comparable"]:
        lines.append("Not comparable:")
        lines += _not_comparable_lines(result["not_comparable"])
    lines += [f"Note: {note}" for note in result["notes"]]
    key = result.get("cache_key")
    lines.append(f"Inputs hashed: {len(result['inputs'])}; algorithm {result['algorithm']}, "
                 f"tolerances v{result['tolerances_version']}"
                 + (f"; cache key {key[:12]}" if key else "") + f"; elapsed {result['elapsed_s']} s")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- CLI

def _parse_gain(spec: str) -> tuple[str, float]:
    name, sep, value = spec.partition("=")
    try:
        gain = float(value)
    except ValueError:
        gain = math.nan
    if not sep or not name or not math.isfinite(gain):
        raise ValueError(f"--section-gain {spec!r}: expected NAME=DB (for example chorus1=2.0)")
    return name, gain


def _section_gain_points(run_dir: Path, ref_path: Path | None, specs: list[str]) -> list:
    """vocal.automation points with each named section replaced by its plateau; refuses a locked
    setting, a section named twice (the second request would silently replace the first) and
    two sections whose ramped intervals overlap (the result would depend on their order)."""
    run_dir = Path(run_dir)
    report = _read_object(run_dir / "report.json")
    ref_path = _find_reference(run_dir, report, ref_path)
    if ref_path is None:
        raise ValueError("--section-gain needs a reference with sections (assess.json); none found")
    ref = load_assess(ref_path)
    if _is_locked(["vocal.automation"], ref["locked_settings"]):
        raise ValueError("vocal.automation is in locked_settings of the reference; its points are not changed")
    sections = {s["name"]: s for s in ref["sections"]}
    config = _read_object(run_dir / "config.json")
    vocal = config.get("vocal")
    if not isinstance(vocal, dict):
        raise ValueError(f"{run_dir / 'config.json'}: no vocal settings (not a resolved cover_mix config)")
    points = vocal.get("automation") or []
    requested = [_parse_gain(spec) for spec in specs]
    names = [name for name, _ in requested]
    for name in dict.fromkeys(names):
        if names.count(name) > 1:
            raise ValueError(f"--section-gain {name}: section requested twice; give each section once")
    for name, gain in requested:
        if name not in sections:
            raise ValueError(f"--section-gain {name}: no section named {name!r} in {ref_path.name} "
                             f"(sections: {', '.join(sections) or 'none'})")
    # Each plateau replaces the points within its ramped interval, so two intervals that overlap
    # would make the result depend on the order of the requests.
    spans = {name: (float(sections[name]["start_s"]) - RAMP_S / 2, float(sections[name]["end_s"]) + RAMP_S / 2)
             for name in names}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if spans[a][0] <= spans[b][1] and spans[b][0] <= spans[a][1]:
                raise ValueError(f"--section-gain: the ramps of sections {a!r} and {b!r} overlap "
                                 f"(each plateau has {RAMP_S:g} s ramps centred on its edges); "
                                 "request them in separate renders")
    for name, gain in requested:
        points = section_automation(points, sections[name], gain)
    return points


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="a cover_mix run folder (runs/NNN-xxxx)")
    parser.add_argument("--reference", type=Path, help="assess.json (default: found next to the song's config)")
    parser.add_argument("--section-gain", action="append", default=[], metavar="NAME=DB",
                        help="print vocal.automation points for this section gain (repeatable); writes nothing")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        if args.section_gain:
            print(json.dumps(_section_gain_points(args.run_dir, args.reference, args.section_gain)))
        else:
            assess_run(args.run_dir, args.reference)
            print((args.run_dir / "assessment.txt").read_text(encoding="utf-8"), end="")
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_ERROR
    except sf.SoundFileError as error:         # a stem or input that is not readable audio
        print(f"error: unreadable audio: {error}", file=sys.stderr)
        return EXIT_ERROR
    return 0


if __name__ == "__main__":
    sys.exit(main())
