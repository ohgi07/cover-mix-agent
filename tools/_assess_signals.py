"""cover_assess inputs: the per-song reference file and one run's signals on one timeline.

`load_assess` validates assess.json. `load_signals` loads the render stems (already on
the render timeline, never shifted again), the raw lead recording placed as the renderer
places it, and the original song's stems shifted onto the MR timeline by
`original_delay_ms`, all as float32 (n, 2) at 48 kHz cropped to one main-body length.
Without `original_backing` the render's own MR stands in for it; the MR defines time
zero, so it is never shifted. Cover inputs (lead takes, MR) are found in the run's
song folder and checked against the digests the render recorded.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from math import gcd
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.signal import resample_poly

from _cover_vocals import place
from cover_masking import _as_mix_stereo
from cover_mix import _group_bus, vocal_plan

METRIC_IDS = ("balance_db", "masking_msr", "presence_balance_db", "mix_clarity_l2pm", "tone_shift_db",
              "tail_ratio_db", "dynamics_spread_db", "sibilance_db", "dry_balance_db")
SR = 48000
PSYCHO_SR = 44100
DELAY_LIMIT_MS = 2000
NAME_RE = re.compile(r"^[a-z0-9_-]{1,32}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
TOP_KEYS = ("schema_version", "original_vocal", "original_backing", "original_delay_ms",
            "sections", "exclude", "locked_settings")
SECTION_KEYS = ("name", "start_s", "end_s", "key", "original_extra_vocals")
NO_LEAD_STEM_NOTE = "no stems/lead.wav (run predates it); re-render for dry-lead metrics"


# --------------------------------------------------------------------------- assess.json

def _no_duplicate_keys(pairs: list) -> dict:
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"assess: duplicate key {key!r} (the later one would silently win)")
        out[key] = value
    return out


def _finite(value) -> bool:
    """A JSON number that is a finite float; an integer too large for a float is not."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _number(value, where: str) -> float:
    if not _finite(value):
        raise ValueError(f"{where}: expected a finite number, got {_short(value)}")
    return value


def _short(value) -> str:
    """repr, shortened: a 400-digit JSON integer is not worth quoting whole."""
    text = repr(value)
    return text if len(text) <= 40 else text[:37] + "..."


def _flag(value, where: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{where}: expected true or false, got {value!r}")
    return value


def _path_text(value, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: expected a nonempty file path string, got {value!r}")
    return value


def _check_keys(obj, allowed: tuple, where: str) -> None:
    if not isinstance(obj, dict):
        raise ValueError(f"{where}: expected a JSON object")
    for key in obj:
        if key not in allowed:
            raise ValueError(f"{where}: unknown key {key!r} (allowed: {', '.join(allowed)})")


def _sections(raw) -> list[dict]:
    if not isinstance(raw, list):
        raise ValueError("sections: expected a list")
    out, names = [], set()
    for i, item in enumerate(raw):
        where = f"sections[{i}]"
        _check_keys(item, SECTION_KEYS, where)
        for required in ("name", "start_s", "end_s"):
            if required not in item:
                raise ValueError(f"{where}.{required}: required")
        name = item["name"]
        if not isinstance(name, str) or not NAME_RE.match(name):
            raise ValueError(f"{where}.name: {name!r} must match [a-z0-9_-]{{1,32}}")
        if name in names:
            raise ValueError(f"{where}.name: duplicate section name {name!r}")
        names.add(name)
        start, end = _number(item["start_s"], f"{where}.start_s"), _number(item["end_s"], f"{where}.end_s")
        if start < 0:
            raise ValueError(f"{where}.start_s: must be 0 or more, got {start}")
        if end <= start:
            raise ValueError(f"{where}.end_s: must be after start_s ({start}), got {end}")
        out.append({"name": name, "start_s": start, "end_s": end,
                    "key": _flag(item.get("key", False), f"{where}.key"),
                    "original_extra_vocals": _flag(item.get("original_extra_vocals", False),
                                                   f"{where}.original_extra_vocals")})
    ordered = sorted(range(len(out)), key=lambda i: out[i]["start_s"])
    for p, q in zip(ordered, ordered[1:]):
        if out[q]["start_s"] < out[p]["end_s"]:
            raise ValueError(f"sections[{q}].start_s: {out[q]['start_s']} overlaps sections[{p}] "
                             f"({out[p]['name']!r} ends at {out[p]['end_s']})")
    return out


def _exclude(raw, names: set) -> list[dict]:
    if not isinstance(raw, list):
        raise ValueError("exclude: expected a list")
    out = []
    for i, item in enumerate(raw):
        where = f"exclude[{i}]"
        _check_keys(item, ("section", "metrics"), where)
        section = item.get("section")
        if not isinstance(section, str):
            raise ValueError(f"{where}.section: expected a section name string, got {section!r}")
        if section not in names:
            raise ValueError(f"{where}.section: {section!r} is not a section name")
        metrics = item.get("metrics")
        if not isinstance(metrics, list) or not metrics:
            raise ValueError(f"{where}.metrics: expected a nonempty list of metric ids")
        for j, metric in enumerate(metrics):
            if not isinstance(metric, str):
                raise ValueError(f"{where}.metrics[{j}]: expected a metric id string, got {metric!r}")
            if metric not in METRIC_IDS:
                raise ValueError(f"{where}.metrics: unknown metric {metric!r} (allowed: {', '.join(METRIC_IDS)})")
        out.append({"section": section, "metrics": list(metrics)})
    return out


def read_json(path: Path, **kwargs):
    """Parsed JSON file (UTF-8). A syntax or encoding error becomes a ValueError naming the file."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"), **kwargs)
    except ValueError as exc:      # syntax, encoding, a duplicate key, an integer past Python's digit limit
        raise ValueError(f"{path}: invalid JSON ({exc})") from None


def load_assess(path: Path) -> dict:
    """Read and validate assess.json; defaults are filled in. Raises ValueError naming the path."""
    raw = read_json(path, object_pairs_hook=_no_duplicate_keys)
    _check_keys(raw, TOP_KEYS, "assess")
    if raw.get("schema_version") != 1:
        raise ValueError(f"schema_version: expected 1, got {raw.get('schema_version')!r}")
    delay = _number(raw.get("original_delay_ms", 0), "original_delay_ms")
    if not -DELAY_LIMIT_MS <= delay <= DELAY_LIMIT_MS:
        raise ValueError(f"original_delay_ms: {delay} outside -{DELAY_LIMIT_MS}..{DELAY_LIMIT_MS}")
    sections = _sections(raw.get("sections", []))
    locked = raw.get("locked_settings", [])
    if not isinstance(locked, list) or not all(isinstance(s, str) and s for s in locked):
        raise ValueError("locked_settings: expected a list of setting paths")
    backing = raw.get("original_backing")
    vocal = raw.get("original_vocal")
    if backing is not None and vocal is None:
        raise ValueError("original_backing: needs original_vocal (a backing alone cannot be compared)")
    return {"schema_version": 1,
            "original_vocal": None if vocal is None else _path_text(vocal, "original_vocal"),
            "original_backing": None if backing is None else _path_text(backing, "original_backing"),
            "original_delay_ms": delay,
            "sections": sections,
            "exclude": _exclude(raw.get("exclude", []), {s["name"] for s in sections}),
            "locked_settings": list(locked)}


# --------------------------------------------------------------------------- signals

@dataclass
class Signals:
    """One run's signals: float32 (n, 2) at `sr`, all cropped to the main body `body_n`."""
    sr: int
    body_n: int
    cover_vocal: np.ndarray
    cover_backing: np.ndarray
    cover_mix: np.ndarray
    raw_lead: np.ndarray
    cover_lead_dry: np.ndarray | None
    original_vocal: np.ndarray | None
    original_backing: np.ndarray | None
    report: dict
    config: dict
    song_dir: Path
    hashes: dict[str, str]
    notes: list[str] = field(default_factory=list)


def file_sha256(path: Path) -> str:
    """SHA-256 of a file, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _resample(x: np.ndarray, from_sr: int, to_sr: int) -> np.ndarray:
    if from_sr == to_sr:
        return x
    g = gcd(from_sr, to_sr)
    return resample_poly(x, to_sr // g, from_sr // g, axis=0).astype(np.float32, copy=False)


def _read_stereo(path: Path, sr: int) -> np.ndarray:
    """Audio file as float32 (n, 2) at sr (mono becomes stereo as in the renderer)."""
    data, file_sr = sf.read(path, always_2d=True, dtype="float32")
    if data.shape[1] != 2:
        data = _as_mix_stereo(data, path.name)
    elif not data.size or not np.isfinite(data).all():
        raise ValueError(f"{path.name}: expected finite nonempty mono or stereo audio")
    return np.ascontiguousarray(_resample(data, file_sr, sr), dtype=np.float32)


def _fit(x: np.ndarray, n: int) -> np.ndarray:
    """Crop to n frames, zero-padding when shorter, as float32."""
    x = x[:n]
    if len(x) < n:
        x = np.pad(x, ((0, n - len(x)), (0, 0)))
    return np.ascontiguousarray(x, dtype=np.float32)


def _crop_stem(path: Path, n: int) -> np.ndarray:
    """A render stem at SR (resampled if the run used another rate), cropped to the body."""
    x = _read_stereo(path, SR)
    if len(x) < n:
        raise ValueError(f"{path.name}: {len(x)} frames, shorter than the main body ({n})")
    return np.ascontiguousarray(x[:n])


def _frames_at_sr(path: Path) -> int:
    """Frame count of an audio file after resampling to SR, from the header only."""
    info = sf.info(str(path))
    if info.samplerate == SR:
        return info.frames
    g = gcd(SR, info.samplerate)
    return -(-info.frames * (SR // g) // (info.samplerate // g))       # resample_poly rounds up


def _song_dir(report: dict, run_dir: Path) -> Path:
    """Where the render found its inputs: the config's folder, else the song folder of the run.

    Never the reference's folder: an explicit reference only locates its own original stems.
    """
    source = report.get("config_source")
    if isinstance(source, str) and source and Path(source).is_file():
        return Path(source).parent
    return Path(run_dir).resolve().parent.parent


MAX_SONG_SECONDS = 86400                                 # a day: bounds the frame count it implies


def _body_seconds(report: dict, where: Path) -> float:
    value = report.get("song_duration_s")
    if value is None:
        try:
            value = report["delivery"]["checks"]["duration_s"]["minimum"]
        except (KeyError, TypeError):
            raise ValueError(f"{where}: no song_duration_s or delivery.checks.duration_s.minimum") from None
    if not (_finite(value) and 0 < value <= MAX_SONG_SECONDS):
        raise ValueError(f"{where}: song duration: expected a finite positive number of seconds "
                         f"up to {MAX_SONG_SECONDS}, got {_short(value)}")
    return float(value)


def _run_json(path: Path) -> dict:
    data = read_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return data


def _plan(config: dict, where: Path) -> tuple[list, list, dict, int, str, float]:
    """(lead tracks, other vocal tracks, lead group, run rate, backing path, global vocal offset)
    of a resolved config."""
    try:
        tracks, groups = vocal_plan(config)
        lead = [t for t in tracks if t["group"] == "lead"]
        others = [t for t in tracks if t["group"] != "lead"]
        for t in tracks:
            if not (isinstance(t["name"], str) and isinstance(t["path"], str)):
                raise TypeError(f"track {t['name']!r}: name and path must be strings")
        fields = (lead, others, groups["lead"], int(config["output"]["sample_rate"]),
                  str(config["inputs"]["backing"]), float(config["inputs"]["vocal_offset_ms"]))
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f"{where}: not a resolved cover_mix config ({type(exc).__name__}: {exc})") from None
    if not lead:
        raise ValueError(f"{where}: no track in group 'lead'")
    return fields


def _recorded_digests(report: dict, lead_tracks: list, other_tracks: list, multi: bool,
                      where: Path) -> tuple[dict, dict, str]:
    """({lead track name: sha256}, {other vocal track name: sha256}, backing sha256) as the
    render recorded them.

    One ValueError lists every input whose digest is missing or malformed: without it the
    file on disk cannot be verified as the one the run was rendered from.
    """
    recorded = report.get("inputs")
    if not isinstance(recorded, dict):
        raise ValueError(f"report.inputs: expected an object with the render's input records ({where})")
    problems: list[str] = []

    def digest(record, label: str) -> str | None:
        if record is None:
            problems.append(f"{label} (no record)")
        elif not isinstance(record, dict):
            problems.append(f"{label} (malformed record)")
        elif "sha256" not in record:
            problems.append(f"{label} (no sha256 recorded)")
        elif not (isinstance(record["sha256"], str) and SHA256_RE.match(record["sha256"])):
            problems.append(f"{label} (malformed record)")
        else:
            return record["sha256"]
        return None

    table = recorded.get("vocals") if multi else None
    if multi and not isinstance(table, dict):
        problems.append("report.inputs.vocals (no record)" if table is None else
                        "report.inputs.vocals (malformed record)")
        table = {}
    leads = {t["name"]: digest(table.get(t["name"]) if multi else recorded.get("vocal"),
                               f"lead track {t['name']!r}") for t in lead_tracks}
    others = {t["name"]: digest(table.get(t["name"]), f"vocal track {t['name']!r}") for t in other_tracks}
    backing = digest(recorded.get("backing"), "backing")
    if problems:
        raise ValueError(f"report.inputs: input(s) could not be verified: {', '.join(problems)}; "
                         f"re-render the run to record them ({where})")
    return leads, others, backing


def _check_hash(path: Path, expected: str, what: str, hashes: dict, key: str) -> None:
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f"{path.name}: sha256 differs from the one recorded for the render's {what}; "
                         "this is not the file the run was rendered from")
    hashes[key] = actual


def load_signals(run_dir: Path, ref: dict | None, ref_path: Path | None) -> Signals:
    """Load one run's signals on one timeline. Raises ValueError for a changed or short input."""
    run_dir = Path(run_dir)
    report = _run_json(run_dir / "report.json")
    config = _run_json(run_dir / "config.json")
    lead_tracks, other_tracks, lead_group, run_sr, backing_rel, offset_ms = _plan(config, run_dir / "config.json")
    lead_digests, other_digests, backing_digest = _recorded_digests(
        report, lead_tracks, other_tracks, "vocals" in config["inputs"], run_dir / "report.json")
    song_dir = _song_dir(report, run_dir)
    hashes: dict[str, str] = {}
    notes: list[str] = []

    for t in lead_tracks:
        path = (song_dir / t["path"]).resolve()
        if not path.is_file():
            raise ValueError(f"{path.name}: lead input not found under {song_dir}")
        _check_hash(path, lead_digests[t["name"]], f"lead input {t['name']!r}", hashes,
                    f"lead_input:{t['name']}")
    backing_path = (song_dir / backing_rel).resolve()
    if not backing_path.is_file():
        raise ValueError(f"{backing_path.name}: backing input not found under {song_dir}")
    _check_hash(backing_path, backing_digest, "backing input", hashes, "backing_input")
    # The other vocal groups reach vocal_post_fader.wav but are never read here: their identity is
    # the digest the render recorded, so a replaced take shows as a changed input in cover_compare.
    for name, digest in other_digests.items():
        hashes[f"vocal_input:{name}"] = digest

    originals: dict[str, np.ndarray] = {}
    if ref is not None and ref["original_vocal"]:
        base = Path(ref_path).resolve().parent if ref_path is not None else song_dir
        shift = -round(ref["original_delay_ms"] * SR / 1000)
        supplied = {"original_vocal": ref["original_vocal"]}
        if ref["original_backing"]:
            supplied["original_backing"] = ref["original_backing"]
        for key, rel in supplied.items():                  # the original's stems move onto the MR timeline
            path = (base / rel).resolve()
            if not path.is_file():
                raise ValueError(f"{path.name}: {key} not found at {path}")
            hashes[key] = file_sha256(path)
            x = _read_stereo(path, SR)
            originals[key] = np.ascontiguousarray(place(x, shift), dtype=np.float32) if shift else x
        if "original_backing" not in supplied:             # the render's MR defines time zero: never shifted
            hashes["original_backing"] = hashes["backing_input"]
            originals["original_backing"] = _read_stereo(backing_path, SR)
    if ref_path is not None and Path(ref_path).is_file():
        hashes["assess.json"] = file_sha256(Path(ref_path))

    body_n = round(_body_seconds(report, run_dir / "report.json") * SR)
    if originals:
        body_n = min(body_n, *(len(x) for x in originals.values()))
    # song_duration_s is rounded to 1 ms; never ask for more than the stems hold (sends-off renders)
    body_n = min(body_n, *(_frames_at_sr(run_dir / name) for name in
                           ("vocal_post_fader.wav", "backing_post_fader.wav", "mix.wav")))
    if body_n <= 0:
        raise ValueError("main body is empty (the render or the originals have no common span)")

    stems = {"cover_vocal": "vocal_post_fader.wav", "cover_backing": "backing_post_fader.wav",
             "cover_mix": "mix.wav"}
    loaded = {}
    for attr, name in stems.items():
        loaded[attr] = _crop_stem(run_dir / name, body_n)
        hashes[name] = file_sha256(run_dir / name)
    lead_stem = run_dir / "stems" / "lead.wav"
    if lead_stem.is_file():
        loaded["cover_lead_dry"] = _crop_stem(lead_stem, body_n)
        hashes["stems/lead.wav"] = file_sha256(lead_stem)
    else:
        loaded["cover_lead_dry"] = None
        notes.append(NO_LEAD_STEM_NOTE)

    bus, _, _ = _group_bus("lead", lead_tracks, lead_group, run_sr, song_dir, offset_ms)
    raw_lead = _fit(_resample(bus, run_sr, SR), body_n)
    del bus
    return Signals(sr=SR, body_n=body_n, raw_lead=raw_lead,
                   original_vocal=_fit(originals["original_vocal"], body_n) if originals else None,
                   original_backing=_fit(originals["original_backing"], body_n) if originals else None,
                   report=report, config=config, song_dir=song_dir, hashes=hashes, notes=notes, **loaded)


# --------------------------------------------------------------------------- levels

def common_gain_pair(vocal: np.ndarray, backing: np.ndarray, sr: int,
                     target_lufs: float = -23.0) -> tuple[np.ndarray, np.ndarray]:
    """One common gain for the pair so that vocal + backing measures target_lufs (balance kept)."""
    total = vocal.astype(np.float64) + backing
    try:
        loudness = float(pyln.Meter(sr).integrated_loudness(total))
    except ValueError:
        raise ValueError("pair is too short to measure loudness (needs at least 0.4 s)") from None
    if not math.isfinite(loudness):
        raise ValueError("pair is silent or too quiet to measure loudness")
    gain = np.float32(10 ** ((target_lufs - loudness) / 20))
    return (vocal * gain).astype(np.float32, copy=False), (backing * gain).astype(np.float32, copy=False)


def to_psycho_mono(x: np.ndarray, sr: int) -> np.ndarray:
    """(L+R)/2 resampled to 44.1 kHz, the format of the auditory-model analyses."""
    mono = ((x[:, 0].astype(np.float64) + x[:, 1]) / 2).astype(np.float32)
    g = gcd(sr, PSYCHO_SR)
    return resample_poly(mono, PSYCHO_SR // g, sr // g).astype(np.float32, copy=False)
