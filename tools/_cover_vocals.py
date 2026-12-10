"""Per-track helpers for cover_mix with several vocal tracks: load, place, pan, sum.

A track is read at its own channel count (mono stays mono) so panning can use
the right law; it is placed on the song timeline, panned to stereo and summed
into its group bus. cover_mix does the trims and the processing chain.
"""

from __future__ import annotations

import hashlib
import json
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from cover_masking import _as_mix_stereo


def load_raw(path: Path, sr: int) -> tuple[np.ndarray, dict]:
    """(n, 1 or 2) float64 audio at sr, plus file info (path, hash, rate, channels)."""
    data, file_sr = sf.read(path, always_2d=True, dtype="float64")
    if not data.size or data.shape[1] not in (1, 2) or not np.isfinite(data).all():
        raise ValueError(f"{path}: expected finite nonempty mono or stereo audio")
    info = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "sample_rate": file_sr, "channels": data.shape[1],
            "duration_s": round(len(data) / file_sr, 3)}
    edit = edit_provenance(path, info["sha256"])
    if edit:
        info["vocal_edit"] = edit
    if file_sr != sr:
        g = gcd(sr, file_sr)
        data = resample_poly(data, sr // g, file_sr // g, axis=0)
        info["resampled_to"] = sr
    return data, info


def edit_provenance(path: Path, sha256: str) -> dict | None:
    """The vocal_edit inputs behind an edited vocal: from the report.json beside it, only when that
    report names this exact file (by SHA-256)."""
    report_path = Path(path).parent / "report.json"
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(report, dict) or report.get("tool") != "vocal_edit":
        return None
    if report.get("output", {}).get("sha256") != sha256:
        return None
    inputs = report.get("inputs", {})
    return {"report": str(report_path), "source_vocal_content_hash": inputs.get("vocal_content_hash"),
            "notes_sha256": inputs.get("notes_sha256"), "edits_sha256": inputs.get("edits_sha256")}


def offset_samples(sr: int, start_s: float, offset_ms: float) -> int:
    """Song-timeline position in samples; offsets are summed in ms and rounded once."""
    return int(round((start_s * 1000 + offset_ms) * sr / 1000))


def placed_frames(path: Path, sr: int, offset: int) -> int:
    """Length after resampling to sr and placing at offset, read from the header only."""
    info = sf.info(str(path))
    frames = info.frames
    if info.samplerate != sr:
        g = gcd(sr, info.samplerate)
        up, down = sr // g, info.samplerate // g
        frames = -(-frames * up // down)                 # resample_poly rounds up
    return max(0, frames + offset)


def place(x: np.ndarray, offset: int) -> np.ndarray:
    """Delay by offset samples (pad) or advance (crop the start)."""
    out = np.pad(x, ((offset, 0), (0, 0))) if offset >= 0 else x[-offset:]
    if not len(out):
        raise ValueError("nothing left after placement (the offset crops the whole file)")
    return out


def pan_track(x: np.ndarray, pan: float) -> np.ndarray:
    """(n, 2) placement in the stereo mix.

    Mono: constant-power pan (pan 0 is the plain centre conversion). Stereo:
    balance; both sides stay at 1.0 in the centre and only the far side drops.
    """
    if x.shape[1] == 1:
        if pan == 0:
            return _as_mix_stereo(x, "track")
        theta = (pan + 1) * np.pi / 4
        return np.column_stack((x[:, 0] * np.cos(theta), x[:, 0] * np.sin(theta)))
    if pan == 0:
        return x
    theta = (pan + 1) * np.pi / 4
    gains = np.minimum(1.0, np.sqrt(2.0) * np.array([np.cos(theta), np.sin(theta)]))
    return x * gains


def add_into(bus: np.ndarray | None, x: np.ndarray) -> np.ndarray:
    """Sum x into bus in place (into the longer of the two). The first track is used as is.

    Both buffers belong to the caller's group assembly, so either may be reused.
    """
    if bus is None:
        return x
    if len(x) > len(bus):
        bus, x = x, bus
    bus[:len(x)] += x
    return bus
