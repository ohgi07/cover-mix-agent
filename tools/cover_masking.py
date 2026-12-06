"""Time-local masking map for one lead vocal over one stereo backing track.

Answers "where, in which band and by how much is the vocal buried at the
levels it will actually be mixed at?". Nothing is normalized: the inputs are compared exactly as they will be summed (pass the
fader offsets with --vocal-gain-db / --backing-gain-db, or analyze already
processed stems). A mono vocal is treated as centre-panned at constant power.

Method: 100 ms Hann frames (50 ms hop), 1/3-octave band power summed over
channels. A frame is vocal-active when its K-weighted level is within
--active-range-db of the vocal's loud level (95th percentile). In an active
frame, a band counts only when the vocal has content there (within 30 dB of
its strongest band). A cell is flagged when the backing exceeds the vocal in
that band by more than --gap-threshold-db. Neighbouring flagged cells are
merged into events of at least --min-duration-s.

Findings are candidates to audition, not proof of inaudibility: band power
ignores spectral fine structure, temporal masking and lyric context.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy import ndimage

THIRD_OCTAVE_CENTERS_HZ = (200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600,
                           2000, 2500, 3150, 4000, 5000, 6300, 8000)
PRESENCE_HZ = (1000.0, 5000.0)   # bands weighted 1.0 in severity; others 0.5
_EPS = 1e-20


def _as_mix_stereo(x: np.ndarray, name: str) -> np.ndarray:
    """(n,) / (n,1) / (n,2) -> (n,2) as it sits in a stereo mix."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[1] not in (1, 2) or not arr.size:
        raise ValueError(f"{name} must be nonempty mono or stereo audio")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains nonfinite samples")
    if arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1) / np.sqrt(2.0)
    return arr


def _k_weighted(x: np.ndarray, sr: int) -> np.ndarray:
    out = x.copy()
    for stage in pyln.Meter(sr)._filters.values():
        for ch in range(out.shape[1]):
            out[:, ch] = stage.apply_filter(out[:, ch])
    return out


def _frame_levels_db(x: np.ndarray, frame: int, hop: int, n_frames: int) -> np.ndarray:
    """BS.1770-style level per frame: sum over channels of mean square."""
    csum = np.concatenate(([0.0], np.cumsum(np.sum(np.square(x), axis=1))))
    starts = np.arange(n_frames) * hop
    ms = (csum[starts + frame] - csum[starts]) / frame
    return -0.691 + 10 * np.log10(ms + _EPS)


def _band_powers_db(x: np.ndarray, sr: int, frame: int, hop: int, n_frames: int,
                    edges: list[tuple[float, float]]) -> np.ndarray:
    """(bands, frames) band power in dB, summed over channels."""
    window = np.hanning(frame)
    freqs = np.fft.rfftfreq(frame, 1.0 / sr)
    masks = [(freqs >= lo) & (freqs < hi) for lo, hi in edges]
    norm = 2.0 / np.sum(window) ** 2
    out = np.empty((len(edges), n_frames))
    chunk = 256
    for first in range(0, n_frames, chunk):
        idx = np.arange(first, min(first + chunk, n_frames)) * hop
        power = np.zeros((len(idx), len(freqs)))
        for ch in range(x.shape[1]):
            frames = np.stack([x[i:i + frame, ch] for i in idx]) * window
            power += np.abs(np.fft.rfft(frames, axis=1)) ** 2
        for b, mask in enumerate(masks):
            out[b, first:first + len(idx)] = power[:, mask].sum(axis=1) * norm
    return 10 * np.log10(out + _EPS)


def _summary(values: np.ndarray) -> dict:
    if not values.size:
        return {"median": None, "p10": None, "p90": None}
    return {"median": round(float(np.median(values)), 2),
            "p10": round(float(np.percentile(values, 10)), 2),
            "p90": round(float(np.percentile(values, 90)), 2)}


def masking_map(vocal: np.ndarray, backing: np.ndarray, sr: int, *,
                frame_ms: float = 100.0, hop_ms: float = 50.0,
                gap_threshold_db: float = 6.0, active_range_db: float = 30.0,
                band_range_db: float = 30.0, min_duration_s: float = 0.3,
                window_s: float = 5.0, min_window_active_s: float = 0.25,
                max_events: int = 30, both_active: bool = False) -> dict:
    """Masking events and a balance timeline at the given (post-fader) levels.

    both_active restricts the analysis to frames where the second signal is
    active too; use it when that signal is often silent (other vocals), so its
    silence does not count as balance.
    """
    if not all(np.isfinite(v) and v > 0 for v in (frame_ms, hop_ms, active_range_db,
                                                  band_range_db, window_s)):
        raise ValueError("Frame, hop, ranges and window must be positive")
    v = _as_mix_stereo(vocal, "vocal")
    b = _as_mix_stereo(backing, "backing")
    n = max(len(v), len(b))
    v = np.pad(v, ((0, n - len(v)), (0, 0)))
    b = np.pad(b, ((0, n - len(b)), (0, 0)))
    frame = int(round(frame_ms * sr / 1000))
    hop = int(round(hop_ms * sr / 1000))
    if n < frame:
        raise ValueError("Audio is shorter than one analysis frame")
    n_frames = 1 + (n - frame) // hop
    hop_s, frame_s = hop / sr, frame / sr

    centers = [c for c in THIRD_OCTAVE_CENTERS_HZ if c * 2 ** (1 / 6) < sr / 2]
    edges = [(c / 2 ** (1 / 6), c * 2 ** (1 / 6)) for c in centers]
    v_bands = _band_powers_db(v, sr, frame, hop, n_frames, edges)
    b_bands = _band_powers_db(b, sr, frame, hop, n_frames, edges)
    v_level = _frame_levels_db(_k_weighted(v, sr), frame, hop, n_frames)
    b_level = _frame_levels_db(_k_weighted(b, sr), frame, hop, n_frames)

    loud = float(np.percentile(v_level, 95))
    active = v_level >= max(-70.0, loud - active_range_db)
    if both_active:
        active &= b_level >= max(-70.0, float(np.percentile(b_level, 95)) - active_range_db)
    relevant = active[None, :] & (v_bands >= v_bands.max(axis=0, keepdims=True) - band_range_db) \
        & (v_bands > -100.0)
    gap = b_bands - v_bands
    flagged = relevant & (gap > gap_threshold_db)

    weights = np.array([1.0 if PRESENCE_HZ[0] <= c <= PRESENCE_HZ[1] else 0.5 for c in centers])
    closed = ndimage.binary_closing(flagged, structure=np.ones((1, 3), bool))
    labels, count = ndimage.label(closed | flagged)
    events = []
    for k in range(1, count + 1):
        cells = (labels == k) & flagged
        if not cells.any():
            continue
        band_idx, frame_idx = np.nonzero(labels == k)
        start_s = float(frame_idx.min() * hop_s)
        end_s = float(frame_idx.max() * hop_s + frame_s)
        if end_s - start_s < min_duration_s:
            continue
        cell_gap = gap[cells]
        excess = (gap - gap_threshold_db) * weights[:, None] * hop_s
        per_band = np.where(cells, gap, -np.inf).max(axis=1)
        events.append({
            "start_s": round(start_s, 3), "end_s": round(end_s, 3),
            "duration_s": round(end_s - start_s, 3),
            "band_low_hz": round(edges[band_idx.min()][0], 1),
            "band_high_hz": round(edges[band_idx.max()][1], 1),
            "peak_band_hz": centers[int(np.argmax(per_band))],
            "mean_gap_db": round(float(np.mean(cell_gap)), 2),
            "max_gap_db": round(float(np.max(cell_gap)), 2),
            "severity": round(float(np.sum(excess[cells])), 3),
        })
    events.sort(key=lambda e: e["severity"], reverse=True)

    diff = v_level - b_level
    centers_s = np.arange(n_frames) * hop_s + frame_s / 2
    # A window reports balance only when the vocal sings for a meaningful part
    # of it; one boundary frame of a phrase that ends there is not enough.
    min_active_frames = max(1, int(np.ceil(min_window_active_s / hop_s)))
    timeline = []
    for w0 in np.arange(0.0, n / sr, window_s):
        sel = (centers_s >= w0) & (centers_s < w0 + window_s)
        act = sel & active
        sings = act.sum() >= min_active_frames
        cells = relevant[:, act]
        timeline.append({
            "start_s": round(float(w0), 3),
            "end_s": round(float(min(w0 + window_s, n / sr)), 3),
            "vocal_active_s": round(float(act.sum() * hop_s), 2),
            "vocal_minus_backing_db": round(float(np.median(diff[act])), 2) if sings else None,
            "masked_fraction": (round(float(flagged[:, act].sum() / max(cells.sum(), 1)), 3)
                                if sings else None),
        })

    band_summary = []
    for i, c in enumerate(centers):
        rel = relevant[i]
        band_summary.append({
            "hz": c,
            "masked_fraction": round(float(flagged[i].sum() / rel.sum()), 3) if rel.any() else None,
            "median_gap_db": round(float(np.median(gap[i, rel])), 2) if rel.any() else None,
        })
    severity_by_band = (np.where(flagged, gap - gap_threshold_db, 0) * weights[:, None]).sum(axis=1)
    return {
        "method": "post-fader 1/3-octave band power; vocal-active frames only",
        "frame_ms": frame_ms, "hop_ms": hop_ms, "gap_threshold_db": gap_threshold_db,
        "active_range_db": active_range_db, "band_range_db": band_range_db,
        "min_duration_s": min_duration_s, "duration_s": round(n / sr, 3),
        "vocal_active_fraction": round(float(active.mean()), 3),
        "vocal_minus_backing_db": _summary(diff[active]),
        "event_count": len(events),
        "events": events[:max_events],
        "largest_masking_band_hz": (centers[int(np.argmax(severity_by_band))]
                                    if severity_by_band.max() > 0 else None),
        "band_summary": band_summary,
        "timeline": timeline,
        "interpretation": "Candidates to audition at these timestamps; not proof of inaudibility.",
    }


def _clock(seconds: float) -> str:
    return f"{int(seconds // 60):02d}:{seconds % 60:04.1f}"


def _text_report(report: dict) -> str:
    bal = report["vocal_minus_backing_db"]
    lines = [
        f"Vocal vs backing masking map ({report['method']})",
        f"Gains: vocal {report['vocal_gain_db']:+.1f} dB, backing {report['backing_gain_db']:+.1f} dB",
        f"Vocal active {report['vocal_active_fraction'] * 100:.0f}% of {report['duration_s']:.1f} s; "
        f"vocal minus backing (K-weighted, active frames): median {bal['median']} dB "
        f"(p10 {bal['p10']}, p90 {bal['p90']})",
        f"Events (backing > vocal by more than {report['gap_threshold_db']} dB in a vocal band): "
        f"{report['event_count']}; largest masking band: {report['largest_masking_band_hz']} Hz",
    ]
    for e in report["events"]:
        lines.append(f"  {_clock(e['start_s'])}-{_clock(e['end_s'])}  "
                     f"{e['band_low_hz'] / 1000:.2f}-{e['band_high_hz'] / 1000:.2f} kHz  "
                     f"gap mean {e['mean_gap_db']:+.1f} dB, max {e['max_gap_db']:+.1f} dB, "
                     f"peak band {e['peak_band_hz']} Hz")
    lines.append("Timeline (window start: vocal-backing dB, masked fraction):")
    for w in report["timeline"]:
        vb = "  -  " if w["vocal_minus_backing_db"] is None else f"{w['vocal_minus_backing_db']:+5.1f}"
        mf = "-" if w["masked_fraction"] is None else f"{w['masked_fraction'] * 100:.0f}%"
        lines.append(f"  {_clock(w['start_s'])}  {vb}  {mf}")
    lines.append(report["interpretation"])
    return "\n".join(lines) + "\n"


def _save_plot(report: dict, vocal: np.ndarray, backing: np.ndarray, sr: int, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 4))
    for w in report["timeline"]:
        if w["vocal_minus_backing_db"] is not None:
            ax.hlines(w["vocal_minus_backing_db"], w["start_s"], w["end_s"], color="tab:blue")
    for e in report["events"]:
        ax.axvspan(e["start_s"], e["end_s"], color="tab:red", alpha=0.2)
    ax.axhline(0, color="gray", lw=0.5)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("vocal - backing (dB, K-weighted)")
    ax.set_title("Vocal balance per window (blue) and masking events (red)")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def analyze_files(vocal_path: Path, backing_path: Path, output_dir: Path, *,
                  vocal_gain_db: float = 0.0, backing_gain_db: float = 0.0,
                  plot: bool = False, **options) -> dict:
    vocal, sr_v = sf.read(vocal_path, always_2d=True, dtype="float64")
    backing, sr_b = sf.read(backing_path, always_2d=True, dtype="float64")
    if sr_v != sr_b:
        raise ValueError(f"Vocal and backing sample rates differ ({sr_v} vs {sr_b} Hz)")
    if not (np.isfinite(vocal_gain_db) and np.isfinite(backing_gain_db)):
        raise ValueError("Gains must be finite")
    vocal = vocal * 10 ** (vocal_gain_db / 20)
    backing = backing * 10 ** (backing_gain_db / 20)
    report = {"vocal_path": str(vocal_path), "backing_path": str(backing_path),
              "sample_rate": sr_v, "vocal_gain_db": vocal_gain_db,
              "backing_gain_db": backing_gain_db,
              **masking_map(vocal, backing, sr_v, **options)}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "cover_masking.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output_dir / "cover_masking.txt").write_text(_text_report(report), encoding="utf-8")
    if plot:
        _save_plot(report, vocal, backing, sr_v, output_dir / "cover_masking.png")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("vocal_path", type=Path)
    parser.add_argument("backing_path", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vocal-gain-db", type=float, default=0.0)
    parser.add_argument("--backing-gain-db", type=float, default=0.0)
    parser.add_argument("--gap-threshold-db", type=float, default=6.0)
    parser.add_argument("--active-range-db", type=float, default=30.0)
    parser.add_argument("--min-duration-s", type=float, default=0.3)
    parser.add_argument("--window-s", type=float, default=5.0)
    parser.add_argument("--plot", action="store_true", help="Also write cover_masking.png")
    args = parser.parse_args()
    report = analyze_files(args.vocal_path, args.backing_path, args.output_dir,
                           vocal_gain_db=args.vocal_gain_db, backing_gain_db=args.backing_gain_db,
                           plot=args.plot, gap_threshold_db=args.gap_threshold_db,
                           active_range_db=args.active_range_db,
                           min_duration_s=args.min_duration_s, window_s=args.window_s)
    print(_text_report(report), end="")


if __name__ == "__main__":
    main()
