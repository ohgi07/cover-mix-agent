"""Vocal pitch correction to a named musical scale (monophonic vocal).

Chain placement: AFTER the additive EQ in the vocal chain, BEFORE saturation
and reverb sends. The corrected vocal goes back through the rest of the chain.

Algorithm:
  1. Praat (parselmouth) analyses the vocal into a Manipulation: its own pitch
     points (autocorrelation, 10 ms) and the glottal pulses it resynthesises on.
  2. librosa.pyin runs on the same audio (at 16 kHz) as a second opinion. A
     Praat pitch point is corrected only where pYIN calls the frame voiced with
     probability >= min_confidence and the two trackers agree within 50 cents;
     anything else (breaths, consonants, an octave error in either tracker) is
     left alone.
  3. The target of a corrected point is the nearest pitch of the scale in
     continuous MIDI (ties go to the lower note). `strength` scales the distance
     in cents: 0.5 moves a 40-cent error by 20 cents, 1 lands on the scale.
  4. Each corrected point is multiplied by its correction, so only the requested
     change is applied to the singer's own pitch curve (the tracker's curve is
     never imposed). Praat resynthesises by overlap-add (TD-PSOLA) on the
     original pulses; formants stay roughly in place for small moves.
  5. strength 0, or no point to correct: the input samples are copied unchanged.
  6. The output is analysed again and the achieved correction is compared with
     the requested one (median and 95th percentile of the absolute error, cents).

Channels: mono is processed as is. A stereo file with two identical channels is
processed once and written back as two identical channels. A stereo file with
different channels is refused unless downmix=True (--downmix), which corrects
the channel average and writes one channel.

Presets:
  pitch_correct_subtle      strength 0.3, gentle nudge
  pitch_correct_pop         strength 0.7, modern-pop snap
  pitch_correct_hard_tune   strength 1.0, full Auto-Tune effect

Usage:
  python tools/apply_pitch_correct.py vocal.wav --output-dir DIR \
      --scale-root F# --scale-mode minor --strength 0.7
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from _recall import record_operation

try:
    import parselmouth
    from parselmouth.praat import call
    _HAS_PARSELMOUTH = True
except ImportError:
    _HAS_PARSELMOUTH = False


PRESETS_DIR = Path(__file__).parent / "presets"

PRESETS: dict[str, dict] = {
    "pitch_correct_subtle": {
        "description": "Gentle pitch nudge — preserves vocal character and pitch nuance",
        "notes": "strength 0.3. The detected pitch deviation from the nearest scale note is reduced by 30%. Use when the take has minor wobble but you don't want the corrected sound.",
        "strength": 0.3,
    },
    "pitch_correct_pop": {
        "description": "Modern pop snap — moderate correction, still natural",
        "notes": "strength 0.7. Strong corrective effect but not the full Auto-Tune sound — pitch deviation reduced by 70%. Standard for pop / rock leads.",
        "strength": 0.7,
    },
    "pitch_correct_hard_tune": {
        "description": "Full Auto-Tune effect — instant snap to scale grid",
        "notes": "strength 1.0. Pitch fully quantised to the scale grid. This is the audible 'Cher / T-Pain' effect when combined with fast pitch-tracking settings.",
        "strength": 1.0,
    },
}

# 12-TET semitone offsets from the scale root
_SCALE_DEGREES = {
    "major":             [0, 2, 4, 5, 7, 9, 11],
    "minor":             [0, 2, 3, 5, 7, 8, 10],
    "natural_minor":     [0, 2, 3, 5, 7, 8, 10],
    "harmonic_minor":    [0, 2, 3, 5, 7, 8, 11],
    "dorian":            [0, 2, 3, 5, 7, 9, 10],
    "mixolydian":        [0, 2, 4, 5, 7, 9, 10],
    "chromatic":         list(range(12)),  # snaps to the nearest semitone
}

_NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_ENHARMONIC = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}

TIME_STEP_S = 0.01                 # Praat pitch analysis step
ANALYSIS_SR = 16000                # pYIN second opinion runs at this rate
PYIN_FRAME, PYIN_HOP = 1024, 160   # 64 ms frames, 10 ms hop at 16 kHz
TRACKER_AGREEMENT_CENTS = 50.0
RANGE_EDGE = 0.03                  # within 3 % of fmin/fmax counts as touching the search range
RANGE_WARN_FRACTION = 0.01


def _note_to_semitone(note: str) -> int:
    """Convert a note name (e.g. 'F#', 'Bb', 'A') to a 0-11 semitone index from C."""
    note = note.strip()
    note = _ENHARMONIC.get(note, note)
    if note not in _NOTE_NAMES:
        raise ValueError(f"Unknown note name: '{note}'. Use C, C#, D, ..., B (or flats: Bb, Eb, etc.)")
    return _NOTE_NAMES.index(note)


def _build_scale(root: str, mode: str) -> list[int]:
    """Return the 12-TET semitone indices of every scale degree (octave-wrapped)."""
    if mode not in _SCALE_DEGREES:
        raise ValueError(f"Unknown mode: '{mode}'. Available: {list(_SCALE_DEGREES)}")
    root_semi = _note_to_semitone(root)
    return [(root_semi + d) % 12 for d in _SCALE_DEGREES[mode]]


def _quantise_to_scale(f0_hz: np.ndarray, scale_semis: list[int]) -> np.ndarray:
    """Nearest pitch of the scale to each frequency, measured in continuous MIDI.

    Ties go to the lower note. Non-finite or non-positive values pass through.
    """
    out = np.array(f0_hz, dtype=float, copy=True)
    voiced = np.isfinite(out) & (out > 0)
    if not voiced.any():
        return out
    midi = 69 + 12 * np.log2(out[voiced] / 440.0)
    degrees = np.array(sorted({int(s) % 12 for s in scale_semis}), dtype=float)
    nearest_octave = degrees[None, :] + 12 * np.round((midi[:, None] - degrees[None, :]) / 12)
    candidates = np.concatenate((nearest_octave - 12, nearest_octave, nearest_octave + 12), axis=1)
    distance = np.abs(candidates - midi[:, None])
    closest = distance.min(axis=1, keepdims=True)
    target = np.where(distance <= closest + 1e-9, candidates, np.inf).min(axis=1)
    out[voiced] = 440.0 * 2.0 ** ((target - 69) / 12)
    return out


def _blend_pitch(f0_orig: np.ndarray, f0_quantised: np.ndarray, strength: float) -> np.ndarray:
    """Move each pitch toward its target by `strength` of the distance in cents.

    strength = 0 → original, 1 → target, 0.5 → halfway in cents (not in Hz).
    """
    strength = max(0.0, min(1.0, strength))
    out = np.array(f0_orig, dtype=float, copy=True)
    q = np.asarray(f0_quantised, dtype=float)
    ok = np.isfinite(out) & np.isfinite(q) & (out > 0) & (q > 0)
    out[ok] = out[ok] * (q[ok] / out[ok]) ** strength
    return out


def _point_corrections(points_hz, pyin_hz, pyin_prob, pyin_voiced, scale_semis: list[int],
                       strength: float, min_confidence: float) -> tuple[np.ndarray, dict]:
    """Correction in cents for each Praat pitch point, and how many points were left alone.

    A point moves only where pYIN calls the frame voiced with probability >=
    min_confidence and both trackers agree within TRACKER_AGREEMENT_CENTS.
    """
    points_hz = np.asarray(points_hz, dtype=float)
    pyin_hz = np.asarray(pyin_hz, dtype=float)
    confident = (np.asarray(pyin_voiced, dtype=bool)
                 & (np.asarray(pyin_prob, dtype=float) >= min_confidence)
                 & np.isfinite(pyin_hz) & (pyin_hz > 0)
                 & np.isfinite(points_hz) & (points_hz > 0))
    agree = np.zeros_like(confident)
    agree[confident] = (np.abs(1200 * np.log2(points_hz[confident] / pyin_hz[confident]))
                        <= TRACKER_AGREEMENT_CENTS)
    move = confident & agree
    cents = np.zeros(len(points_hz))
    if move.any():
        target = _blend_pitch(points_hz[move], _quantise_to_scale(points_hz[move], scale_semis), strength)
        cents[move] = 1200 * np.log2(target / points_hz[move])
    counts = {"corrected": int(move.sum()), "low_confidence": int((~confident).sum()),
              "tracker_disagreement": int((confident & ~agree).sum())}
    return cents, counts


def _read_tier(tier, tmp: Path) -> tuple[float, float, np.ndarray, np.ndarray]:
    """(xmin, xmax, times, values) of a Praat PitchTier, via its short text file."""
    path = tmp / "tier_in.PitchTier"
    call(tier, "Save as short text file", str(path))
    raw = path.read_bytes()
    text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8")
    numbers = [float(line) for line in text.splitlines()[2:] if line.strip()]
    xmin, xmax, n = numbers[0], numbers[1], int(numbers[2])
    pairs = np.array(numbers[3:3 + 2 * n], dtype=float).reshape(n, 2) if n else np.zeros((0, 2))
    return xmin, xmax, pairs[:, 0], pairs[:, 1]


def _write_tier(tmp: Path, xmin: float, xmax: float, times: np.ndarray, values: np.ndarray):
    path = tmp / "tier_out.PitchTier"
    lines = ['File type = "ooTextFile"', 'Object class = "PitchTier"', "",
             repr(float(xmin)), repr(float(xmax)), str(len(times))]
    for t, v in zip(times, values):
        lines += [repr(float(t)), repr(float(v))]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return parselmouth.read(str(path))


def _pyin_at(mono: np.ndarray, sr: int, times: np.ndarray, fmin_hz: float, fmax_hz: float):
    """pYIN F0, voicing flag and probability at the given times (nearest 10 ms frame)."""
    y = librosa.resample(mono, orig_sr=sr, target_sr=ANALYSIS_SR) if sr != ANALYSIS_SR else mono
    f0, voiced, prob = librosa.pyin(y, fmin=fmin_hz, fmax=fmax_hz, sr=ANALYSIS_SR,
                                    frame_length=PYIN_FRAME, hop_length=PYIN_HOP)
    k = np.clip(np.round(times * ANALYSIS_SR / PYIN_HOP).astype(int), 0, len(f0) - 1)
    return f0[k], voiced[k], prob[k]


def _range_warning(points_hz: np.ndarray, fmin_hz: float, fmax_hz: float) -> str | None:
    if not len(points_hz):
        return None
    low = float(np.mean(points_hz <= fmin_hz * (1 + RANGE_EDGE)))
    high = float(np.mean(points_hz >= fmax_hz * (1 - RANGE_EDGE)))
    notes = []
    if low > RANGE_WARN_FRACTION:
        notes.append(f"{low:.0%} of the pitch points lie within {RANGE_EDGE:.0%} of fmin "
                     f"({fmin_hz:g} Hz): the voice may go lower than the search range; lower --fmin")
    if high > RANGE_WARN_FRACTION:
        notes.append(f"{high:.0%} of the pitch points lie within {RANGE_EDGE:.0%} of fmax "
                     f"({fmax_hz:g} Hz): the voice may go higher than the search range; raise --fmax")
    return "; ".join(notes) or None


def _channels(data: np.ndarray, input_path: Path, downmix: bool) -> tuple[np.ndarray, str]:
    """Mono signal to correct and the channel policy used to write it back."""
    if data.shape[1] == 1:
        return data[:, 0], "mono"
    if data.shape[1] == 2 and np.array_equal(data[:, 0], data[:, 1]):
        return data[:, 0], "dual_mono"
    if data.shape[1] == 2 and downmix:
        return data.mean(axis=1), "downmix"
    if data.shape[1] == 2:
        raise ValueError(f"{input_path}: the two channels differ; pitch correction works on one "
                         "voice. Pass downmix=True (--downmix) to correct the channel average and "
                         "write one channel.")
    raise ValueError(f"{input_path}: expected mono or stereo audio, got {data.shape[1]} channels")


def _write_like_input(path: Path, mono: np.ndarray, policy: str, sr: int, subtype: str):
    out = np.column_stack((mono, mono)) if policy == "dual_mono" else mono[:, None]
    sf.write(str(path), out, sr, subtype=subtype)


@record_operation("apply_pitch_correct")
def apply_pitch_correct(
    input_path: Path,
    output_dir: Path,
    scale_root: str,
    scale_mode: str,
    strength: float,
    fmin_hz: float = 65.0,
    fmax_hz: float = 1100.0,
    preset_name: str | None = None,
    min_confidence: float = 0.5,
    downmix: bool = False,
) -> dict:
    if not _HAS_PARSELMOUTH:
        raise ImportError("praat-parselmouth not available — pip install praat-parselmouth "
                          "(it is listed in requirements.txt)")
    scale_semis = _build_scale(scale_root, scale_mode)
    strength = max(0.0, min(1.0, float(strength)))
    data, sr = sf.read(str(input_path), always_2d=True, dtype="float64")
    if not data.size or not np.isfinite(data).all():
        raise ValueError(f"{input_path}: expected finite, non-empty audio")
    mono, policy = _channels(data, input_path, downmix)
    in_subtype = sf.info(str(input_path)).subtype
    copy_subtype = in_subtype if sf.check_format("WAV", in_subtype) else "FLOAT"

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / (input_path.stem + "_pitched.wav")
    stats = {"pitch_points": 0, "corrected_points": 0, "skipped_low_confidence": 0,
             "skipped_tracker_disagreement": 0, "mean_cents_shift": 0.0, "peak_cents_shift": 0.0,
             "measured": None, "range_warning": None}
    bypass_reason = "strength is 0" if strength == 0 else None

    if bypass_reason is None:
        sound = parselmouth.Sound(mono, sampling_frequency=sr)
        manipulation = call(sound, "To Manipulation", TIME_STEP_S, fmin_hz, fmax_hz)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            xmin, xmax, times, hz = _read_tier(call(manipulation, "Extract pitch tier"), tmp)
            pyin_hz, pyin_voiced, pyin_prob = (_pyin_at(mono, sr, times, fmin_hz, fmax_hz) if len(times)
                                               else (np.zeros(0), np.zeros(0, bool), np.zeros(0)))
            cents, counts = _point_corrections(hz, pyin_hz, pyin_prob, pyin_voiced, scale_semis,
                                               strength, min_confidence)
            moved = cents != 0
            stats.update(pitch_points=int(len(times)), corrected_points=counts["corrected"],
                         skipped_low_confidence=counts["low_confidence"],
                         skipped_tracker_disagreement=counts["tracker_disagreement"],
                         range_warning=_range_warning(hz, fmin_hz, fmax_hz))
            if not moved.any():
                bypass_reason = "no confident pitch point to correct"
            else:
                stats["mean_cents_shift"] = round(float(np.mean(cents[moved])), 1)
                stats["peak_cents_shift"] = round(float(np.max(np.abs(cents[moved]))), 1)
                tier = _write_tier(tmp, xmin, xmax, times, hz * 2.0 ** (cents / 1200))
                call([tier, manipulation], "Replace pitch tier")
                corrected = call(manipulation, "Get resynthesis (overlap-add)").values[0]
                corrected = np.pad(corrected, (0, max(0, len(mono) - len(corrected))))[: len(mono)]
                _write_like_input(output_path, corrected, policy, sr, "FLOAT")
                stats["measured"] = _measure(corrected, sr, times[moved], hz[moved], cents[moved],
                                             fmin_hz, fmax_hz)

    if bypass_reason is not None:
        _write_like_input(output_path, mono, policy, sr, copy_subtype)

    report = {
        "input": str(input_path),
        "output": str(output_path),
        "preset": preset_name,
        "settings": {
            "scale_root": scale_root,
            "scale_mode": scale_mode,
            "strength": strength,
            "fmin_hz": fmin_hz,
            "fmax_hz": fmax_hz,
            "min_confidence": min_confidence,
            "downmix": downmix,
        },
        "channel_policy": policy,
        "bypassed": bypass_reason is not None,
        "bypass_reason": bypass_reason,
        "engine": {
            "pitch_points": "Praat To Manipulation (autocorrelation, 10 ms)",
            "second_opinion": f"librosa.pyin at {ANALYSIS_SR} Hz, 10 ms; agreement within "
                              f"{TRACKER_AGREEMENT_CENTS:g} cents",
            "resynthesis": "Praat overlap-add (TD-PSOLA) on the original pulses",
            "praat": getattr(parselmouth, "PRAAT_VERSION", None),
            "parselmouth": getattr(parselmouth, "__version__", None),
        },
        "stats": stats,
        "sample_rate": sr,
    }
    (output_dir / "pitch_correct_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def _measure(corrected: np.ndarray, sr: int, times: np.ndarray, before_hz: np.ndarray,
             requested_cents: np.ndarray, fmin_hz: float, fmax_hz: float) -> dict:
    """Achieved minus requested correction at the corrected points, from Praat's pitch of the output."""
    pitch = call(parselmouth.Sound(corrected, sampling_frequency=sr), "To Pitch", TIME_STEP_S,
                 fmin_hz, fmax_hz)
    after = np.array([call(pitch, "Get value at time", float(t), "Hertz", "linear") for t in times])
    ok = np.isfinite(after) & (after > 0)
    if not ok.any():
        return {"points": 0, "median_error_cents": None, "p95_abs_error_cents": None}
    error = 1200 * np.log2(after[ok] / before_hz[ok]) - requested_cents[ok]
    return {"points": int(ok.sum()), "median_error_cents": round(float(np.median(error)), 1),
            "p95_abs_error_cents": round(float(np.percentile(np.abs(error), 95)), 1)}


def _load_preset(name: str) -> dict:
    if name in PRESETS:
        return PRESETS[name]
    path = PRESETS_DIR / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    raise ValueError(f"Unknown preset: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Vocal pitch correction to a scale (Praat pitch points with a pYIN second "
                    "opinion, Praat overlap-add resynthesis).",
    )
    parser.add_argument("input", nargs="?", type=Path, help="Input vocal WAV (mono)")
    parser.add_argument("--output-dir", type=Path, required=False)
    parser.add_argument("--scale-root", default="A", help="Scale root note (C, C#, D, ... B, or flat: Bb, Eb)")
    parser.add_argument("--scale-mode", default="minor",
                        choices=list(_SCALE_DEGREES),
                        help="Scale mode (default: minor)")
    parser.add_argument("--strength", type=float, default=None,
                        help="Pitch correction strength 0..1 (0=no correction, 1=full snap)")
    parser.add_argument("--preset", choices=list(PRESETS), default=None)
    parser.add_argument("--fmin", type=float, default=65.0, help="Lower vocal pitch bound (Hz)")
    parser.add_argument("--fmax", type=float, default=1100.0, help="Upper vocal pitch bound (Hz)")
    parser.add_argument("--min-confidence", type=float, default=0.5,
                        help="pYIN voicing probability a point needs before it is corrected (0..1)")
    parser.add_argument("--downmix", action="store_true",
                        help="Correct the average of a stereo file with different channels (writes mono)")
    parser.add_argument("--list-presets", action="store_true")
    args = parser.parse_args()

    if args.list_presets:
        for name, p in PRESETS.items():
            print(f"  {name:<28} strength={p['strength']}  — {p['description']}")
        return

    if not args.input or not args.output_dir:
        parser.error("input and --output-dir required")
    if not 0.0 <= args.min_confidence <= 1.0 or not math.isfinite(args.min_confidence):
        parser.error("--min-confidence must be between 0 and 1")

    if args.preset:
        p = _load_preset(args.preset)
        strength = p["strength"]
    else:
        strength = args.strength if args.strength is not None else 0.7

    if args.strength is not None:
        strength = args.strength

    apply_pitch_correct(
        args.input, args.output_dir,
        scale_root=args.scale_root,
        scale_mode=args.scale_mode,
        strength=strength,
        fmin_hz=args.fmin, fmax_hz=args.fmax,
        preset_name=args.preset,
        min_confidence=args.min_confidence,
        downmix=args.downmix,
    )


if __name__ == "__main__":
    main()
