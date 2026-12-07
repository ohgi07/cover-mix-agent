"""apply_pitch_correct: scale targets in continuous pitch, cents-space strength,
confidence gating, no-op passthrough, channel policy, and measured accuracy,
including at the edges of sung notes (no pull toward 0 Hz)."""

import json
import sys
from pathlib import Path

import numpy as np
import parselmouth
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import apply_pitch_correct as apc  # noqa: E402
from apply_pitch_correct import (_blend_pitch, _build_scale, _quantise_to_scale,  # noqa: E402
                                 apply_pitch_correct)

SR = 48000
A3, E4 = 220.0, 329.6276


def _midi_to_hz(m):
    return 440.0 * 2 ** ((np.asarray(m, dtype=float) - 69) / 12)


def _cents(a, b):
    return 1200 * np.log2(np.asarray(a, dtype=float) / np.asarray(b, dtype=float))


def _voice(f0, seconds, sr=SR):
    """Harmonic tone with 15 ms fades, a stand-in for a sustained sung vowel."""
    t = np.arange(int(seconds * sr)) / sr
    phase = 2 * np.pi * f0 * t
    y = sum((0.6 / k) * np.sin(k * phase) for k in range(1, 16))
    fade = int(0.015 * sr)
    env = np.ones_like(y)
    env[:fade] = np.linspace(0, 1, fade)
    env[-fade:] = np.linspace(1, 0, fade)
    return 0.3 * env * y / np.max(np.abs(y))


def _gap(seconds, sr=SR):
    return np.zeros(int(seconds * sr))


def _detuned_song():
    """Two notes, 35 cents sharp of A3 and 30 cents flat of E4, separated by silence.

    Returns the signal and the (start, end, target_hz) of each note.
    """
    parts, notes, t = [_gap(0.1)], [], 0.1
    for hz, target in ((A3 * 2 ** (35 / 1200), A3), (E4 * 2 ** (-30 / 1200), E4)):
        parts.append(_voice(hz, 0.6))
        notes.append((t, t + 0.6, target))
        t += 0.6
        parts.append(_gap(0.25))
        t += 0.25
    return np.concatenate(parts), notes


def _write(path, data, subtype="PCM_24"):
    sf.write(path, data, SR, subtype=subtype)
    return path


def _pitch_errors(path, notes, edge_s=0.05):
    """Cents from each note's target, split into note edges and note interiors."""
    y, sr = sf.read(path, dtype="float64", always_2d=True)
    pitch = parselmouth.Sound(y[:, 0], sampling_frequency=sr).to_pitch_ac(
        time_step=0.005, pitch_floor=65, pitch_ceiling=1100)
    edges, interior = [], []
    for start, end, target in notes:
        for t in np.arange(start + 0.02, end - 0.02, 0.005):
            hz = pitch.get_value_at_time(t)
            if not np.isfinite(hz):
                continue
            err = abs(_cents(hz, target))
            (edges if min(t - start, end - t) < edge_s else interior).append(err)
    return np.array(edges), np.array(interior)


# ---------------------------------------------------------------- scale targets and strength

def test_quantise_picks_the_nearest_scale_pitch_by_continuous_distance():
    c_major = _build_scale("C", "major")
    # 61.4 is 0.6 semitone below D (in scale) and 1.4 above C: D is nearer.
    out = _quantise_to_scale(_midi_to_hz([61.4]), c_major)
    assert abs(_cents(out[0], _midi_to_hz(62))) < 0.01


def test_quantise_ties_go_to_the_lower_note():
    c_major = _build_scale("C", "major")
    out = _quantise_to_scale(_midi_to_hz([63.0]), c_major)       # D#: halfway between D and E
    assert abs(_cents(out[0], _midi_to_hz(62))) < 0.01


def test_strength_blends_in_cents_not_hz():
    out = _blend_pitch(np.array([100.0]), np.array([200.0]), 0.5)
    assert abs(out[0] - 100 * np.sqrt(2)) < 1e-6                 # half of an octave is a tritone


# ---------------------------------------------------------------- which points move

def test_point_corrections_move_only_confident_points_where_both_trackers_agree():
    a_minor = _build_scale("A", "minor")
    sharp = A3 * 2 ** (35 / 1200)
    praat = np.array([sharp, sharp, sharp, sharp, sharp])
    pyin = np.array([sharp, sharp, sharp / 2, np.nan, sharp])
    prob = np.array([0.9, 0.3, 0.9, 0.0, 0.9])
    voiced = np.array([True, True, True, False, False])
    cents, counts = apc._point_corrections(praat, pyin, prob, voiced, a_minor, strength=0.5,
                                           min_confidence=0.5)
    assert cents[0] == pytest.approx(-17.5, abs=0.01)             # half of the 35-cent error
    assert list(cents[1:]) == [0.0, 0.0, 0.0, 0.0]
    assert counts == {"corrected": 1, "low_confidence": 3, "tracker_disagreement": 1}


# ---------------------------------------------------------------- rendering

def test_strength_zero_copies_the_input_samples(tmp_path):
    song, _ = _detuned_song()
    src = _write(tmp_path / "vocal.wav", song)
    report = apply_pitch_correct(src, tmp_path / "out", "A", "minor", strength=0.0)
    assert report["bypassed"] is True
    a, _ = sf.read(src, dtype="float64")
    b, _ = sf.read(report["output"], dtype="float64")
    np.testing.assert_array_equal(a, b)


def test_correction_lands_on_the_scale_including_note_edges(tmp_path):
    song, notes = _detuned_song()
    src = _write(tmp_path / "vocal.wav", song)
    report = apply_pitch_correct(src, tmp_path / "out", "A", "minor", strength=1.0)
    edges, interior = _pitch_errors(report["output"], notes)
    before_edges, before_interior = _pitch_errors(src, notes)
    assert np.median(before_interior) > 25                       # the input really is detuned
    assert np.percentile(interior, 95) < 8
    assert np.percentile(edges, 95) < 15


def test_a_small_correction_keeps_the_singers_own_contour(tmp_path):
    """An in-tune vibrato note with a tiny strength must come out with its own pitch curve:
    the correction is applied to the voice, the tracker's coarse curve is not imposed."""
    t = np.arange(int(1.2 * SR)) / SR
    phase = 2 * np.pi * np.cumsum(A3 * 2 ** (30 * np.sin(2 * np.pi * 5.5 * t) / 1200)) / SR
    y = sum((0.6 / k) * np.sin(k * phase) for k in range(1, 16))
    y = 0.3 * y / np.max(np.abs(y))
    fade = int(0.02 * SR)
    y[:fade] *= np.linspace(0, 1, fade)
    y[-fade:] *= np.linspace(1, 0, fade)
    src = _write(tmp_path / "vib.wav", np.concatenate((_gap(0.1), y, _gap(0.1))))
    report = apply_pitch_correct(src, tmp_path / "out", "A", "minor", strength=0.01)

    def contour(path):
        a, sr = sf.read(path, dtype="float64", always_2d=True)
        p = parselmouth.Sound(a[:, 0], sampling_frequency=sr).to_pitch_ac(
            time_step=0.005, pitch_floor=65, pitch_ceiling=1100)
        return np.array([p.get_value_at_time(x) for x in np.arange(0.2, 1.2, 0.005)])

    before, after = contour(src), contour(report["output"])
    ok = np.isfinite(before) & np.isfinite(after)
    diff = _cents(after[ok], before[ok])
    # Praat's own resynthesis of an unchanged curve measures about 1 cent RMS here;
    # imposing the pYIN curve (the earlier psola path) measured 2.1 cents.
    assert np.sqrt(np.mean(diff ** 2)) < 1.5


def test_a_tracker_octave_error_does_not_move_the_voice(tmp_path, monkeypatch):
    """pYIN occasionally reports a voiced frame an octave off. The voice must not follow it."""
    real_pyin = apc.librosa.pyin
    window = (0.40, 0.46)

    def pyin_with_octave_error(y, *args, sr=22050, hop_length=None, frame_length=2048, **kwargs):
        f0, flag, prob = real_pyin(y, *args, sr=sr, hop_length=hop_length, frame_length=frame_length,
                                   **kwargs)
        times = np.arange(len(f0)) * (hop_length or frame_length // 4) / sr
        wrong = (times >= window[0]) & (times < window[1]) & flag
        f0, prob = f0.copy(), prob.copy()
        f0[wrong] *= 2
        prob[wrong] = 0.95
        return f0, flag, prob

    monkeypatch.setattr(apc.librosa, "pyin", pyin_with_octave_error)
    sharp = A3 * 2 ** (35 / 1200)
    song = np.concatenate((_gap(0.1), _voice(sharp, 0.8), _gap(0.1)))
    src = _write(tmp_path / "vocal.wav", song)
    report = apply_pitch_correct(src, tmp_path / "out", "A", "minor", strength=1.0)
    y, sr = sf.read(report["output"], dtype="float64", always_2d=True)
    pitch = parselmouth.Sound(y[:, 0], sampling_frequency=sr).to_pitch_ac(
        time_step=0.005, pitch_floor=65, pitch_ceiling=1100)
    inside = [pitch.get_value_at_time(t) for t in np.arange(window[0] + 0.01, window[1] - 0.01, 0.005)]
    inside = np.array([hz for hz in inside if np.isfinite(hz)])
    assert len(inside) > 3
    assert np.all(np.abs(_cents(inside, sharp)) < 50)              # left alone, not an octave up


def test_report_measures_the_achieved_correction(tmp_path):
    song, _ = _detuned_song()
    src = _write(tmp_path / "vocal.wav", song)
    stats = apply_pitch_correct(src, tmp_path / "out", "A", "minor", strength=1.0)["stats"]
    assert stats["corrected_points"] > 50
    measured = stats["measured"]
    assert measured["points"] > 50
    assert abs(measured["median_error_cents"]) < 5
    assert measured["p95_abs_error_cents"] < 15


def test_pitch_near_the_search_range_is_reported(tmp_path):
    src = _write(tmp_path / "low.wav", np.concatenate((_gap(0.1), _voice(82.0, 0.8), _gap(0.1))))
    report = apply_pitch_correct(src, tmp_path / "out", "E", "minor", strength=0.5,
                                 fmin_hz=80.0, fmax_hz=600.0)
    assert report["stats"]["range_warning"]
    assert "fmin" in report["stats"]["range_warning"]


# ---------------------------------------------------------------- channels

def test_stereo_with_different_channels_is_refused_without_downmix(tmp_path):
    song, _ = _detuned_song()
    src = _write(tmp_path / "st.wav", np.column_stack((song, 0.5 * song)))
    with pytest.raises(ValueError, match="downmix"):
        apply_pitch_correct(src, tmp_path / "out", "A", "minor", strength=1.0)


def test_dual_mono_stays_two_identical_channels(tmp_path):
    song, _ = _detuned_song()
    src = _write(tmp_path / "dm.wav", np.column_stack((song, song)))
    report = apply_pitch_correct(src, tmp_path / "out", "A", "minor", strength=1.0)
    y, _ = sf.read(report["output"], always_2d=True)
    assert y.shape[1] == 2
    np.testing.assert_array_equal(y[:, 0], y[:, 1])
    assert report["channel_policy"] == "dual_mono"


def test_downmix_writes_one_channel_and_says_so(tmp_path):
    song, _ = _detuned_song()
    src = _write(tmp_path / "st.wav", np.column_stack((song, 0.5 * song)))
    report = apply_pitch_correct(src, tmp_path / "out", "A", "minor", strength=1.0, downmix=True)
    assert sf.info(report["output"]).channels == 1
    assert report["channel_policy"] == "downmix"
    record = json.loads((Path(report["output"]).with_suffix(".operation.json")).read_text(encoding="utf-8"))
    assert record["args"]["kwargs"]["downmix"] is True
