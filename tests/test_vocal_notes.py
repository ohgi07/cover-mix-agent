"""vocal_notes: note segmentation on a 10 ms pitch track (steps split, vibrato, drift, glides,
dropouts and tracker glitches do not), per-note description, the Praat cross-check, and the full
RMVPE run when the ONNX model is available (CMA_RMVPE_ONNX)."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import vocal_notes as vn  # noqa: E402

SR = 48000
HOP = 0.01


def _flat(level_c, seconds):
    return np.full(int(round(seconds / HOP)), float(level_c))


def _bounds(notes):
    return [(a, b) for a, b in notes]


# ---------------------------------------------------------------------------
# segment_notes: frame-level cents (NaN = unvoiced) -> [(first_frame, end_frame)]
# ---------------------------------------------------------------------------

def test_pitch_steps_start_new_notes():
    c = np.concatenate([_flat(6000, 0.3), _flat(6200, 0.3), _flat(6400, 0.3)])
    c += np.random.default_rng(0).normal(0, 3, len(c))
    assert _bounds(vn.segment_notes(c)) == [(0, 30), (30, 60), (60, 90)]


def test_vibrato_and_drift_do_not_split_a_note():
    t = np.arange(150) * HOP
    c = 6000 + 60 * np.sin(2 * np.pi * 5.5 * t) + 80 * t / t[-1]
    assert _bounds(vn.segment_notes(c)) == [(0, 150)]


def test_slow_wide_vibrato_does_not_split_a_note():
    t = np.arange(200) * HOP
    c = 6000 + 70 * np.sin(2 * np.pi * 4.5 * t)
    assert len(vn.segment_notes(c)) == 1


def test_glide_belongs_to_the_note_it_leads_into():
    c = np.concatenate([_flat(6000, 0.3), np.linspace(6000, 6400, 10), _flat(6400, 0.3)])
    (a0, b0), (a1, b1) = vn.segment_notes(c)
    assert (a0, b1) == (0, 70)
    assert abs(b0 - 30) <= 2 and a1 == b0


def test_unvoiced_gap_splits_but_a_dropout_does_not():
    gap = np.full(5, np.nan)
    c = np.concatenate([_flat(6000, 0.2), gap, _flat(6000, 0.2)])
    assert _bounds(vn.segment_notes(c)) == [(0, 20), (25, 45)]
    dropout = np.concatenate([_flat(6000, 0.2), np.full(2, np.nan), _flat(6000, 0.2)])
    assert _bounds(vn.segment_notes(dropout)) == [(0, 42)]


def test_fast_flat_notes_are_kept():
    c = np.concatenate([_flat(v, 0.08) for v in (6000, 6200, 6400, 6200, 6000)])
    assert len(vn.segment_notes(c)) == 5


def test_neighbour_tone_is_not_mistaken_for_vibrato():
    c = np.concatenate([_flat(6200, 0.3), _flat(6400, 0.1), _flat(6200, 0.3)])
    assert len(vn.segment_notes(c)) == 3


def test_blip_shorter_than_a_note_and_octave_glitch_do_not_split():
    c = _flat(6000, 0.6)
    c[20:24] = 6200            # 40 ms excursion
    c[40:43] = 7200            # 30 ms octave error
    assert _bounds(vn.segment_notes(c)) == [(0, 60)]


def test_very_short_voiced_run_is_dropped():
    c = np.concatenate([np.full(10, np.nan), _flat(6000, 0.02), np.full(10, np.nan), _flat(6000, 0.3)])
    assert _bounds(vn.segment_notes(c)) == [(22, 52)]


def test_threshold_controls_what_counts_as_a_new_note():
    c = np.concatenate([_flat(6000, 0.3), _flat(6060, 0.3)])
    assert len(vn.segment_notes(c, threshold_cents=50)) == 2
    assert len(vn.segment_notes(c, threshold_cents=80)) == 1


# ---------------------------------------------------------------------------
# describe_note
# ---------------------------------------------------------------------------

def test_centre_is_the_median_of_the_middle_of_the_note():
    c = np.concatenate([np.linspace(6700, 6960, 10), _flat(6960, 0.4), np.linspace(6960, 6800, 10)])
    d = vn.describe_note(c, np.full(len(c), 0.9), c.copy(), 0, len(c))
    assert d["centre_midi"] == pytest.approx(69.6, abs=0.005)
    assert d["iqr_c"] < 5


def test_drift_and_vibrato_are_measured():
    t = np.arange(100) * HOP
    c = 6000 + 80 * t / t[-1] + 50 * np.sin(2 * np.pi * 5.5 * t)
    d = vn.describe_note(c, np.full(len(c), 0.9), c.copy(), 0, len(c))
    assert d["drift_c"] == pytest.approx(80, abs=10)
    assert d["vibrato_rate_hz"] == pytest.approx(5.5, abs=0.4)
    assert d["vibrato_extent_c"] == pytest.approx(50, abs=8)


def test_vibrato_is_measured_past_a_glide_at_the_note_end():
    t = np.arange(60) * HOP
    c = 6000 + 40 * np.sin(2 * np.pi * 5.5 * t)
    c[-10:] += np.linspace(0, -300, 10)
    d = vn.describe_note(c, np.full(60, 0.9), c.copy(), 0, 60)
    assert d["vibrato_rate_hz"] == pytest.approx(5.5, abs=0.4)
    assert d["vibrato_extent_c"] == pytest.approx(40, abs=8)


def test_glides_and_irregular_wobble_are_not_vibrato():
    scoop = np.concatenate([np.linspace(5800, 6000, 8), _flat(6000, 0.52)])
    d = vn.describe_note(scoop, np.full(60, 0.9), scoop.copy(), 0, 60)
    assert d["vibrato_rate_hz"] is None
    wobble = 6000 + np.cumsum(np.random.default_rng(3).normal(0, 6, 150))
    wobble -= np.linspace(0, wobble[-1] - 6000, 150)
    d = vn.describe_note(wobble, np.full(150, 0.9), wobble.copy(), 0, 150)
    assert d["vibrato_rate_hz"] is None


def test_no_vibrato_on_short_or_steady_notes():
    steady = 6000 + np.random.default_rng(1).normal(0, 2, 80)
    d = vn.describe_note(steady, np.full(80, 0.9), steady.copy(), 0, 80)
    assert d["vibrato_rate_hz"] is None and d["vibrato_extent_c"] is None
    t = np.arange(20) * HOP
    short = 6000 + 50 * np.sin(2 * np.pi * 5.5 * t)
    d = vn.describe_note(short, np.full(20, 0.9), short.copy(), 0, 20)
    assert d["vibrato_rate_hz"] is None


def test_praat_agreement_and_flags():
    c = _flat(6000, 0.5)
    praat = c.copy()
    praat[:20] = c[:20] + 1200          # octave error on 40 % of the note
    d = vn.describe_note(c, np.full(50, 0.9), praat, 0, 50)
    assert d["praat_agreement"] == pytest.approx(0.6, abs=0.01)
    assert d["praat_voiced"] == 1.0
    assert "tracker_disagreement" in d["flags"]
    short = vn.describe_note(_flat(6000, 0.08), np.full(8, 0.9), _flat(6000, 0.08), 0, 8)
    assert "short" in short["flags"]


def test_praat_silence_is_reported_apart_from_pitch_disagreement():
    c = _flat(6000, 0.5)
    edges = c.copy()
    edges[:15] = np.nan                 # Praat unvoiced on 30 % (onset): no flag
    d = vn.describe_note(c, np.full(50, 0.9), edges, 0, 50)
    assert d["praat_agreement"] == 1.0 and d["praat_voiced"] == pytest.approx(0.7)
    assert d["flags"] == []
    mostly = c.copy()
    mostly[:30] = np.nan                # Praat unvoiced on 60 %
    d = vn.describe_note(c, np.full(50, 0.9), mostly, 0, 50)
    assert d["flags"] == ["praat_unvoiced"]


# ---------------------------------------------------------------------------
# RMVPE front end and decoder (no model needed)
# ---------------------------------------------------------------------------

def test_decoder_reads_the_salience_peak_as_cents():
    hidden = np.zeros((3, 360), dtype=np.float32)
    hidden[0, 180] = 1.0                       # bin 180 -> 20 * 180 + 1997.38 cents above 10 Hz
    hidden[1, 100] = 0.02                      # below the voicing threshold
    f0, sal = vn.decode_salience(hidden)
    assert f0[0] == pytest.approx(10 * 2 ** ((20 * 180 + 1997.3794084376191) / 1200), rel=1e-6)
    assert f0[1] == 0 and f0[2] == 0
    assert sal[0] == pytest.approx(1.0)


def test_chunked_inference_matches_one_pass():
    rng = np.random.default_rng(2)
    mel = rng.normal(size=(1, 128, 5000)).astype(np.float32)

    def net(m):                                 # a causal-free local operator: output depends on +-3 frames
        k = np.ones(7) / 7
        x = m[0].mean(0)
        y = np.convolve(np.pad(x, 3, mode="edge"), k, mode="valid")
        return np.repeat(y[None, :, None], 360, axis=2)

    whole = vn.infer_salience(net, mel, chunk=10**6)
    parts = vn.infer_salience(net, mel, chunk=2000, context=100)
    assert parts.shape == (5000, 360)
    np.testing.assert_allclose(parts, whole, atol=1e-6)


# ---------------------------------------------------------------------------
# Unvoiced gaps: frame features, segments and onset kinds
# ---------------------------------------------------------------------------

def _tone(seconds, f0=220.0, level=0.3):
    """Steady harmonic vowel (harmonics to 8 kHz, 1/k amplitudes): little energy above 4 kHz."""
    t = np.arange(int(round(seconds * SR))) / SR
    y = sum(np.sin(2 * np.pi * k * f0 * t) / k for k in range(1, int(8000 // f0) + 1))
    return level * y / np.max(np.abs(y))


def _noise(seconds, kind, level, seed):
    """'hiss': white noise high-passed at 4 kHz (an s); 'breath': white noise through a one-pole
    low-pass at 2 kHz (broadband, about a quarter of its power above 4 kHz); 'floor': room rumble
    low-passed at 300 Hz."""
    from scipy.signal import butter, sosfilt
    x = np.random.default_rng(seed).normal(0, 1, int(round(seconds * SR)))
    if kind == "hiss":
        x = sosfilt(butter(4, 4000, "highpass", fs=SR, output="sos"), x)
    elif kind == "breath":
        x = sosfilt(butter(1, 2000, "lowpass", fs=SR, output="sos"), x)
    else:
        x = sosfilt(butter(2, 300, "lowpass", fs=SR, output="sos"), x)
    return level * x / np.sqrt(np.mean(x ** 2))


def _frames(seconds):
    return int(round(seconds / HOP))


def _classify(pieces, floor_level=0.0):
    """Concatenate (kind, seconds) pieces; 'vowel' pieces are the notes. Returns the note frame
    ranges, the segments and the onset kinds."""
    audio, parts, k = [], [], 0
    for i, (kind, seconds) in enumerate(pieces):
        n = int(round(seconds * SR))
        if kind == "vowel":
            audio.append(_tone(seconds))
            parts.append((k, k + _frames(seconds)))
        elif kind == "tail":                     # the vowel going on, 20 dB down, unpitched for the tracker
            audio.append(_tone(seconds, level=0.03))
        elif kind == "silence":
            audio.append(np.zeros(n))
        else:
            audio.append(_noise(seconds, kind, {"hiss": 0.05, "breath": 0.01}[kind], seed=i))
        k += _frames(seconds)
    mono = np.concatenate(audio)
    if floor_level:
        mono = mono + _noise(len(mono) / SR, "floor", floor_level, seed=99)
    level, hf = vn.frame_features(mono, SR, k)
    segments, onsets = vn.classify_gaps(parts, level, hf)
    return parts, segments, onsets


def _kinds(segments):
    return [(s["kind"], s["note"], s["side"]) for s in segments]


def test_frame_features_read_level_and_high_frequency_share():
    mono = np.concatenate([_tone(0.3), _noise(0.3, "hiss", 0.05, 1), np.zeros(int(0.3 * SR))])
    level, hf = vn.frame_features(mono, SR, 90)
    assert len(level) == len(hf) == 90
    assert hf[5:25].max() < 0.08 and hf[35:55].min() > 0.9        # vowel / s
    assert level[5:25] == pytest.approx(20 * np.log10(np.sqrt(np.mean(_tone(0.3) ** 2))), abs=1.0)
    assert level[35:55] == pytest.approx(20 * np.log10(0.05), abs=1.5)
    assert level[65:85].max() < -100


def test_consonant_breath_and_silence_in_gaps_are_classified():
    parts, segments, onsets = _classify(
        [("silence", 0.2), ("hiss", 0.08), ("vowel", 0.4), ("silence", 0.25), ("breath", 0.3),
         ("silence", 0.15), ("vowel", 0.4), ("silence", 0.2)], floor_level=0.0005)
    assert _kinds(segments) == [("silence", None, None), ("consonant", 0, "before"), ("silence", None, None),
                                ("breath", 1, "before"), ("silence", None, None), ("silence", None, None)]
    consonant, breath = segments[1], segments[3]
    assert abs(consonant["a"] - 20) <= 2 and consonant["b"] == parts[0][0]
    assert abs(breath["a"] - 93) <= 2 and abs(breath["b"] - 123) <= 2
    assert segments[-1]["b"] == parts[-1][1] + 20                  # the trailing gap runs to the end
    assert onsets == ["after_consonant", "after_silence"]


def test_a_breath_in_a_pause_belongs_to_the_next_note_even_when_nearer_the_last():
    _, segments, onsets = _classify([("vowel", 0.4), ("silence", 0.08), ("breath", 0.3), ("silence", 0.25),
                                     ("vowel", 0.4)], floor_level=0.0005)
    assert ("breath", 1, "before") in _kinds(segments)
    assert onsets[1] == "after_silence"


def test_room_noise_is_silence_not_voice():
    _, segments, _ = _classify([("vowel", 0.4), ("silence", 0.5), ("vowel", 0.4)], floor_level=0.002)
    assert _kinds(segments) == [("silence", None, None)]


def test_tail_and_consonant_in_one_gap_go_to_their_own_notes():
    parts, segments, onsets = _classify([("vowel", 0.4), ("tail", 0.05), ("hiss", 0.07), ("vowel", 0.4)])
    assert _kinds(segments) == [("voice", 0, "after"), ("consonant", 1, "before")]
    assert segments[0]["a"] == parts[0][1] and segments[1]["b"] == parts[1][0]
    assert abs(segments[0]["b"] - (parts[0][1] + 5)) <= 2
    assert onsets == ["after_silence", "after_consonant"]


def test_onset_kinds_mark_pitch_changes_and_short_noise_as_consonant():
    parts, segments, onsets = _classify([("vowel", 0.3), ("vowel", 0.3), ("silence", 0.3), ("breath", 0.05),
                                         ("vowel", 0.3)])
    assert parts[0][1] == parts[1][0]
    assert onsets == ["after_silence", "pitch_change", "after_consonant"]   # 50 ms of breath noise: an h
    assert _kinds(segments)[-1] == ("consonant", 2, "before")


def test_energy_onset_is_the_start_of_the_attached_consonant():
    parts, segments, _ = _classify([("silence", 0.2), ("hiss", 0.1), ("vowel", 0.3), ("silence", 0.2),
                                    ("breath", 0.3), ("silence", 0.1), ("vowel", 0.3)])
    starts = vn.energy_onsets(parts, segments)
    assert abs(starts[0] - 20) <= 2                     # the s
    assert starts[1] == parts[1][0]                     # a breath before a pause is not the syllable


def test_a_consonant_within_20_ms_of_its_note_is_joined_to_it():
    # 30 ms holes: two frames below the threshold once the 20 ms window has smeared the edges
    parts, segments, onsets = _classify([("vowel", 0.3), ("silence", 0.3), ("hiss", 0.08), ("silence", 0.03),
                                         ("vowel", 0.3), ("silence", 0.03), ("tail", 0.1), ("silence", 0.2)])
    assert onsets[1] == "after_consonant"
    assert abs(vn.energy_onsets(parts, segments)[1] - (parts[1][0] - 11)) <= 1
    assert ("consonant", 1, "before") in _kinds(segments) and ("voice", 1, "after") in _kinds(segments)
    tail = next(s for s in segments if s["kind"] == "voice")
    assert tail["a"] == parts[1][1]                                   # no 20 ms of "silence" left in between


def test_no_notes_gives_one_silence_segment():
    level, hf = vn.frame_features(np.zeros(SR), SR, 100)
    segments, onsets = vn.classify_gaps([], level, hf)
    assert _kinds(segments) == [("silence", None, None)] and onsets == []
    assert (segments[0]["a"], segments[0]["b"]) == (0, 100)


# ---------------------------------------------------------------------------
# Full run with the real model
# ---------------------------------------------------------------------------

MODEL = os.environ.get("CMA_RMVPE_ONNX")
needs_model = pytest.mark.skipif(not MODEL or not Path(MODEL).is_file(),
                                 reason="set CMA_RMVPE_ONNX to the RMVPE ONNX model to run")


def _voice(f0, seconds):
    """Harmonic tone with a light 5.5 Hz, +-15 cent vibrato (RMVPE drops voicing on a perfectly
    static tone after a few hundred ms; sung vowels are never that static)."""
    t = np.arange(int(seconds * SR)) / SR
    phase = 2 * np.pi * np.cumsum(f0 * 2 ** (15 * np.sin(2 * np.pi * 5.5 * t) / 1200)) / SR
    y = sum((0.6 / k) * np.sin(k * phase) for k in range(1, 16))
    fade = int(0.015 * SR)
    env = np.ones_like(y)
    env[:fade] = np.linspace(0, 1, fade)
    env[-fade:] = np.linspace(1, 0, fade)
    return 0.3 * env * y / np.max(np.abs(y))


@needs_model
def test_full_run_finds_the_sung_notes(tmp_path):
    midi = [57.0, 60.3, 63.8]                   # A3, C4 +30 c, E4 -20 c
    gap = np.zeros(int(0.15 * SR))
    mono = np.concatenate([gap] + sum(([_voice(440 * 2 ** ((m - 69) / 12), 0.4), gap] for m in midi), []))
    stereo = np.column_stack((mono, 0.5 * mono))     # different channels: analysed as their average
    wav = tmp_path / "take.wav"
    sf.write(wav, np.concatenate([np.zeros((SR // 2, 2)), stereo]), SR, subtype="PCM_24")

    report = vn.vocal_notes(wav, tmp_path / "out", model_path=Path(MODEL), start_s=0.4)

    notes = json.loads((tmp_path / "out" / "notes.json").read_text(encoding="utf-8"))
    assert notes == report
    # within 10 cents: a 0.4 s note holds about two vibrato cycles, so its median moves a little
    assert [n["centre_midi"] for n in notes["notes"]] == pytest.approx(midi, abs=0.1)
    first = notes["notes"][0]
    assert first["start_s"] == pytest.approx(0.5 + 0.15, abs=0.03)   # absolute file time
    assert all(n["praat_agreement"] > 0.9 for n in notes["notes"])
    assert notes["schema_version"] == 2
    # the 15 ms fade-in can sound a frame before RMVPE voices it: at most a 30 ms "voice" lead-in
    assert {n["onset_kind"] for n in notes["notes"]} <= {"after_silence", "after_voice"}
    assert all(0 <= n["start_s"] - n["energy_onset_s"] <= 0.03 for n in notes["notes"])
    segs = notes["segments"]
    assert {s["kind"] for s in segs} <= {"silence", "voice"}         # digital silence and fading edges
    assert segs[0]["start_s"] == 0.4 and segs[-1]["end_s"] == pytest.approx(0.4 + notes["analysis"]["frames"] * HOP)
    spans = sorted([(s["start_s"], s["end_s"]) for s in segs] + [(n["start_s"], n["end_s"]) for n in notes["notes"]])
    assert all(x[1] == pytest.approx(y[0]) for x, y in zip(spans, spans[1:]))     # notes and segments tile the range
    assert notes["input"]["content_hash"].startswith("audio-sha256:")
    assert notes["model"]["sha256"] and notes["analysis"]["start_s"] == 0.4
    frames = json.loads((tmp_path / "out" / "frames.json").read_text(encoding="utf-8"))
    assert len(frames["f0_hz"]) == len(frames["salience"]) == len(frames["praat_hz"]) == notes["analysis"]["frames"]
    assert (tmp_path / "out" / "notes.txt").read_text(encoding="utf-8").count("\n") >= 4


@needs_model
def test_silence_gives_no_notes(tmp_path):
    wav = tmp_path / "silence.wav"
    sf.write(wav, np.zeros(SR), SR)
    report = vn.vocal_notes(wav, tmp_path / "out", model_path=Path(MODEL))
    assert report["notes"] == [] and report["analysis"]["voiced_frames"] == 0
