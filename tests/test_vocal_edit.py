"""vocal_edit: the per-frame target curve (round-3 baseline, drift/vibrato split, glide protection,
per-boundary transitions), the splice into the dry take (pop countermeasures), note gains, the
level-step and harmonic-envelope diagnostics, and the tool's validation and outputs. Synthetic
signals; the tool test renders with Praat (no RMVPE model needed)."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import vocal_edit as ve  # noqa: E402
from _recall import content_hash  # noqa: E402

SR = 48000
HOP = 480
DATA = Path(__file__).resolve().parent / "data" / "round3_curves.json"


ROUND3 = {"steady": {"drift_keep": 0.5, "vibrato_keep": 0.5}}      # the stage-1 round-3 baseline


def _round3_case(name):
    case = json.loads(DATA.read_text(encoding="utf-8"))[name]
    notes = [{"id": i, "start": a, "end": b} for i, a, b in case["notes"]]
    rows = [{"id": i, "status": s, "shift_c": c} for i, s, c in case["rows"]]
    return case, notes, rows


@pytest.mark.parametrize("name", ["p1_fast_111s", "p2_sustained_223s", "p3_high_121s"])
def test_round3_settings_reproduce_round3_within_a_tenth_of_a_cent(name):
    case, notes, rows = _round3_case(name)
    n = case["n_samples"]
    curve, info = ve.target_curve(n, SR, notes, rows, np.array(case["f0_hz"]), settings=ROUND3)
    frames = curve[np.minimum(np.arange(len(case["curve_c"])) * HOP, n - 1)]
    assert np.max(np.abs(frames - np.array(case["curve_c"]))) <= 0.1


@pytest.mark.parametrize("name,attached,steadied", [("p1_fast_111s", [5, 15, 25], [16]),
                                                     ("p2_sustained_223s", [5], [3, 4])])
def test_round3_rules_attach_tails_and_steady_long_notes(name, attached, steadied):
    case, notes, rows = _round3_case(name)
    _, info = ve.target_curve(case["n_samples"], SR, notes, rows, np.array(case["f0_hz"]))
    assert sorted(info["attached"]) == attached
    assert sorted(info["steadied"]) == steadied


# ---------------------------------------------------------------------------
# drift / vibrato split and glide protection (10 ms frames)

def _t(seconds):
    return np.arange(int(round(seconds / 0.01))) * 0.01


@pytest.mark.parametrize("drift_kind,rate,extent", [("line", 6.0, 30.0), ("line", 5.0, 15.0),
                                                     ("slow", 7.0, 40.0), ("slow", 5.5, 25.0)])
def test_split_separates_drift_from_vibrato_within_3_cents(drift_kind, rate, extent):
    t = _t(1.5)
    drift = np.linspace(-40, 40, len(t)) if drift_kind == "line" else 40 * np.sin(2 * np.pi * 0.5 * t)
    vib = extent * np.sin(2 * np.pi * rate * t + 0.4)
    slow, fast = ve.split_deviation(drift + vib, 1 / (rate * 0.01))
    assert np.sqrt(np.mean((slow - drift) ** 2)) <= 3
    assert np.sqrt(np.mean((fast - vib) ** 2)) <= 3


def test_without_vibrato_everything_is_drift():
    dev = np.linspace(-30, 30, 120)
    slow, fast = ve.split_deviation(dev, None)
    assert np.array_equal(slow, dev) and not fast.any()


def _note_case(cents_track, status="edit", shift=40.0):
    """One long note (frames 10..len-10) in a 10 ms track; samples at 48 kHz."""
    n_frames = len(cents_track)
    f0 = np.where(np.isfinite(cents_track), 440 * 2 ** ((cents_track - 6900) / 1200), 0.0)
    notes = [{"id": 1, "start": 10 * HOP, "end": (n_frames - 10) * HOP}]
    rows = [{"id": 1, "status": status, "shift_c": shift}]
    return n_frames * HOP, notes, rows, f0


def _vibrato_note(seconds=1.4, rate=6.0, extent=30.0):
    n = int(round(seconds / 0.01)) + 20
    t = np.arange(n) * 0.01
    c = 6200 + np.linspace(-30, 30, n) + extent * np.sin(2 * np.pi * rate * t)
    c[:10] = c[-10:] = np.nan
    return c


def _frames(curve, n_frames):
    return curve[np.minimum(np.arange(n_frames) * HOP, len(curve) - 1)]


def test_keep_one_leaves_the_pitch_untouched_apart_from_the_shift():
    c = _vibrato_note()
    n, notes, rows, f0 = _note_case(c)
    curve, _ = ve.target_curve(n, SR, notes, rows, f0, settings={"steady": {"drift_keep": 1.0, "vibrato_keep": 1.0}})
    plain, _ = ve.target_curve(n, SR, notes, rows, f0, settings={"steady": {"min_s": 99.0}})
    assert np.max(np.abs(curve - plain)) < 1e-9


def test_equal_keeps_match_the_round3_rule_on_a_vibrato_note():
    c = _vibrato_note()
    n, notes, rows, f0 = _note_case(c)
    split, info = ve.target_curve(n, SR, notes, rows, f0, settings=ROUND3)
    assert info["notes"][1]["vibrato_rate_hz"] is not None
    plain, _ = ve.target_curve(n, SR, notes, rows, f0, settings={"steady": {"min_s": 99.0}})
    seg = c[10:-10]
    k = np.arange(len(seg))
    taper = np.clip(np.minimum(k, len(seg) - 1 - k) / 8, 0, 1)
    expected = -0.5 * (seg - np.median(seg)) * taper
    got = _frames(split - plain, len(c))[10:-10]
    assert np.max(np.abs(got - expected)) < 1e-6


def test_vibrato_keep_one_reduces_only_the_drift():
    c = _vibrato_note(rate=6.0, extent=30.0)
    n, notes, rows, f0 = _note_case(c)
    curve, _ = ve.target_curve(n, SR, notes, rows, f0, settings={"steady": {"drift_keep": 0.0, "vibrato_keep": 1.0}})
    plain, _ = ve.target_curve(n, SR, notes, rows, f0, settings={"steady": {"min_s": 99.0}})
    result = (c + _frames(curve - plain, len(c)))[30:-30]          # pitch after the edit, middle part
    t = np.arange(len(c))[30:-30] * 0.01
    vib = 30 * np.sin(2 * np.pi * 6.0 * t)
    residual = result - np.median(result) - vib
    assert np.sqrt(np.mean(residual ** 2)) <= 4          # drift gone, vibrato kept


def test_glide_protection_keeps_onset_scoops_and_end_falls():
    n_frames = 160
    c = np.full(n_frames, 6200.0)
    c[10:20] = np.linspace(6050, 6200, 10)            # 100 ms scoop up into the note
    c[140:150] = np.linspace(6200, 6020, 10)          # 100 ms fall at the end
    c[20:140] += 20 * np.sin(2 * np.pi * 6 * np.arange(120) * 0.01)
    c[:10] = c[150:] = np.nan
    n, notes, rows, f0 = _note_case(c)
    s = {"steady": {"drift_keep": 0.0, "vibrato_keep": 0.0, "protect_glides": True}}
    curve, info = ve.target_curve(n, SR, notes, rows, f0, settings=s)
    plain, _ = ve.target_curve(n, SR, notes, rows, f0, settings={"steady": {"min_s": 99.0}})
    change = _frames(curve - plain, n_frames)
    assert np.max(np.abs(change[10:20])) <= 2 and np.max(np.abs(change[140:150])) <= 2
    assert np.max(np.abs(change[60:100])) > 10            # the steady middle is still flattened
    unprotected, _ = ve.target_curve(n, SR, notes, rows, f0, settings={"steady": {"drift_keep": 0.0, "vibrato_keep": 0.0}})
    assert np.max(np.abs(_frames(unprotected - plain, n_frames)[10:20])) > 20


def test_a_boundary_transition_can_be_lengthened():
    notes = [{"id": 1, "start": 0, "end": 24000}, {"id": 2, "start": 24000, "end": 48000}]
    rows = [{"id": 1, "status": "edit", "shift_c": 0.0}, {"id": 2, "status": "edit", "shift_c": 60.0}]
    f0 = np.full(101, 220.0)

    def ramp_ms(curve):
        inside = np.flatnonzero((curve > 0.6) & (curve < 59.4) & (np.arange(len(curve)) < 40000))   # not the end
        return (inside[-1] - inside[0]) / 48

    default, _ = ve.target_curve(48000, SR, notes, rows, f0)
    longer, _ = ve.target_curve(48000, SR, notes, rows, f0, transitions=[(0.5, 80.0)])
    assert ramp_ms(default) == pytest.approx(30, abs=2)
    assert ramp_ms(longer) == pytest.approx(80, abs=2)


def test_hold_puts_the_shift_in_place_before_a_note_that_follows_silence():
    # a note 0.5-0.9 s after silence, then one 0.95-1.2 s (bridged gap) with another shift
    notes = [{"id": 1, "start": 24000, "end": 43200}, {"id": 2, "start": 45600, "end": 57600}]
    rows = [{"id": 1, "status": "edit", "shift_c": 60.0}, {"id": 2, "status": "edit", "shift_c": 20.0}]
    f0 = np.full(151, 220.0)
    default, _ = ve.target_curve(72000, SR, notes, rows, f0)
    held, _ = ve.target_curve(72000, SR, notes, rows, f0, {"curve": {"hold_ms": 30.0}})
    on, off = 24000, 57600
    assert default[on] == pytest.approx(30, abs=2)                 # half way up at the first voiced sample
    assert np.all(np.abs(held[on:on + 960] - 60) < 0.5)            # full shift from the first sample
    assert np.all(np.abs(held[off - 960:off] - 20) < 0.5)          # and up to the last one
    assert np.all(held[:on - int(0.05 * SR)] == 0)                 # the ramp stays inside the silence
    inside = slice(43200 - 2400, 45600 + 2400)                     # the bridged gap is unchanged
    assert np.allclose(held[inside], default[inside])


# ---------------------------------------------------------------------------
# splice, gains and diagnostics

def _tone(seconds, f=220.0, amp=0.1, harmonics=5):
    t = np.arange(int(seconds * SR)) / SR
    return amp * sum(np.sin(2 * np.pi * f * h * t) / h for h in range(1, harmonics + 1))


def test_level_steps_count_only_steps_the_dry_take_does_not_have():
    dry = _tone(1.0)
    dry[24000:] *= 0.3                                   # a step already in the take
    y = dry.copy()
    y[12000:] *= 2.5                                     # +8 dB step only in the output
    steps = ve.level_steps(y, dry, SR)
    assert len(steps) == 1 and steps[0] == pytest.approx(0.25, abs=0.006)
    assert ve.level_steps(dry, dry, SR) == []


def test_level_match_removes_the_step_at_a_junction():
    dry = _tone(1.0)
    wet = dry.copy()
    wet[18000:18960] *= 10 ** (5 / 20)                   # processed audio 5 dB louder just after the junction
    voiced = np.zeros(101, bool)
    voiced[40:70] = True
    curve = np.where((np.arange(48000) > 18000) & (np.arange(48000) < 34000), 30.0, 0.0)
    plain, _ = ve.splice(dry, wet, curve, voiced, SR)
    matched, _ = ve.splice(dry, wet, curve, voiced, SR, settings={"level_match_ms": 20})
    assert len(ve.level_steps(plain, dry, SR)) >= 1
    assert ve.level_steps(matched, dry, SR) == []


def test_crossfade_length_is_a_setting():
    dry = _tone(1.0)
    wet = -dry
    voiced = np.zeros(101, bool)
    voiced[40:70] = True
    curve = np.where((np.arange(48000) > 18000) & (np.arange(48000) < 34000), 30.0, 0.0)
    for ms in (10, 25):
        out, info = ve.splice(dry, wet, curve, voiced, SR, settings={"crossfade_ms": ms, "align_ms": 0})
        mix = (dry - out) / (2 * np.where(np.abs(dry) > 1e-3, dry, np.nan))    # share of wet, 0..1
        ramp = np.flatnonzero((mix > 1e-6) & (mix < 1 - 1e-6) & (np.arange(48000) < 26000))
        assert (ramp[-1] - ramp[0]) / 48 == pytest.approx(ms, abs=1.5)


def _two_close_runs():
    """A tone in two voiced stretches 10 ms apart once padded, and a processed copy that is 60
    samples early in the first and 60 late in the second, so each stretch needs its own lag."""
    dry = _tone(1.0)
    voiced = np.ones(100, bool)
    voiced[:10] = voiced[90:] = voiced[48:52] = False
    k = np.arange(len(dry))
    wet = np.interp(k + np.interp(k / SR, [0.494, 0.496], [60, -60]), k, dry)
    return dry, wet, np.full(len(dry), 50.0), voiced


@pytest.mark.parametrize("ms", [10, 30])
def test_close_stretches_join_without_a_jump(ms):
    dry, wet, curve, voiced = _two_close_runs()
    out, info = ve.splice(dry, wet, curve, voiced, SR, settings={"crossfade_ms": ms})
    first, second = info["region_lags"]
    assert (first, second) == (-60, 60)                      # the case: two lags, close together
    assert np.abs(np.diff(out)).max() < 1.1 * np.abs(np.diff(dry)).max()


def test_a_stretch_keeps_its_own_alignment_up_to_its_end():
    dry, wet, curve, voiced = _two_close_runs()
    out, _ = ve.splice(dry, wet, curve, voiced, SR)
    before_the_gap = slice(int(0.470 * SR), int(0.485 * SR))
    assert np.abs(out - dry)[before_the_gap].max() < 0.02 * np.abs(dry).max()


def test_note_gain_reaches_its_value_in_the_middle_and_covers_attached_sounds():
    n = 48000
    spans = [(12000, 24000, 3.0)]                        # note 0.25-0.5 s with its onset consonant
    g = ve.gain_curve(n, SR, spans, ramp_ms=15)
    assert 20 * np.log10(g[18000]) == pytest.approx(3.0, abs=0.1)
    assert 20 * np.log10(g[12000 + 400]) == pytest.approx(3.0, abs=0.1)     # 8 ms in: past the half ramp
    assert g[12000 - 400] == pytest.approx(1.0) and g[30000] == pytest.approx(1.0)
    ramp = np.flatnonzero((g > 1 + 1e-9) & (g < 10 ** (3 / 20) - 1e-9) & (np.arange(n) < 18000))
    assert (ramp[-1] - ramp[0]) / 48 == pytest.approx(15, abs=1.5)


def test_harmonic_envelope_difference_is_zero_for_the_same_audio_and_grows_with_tilt():
    x = _tone(1.0, harmonics=36)
    f0 = np.full(101, 220.0)
    shift = np.zeros(101)
    assert ve.harmonic_envelope_diff(x, x, SR, f0, shift, 20, 80) == pytest.approx(0.0, abs=1e-9)
    values = []
    for beta in (0.2, 0.5, 0.8):
        y = x.copy()
        y[1:] -= beta * x[:-1]                         # pre-emphasis: a rising spectral tilt
        values.append(ve.harmonic_envelope_diff(x, y, SR, f0, shift, 20, 80))
    assert values[0] > 0.1 and values[0] < values[1] < values[2]


# ---------------------------------------------------------------------------
# the tool

def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_inputs(tmp_path, shift=50.0, gain_db=None, gain_note=2):
    """A vocal of two sung notes (0.5-1.3 s at MIDI 57, 1.6-2.4 s at MIDI 59) with a noise burst
    before the first, its notes.json/frames.json (true pitch) and an edits.json proposal."""
    n = int(2.8 * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(3)
    y = 0.0005 * rng.standard_normal(n)
    track = np.zeros(280)
    for (a, b, midi) in ((0.5, 1.3, 57), (1.6, 2.4, 59)):
        f = 440 * 2 ** ((midi - 69) / 12) * 2 ** (8 * np.sin(2 * np.pi * 5.5 * t) / 1200)
        phase = 2 * np.pi * np.cumsum(f) / SR
        env = np.clip(np.minimum(t - a, b - t) / 0.02, 0, 1)
        y += env * 0.2 * sum(np.sin(h * phase) / h for h in range(1, 8))
        track[int(round(a / 0.01)):int(round(b / 0.01))] = 440 * 2 ** ((midi - 69) / 12)
    y[int(0.44 * SR):int(0.5 * SR)] += 0.02 * rng.standard_normal(int(0.06 * SR))
    wav = tmp_path / "vocal.wav"
    sf.write(wav, y, SR, subtype="PCM_24")
    nd = tmp_path / "notes"
    nd.mkdir()
    frames = {"start_s": 0.0, "hop_s": 0.01, "f0_hz": track.tolist(), "salience": (track > 0).astype(float).tolist(),
              "praat_hz": track.tolist()}
    (nd / "frames.json").write_text(json.dumps(frames), encoding="utf-8")
    notes = [{"id": 1, "start_s": 0.5, "end_s": 1.3, "dur_s": 0.8, "onset_kind": "after_consonant", "energy_onset_s": 0.44,
              "centre_midi": 57.0, "iqr_c": 8.0, "vibrato_rate_hz": None, "flags": []},
             {"id": 2, "start_s": 1.6, "end_s": 2.4, "dur_s": 0.8, "onset_kind": "after_silence", "energy_onset_s": 1.6,
              "centre_midi": 59.0, "iqr_c": 8.0, "vibrato_rate_hz": None, "flags": []}]
    segments = [{"start_s": 0.0, "end_s": 0.44, "kind": "silence", "note_id": None, "side": None},
                {"start_s": 0.44, "end_s": 0.5, "kind": "consonant", "note_id": 1, "side": "before"},
                {"start_s": 1.3, "end_s": 1.6, "kind": "silence", "note_id": None, "side": None},
                {"start_s": 2.4, "end_s": 2.8, "kind": "silence", "note_id": None, "side": None}]
    report = {"schema_version": 2, "tool": "vocal_notes", "input": {"path": str(wav), "content_hash": content_hash(wav)},
              "frames_file": {"name": "frames.json", "sha256": _sha(nd / "frames.json")}, "notes": notes, "segments": segments}
    (nd / "notes.json").write_text(json.dumps(report), encoding="utf-8")
    rows = [{"id": 1, "start_s": 0.5, "end_s": 1.3, "status": "edit", "shift_c": shift},
            {"id": 2, "start_s": 1.6, "end_s": 2.4, "status": "unstable", "shift_c": 0.0}]
    if gain_db is not None:
        rows[gain_note - 1]["gain_db"] = gain_db
    edits = {"schema_version": 1, "tool": "vocal_reference", "kind": "proposal",
             "source": {"cover_notes_sha256": _sha(nd / "notes.json")}, "notes": rows}
    (tmp_path / "edits.json").write_text(json.dumps(edits), encoding="utf-8")
    return wav, nd / "notes.json", tmp_path / "edits.json"


def _praat_cents(y, a, b, floor=100):
    import parselmouth
    p = parselmouth.Sound(y[int(a * SR):int(b * SR)], sampling_frequency=SR).to_pitch(0.01, floor, 600)
    f = p.selected_array["frequency"]
    return float(np.median(1200 * np.log2(f[f > 0] / 440) + 6900))


def _write_low_note_inputs(tmp_path, low_flags=()):
    """8 s at 220 Hz, then 0.15 s at 120 Hz (under 2 % of the voiced frames), both edited."""
    n = int(9.0 * SR)
    t = np.arange(n) / SR
    y = 0.0005 * np.random.default_rng(4).standard_normal(n)
    track = np.zeros(900)
    spans = ((0.3, 8.3, 220.0), (8.4, 8.55, 120.0))
    for a, b, f in spans:
        env = np.clip(np.minimum(t - a, b - t) / 0.02, 0, 1)
        y += env * 0.2 * sum(np.sin(2 * np.pi * h * f * t) / h for h in range(1, 8))
        track[int(round(a / 0.01)):int(round(b / 0.01))] = f
    wav = tmp_path / "vocal.wav"
    sf.write(wav, y, SR, subtype="PCM_24")
    nd = tmp_path / "notes"
    nd.mkdir()
    frames = {"start_s": 0.0, "hop_s": 0.01, "f0_hz": track.tolist(), "salience": (track > 0).astype(float).tolist(),
              "praat_hz": track.tolist()}
    (nd / "frames.json").write_text(json.dumps(frames), encoding="utf-8")
    notes = [{"id": i + 1, "start_s": a, "end_s": b, "dur_s": round(b - a, 2), "onset_kind": "after_silence",
              "energy_onset_s": a, "centre_midi": 69 + 12 * np.log2(f / 440), "iqr_c": 5.0, "vibrato_rate_hz": None,
              "flags": list(low_flags) if i else []} for i, (a, b, f) in enumerate(spans)]
    report = {"schema_version": 2, "tool": "vocal_notes", "input": {"path": str(wav), "content_hash": content_hash(wav)},
              "frames_file": {"name": "frames.json", "sha256": _sha(nd / "frames.json")}, "notes": notes, "segments": []}
    (nd / "notes.json").write_text(json.dumps(report), encoding="utf-8")
    rows = [{"id": 1, "start_s": 0.3, "end_s": 8.3, "status": "edit", "shift_c": 20.0},
            {"id": 2, "start_s": 8.4, "end_s": 8.55, "status": "edit", "shift_c": 50.0}]
    edits = {"schema_version": 1, "tool": "vocal_reference", "kind": "proposal",
             "source": {"cover_notes_sha256": _sha(nd / "notes.json")}, "notes": rows}
    (tmp_path / "edits.json").write_text(json.dumps(edits), encoding="utf-8")
    return wav, nd / "notes.json", tmp_path / "edits.json"


def test_tool_renders_a_short_low_edited_note_with_its_own_floor(tmp_path):
    # the region's pitch floor comes from its 2nd percentile (0.75 x 220 Hz), so a short note below it
    # was resynthesised at a harmonic or left unshifted (stage 6, 신호등 note 369). Lowering the
    # whole region's floor changed the other notes' render (new crossfade dips), so the low note
    # gets a second render with a lower floor, used only around it.
    wav, notes, edits = _write_low_note_inputs(tmp_path)
    report = ve.vocal_edit(wav, notes, edits, tmp_path / "out")
    y, _ = sf.read(tmp_path / "out" / "edited.wav")
    x, _ = sf.read(wav)
    region = report["regions"][0]
    assert region["praat_floor_hz"] == 165                     # the region keeps its own floor
    assert region["low_floor_hz"] <= 0.75 * 120 + 1 and region["low_floor_notes"] == [2]
    assert _praat_cents(y, 8.43, 8.52, floor=75) - _praat_cents(x, 8.43, 8.52, floor=75) == pytest.approx(50, abs=8)
    assert _praat_cents(y, 2.0, 6.0) - _praat_cents(x, 2.0, 6.0) == pytest.approx(20, abs=5)


def test_tool_gives_no_second_render_to_a_low_note_praat_hears_as_unvoiced(tmp_path):
    # with no pitch for Praat to lock onto there is no harmonic to come out at (신호등 notes 334, 544)
    wav, notes, edits = _write_low_note_inputs(tmp_path, low_flags=("short", "praat_unvoiced"))
    report = ve.vocal_edit(wav, notes, edits, tmp_path / "out")
    assert "low_floor_hz" not in report["regions"][0]


def test_tool_regions_without_low_notes_have_no_second_render(tmp_path):
    wav, notes, edits = _write_inputs(tmp_path, shift=50.0)
    report = ve.vocal_edit(wav, notes, edits, tmp_path / "out")
    assert all("low_floor_hz" not in g for g in report["regions"])


def test_tool_shifts_the_edited_note_and_leaves_the_rest_alone(tmp_path):
    wav, notes, edits = _write_inputs(tmp_path, shift=50.0, gain_db=-3.0)
    report = ve.vocal_edit(wav, notes, edits, tmp_path / "out")
    y, sr = sf.read(tmp_path / "out" / "edited.wav")
    x, _ = sf.read(wav)
    assert sr == SR and len(y) == len(x)
    assert _praat_cents(y, 0.7, 1.1) - _praat_cents(x, 0.7, 1.1) == pytest.approx(50, abs=5)
    assert np.array_equal(y[:int(0.3 * SR)], x[:int(0.3 * SR)])                       # outside the region: the dry take
    level = lambda s, a, b: 10 * np.log10(np.mean(s[int(a * SR):int(b * SR)] ** 2))  # noqa: E731
    assert level(y, 1.8, 2.2) - level(x, 1.8, 2.2) == pytest.approx(-3.0, abs=0.1)   # gain without a pitch edit
    assert report["notes"]["edited"] == [1] and report["notes"]["gain"] == {"2": -3.0}
    for key in ("inputs", "settings", "regions", "splice", "metrics", "harmonic_envelope", "output"):
        assert key in report
    assert report["output"]["content_hash"] == content_hash(tmp_path / "out" / "edited.wav")
    assert (tmp_path / "out" / "report.json").is_file() and (tmp_path / "out" / "report.txt").is_file()


def test_tool_gain_covers_the_consonant_attached_to_the_note(tmp_path):
    wav, notes, edits = _write_inputs(tmp_path, gain_db=-3.0, gain_note=1)
    ve.vocal_edit(wav, notes, edits, tmp_path / "out")
    y, _ = sf.read(tmp_path / "out" / "edited.wav")
    x, _ = sf.read(wav)
    level = lambda s, a, b: 10 * np.log10(np.mean(s[int(a * SR):int(b * SR)] ** 2))  # noqa: E731
    assert level(y, 0.45, 0.475) - level(x, 0.45, 0.475) == pytest.approx(-3.0, abs=0.1)   # the onset consonant
    assert level(y, 0.2, 0.42) - level(x, 0.2, 0.42) == pytest.approx(0.0, abs=0.01)      # the silence before it


def test_tool_refuses_edits_made_for_other_notes(tmp_path):
    wav, notes, edits = _write_inputs(tmp_path)
    e = json.loads(edits.read_text(encoding="utf-8"))
    e["source"]["cover_notes_sha256"] = "0" * 64
    edits.write_text(json.dumps(e), encoding="utf-8")
    with pytest.raises(ValueError, match="notes.json"):
        ve.vocal_edit(wav, notes, edits, tmp_path / "out")


def test_tool_refuses_a_different_vocal(tmp_path):
    wav, notes, edits = _write_inputs(tmp_path)
    other = tmp_path / "other.wav"
    x, _ = sf.read(wav)
    sf.write(other, x * 0.5, SR, subtype="PCM_24")
    with pytest.raises(ValueError, match="vocal"):
        ve.vocal_edit(other, notes, edits, tmp_path / "out")


@pytest.mark.parametrize("field,value", [("shift_c", 250.0), ("gain_db", 9.0)])
def test_tool_refuses_out_of_range_edits(tmp_path, field, value):
    wav, notes, edits = _write_inputs(tmp_path)
    e = json.loads(edits.read_text(encoding="utf-8"))
    e["notes"][0][field] = value
    edits.write_text(json.dumps(e), encoding="utf-8")
    with pytest.raises(ValueError, match=field):
        ve.vocal_edit(wav, notes, edits, tmp_path / "out")


def test_cover_mix_records_the_edit_behind_an_edited_vocal(tmp_path):
    import _cover_vocals
    wav, notes, edits = _write_inputs(tmp_path)
    report = ve.vocal_edit(wav, notes, edits, tmp_path / "out")
    edited = tmp_path / "out" / "edited.wav"
    _, info = _cover_vocals.load_raw(edited, SR)
    assert info["vocal_edit"]["edits_sha256"] == report["inputs"]["edits_sha256"]
    assert info["vocal_edit"]["source_vocal_content_hash"] == report["inputs"]["vocal_content_hash"]
    _, plain = _cover_vocals.load_raw(wav, SR)                   # no vocal_edit report beside it
    assert "vocal_edit" not in plain
    x, _ = sf.read(edited)
    sf.write(edited, x * 0.9, SR, subtype="FLOAT")              # changed after the edit: not claimed
    _, changed = _cover_vocals.load_raw(edited, SR)
    assert "vocal_edit" not in changed
