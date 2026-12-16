"""vocal_reference: global offset, onset-anchored alignment of a cover vocal to the original's
vocal (from vocal_notes outputs), the voiced-onset vs energy-onset residual comparison, the
reference quality score and per-note pitch targets. Synthetic 10 ms tracks; no model needed."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import vocal_reference as vr  # noqa: E402

HOP = 0.01
# a melody of (onset s, length s, midi) with pauses between phrases; 15 voiced onsets
MELODY = [(0.5, 0.4, 60), (1.0, 0.3, 62), (1.3, 0.3, 64), (1.7, 0.6, 65), (2.8, 0.4, 67), (3.3, 0.4, 65),
          (3.8, 0.8, 64), (5.2, 0.3, 62), (5.6, 0.3, 60), (6.0, 0.9, 62), (7.5, 0.4, 64), (8.0, 0.4, 65),
          (8.5, 0.3, 67), (8.9, 1.0, 69), (10.5, 0.5, 67), (11.1, 0.4, 65), (11.6, 1.2, 64)]


def _track(melody, length_s=14.0, detune=None, consonant_ms=None, praat_off=None, wobble=None, unvoiced=None,
           shift=None):
    """Frame arrays and note ranges for a melody. detune: {index: cents}; consonant_ms: {index: ms}
    of consonant before the voiced onset; praat_off: {index: fraction of the note where Praat is
    unvoiced}; wobble: {index: cents of square-wave wobble}; unvoiced: {index: True} drops the
    note; shift: function onset_s -> onset_s (timing)."""
    detune, consonant_ms = detune or {}, consonant_ms or {}
    praat_off, wobble, unvoiced = praat_off or {}, wobble or {}, unvoiced or {}
    n = int(round(length_s / HOP))
    cents = np.full(n, np.nan)
    praat = np.full(n, np.nan)
    parts, kinds, energy = [], [], []
    rng = np.random.default_rng(len(melody))
    for i, (on, dur, midi) in enumerate(melody):
        if unvoiced.get(i):
            continue
        t = shift(on) if shift else on
        a, b = int(round(t / HOP)), int(round((t + dur) / HOP))
        c = midi * 100 + detune.get(i, 0.0) + rng.normal(0, 2, b - a)
        if wobble.get(i):
            c = c + wobble[i] * np.sign(np.sin(np.arange(b - a) * 2 * np.pi / 9))
        cents[a:b] = c
        p = c.copy()
        p[:int(round(praat_off.get(i, 0.0) * (b - a)))] = np.nan
        praat[a:b] = p
        kinds.append("pitch_change" if parts and parts[-1][1] == a else
                     ("after_consonant" if consonant_ms.get(i) else "after_silence"))
        energy.append(a - int(round(consonant_ms.get(i, 0) / 1000 / HOP)))
        parts.append((a, b))
    salience = np.where(np.isfinite(cents), 0.9, 0.0)
    return vr.make_track(0.0, cents, salience, praat, parts, kinds, energy)


def _cover_shift(t):
    """Cover timing: 1.23 s later overall, and 60 ms later again from 7 s on."""
    return t + 1.23 + (0.06 if t >= 7.0 else 0.0)


# ---------------------------------------------------------------------------

def test_global_offset_recovers_a_known_lag():
    original = _track(MELODY)
    cover = _track(MELODY, length_s=16.0, shift=lambda t: t + 1.23)
    off = vr.global_offset(cover, original)
    assert off["offset_s"] == pytest.approx(1.23, abs=0.01)


def test_onset_anchors_recover_a_local_lag_within_10_ms():
    consonants = {i: 30 + 25 * (i % 4) for i in range(len(MELODY))}      # 30-105 ms, unlike the original's
    original = _track(MELODY, consonant_ms={i: 60 for i in range(len(MELODY))})
    cover = _track(MELODY, length_s=16.0, shift=_cover_shift, consonant_ms=consonants)
    result = vr.align(cover, original)
    assert result["offset"]["offset_s"] == pytest.approx(1.23, abs=0.03)
    anchors = result["pairs"]
    assert len(anchors) >= 12
    for p in anchors:
        expected = _cover_shift(p["original_voiced_s"])
        assert p["cover_voiced_s"] == pytest.approx(expected, abs=0.01)
    tmap = result["time_map"]
    for on, _, _ in MELODY:                                         # every voiced onset, mapped back
        c = int(round(_cover_shift(on) / HOP))
        assert tmap(c) * HOP == pytest.approx(on, abs=0.01)


def test_voiced_onsets_leave_a_smaller_residual_when_consonants_differ():
    consonants = {i: 30 + 25 * (i % 4) for i in range(len(MELODY))}
    original = _track(MELODY, consonant_ms={i: 60 for i in range(len(MELODY))})
    cover = _track(MELODY, length_s=16.0, shift=_cover_shift, consonant_ms=consonants)
    cmp = vr.align(cover, original)["onset_residuals"]
    assert cmp["pairs"] >= 12
    assert cmp["voiced"]["median_abs_ms"] <= 10
    assert cmp["energy"]["median_abs_ms"] >= 20
    assert cmp["smaller"] == "voiced"


def test_targets_follow_the_original_pitch_with_stage1_rules():
    original = _track(MELODY, wobble={10: 120}, unvoiced={12: True}, praat_off={14: 0.7})
    cover = _track(MELODY, length_s=16.0, shift=lambda t: t + 1.0,
                   detune={0: 30, 1: -60, 2: 5, 3: 200, 4: -25, 10: 30, 12: 40, 14: 40},
                   wobble={6: 150})
    rows = {r["id"]: r for r in vr.reference_targets(cover, original)["notes"]}
    assert rows[1]["status"] == "edit" and rows[1]["shift_c"] == pytest.approx(-30, abs=3)
    assert rows[2]["status"] == "edit" and rows[2]["shift_c"] == pytest.approx(60, abs=3)
    assert rows[3]["status"] == "in_tune" and rows[3]["shift_c"] == 0.0
    assert rows[4]["status"] == "too_far" and rows[4]["shift_c"] == 0.0
    assert rows[4]["shift_c_unapplied"] == pytest.approx(-200, abs=3)
    assert rows[5]["target_midi"] == pytest.approx(67.0, abs=0.03)
    assert rows[7]["status"] == "unstable"
    assert rows[11]["status"] == "unclear_reference"                  # the original wobbles there
    assert rows[13]["status"] == "no_reference"                       # the original is silent there
    assert rows[15]["status"] == "unclear_reference" and rows[15]["ref_quality"] < 0.5   # Praat unvoiced


def test_an_equally_steady_reference_is_read_where_the_map_puts_it():
    """The +-40 ms search moves only for a clearly steadier stretch, not for noise-level gains."""
    rows = vr.reference_targets(_track(MELODY, length_s=16.0, shift=lambda t: t + 1.0), _track(MELODY))["notes"]
    searched = [r["ref_search_ms"] for r in rows if "ref_search_ms" in r]
    assert len(searched) >= 12 and set(searched) == {0}


def test_reference_quality_is_the_share_of_frames_both_trackers_confirm():
    original = _track(MELODY, praat_off={0: 0.5})
    reliable, summary = vr.reference_quality(original)
    a, b = original.notes[0]["a"], original.notes[0]["b"]
    assert reliable[a:b].mean() == pytest.approx(0.5, abs=0.05)
    assert reliable[original.notes[1]["a"]:original.notes[1]["b"]].all()
    assert 0.9 < summary["reliable_pct_of_voiced"] / 100 < 1.0


def test_short_notes_are_left_to_the_editor():
    melody = MELODY[:3] + [(1.6, 0.08, 66)] + MELODY[4:]
    rows = vr.reference_targets(_track(melody, length_s=16.0, shift=lambda t: t + 1.0), _track(melody))["notes"]
    assert rows[3]["status"] == "short" and rows[3]["shift_c"] == 0.0


# ---------------------------------------------------------------------------
# Files: vocal_notes outputs in, reference.json / edits.json / reference.txt out
# ---------------------------------------------------------------------------

def _write_notes(directory: Path, track_args: dict) -> Path:
    t = _track(**track_args)
    directory.mkdir(parents=True)
    hz = np.where(np.isfinite(t.cents), 440 * 2 ** ((t.cents - 6900) / 1200), 0.0)
    phz = np.where(np.isfinite(t.praat), 440 * 2 ** ((t.praat - 6900) / 1200), 0.0)
    frames = {"start_s": 0.0, "hop_s": HOP, "f0_hz": hz.round(2).tolist(), "salience": t.salience.tolist(),
              "praat_hz": phz.round(2).tolist()}
    (directory / "frames.json").write_text(json.dumps(frames), encoding="utf-8")
    notes = [{"id": q["id"], "start_s": round(q["a"] * HOP, 3), "end_s": round(q["b"] * HOP, 3),
              "dur_s": round((q["b"] - q["a"]) * HOP, 3), "onset_kind": q["onset_kind"],
              "energy_onset_s": round(q["energy_a"] * HOP, 3), "centre_midi": round(q["centre_c"] / 100, 3),
              "iqr_c": q["iqr_c"], "flags": []} for q in t.notes]
    import hashlib
    report = {"schema_version": 2, "tool": "vocal_notes",
              "input": {"path": str(directory / "take.wav"), "content_hash": "audio-sha256:test"},
              "analysis": {"start_s": 0.0, "hop_s": HOP, "frames": len(hz)},
              "frames_file": {"path": str(directory / "frames.json"),
                              "sha256": hashlib.sha256((directory / "frames.json").read_bytes()).hexdigest()},
              "notes": notes, "segments": []}
    path = directory / "notes.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


def test_tool_writes_reference_edits_and_table(tmp_path):
    cover = _write_notes(tmp_path / "cover", {"melody": MELODY, "length_s": 16.0, "shift": _cover_shift,
                                              "detune": {1: -60}})
    original = _write_notes(tmp_path / "original", {"melody": MELODY})
    report = vr.vocal_reference(cover, original, tmp_path / "out")
    saved = json.loads((tmp_path / "out" / "reference.json").read_text(encoding="utf-8"))
    edits = json.loads((tmp_path / "out" / "edits.json").read_text(encoding="utf-8"))
    assert saved == report
    assert saved["global_offset"]["offset_s"] == pytest.approx(1.23, abs=0.03)
    assert saved["inputs"]["cover"]["notes_sha256"] and saved["inputs"]["original"]["notes_sha256"]
    assert edits["source"]["cover_notes_sha256"] == saved["inputs"]["cover"]["notes_sha256"]
    edited = [n for n in edits["notes"] if n["status"] == "edit"]
    assert [n["id"] for n in edited] == [2] and edited[0]["shift_c"] == pytest.approx(60, abs=3)
    assert "voiced" in (tmp_path / "out" / "reference.txt").read_text(encoding="utf-8")


def test_tool_refuses_frames_that_do_not_match_the_notes(tmp_path):
    cover = _write_notes(tmp_path / "cover", {"melody": MELODY, "length_s": 16.0, "shift": _cover_shift})
    original = _write_notes(tmp_path / "original", {"melody": MELODY})
    (tmp_path / "original" / "frames.json").write_text(
        (tmp_path / "original" / "frames.json").read_text(encoding="utf-8").replace("0.9", "0.8"), encoding="utf-8")
    with pytest.raises(ValueError, match="frames.json"):
        vr.vocal_reference(cover, original, tmp_path / "out")


def test_tool_refuses_notes_without_segments(tmp_path):
    cover = _write_notes(tmp_path / "cover", {"melody": MELODY, "length_s": 16.0, "shift": _cover_shift})
    original = _write_notes(tmp_path / "original", {"melody": MELODY})
    data = json.loads(original.read_text(encoding="utf-8"))
    data["schema_version"] = 1
    original.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        vr.vocal_reference(cover, original, tmp_path / "out")


# ---------------------------------------------------------------------------
# Semitone targets with the backing (stage 6 of the vocal-editing plan)
# ---------------------------------------------------------------------------

def _chroma(*pcs):
    """A backing that holds these pitch classes (0 = C), as chroma_of(t0, t1)."""
    h = np.full(1200, 0.05)
    for pc in pcs:
        h[(np.arange(-20, 21) + pc * 100) % 1200] = 3.0
    return lambda t0, t1: h


def _row(i, start, midi, status="edit", target=None, dur=0.3, iqr=10.0):
    r = {"id": i, "start_s": start, "end_s": round(start + dur, 3), "dur_s": dur, "cover_midi": midi,
         "cover_iqr_c": iqr, "status": status, "shift_c": 0.0}
    if target is not None:
        r["target_midi"] = target
    return r


def _orig(*notes):
    return [{"id": k, "start_s": a, "end_s": b, "centre_midi": m, "flags": []} for k, (a, b, m) in enumerate(notes)]


def _snap(rows, chroma, original=(), offset_s=0.0, shares=None):
    return {r["id"]: r for r in vr.snap_targets(rows, list(original), chroma, offset_s, original_shares=shares)}


def test_snap_moves_a_wrong_semitone_to_the_originals_only_when_the_backing_backs_it():
    rows = [_row(1, 1.0, 60.40, target=61.02)]                      # sung C4+40, the original sings C#4
    assert _snap(rows, _chroma(1))[1]["shift_c"] == pytest.approx(60, abs=0.1)
    assert _snap(rows, _chroma(0))[1]["shift_c"] == pytest.approx(-40, abs=0.1)


def test_snap_follows_the_original_through_a_run_sung_a_semitone_off_despite_the_backing():
    # five paired notes in 2 s all sung a semitone under the original (stage 6, 2:28-2:38): the
    # original's line wins even where the backing supports the singer's semitones
    run = [_row(i, 1.0 + 0.4 * i, m + 0.35, target=m + 1.0) for i, m in enumerate((60, 62, 64, 65, 67))]
    got = _snap(run, _chroma(0, 2, 4, 5, 7))
    assert [got[i]["shift_c"] for i in range(5)] == [pytest.approx(65, abs=0.1)] * 5
    assert all("run" in got[i]["snap_rule"] for i in range(5))
    # one such note among notes the singer sang on the original's semitones is left to the backing
    lone = [_row(i, 1.0 + 0.4 * i, m + 0.05, target=m) for i, m in enumerate((60, 62, 64, 65, 67))]
    lone[2] = _row(2, 1.8, 64.35, target=65.0)
    assert _snap(lone, _chroma(0, 2, 4, 7))[2]["shift_c"] == pytest.approx(-35, abs=0.1)   # F unsupported


def test_snap_limit_counts_the_nearer_of_the_original_pitch_and_its_semitone():
    # stage 6 notes 280/306: the original's pitch is 115 c away, its semitone 127 c
    near = _snap([_row(1, 1.0, 59.73, target=60.88)], _chroma(1))[1]
    assert near["shift_c"] == pytest.approx(127, abs=0.1)
    far = _snap([_row(1, 1.0, 59.60, target=61.30)], _chroma(1))[1]   # 140 c and 170 c: too far
    assert far["shift_c"] == pytest.approx(40, abs=0.1)


def test_snap_puts_an_ambiguous_note_without_reference_on_a_semitone_the_original_sings():
    # the original sings B, D# and C# around it; C is not among them (stage 6 note 55)
    original = _orig((2.0, 3.0, 59.0), (3.0, 4.0, 63.0), (6.0, 7.0, 61.0))
    rows = [_row(1, 7.0, 59.52, status="unclear_reference"),          # 48 c over B, 52 c under C
            _row(2, 8.0, 60.20, status="no_reference"),               # 20 c from C: not ambiguous
            _row(3, 9.0, 60.05, status="unclear_reference")]          # under 10 c: left alone
    got = _snap(rows, _chroma(0), original, offset_s=2.0)             # backing time = cover time - 2 s
    assert got[1]["shift_c"] == pytest.approx(-52, abs=0.1)
    assert got[2]["shift_c"] == pytest.approx(-20, abs=0.1)
    assert got[3]["shift_c"] == 0.0 and got[3]["status"] == "unshifted"


def test_snap_moves_a_note_without_original_target_off_a_semitone_the_backing_rejects():
    # stage 6 note 307 (2:20): sung C4+13 for 0.7 s; the original wobbles around C# (no clear target)
    # and the backing holds C# but no C
    rows = [_row(1, 1.0, 60.13, status="unclear_reference", dur=0.7)]
    leans = lambda t0, t1: {61: 0.45, 60: 0.3, 59: 0.25}
    got = _snap(rows, _chroma(1), shares=leans)[1]
    assert got["shift_c"] == pytest.approx(87, abs=0.1) and "backing" in got["snap_rule"]
    assert _snap(rows, _chroma(1, 0), shares=leans)[1]["shift_c"] == pytest.approx(-13, abs=0.1)   # C supported
    assert _snap(rows, _chroma(1), shares=lambda t0, t1: {61: 0.3, 60: 0.4, 59: 0.3})[1]["shift_c"] == \
        pytest.approx(-13, abs=0.1)                                                                  # no lean to C#
    assert _snap(rows, _chroma(1))[1]["shift_c"] == pytest.approx(-13, abs=0.1)                     # no original frames


def test_snap_reads_the_original_where_the_alignment_puts_the_note():
    rows = [{**_row(1, 5.0, 60.13, status="unclear_reference", dur=0.7), "ref_start_s": 3.8}]
    seen = []
    vr.snap_targets(rows, [], _chroma(1), 1.0, original_shares=lambda t0, t1: seen.append((t0, t1)) or None)
    assert seen and seen[0] == (pytest.approx(3.8), pytest.approx(4.5))


def test_snap_lets_an_unsteady_note_follow_its_steady_neighbour():
    rows = [_row(1, 1.0, 60.30, dur=0.4),
            _row(2, 1.42, 62.45, status="unstable", dur=0.18, iqr=120.0),   # 45 c off, touching note 1
            _row(3, 3.0, 62.45, status="unstable", dur=0.18, iqr=120.0)]    # no steady note within 0.3 s
    got = _snap(rows, _chroma(0, 2))
    assert got[1]["shift_c"] == pytest.approx(-30, abs=0.1)
    assert got[2]["shift_c"] == pytest.approx(-30, abs=0.1) and "follows note 1" in got[2]["snap_rule"]
    assert got[3]["shift_c"] == 0.0


def _write_backing(path: Path, seconds=17.0, sr=16000):
    import soundfile as sf
    t = np.arange(int(seconds * sr)) / sr
    y = sum(0.1 * np.sin(2 * np.pi * 440 * 2 ** ((m - 69) / 12) * t) for m in (60, 64, 67))
    sf.write(path, y, sr)
    return path


def test_tool_writes_semitone_edits_for_vocal_edit_with_the_backing(tmp_path):
    cover = _write_notes(tmp_path / "cover", {"melody": MELODY, "length_s": 16.0, "shift": _cover_shift,
                                              "detune": {1: -60, 3: 30}})
    original = _write_notes(tmp_path / "original", {"melody": MELODY})
    backing = _write_backing(tmp_path / "backing.wav")
    vr.vocal_reference(cover, original, tmp_path / "out", backing=backing)
    snap = json.loads((tmp_path / "out" / "edits_snap.json").read_text(encoding="utf-8"))
    edits = json.loads((tmp_path / "out" / "edits.json").read_text(encoding="utf-8"))
    assert snap["tool"] == "vocal_reference" and snap["kind"] == "edit"
    assert snap["source"]["cover_notes_sha256"] == edits["source"]["cover_notes_sha256"]
    assert snap["source"]["backing_sha256"] and snap["source"]["backing_offset_s"] == pytest.approx(1.23, abs=0.03)
    assert snap["settings"] == vr.SNAP_EDIT_SETTINGS
    assert [n["id"] for n in snap["notes"]] == [n["id"] for n in edits["notes"]]
    assert all((n["status"] == "edit") == (n["shift_c"] != 0) for n in snap["notes"])
    assert all(abs(n["cover_midi"] + n["shift_c"] / 100 - round(n["cover_midi"] + n["shift_c"] / 100)) < 0.005
               for n in snap["notes"] if n["status"] == "edit" and "follows" not in n["snap_rule"])


def test_tool_checks_listening_expectations_against_a_reviewed_edit(tmp_path):
    cover = _write_notes(tmp_path / "cover", {"melody": MELODY, "length_s": 16.0, "shift": _cover_shift,
                                              "detune": {1: -60, 3: 30}})
    original = _write_notes(tmp_path / "original", {"melody": MELODY})
    backing = _write_backing(tmp_path / "backing.wav")
    vr.vocal_reference(cover, original, tmp_path / "first", backing=backing)
    expect = tmp_path / "expectations.json"
    expect.write_text(json.dumps({"schema_version": 1, "expectations": [
        {"kind": "keep", "span_s": [0.0, 16.0], "from": "first/edits_snap.json", "quote": "fine"},
        {"kind": "change", "span_s": [2.0, 4.0], "from": "first/edits_snap.json", "quote": "odd here"}]}),
        encoding="utf-8")
    vr.vocal_reference(cover, original, tmp_path / "second", backing=backing, expect=expect)
    snap = json.loads((tmp_path / "second" / "edits_snap.json").read_text(encoding="utf-8"))
    keep, change = snap["expectations"]["results"]
    assert keep["passed"] is True and change["passed"] is False and change["changed_notes"] == []
    assert snap["expectations"]["passed"] == 1 and snap["expectations"]["failed"] == 1


def test_expectation_spans_are_heard_times_on_the_backing_timeline(tmp_path):
    cover = _write_notes(tmp_path / "cover", {"melody": MELODY, "length_s": 16.0, "shift": _cover_shift,
                                              "detune": {1: -60, 3: 30}})
    original = _write_notes(tmp_path / "original", {"melody": MELODY})
    backing = _write_backing(tmp_path / "backing.wav")
    vr.vocal_reference(cover, original, tmp_path / "first", backing=backing)
    reviewed = json.loads((tmp_path / "first" / "edits_snap.json").read_text(encoding="utf-8"))
    note = next(n for n in reviewed["notes"] if n["id"] == 2)
    note["status"], note["shift_c"] = "edit", note["shift_c"] + 50          # what the listener heard differed
    (tmp_path / "reviewed.json").write_text(json.dumps(reviewed), encoding="utf-8")
    heard = note["start_s"] - 1.23                                         # its time in the mix
    expect = tmp_path / "expectations.json"
    expect.write_text(json.dumps({"schema_version": 1, "expectations": [
        {"kind": "change", "span_s": [heard - 0.1, heard + 0.1], "from": "reviewed.json", "quote": "odd"}]}),
        encoding="utf-8")
    vr.vocal_reference(cover, original, tmp_path / "second", backing=backing, expect=expect)
    result = json.loads((tmp_path / "second" / "edits_snap.json").read_text(encoding="utf-8"))["expectations"]
    assert result["results"][0]["changed_notes"] == [2] and result["passed"] == 1


def test_tool_refuses_expectations_from_another_take(tmp_path):
    cover = _write_notes(tmp_path / "cover", {"melody": MELODY, "length_s": 16.0, "shift": _cover_shift})
    original = _write_notes(tmp_path / "original", {"melody": MELODY})
    backing = _write_backing(tmp_path / "backing.wav")
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"kind": "edit", "source": {"cover_notes_sha256": "0" * 64}, "notes": []}),
                     encoding="utf-8")
    expect = tmp_path / "expectations.json"
    expect.write_text(json.dumps({"schema_version": 1, "expectations": [
        {"kind": "keep", "span_s": [0.0, 16.0], "from": "other.json", "quote": "fine"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="another take"):
        vr.vocal_reference(cover, original, tmp_path / "out", backing=backing, expect=expect)
