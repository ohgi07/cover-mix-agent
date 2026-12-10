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
