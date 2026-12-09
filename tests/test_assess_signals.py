"""_assess_signals: reference validation, input identity and the original / MR timeline.

Run folders are built without rendering: a resolved config, a report with the input
digests, and noise stems. The inputs carry single-sample clicks so positions are exact.
"""

import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from _assess_signals import SR, file_sha256, load_assess, load_signals, read_json
from cover_mix import load_config

SECONDS = 3.0
TAKE_HIT_S = 0.5          # the cover take's click
MR_HIT_S = 1.0            # the MR's accent
ORIG_HIT_S = 1.1          # the original stems' click


def clicks(seconds: float, hits, sr: int = SR, stereo: bool = False) -> np.ndarray:
    """Silence with one click per (time_s, amplitude) at round(time_s * sr)."""
    x = np.zeros(round(seconds * sr))
    for t, amp in hits:
        x[round(t * sr)] = amp
    return np.column_stack((x, x)) if stereo else x


def write_wav(path: Path, x: np.ndarray, sr: int = SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, x, sr, subtype="FLOAT")


def peak_at(x: np.ndarray) -> int:
    return int(np.argmax(np.abs(x[:, 0])))


def make_run(song: Path, config_raw: dict, *, seconds: float = SECONDS, name: str = "001-test") -> Path:
    """song/runs/<name> without a render: resolved config, report with input digests, noise stems."""
    cfg = song / "cover.json"
    cfg.write_text(json.dumps(config_raw, ensure_ascii=False), encoding="utf-8")
    config = load_config(cfg)
    run_dir = song / "runs" / name
    (run_dir / "stems").mkdir(parents=True)
    noise = np.random.default_rng(0).standard_normal((round(seconds * SR), 2)) * 0.01
    for stem in ("vocal_post_fader.wav", "backing_post_fader.wav", "mix.wav", "stems/lead.wav"):
        sf.write(run_dir / stem, noise, SR, subtype="FLOAT")

    def record(rel: str) -> dict:
        path = (song / rel).resolve()
        return {"path": str(path), "sha256": file_sha256(path)}

    ins = config["inputs"]
    inputs = ({"vocals": {t["name"]: record(t["path"]) for t in ins["vocals"]}} if "vocals" in ins
              else {"vocal": record(ins["vocal"])})
    inputs["backing"] = record(ins["backing"])
    (run_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    (run_dir / "report.json").write_text(json.dumps(
        {"schema": "cover_mix_report/1", "config_source": str(cfg), "song_duration_s": seconds,
         "inputs": inputs}, ensure_ascii=False), encoding="utf-8")
    return run_dir


def simple_song(folder: Path, *, lead_sr: int = SR) -> Path:
    """One take (click at 0.5 s, optionally at another rate) over a stereo MR (click at 1.0 s)."""
    write_wav(folder / "vocal.wav", clicks(SECONDS, [(TAKE_HIT_S, 0.5)], lead_sr), lead_sr)
    write_wav(folder / "mr.wav", clicks(SECONDS, [(MR_HIT_S, 0.8)], stereo=True))
    return make_run(folder, {"schema_version": 1, "inputs": {"vocal": "vocal.wav", "backing": "mr.wav"}})


def write_ref(path: Path, **fields) -> dict:
    path.write_text(json.dumps({"schema_version": 1, "original_vocal": "orig_vocal.wav", **fields},
                               ensure_ascii=False), encoding="utf-8")
    return load_assess(path)


def edit_json(path: Path, change) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------- I4: the MR defines time zero

@pytest.mark.parametrize("delay_ms", [100, -100])
def test_fallback_backing_is_the_render_mr_on_time_zero(tmp_path, delay_ms):
    song = tmp_path / "song"
    run_dir = simple_song(song)
    write_wav(song / "orig_vocal.wav", clicks(SECONDS, [(ORIG_HIT_S, 0.5)]))
    ref = write_ref(song / "assess.json", original_delay_ms=delay_ms)
    s = load_signals(run_dir, ref, song / "assess.json")
    assert peak_at(s.original_vocal) == round((ORIG_HIT_S - delay_ms / 1000) * SR)
    assert peak_at(s.original_backing) == round(MR_HIT_S * SR)            # not moved by the delay
    mr, _ = sf.read(song / "mr.wav", always_2d=True, dtype="float32")
    assert np.array_equal(s.original_backing, mr[:s.body_n])
    assert s.hashes["original_backing"] == file_sha256(song / "mr.wav") == s.hashes["backing_input"]


@pytest.mark.parametrize("delay_ms", [100, -100])
def test_supplied_original_stems_both_move_by_the_delay(tmp_path, delay_ms):
    song = tmp_path / "song"
    run_dir = simple_song(song)
    write_wav(song / "orig_vocal.wav", clicks(SECONDS, [(ORIG_HIT_S, 0.5)]))
    write_wav(song / "orig_backing.wav", clicks(SECONDS, [(ORIG_HIT_S, 0.8)], stereo=True))
    ref = write_ref(song / "assess.json", original_backing="orig_backing.wav", original_delay_ms=delay_ms)
    s = load_signals(run_dir, ref, song / "assess.json")
    expected = round((ORIG_HIT_S - delay_ms / 1000) * SR)
    assert s.original_vocal.shape[1] == 2                                # a mono original comes back stereo
    assert peak_at(s.original_vocal) == expected
    assert peak_at(s.original_backing) == expected


@pytest.mark.parametrize("delay_ms, expected", [
    (10.4, 52301), (-10.4, 53299),             # 499.2 samples -> 499 (rounds down, both signs)
    (0.01, 52800),                             # 0.48 samples -> 0: no shift
])
def test_fractional_delays_round_to_the_nearest_sample(tmp_path, delay_ms, expected):
    song = tmp_path / "song"
    run_dir = simple_song(song)
    write_wav(song / "orig_vocal.wav", clicks(SECONDS, [(ORIG_HIT_S, 0.5)]))
    write_wav(song / "orig_backing.wav", clicks(SECONDS, [(ORIG_HIT_S, 0.8)], stereo=True))
    ref = write_ref(song / "assess.json", original_backing="orig_backing.wav", original_delay_ms=delay_ms)
    s = load_signals(run_dir, ref, song / "assess.json")
    assert peak_at(s.original_vocal) == expected == peak_at(s.original_backing)
    ref = write_ref(song / "assess.json", original_delay_ms=delay_ms)      # fallback MR: unmoved
    s = load_signals(run_dir, ref, song / "assess.json")
    assert peak_at(s.original_vocal) == expected
    assert peak_at(s.original_backing) == round(MR_HIT_S * SR)


# ---------------------------------------------------------------- I7: moved song folder

def test_moved_song_resolves_cover_inputs_from_its_own_folder(tmp_path):
    song = tmp_path / "a" / "song"
    run_dir = simple_song(song)
    moved = tmp_path / "b" / "song"
    shutil.copytree(song, moved)
    shutil.rmtree(tmp_path / "a")                                         # config_source is gone
    originals = tmp_path / "originals"
    write_wav(originals / "orig_vocal.wav", clicks(SECONDS, [(ORIG_HIT_S, 0.5)]))
    write_wav(originals / "vocal.wav", clicks(SECONDS, [(2.0, 0.5)]))    # unrelated, same names
    write_wav(originals / "mr.wav", clicks(SECONDS, [(2.0, 0.8)], stereo=True))
    ref = write_ref(originals / "assess.json")
    run_b = moved / "runs" / run_dir.name
    s = load_signals(run_b, ref, originals / "assess.json")
    assert s.song_dir.resolve() == moved.resolve()
    assert s.hashes["lead_input:lead"] == file_sha256(moved / "vocal.wav")
    assert s.hashes["backing_input"] == file_sha256(moved / "mr.wav")
    assert s.hashes["original_vocal"] == file_sha256(originals / "orig_vocal.wav")
    assert peak_at(s.raw_lead) == round(TAKE_HIT_S * SR)                  # the take, not originals/vocal.wav
    assert peak_at(s.original_backing) == round(MR_HIT_S * SR)            # the song's MR

    write_wav(moved / "mr.wav", clicks(SECONDS, [(1.5, 0.8)], stereo=True))
    with pytest.raises(ValueError, match=r"mr\.wav: sha256 differs .*backing"):
        load_signals(run_b, ref, originals / "assess.json")
    write_wav(moved / "vocal.wav", clicks(SECONDS, [(1.5, 0.5)]))
    with pytest.raises(ValueError, match=r"vocal\.wav: sha256 differs .*lead input 'lead'"):
        load_signals(run_b, None, None)


def test_backing_input_is_hashed_and_verified_without_a_reference(tmp_path):
    song = tmp_path / "song"
    run_dir = simple_song(song)
    s = load_signals(run_dir, None, None)
    assert s.hashes["backing_input"] == file_sha256(song / "mr.wav")
    assert "original_backing" not in s.hashes
    write_wav(song / "mr.wav", clicks(SECONDS, [(1.5, 0.8)], stereo=True))
    with pytest.raises(ValueError, match=r"mr\.wav: sha256 differs"):
        load_signals(run_dir, None, None)


# ---------------------------------------------------------------- T4 minors: named errors

@pytest.mark.parametrize("exclude, message", [
    ([{"metrics": ["balance_db"]}], r"exclude\[0\]\.section"),
    ([{"section": "a", "metrics": [["balance_db"]]}], r"exclude\[0\]\.metrics\[0\]: expected a metric id"),
    ([{"section": "a", "metrics": "balance_db"}], r"exclude\[0\]\.metrics: expected a nonempty list"),
])
def test_exclude_types_are_named_errors(tmp_path, exclude, message):
    path = tmp_path / "assess.json"
    path.write_text(json.dumps({"schema_version": 1, "original_vocal": "v.wav",
                                "sections": [{"name": "a", "start_s": 0, "end_s": 5}],
                                "exclude": exclude}), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_assess(path)


def test_assess_json_parse_error_names_the_file(tmp_path):
    path = tmp_path / "노래" / "assess.json"
    path.parent.mkdir()
    path.write_text('{"schema_version": 1,', encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(str(path)) + ": invalid JSON"):
        load_assess(path)


@pytest.mark.parametrize("name", ["report.json"])          # config.json: the UTF-8 case below
def test_run_json_parse_errors_name_the_file(tmp_path, name):
    run_dir = simple_song(tmp_path / "song")
    (run_dir / name).write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(str(run_dir / name)) + ": invalid JSON"):
        load_signals(run_dir, None, None)


def test_missing_input_digests_list_what_could_not_be_verified(tmp_path):
    run_dir = simple_song(tmp_path / "song")

    def drop(report):
        del report["inputs"]["vocal"]["sha256"]
        del report["inputs"]["backing"]["sha256"]
    edit_json(run_dir / "report.json", drop)
    with pytest.raises(ValueError) as err:
        load_signals(run_dir, None, None)
    text = str(err.value)
    assert "could not be verified" in text
    assert "lead track 'lead'" in text and "backing" in text


@pytest.mark.parametrize("change, message", [
    (lambda r: r["inputs"].update(vocal="vocal.wav"), r"lead track 'lead' \(malformed record\)"),
    (lambda r: r["inputs"].update(backing=None), r"backing \(no record\)"),
    (lambda r: r.pop("inputs"), r"report\.inputs: expected an object"),
    (lambda r: r.pop("song_duration_s"), r"report\.json: no song_duration_s"),
])
def test_malformed_report_records_are_named_input_errors(tmp_path, change, message):
    run_dir = simple_song(tmp_path / "song")
    edit_json(run_dir / "report.json", change)
    with pytest.raises(ValueError, match=message):
        load_signals(run_dir, None, None)


@pytest.mark.parametrize("text", ["Infinity", "NaN", "1" + "0" * 400, "86401"])
def test_a_non_finite_song_duration_is_a_named_input_error(tmp_path, text):
    run_dir = simple_song(tmp_path / "song")
    path = run_dir / "report.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    report["song_duration_s"] = "@DURATION@"
    path.write_text(json.dumps(report).replace('"@DURATION@"', text), encoding="utf-8")
    with pytest.raises(ValueError, match=r"song duration: expected a finite positive number of seconds"):
        load_signals(run_dir, None, None)


@pytest.mark.parametrize("name", ["config.json"])
def test_invalid_utf8_names_the_file(tmp_path, name):
    run_dir = simple_song(tmp_path / "song")
    (run_dir / name).write_bytes(b'{"a": "\xff\xfe"}')                 # not UTF-8
    with pytest.raises(ValueError, match=re.escape(str(run_dir / name)) + ": invalid JSON"):
        load_signals(run_dir, None, None)


def test_malformed_config_is_a_named_error(tmp_path):
    run_dir = simple_song(tmp_path / "song")
    edit_json(run_dir / "config.json", lambda c: c.pop("output"))
    with pytest.raises(ValueError, match=re.escape(str(run_dir / "config.json")) + ": not a resolved"):
        load_signals(run_dir, None, None)


def test_multitrack_record_missing_for_a_lead_track_is_named(tmp_path):
    song = tmp_path / "song"
    write_wav(song / "a.wav", clicks(SECONDS, [(0.5, 0.5)]))
    write_wav(song / "b.wav", clicks(SECONDS, [(1.5, 0.5)]))
    write_wav(song / "mr.wav", clicks(SECONDS, [(MR_HIT_S, 0.8)], stereo=True))
    run_dir = make_run(song, {"schema_version": 1, "inputs": {"backing": "mr.wav", "vocals": [
        {"name": "a", "path": "a.wav"}, {"name": "b", "path": "b.wav"}]}})
    edit_json(run_dir / "report.json", lambda r: r["inputs"]["vocals"].pop("b"))
    with pytest.raises(ValueError, match=r"could not be verified.*lead track 'b' \(no record\)"):
        load_signals(run_dir, None, None)


def test_other_vocal_tracks_carry_their_render_recorded_digests(tmp_path):
    song = tmp_path / "song"
    write_wav(song / "lead.wav", clicks(SECONDS, [(0.5, 0.5)]))
    write_wav(song / "dbl.wav", clicks(SECONDS, [(1.5, 0.5)]))
    write_wav(song / "mr.wav", clicks(SECONDS, [(MR_HIT_S, 0.8)], stereo=True))
    run_dir = make_run(song, {"schema_version": 1, "inputs": {"backing": "mr.wav", "vocals": [
        {"name": "lead", "path": "lead.wav"}, {"name": "dbl", "path": "dbl.wav", "group": "doubles"}]},
        "vocal_groups": {"doubles": {}}})
    recorded = file_sha256(song / "dbl.wav")
    write_wav(song / "dbl.wav", clicks(SECONDS, [(2.0, 0.5)]))           # not re-read: the render's record
    s = load_signals(run_dir, None, None)
    assert s.hashes["vocal_input:dbl"] == recorded
    assert "vocal_input:lead" not in s.hashes and "lead_input:lead" in s.hashes
    edit_json(run_dir / "report.json", lambda r: r["inputs"]["vocals"].pop("dbl"))
    with pytest.raises(ValueError, match=r"could not be verified.*vocal track 'dbl' \(no record\)"):
        load_signals(run_dir, None, None)


# ---------------------------------------------------------------- T4 tests: placement

def test_two_lead_tracks_in_a_non_ascii_folder_are_placed_independently(tmp_path):
    song = tmp_path / "신호등 커버"
    write_wav(song / "verse.wav", clicks(SECONDS, [(0.2, 0.5)]))
    write_wav(song / "chorus.wav", clicks(SECONDS, [(1.5, 0.25)]))
    write_wav(song / "dbl.wav", clicks(SECONDS, [(2.0, 0.5)]))
    write_wav(song / "mr.wav", clicks(SECONDS, [(MR_HIT_S, 0.8)], stereo=True))
    write_wav(song / "원곡 보컬.wav", clicks(SECONDS, [(ORIG_HIT_S, 0.5)]))
    run_dir = make_run(song, {"schema_version": 1,
                              "inputs": {"backing": "mr.wav", "vocal_offset_ms": 50.0, "vocals": [
                                  {"name": "verse", "path": "verse.wav", "start_s": 0.5},
                                  {"name": "chorus", "path": "chorus.wav", "offset_ms": -200.0},
                                  {"name": "dbl", "path": "dbl.wav", "group": "doubles"}]},
                              "vocal_groups": {"doubles": {}}})
    ref = write_ref(song / "assess.json", original_vocal="원곡 보컬.wav")
    s = load_signals(run_dir, ref, song / "assess.json")
    verse, chorus = round((0.5 + 0.2 + 0.05) * SR), round((1.5 - 0.2 + 0.05) * SR)
    left = s.raw_lead[:, 0]
    assert np.flatnonzero(left).tolist() == [verse, chorus]               # the double is not lead
    assert left[verse] / left[chorus] == pytest.approx(2.0, rel=1e-5)     # one group trim for both
    assert {k for k in s.hashes if k.startswith("lead_input:")} == {"lead_input:verse", "lead_input:chorus"}
    assert s.hashes["lead_input:chorus"] == file_sha256(song / "chorus.wav")
    assert peak_at(s.original_vocal) == round(ORIG_HIT_S * SR)
    assert s.song_dir.resolve() == song.resolve()


def test_44k_inputs_land_on_their_48k_positions(tmp_path):
    song = tmp_path / "song"
    run_dir = simple_song(song, lead_sr=44100)
    write_wav(song / "orig_vocal.wav", clicks(SECONDS, [(ORIG_HIT_S, 0.5)], 44100), 44100)
    ref = write_ref(song / "assess.json", original_delay_ms=-20.0)
    s = load_signals(run_dir, ref, song / "assess.json")
    assert abs(peak_at(s.raw_lead) - round(TAKE_HIT_S * SR)) <= 1
    assert abs(peak_at(s.original_vocal) - round((ORIG_HIT_S + 0.02) * SR)) <= 1
    assert peak_at(s.original_backing) == round(MR_HIT_S * SR)


def test_a_huge_integer_delay_is_a_named_error(tmp_path):
    path = tmp_path / "assess.json"
    path.write_text('{"schema_version": 1, "original_vocal": "v.wav", "original_delay_ms": 1' + "0" * 400 + "}",
                    encoding="utf-8")
    with pytest.raises(ValueError, match=r"original_delay_ms: expected a finite number"):
        load_assess(path)


def test_an_integer_past_the_digit_limit_names_the_file(tmp_path):
    path = tmp_path / "report.json"
    path.write_text('{"a": ' + "1" * 5000 + "}", encoding="utf-8")   # legal JSON; int() refuses it
    with pytest.raises(ValueError, match=re.escape(str(path)) + ": invalid JSON"):
        read_json(path)
