"""blind_round: anonymised, level-matched clip sets, the listening page, revealing answers into
experiment preference records, and the wall between those records and delivery evidence."""

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import blind_round as br  # noqa: E402
from _dsp import worst_channel_true_peak_dbfs  # noqa: E402
from _recall import content_hash  # noqa: E402
from review_delivery import listening_status, review_delivery  # noqa: E402

SR = 48000
KEY = "KEY_do_not_open_before_listening.json"
NAMES = ("rawtake", "enginefoo_v1", "enginebar_v2")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tone(path, gain=0.1, freq=330.0, seconds=1.5, sr=SR, spike=0.0, subtype="PCM_24", channels=1):
    """A sine, optionally with one loud half-cycle: a high peak that barely moves the loudness."""
    x = gain * np.sin(2 * np.pi * freq * np.arange(round(seconds * sr)) / sr)
    if spike:
        x[sr // 2:sr // 2 + 24] = spike * np.sin(np.linspace(0, np.pi, 24))
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.column_stack([x] * channels) if channels > 1 else x, sr, subtype=subtype)
    return path


def make_config(folder):
    """Two phrases, three candidates each, sources in a folder whose name must not leak."""
    src = folder / "secret_sources"
    phrases = []
    for i, name in enumerate(("p1", "p2")):
        candidates = [{"name": n, "source": str(tone(src / f"{name}_{n}.wav", 0.03 * (k + 1), 220 * (k + 1)))}
                      for k, n in enumerate(NAMES)]
        phrases.append({"name": name, "title": f"구절 {i + 1}", "candidates": candidates})
    return {"schema_version": 1, "round_id": "test-round", "title": "시험 라운드", "question": "더 자연스러운 쪽",
            "target_lufs": -23, "seed": 11, "phrases": phrases}


@pytest.fixture
def config(tmp_path):
    return make_config(tmp_path)


def build(config, out):
    path = out.parent / f"{out.name}.config.json"
    path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    return br.build_round(path, out)


def key_of(out):
    return json.loads((out / KEY).read_text(encoding="utf-8"))


def label_of(out, phrase, name):
    return next(k for k, c in key_of(out)["phrases"][phrase]["clips"].items() if c["name"] == name)


def respond(out, phrases, path=None, **extra):
    path = path or out.parent / "responses.json"
    path.write_text(json.dumps({"format": "blind_round_responses", "schema_version": 1,
                                "round_id": key_of(out)["round_id"], "phrases": phrases, **extra},
                               ensure_ascii=False), encoding="utf-8")
    return path


def ledger_records(path):
    return br.load_ledger(path)[1]


# --- building a round -------------------------------------------------------------------------

def test_clips_share_one_loudness_and_the_highest_peak_sets_one_trim(config, tmp_path):
    peaky = config["phrases"][0]["candidates"][1]
    tone(Path(peaky["source"]), 0.06, spike=0.95)
    config["target_lufs"] = -14
    build(config, tmp_path / "round")
    phrase = key_of(tmp_path / "round")["phrases"]["p1"]
    assert phrase["common_trim_db"] < -1
    loudness, peaks = [], {}
    for clip in phrase["clips"].values():
        data, sr = sf.read(tmp_path / "round" / clip["file"], always_2d=True)
        loudness.append(pyln.Meter(sr).integrated_loudness(data))
        peaks[clip["name"]] = worst_channel_true_peak_dbfs(data.T)
        assert sf.info(tmp_path / "round" / clip["file"]).subtype == "PCM_24"
    assert np.ptp(loudness) < 0.01
    assert loudness[0] == pytest.approx(-14 + phrase["common_trim_db"], abs=0.01)
    assert max(peaks, key=peaks.get) == peaky["name"]
    assert -3.05 < peaks[peaky["name"]] <= -3
    assert key_of(tmp_path / "round")["phrases"]["p2"]["common_trim_db"] == 0      # per phrase


def test_an_excerpt_is_cut_from_each_source_at_its_own_start(config, tmp_path):
    phrase = config["phrases"][0]
    phrase.update(start_s=0.25, duration_s=1.0)
    phrase["candidates"][2]["start_s"] = 0.5
    build(config, tmp_path / "round")
    clips = key_of(tmp_path / "round")["phrases"]["p1"]["clips"]
    for clip in clips.values():
        start = 0.5 if clip["name"] == NAMES[2] else 0.25
        source, _ = sf.read(clip["source"], start=round(start * SR), frames=SR)
        actual, _ = sf.read(tmp_path / "round" / clip["file"])
        np.testing.assert_allclose(actual, source * 10 ** (clip["gain_db"] / 20), atol=2e-7)


def test_the_seed_fixes_the_order_and_a_drawn_seed_is_recorded(config, tmp_path):
    def names(out):
        return {p: [c["name"] for _, c in sorted(v["clips"].items())] for p, v in key_of(out)["phrases"].items()}

    build(config, tmp_path / "a")
    build(config, tmp_path / "b")
    assert (tmp_path / "a" / KEY).read_bytes() == (tmp_path / "b" / KEY).read_bytes()
    assert (tmp_path / "a" / "listen.html").read_bytes() == (tmp_path / "b" / "listen.html").read_bytes()
    assert len({tuple(br.label_order(list(NAMES), seed).values()) for seed in range(20)}) > 3
    assert len({tuple(br.label_order(list(NAMES), [11, i]).values()) for i in range(20)}) > 3   # phrases differ
    del config["seed"]
    build(config, tmp_path / "drawn")
    config["seed"] = key_of(tmp_path / "drawn")["seed"]
    build(config, tmp_path / "again")
    assert names(tmp_path / "again") == names(tmp_path / "drawn")


def test_a_phrase_seed_reproduces_the_engine_stage1_round3_order():
    """Round 3 shuffled the labels with default_rng(2000 + sum of the phrase name's code points)."""
    names = ["dry", "praat_r2", "praat_r3", "libsonare_r2", "libsonare_r3"]
    heard = {"p1_fast_111s": ["libsonare_r3", "praat_r2", "praat_r3", "dry", "libsonare_r2"],
             "p2_sustained_223s": ["praat_r3", "libsonare_r3", "praat_r2", "dry", "libsonare_r2"],
             "p3_high_121s": ["libsonare_r2", "praat_r3", "libsonare_r3", "praat_r2", "dry"]}
    for phrase, expected in heard.items():
        order = br.label_order(names, 2000 + sum(map(ord, phrase)))
        assert [order[label] for label in "ABCDE"] == expected


def fixed_clip(tmp_path, name="earlier.wav", lufs=-23.0, **kwargs):
    path = tone(tmp_path / "secret_sources" / name, 0.1, 500, **kwargs)
    data, sr = sf.read(path, always_2d=True)
    sf.write(path, data * 10 ** ((lufs - pyln.Meter(sr).integrated_loudness(data)) / 20), sr,
             subtype=kwargs.get("subtype", "PCM_24"))
    return path


def test_fixed_wavs_and_references_are_copied_byte_for_byte(config, tmp_path):
    earlier = fixed_clip(tmp_path)
    singer = tone(tmp_path / "secret_sources" / "singer.wav", sr=44100, seconds=2)
    phrase = config["phrases"][0]
    phrase["candidates"][1] = {"name": NAMES[1], "fixed": str(earlier), "sha256": sha(earlier)}
    phrase["references"] = [{"name": "singer", "label": "원곡 보컬", "source": str(singer)}]
    build(config, tmp_path / "round")
    entry = key_of(tmp_path / "round")["phrases"]["p1"]
    clip = next(c for c in entry["clips"].values() if c["name"] == NAMES[1])
    assert clip["fixed"] is True and clip["sha256"] == sha(earlier) and clip["gain_db"] == 0
    assert (tmp_path / "round" / clip["file"]).read_bytes() == earlier.read_bytes()
    assert (tmp_path / "round" / "p1" / "ref_singer.wav").read_bytes() == singer.read_bytes()
    assert entry["references"][0]["sha256"] == sha(singer)


def test_a_fixed_wav_with_extra_header_data_is_kept_but_reported(config, tmp_path):
    earlier = fixed_clip(tmp_path)
    data = earlier.read_bytes() + b"LIST" + (4).to_bytes(4, "little") + b"INFO"
    earlier.write_bytes(data[:4] + (len(data) - 8).to_bytes(4, "little") + data[8:])
    config["phrases"][0]["candidates"][1] = {"name": NAMES[1], "fixed": str(earlier)}
    result = build(config, tmp_path / "round")
    assert len(result["warnings"]) == 1 and "p1" in result["warnings"][0]
    assert (tmp_path / "round" / "p1" / f"clip_{label_of(tmp_path / 'round', 'p1', NAMES[1])}.wav").read_bytes() == \
        earlier.read_bytes()
    assert not any(n in json.dumps(result) for n in NAMES)


@pytest.mark.parametrize("problem, match", [
    ("wrong_hash", "sha256"), ("off_level", "LUFS"), ("needs_trim", "ceiling"), ("subtype", "PCM_24")])
def test_a_fixed_wav_that_cannot_stay_unchanged_is_refused(config, tmp_path, problem, match):
    earlier = fixed_clip(tmp_path, lufs=-20.0 if problem == "off_level" else -23.0,
                         subtype="PCM_16" if problem == "subtype" else "PCM_24")
    phrase = config["phrases"][0]
    phrase["candidates"][1] = {"name": NAMES[1], "fixed": str(earlier)}
    if problem == "wrong_hash":
        phrase["candidates"][1]["sha256"] = "0" * 64
    if problem == "needs_trim":
        tone(Path(phrase["candidates"][0]["source"]), 0.03, spike=0.95)
        config["tp_ceiling"] = -6
    with pytest.raises(ValueError, match=match):
        build(config, tmp_path / "round")
    assert not (tmp_path / "round").exists()


def test_the_page_and_the_guide_leak_no_names_or_sources(config, tmp_path):
    config["phrases"][0]["candidates"][1] = {"name": NAMES[1], "fixed": str(fixed_clip(tmp_path))}
    build(config, tmp_path / "round")
    out = tmp_path / "round"
    key = key_of(out)
    for text in ((out / "listen.html").read_text(encoding="utf-8"), (out / "LISTEN.md").read_text(encoding="utf-8")):
        lowered = text.lower()
        for word in (*NAMES, "enginefoo", "enginebar", "secret_sources", "earlier.wav", str(tmp_path).lower(),
                     tmp_path.as_posix().lower(), "seed"):
            assert word not in lowered
        for phrase in key["phrases"].values():
            for clip in phrase["clips"].values():
                assert clip["sha256"] not in text and clip["source"].lower() not in lowered
    page = (out / "listen.html").read_text(encoding="utf-8")
    assert KEY not in page
    assert key["round_id"] in page
    assert "http://" not in page and "https://" not in page
    sources = re.findall(r'src="([^"]+)"', page)
    assert sorted(sources) == sorted(f"{p}/clip_{k}.wav" for p in ("p1", "p2") for k in "ABC")
    listed = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert listed == sorted([*sources, KEY, "LISTEN.md", "listen.html"])


@pytest.mark.parametrize("where", ["title", "question", "round_id", "phrase_title", "reference"])
def test_public_text_that_names_a_candidate_is_refused(config, tmp_path, where):
    if where == "phrase_title":
        config["phrases"][1]["title"] = "EngineFoo 구절"
    elif where == "reference":
        config["phrases"][1]["references"] = [{"name": "ref", "label": "enginebar 참고",
                                               "source": config["phrases"][0]["candidates"][0]["source"]}]
    else:
        config[where] = "x-enginefoo"
    with pytest.raises(ValueError, match="enginefoo|enginebar"):
        build(config, tmp_path / "round")
    assert not (tmp_path / "round").exists()


def test_the_judged_span_is_stated_for_every_phrase(config, tmp_path):
    config["phrases"][0].update(judge={"start_s": 0.5, "end_s": 1.1}, song_start_s=111.6)
    build(config, tmp_path / "round")
    for name in ("LISTEN.md", "listen.html"):
        text = (tmp_path / "round" / name).read_text(encoding="utf-8")
        assert "0.5–1.1초만 판정합니다" in text and "앞뒤는 맥락" in text
        assert "클립 전체(1.5초)를 판정합니다" in text
        assert "1:52" in text                                     # where the clip sits in the song
        assert "더 자연스러운 쪽" in text


@pytest.mark.parametrize("change, match", [
    (lambda c: c["phrases"][0].update(judge={"start_s": 0.5, "end_s": 9}), "judge"),
    (lambda c: c["phrases"][0].update(judge={"start_s": 0.5, "end_s": 0.5}), "judge"),
    (lambda c: c["phrases"][0]["candidates"][0].update(fixed="x.wav"), "either"),
    (lambda c: c.update(seed=1.5), "seed"),
    (lambda c: c.update(typo=1), "typo"),
    (lambda c: c["phrases"][0].update(durations=1), "durations"),
    (lambda c: c["phrases"][0]["candidates"][0].update(name=NAMES[1]), "name"),
    (lambda c: c["phrases"][0].update(candidates=c["phrases"][0]["candidates"][:1]), "two"),
    (lambda c: c["phrases"][1].update(name="P1"), "phrase"),
    (lambda c: c["phrases"][0].update(name="../p1"), "phrase"),
    (lambda c: c["phrases"][0].update(duration_s=1.0, start_s=1.0), "fit"),
    (lambda c: c.pop("question"), "question"),
    (lambda c: c.update(target_lufs=float("nan")), "finite"),
    (lambda c: c.update(schema_version=2), "schema_version"),
])
def test_a_bad_config_is_refused_before_anything_is_written(config, tmp_path, change, match):
    change(config)
    with pytest.raises(ValueError, match=match):
        build(config, tmp_path / "round")
    assert not (tmp_path / "round").exists()


@pytest.mark.parametrize("kwargs", [{"sr": 44100}, {"seconds": 1.4}, {"channels": 2}])
def test_clips_that_could_be_told_apart_by_format_are_refused(config, tmp_path, kwargs):
    tone(Path(config["phrases"][1]["candidates"][2]["source"]), 0.05, **kwargs)
    with pytest.raises(ValueError, match="p2"):
        build(config, tmp_path / "round")
    assert not (tmp_path / "round").exists()            # p1 was already written, then removed


def test_an_existing_folder_is_never_overwritten(config, tmp_path):
    (tmp_path / "round").mkdir()
    (tmp_path / "round" / "keep.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(FileExistsError):
        build(config, tmp_path / "round")
    assert (tmp_path / "round" / "keep.txt").read_text(encoding="utf-8") == "mine"


# --- revealing answers ------------------------------------------------------------------------

@pytest.fixture(scope="module")
def built_once(tmp_path_factory):
    folder = tmp_path_factory.mktemp("built")
    build(make_config(folder), folder / "round")
    return folder / "round"


@pytest.fixture
def round_dir(built_once, tmp_path):
    return Path(shutil.copytree(built_once, tmp_path / "round"))


def test_reveal_joins_the_key_and_keeps_the_listeners_words(round_dir):
    a, b, c = (label_of(round_dir, "p1", n) for n in NAMES)
    response = respond(round_dir, {
        "p1": {"best": [a, b], "worst": [c], "undecided": False, "comment": "둘 중 고르기 어려움",
               "clips": {a: "  자연스러움 ", c: "틱틱거림"}}})
    result = br.reveal(round_dir, response, reviewer="user")
    records = ledger_records(round_dir / "listening_feedback.json")
    assert result["records"] == records
    clips = {r["engine"]: r for r in records if "engine" in r}
    assert {n: r["preference"] for n, r in clips.items()} == dict(zip(NAMES, ("tied_best", "tied_best", "worst")))
    assert clips[NAMES[0]]["quote"] == "자연스러움" and clips[NAMES[1]]["quote"] == ""
    assert clips[NAMES[0]]["artifact"] == f"p1/clip_{a}.wav"
    assert clips[NAMES[0]]["artifact_hash"] == sha(round_dir / "p1" / f"clip_{a}.wav")
    phrase = next(r for r in records if "engine" not in r)
    assert phrase["artifact"] == "p1" and phrase["quote"] == "둘 중 고르기 어려움"
    for record in records:
        assert record["scope"] == "engine_experiment_excerpt" and record["reviewer"] == "user"
        assert "responses.json" in record["source"]
        assert "decision" not in record


def test_a_partial_answer_reveals_only_the_answered_phrase(round_dir, capsys):
    a = label_of(round_dir, "p1", NAMES[0])
    response = respond(round_dir, {"p1": {"best": [], "worst": [], "undecided": True, "comment": "",
                                          "clips": {a: "원본?"}},
                                   "p2": {"best": [], "worst": [], "undecided": False, "comment": " ", "clips": {}}})
    result = br.reveal(round_dir, response, reviewer="user", source="chat message 2026-12-25")
    assert result["unanswered_phrases"] == ["p2"]
    assert [r.get("preference") for r in result["records"]] == [None, "undecided"]
    assert {r["phrase"] for r in result["records"]} == {"p1"}
    assert all(r["source"] == "chat message 2026-12-25" for r in result["records"])
    assert "p2/" not in json.dumps(result)


@pytest.mark.parametrize("answer, match", [
    ({"best": ["Z"]}, "Z"), ({"best": ["A"], "worst": ["A"]}, "both"),
    ({"best": ["A"], "undecided": True}, "undecided"), ({"best": ["A", "A"]}, "best"),
    ({"clips": {"Z": "x"}}, "Z"), ({"clips": {"A": 3}}, "text"), ({"winner": "A"}, "winner"),
    ({"best": "A"}, "best"), ({}, "answer")])
def test_an_invalid_answer_is_refused(round_dir, answer, match):
    with pytest.raises(ValueError, match=match):
        br.reveal(round_dir, respond(round_dir, {"p1": answer}), reviewer="user")
    assert not (round_dir / "listening_feedback.json").exists()


def test_answers_for_another_round_or_phrase_are_refused(config, round_dir, tmp_path):
    response = respond(round_dir, {"p9": {"best": ["A"]}})
    with pytest.raises(ValueError, match="p9"):
        br.reveal(round_dir, response, reviewer="user")
    tone(Path(config["phrases"][0]["candidates"][0]["source"]), 0.05, 700)       # same id, other audio
    build(config, tmp_path / "rebuilt")
    assert key_of(tmp_path / "rebuilt")["round_id"] != key_of(round_dir)["round_id"]
    with pytest.raises(ValueError, match="round"):
        br.reveal(tmp_path / "rebuilt", respond(round_dir, {"p1": {"best": ["A"]}}), reviewer="user")


def test_a_clip_that_changed_since_the_build_is_refused(round_dir):
    clip = round_dir / "p1" / "clip_B.wav"
    data = bytearray(clip.read_bytes())
    data[-1] ^= 1
    clip.write_bytes(data)
    response = respond(round_dir, {"p1": {"best": ["A"]}})
    with pytest.raises(ValueError, match="clip_B.wav"):
        br.reveal(round_dir, response, reviewer="user")
    assert not (round_dir / "listening_feedback.json").exists()


def test_an_edited_key_is_refused(round_dir):
    key = key_of(round_dir)
    clips = key["phrases"]["p1"]["clips"]
    clips["A"]["sha256"], clips["B"]["sha256"] = clips["B"]["sha256"], clips["A"]["sha256"]
    (round_dir / KEY).write_text(json.dumps(key), encoding="utf-8")
    with pytest.raises(ValueError, match="key"):
        br.reveal(round_dir, respond(round_dir, {"p2": {"best": ["A"]}}), reviewer="user")


def test_the_same_answers_are_recorded_once(round_dir, tmp_path):
    answers = {"p1": {"best": ["A"], "clips": {"B": "둔탁함"}}}
    response = respond(round_dir, answers, exported_at="2026-12-25T10:00:00Z")
    br.reveal(round_dir, response, reviewer="user")
    ledger = round_dir / "listening_feedback.json"
    before = ledger.read_bytes()
    again = respond(round_dir, answers, tmp_path / "again.json", exported_at="2026-12-25T11:00:00Z")
    for path, where in ((response, None), (again, None), (again, tmp_path / "other_ledger.json")):
        with pytest.raises(ValueError, match="already"):
            br.reveal(round_dir, path, reviewer="user", ledger=where)
    assert ledger.read_bytes() == before and not (tmp_path / "other_ledger.json").exists()
    (round_dir / "revealed.json").unlink()                                      # the ledger alone is enough
    with pytest.raises(ValueError, match="already"):
        br.reveal(round_dir, again, reviewer="user")


def test_a_later_answer_adds_new_phrases_but_cannot_change_revealed_ones(round_dir):
    br.reveal(round_dir, respond(round_dir, {"p1": {"best": ["A"]}}), reviewer="user")
    before = ledger_records(round_dir / "listening_feedback.json")
    with pytest.raises(ValueError, match="p1"):
        br.reveal(round_dir, respond(round_dir, {"p1": {"best": ["B"]}, "p2": {"best": ["C"]}}), reviewer="user")
    result = br.reveal(round_dir, respond(round_dir, {"p1": {"best": ["A"]}, "p2": {"best": ["C"]}}),
                       reviewer="user")
    assert {r["phrase"] for r in result["records"]} == {"p2"}
    assert ledger_records(round_dir / "listening_feedback.json") == before + result["records"]


# --- ledgers and delivery evidence ------------------------------------------------------------

def legacy_records():
    """The shapes of the 46 records from the three engine-stage1 rounds (12 + 18 + 16)."""
    def clip(k, n):
        return {"artifact": f"round{k}/p1/clip_{n}.wav", "artifact_hash": hashlib.sha256(f"{k}-{n}".encode()).hexdigest(),
                "engine": "dry", "reviewer": "user", "source": f"chat message, round {k} (blind)",
                "quote": f"원문 {k}-{n} (베스트)", "scope": "engine_experiment_excerpt"}
    phrase = {"artifact": "round3/p1", "reviewer": "user", "source": "chat message, round 3",
              "quote": "A, C 둘 중 고르기 어려움", "scope": "engine_experiment_excerpt"}
    return [[clip(1, n) for n in range(12)], [clip(2, n) for n in range(18)],
            [clip(3, n) for n in range(15)] + [phrase]]


def delivery_record(audio, **changes):
    return {"artifact_hash": content_hash(audio), "reviewer": "user", "source": "message 7", "quote": "이대로 확정",
            "scope": "full_song", "decision": "approved", **changes}


def test_the_46_legacy_records_are_read_unchanged(tmp_path):
    total = []
    for i, records in enumerate(legacy_records()):
        path = tmp_path / f"{i}.json"
        path.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
        assert ledger_records(path) == records
        total += ledger_records(path)
    assert len(total) == 46
    assert br.delivery_evidence(total)[0] == []


def find_covers():
    """covers/ is not tracked; from a worktree it is in the main checkout above."""
    root = Path(__file__).resolve().parents[1]
    return next((p / "covers" for p in (root, *root.parents)
                 if (p / "covers" / "신호등" / "experiments" / "engine-stage1").is_dir()), None)


needs_covers = pytest.mark.skipif(find_covers() is None, reason="the 신호등 experiment folder is not here")


@needs_covers
def test_the_real_46_records_are_read_unchanged():
    stage1 = find_covers() / "신호등" / "experiments" / "engine-stage1"
    files = [stage1 / "listening_feedback.json", *(stage1 / f"round{k}" / "listening_feedback.json" for k in (2, 3))]
    records = [ledger_records(p) for p in files]
    assert [len(r) for r in records] == [12, 18, 16]
    for path, read in zip(files, records):
        assert read == json.loads(path.read_text(encoding="utf-8"))
        assert br.delivery_evidence(read)[0] == []
        for record in read:
            assert record["scope"] == "engine_experiment_excerpt" and record["quote"] and record["source"]
            clip = path.parent / Path(record["artifact"]).relative_to(path.parent.name) \
                if record["artifact"].startswith("round") else path.parent / record["artifact"]
            if "artifact_hash" in record:
                assert sha(clip) == record["artifact_hash"]


@needs_covers
def test_rebuilding_engine_stage1_round3_matches_the_heard_bundle(tmp_path):
    """Five candidates per phrase, the real key, and every clip's hash: the round-2 clips fixed, the dry
    take cut from the recording, and the round-3 renders from the heard clips (their only copies)."""
    song = find_covers() / "신호등"
    stage1 = song / "experiments" / "engine-stage1"
    names = ["dry", "praat_r2", "praat_r3", "libsonare_r2", "libsonare_r3"]
    cuts = {"p1_fast_111s": (111.59, 9.7), "p2_sustained_223s": (223.28, 4.25), "p3_high_121s": (121.49, 4.04)}
    phrases, heard, hashes = [], {}, {}
    for folder in sorted(p for p in (stage1 / "round3").iterdir() if p.is_dir()):
        heard[folder.name] = json.loads((folder / KEY).read_text(encoding="utf-8"))
        hashes[folder.name] = json.loads((folder / "clip_hashes.json").read_text(encoding="utf-8"))
        r2 = {v: k for k, v in json.loads(
            (stage1 / "round2" / folder.name / KEY).read_text(encoding="utf-8")).items()}
        r3 = {v: k for k, v in heard[folder.name].items()}
        candidates = [{"name": n, "fixed": str(stage1 / "round2" / folder.name / f"clip_{r2[n]}.wav")}
                      if n.endswith("_r2") else {"name": n, "source": str(folder / f"clip_{r3[n]}.wav")}
                      for n in names]
        candidates[0] = {"name": "dry", "source": str(song / "신호등_Vocal.wav"), "start_s": cuts[folder.name][0]}
        phrases.append({"name": folder.name, "duration_s": cuts[folder.name][1], "seed": 2000 + sum(map(ord, folder.name)), "candidates": candidates,
                        "references": [{"name": "original_singer", "label": "원곡 보컬",
                                        "source": str(stage1 / folder.name / "ref_original_singer.wav")}]})
    out = tmp_path / "round3"
    build({"schema_version": 1, "round_id": "engine-stage1-round3", "title": "1단계 엔진 비교 3차",
           "question": "음 보정이 더 자연스러운 클립", "target_lufs": -23, "phrases": phrases}, out)
    key = key_of(out)["phrases"]
    assert len(key) == 3
    for name, phrase in key.items():
        assert {k: c["name"] for k, c in phrase["clips"].items()} == heard[name]
        assert {k: sha(out / c["file"]) for k, c in phrase["clips"].items()} == hashes[name]
        assert sum(c["fixed"] for c in phrase["clips"].values()) == 2
        assert sha(out / name / "ref_original_singer.wav") == sha(stage1 / "round3" / name / "ref_original_singer.wav")


@pytest.mark.parametrize("wrapped", [False, True])
def test_a_mixed_ledger_keeps_every_record_and_yields_only_delivery_evidence(round_dir, tmp_path, wrapped):
    audio = tone(tmp_path / "mix.wav", channels=2)
    prior = legacy_records()[2] + [delivery_record(audio)]
    ledger = tmp_path / "feedback.json"
    ledger.write_text(json.dumps({"overall": "메모", "records": prior} if wrapped else prior, ensure_ascii=False),
                      encoding="utf-8")
    added = br.reveal(round_dir, respond(round_dir, {"p1": {"best": ["A"]}}), reviewer="user", ledger=ledger)["records"]
    container, records = br.load_ledger(ledger)
    assert records == prior + added
    assert container.get("overall") == "메모" if wrapped else container is records
    with pytest.raises(ValueError, match="decision"):                   # review_delivery stops on a mixed ledger
        listening_status(content_hash(audio), records)
    evidence, excluded = br.delivery_evidence(records)
    assert evidence == [prior[-1]]
    assert excluded == {"engine_experiment_excerpt": len(records) - 1}
    assert review_delivery(audio, tmp_path / "review", evidence, tp_ceiling=-1)["delivery_ready"]


def test_a_blind_best_never_approves_a_delivery(round_dir, tmp_path):
    best = br.reveal(round_dir, respond(round_dir, {"p1": {"best": ["A"], "clips": {"A": "이걸로 확정"}}}),
                     reviewer="user")["records"]
    assert best[0]["preference"] == "best"
    evidence, _ = br.delivery_evidence(best)
    result = review_delivery(round_dir / "p1" / "clip_A.wav", tmp_path / "review", evidence, tp_ceiling=-1)
    assert evidence == [] and result["status"] == "listening_pending" and not result["delivery_ready"]


def test_delivery_evidence_never_drops_a_record_that_could_matter(tmp_path):
    audio = tone(tmp_path / "mix.wav")
    good = delivery_record(audio)
    narrow = delivery_record(audio, scope="pitch_edit")                 # an approval outside delivery scopes
    assert br.delivery_evidence([narrow, good]) == ([good], {"pitch_edit": 1})
    no_decision = {k: v for k, v in good.items() if k != "decision"}
    for bad, match in ((no_decision, "decision"), (delivery_record(audio, quote=" "), "quote"),
                       (delivery_record(audio, scope="fullsong", decision="revision_requested"), "fullsong"),
                       (delivery_record(audio, scope="engine_experiment_excerpt"), "experiment"),
                       (delivery_record(audio, scope=None), "scope"), ("text", "record")):
        with pytest.raises(ValueError, match=match):
            br.delivery_evidence([good, bad])


def test_a_file_that_is_not_a_ledger_is_refused(tmp_path):
    path = tmp_path / "x.json"
    path.write_text('{"notes": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="records"):
        br.load_ledger(path)


# --- command line -----------------------------------------------------------------------------

def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["blind_round.py", *map(str, args)])
    br.main()


def test_the_command_line_builds_reveals_and_extracts(config, tmp_path, monkeypatch, capsys):
    cfg, out = tmp_path / "round.json", tmp_path / "round"
    for phrase in config["phrases"]:                                    # sources relative to the config
        for candidate in phrase["candidates"]:
            candidate["source"] = Path(candidate["source"]).relative_to(tmp_path).as_posix()
    cfg.write_text(json.dumps(config), encoding="utf-8")
    run(monkeypatch, cfg, "--output-dir", out)
    printed = capsys.readouterr().out
    assert "listen.html" in printed and not any(n in printed for n in NAMES)
    response = respond(out, {"p1": {"best": ["A"]}})
    with pytest.raises(SystemExit) as error:                            # the listener is never assumed
        run(monkeypatch, out, "--reveal", response)
    assert error.value.code == 2
    capsys.readouterr()
    run(monkeypatch, out, "--reveal", response, "--reviewer", "user")
    assert key_of(out)["phrases"]["p1"]["clips"]["A"]["name"] in capsys.readouterr().out
    with pytest.raises(SystemExit) as error:
        run(monkeypatch, out, "--reveal", response, "--reviewer", "user")
    assert error.value.code == 2 and "already" in capsys.readouterr().err
    evidence = tmp_path / "evidence.json"
    run(monkeypatch, out / "listening_feedback.json", "--delivery-evidence", evidence)
    assert json.loads(evidence.read_text(encoding="utf-8")) == []
    with pytest.raises(SystemExit):                                     # never over the ledger or a file
        run(monkeypatch, out / "listening_feedback.json", "--delivery-evidence", out / "listening_feedback.json")
    assert ledger_records(out / "listening_feedback.json")
