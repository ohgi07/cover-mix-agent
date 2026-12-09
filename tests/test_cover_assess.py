"""cover_assess: reference file validation, timeline and signal loading."""

import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import correlate

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _assess_signals import (METRIC_IDS, common_gain_pair, load_assess, load_signals,
                             to_psycho_mono)
from _assess_phrases import (ALGO_VERSION, HOP_S, PHRASE_MAX_S, Phrase, PhraseMap, active_frames,
                             build_phrase_map, cache_get, cache_key, cache_put,
                             cover_phrase_ends, find_phrases, pair_phrases,
                             split_long, valid_original_ends)
from _assess_metrics import TOLERANCES_VERSION
from cover_assess import (_is_locked, _load_cache, _phrase_map_from, _phrase_map_json, assess_run,
                          section_automation)
from cover_assess import main as cover_assess_main
from cover_mix import run
from test_cover_mix import SR, band_noise, center, place, write_config

PHRASES = ((0.4, -26, 1), (2.4, -20, 2), (4.4, -14, 3), (6.4, -18, 4))


def write_song_inputs(folder: Path, seconds: float = 8) -> None:
    """Four 1 s band-noise phrases at different levels over a loud stereo backing."""
    vocal = place(seconds, [(start, band_noise(1.0, 200, 6000, db, seed))
                            for start, db, seed in PHRASES])
    left = band_noise(seconds, 60, 12000, -12, 5)
    right = band_noise(seconds, 60, 12000, -12, 6)
    folder.mkdir(parents=True, exist_ok=True)
    sf.write(folder / "vocal.wav", vocal, SR, subtype="PCM_24")
    sf.write(folder / "mr.wav", np.column_stack((left, right)), SR, subtype="PCM_24")


def build_song(folder: Path, seconds: float = 8, **sections) -> Path:
    """Inputs, one render and assess.json in folder. Returns the run folder."""
    write_song_inputs(folder, seconds)
    run_dir = run(write_config(folder, **sections))
    (folder / "assess.json").write_text(json.dumps({
        "schema_version": 1, "original_vocal": "vocal.wav", "original_backing": "mr.wav",
        "sections": [{"name": "all", "start_s": 0, "end_s": 8}]}), encoding="utf-8")
    return run_dir


@pytest.fixture(scope="module")
def song(tmp_path_factory):
    """Read-only shared song folder; tests that change files work on their own copy."""
    folder = tmp_path_factory.mktemp("song")
    return folder, build_song(folder)


def write_ref(path: Path, **fields) -> dict:
    ref = {"schema_version": 1, "original_vocal": "vocal.wav", **fields}
    path.write_text(json.dumps(ref, ensure_ascii=False), encoding="utf-8")
    return load_assess(path)


# ---------------------------------------------------------------- load_assess

SPEC_EXAMPLE = {
    "schema_version": 1,
    "original_vocal": "이무진_신호등_vocals.wav",
    "original_backing": "이무진_신호등_inst.wav",
    "original_delay_ms": 0,
    "sections": [
        {"name": "verse1", "start_s": 22.0, "end_s": 39.0, "key": True},
        {"name": "chorus1", "start_s": 60.0, "end_s": 103.0, "key": True,
         "original_extra_vocals": True}],
    "exclude": [{"section": "chorus1", "metrics": ["tail_ratio_db"]}],
    "locked_settings": ["sends.reverb.level_db"],
}


def test_load_assess_fills_defaults(tmp_path):
    path = tmp_path / "assess.json"
    path.write_text(json.dumps(SPEC_EXAMPLE, ensure_ascii=False), encoding="utf-8")
    ref = load_assess(path)
    assert ref["original_vocal"] == "이무진_신호등_vocals.wav"
    assert [s["name"] for s in ref["sections"]] == ["verse1", "chorus1"]
    assert ref["sections"][0]["original_extra_vocals"] is False
    assert ref["sections"][1]["key"] is True and ref["sections"][1]["original_extra_vocals"] is True
    assert ref["exclude"] == SPEC_EXAMPLE["exclude"]
    assert ref["locked_settings"] == ["sends.reverb.level_db"]

    path.write_text(json.dumps({"schema_version": 1, "original_vocal": "v.wav"}), encoding="utf-8")
    ref = load_assess(path)
    assert (ref["original_delay_ms"], ref["sections"], ref["exclude"], ref["locked_settings"]) == (0, [], [], [])
    assert ref["original_backing"] is None
    assert "dry_balance_db" in METRIC_IDS and len(METRIC_IDS) == 9


def sec(name, start, end, **extra):
    return {"name": name, "start_s": start, "end_s": end, **extra}


@pytest.mark.parametrize("raw, message", [
    ('{"schema_version": 1, "original_vocal": "v.wav", "surprise": 1}', "surprise"),
    ('{"schema_version": 1, "original_vocal": "v.wav", "original_vocal": "w.wav"}', "duplicate key"),
    ('{"schema_version": 2, "original_vocal": "v.wav"}', "schema_version"),
    ('{"schema_version": 1, "original_backing": "b.wav"}', "original_backing"),
    (json.dumps({"schema_version": 1, "original_vocal": "v.wav",
                 "sections": [sec("a", 0, 10), sec("b", 9, 20)]}), r"sections\[1\]\.start_s"),
    (json.dumps({"schema_version": 1, "original_vocal": "v.wav",
                 "sections": [sec("a", 5, 5)]}), r"sections\[0\]\.end_s"),
    (json.dumps({"schema_version": 1, "original_vocal": "v.wav",
                 "sections": [sec("Bad Name", 0, 5)]}), r"sections\[0\]\.name"),
    (json.dumps({"schema_version": 1, "original_vocal": "v.wav",
                 "sections": [sec("a", 0, 5), sec("a", 6, 8)]}), r"sections\[1\]\.name"),
    (json.dumps({"schema_version": 1, "original_vocal": "v.wav",
                 "sections": [sec("a", 0, 5, color="red")]}), r"sections\[0\].*color"),
    (json.dumps({"schema_version": 1, "original_vocal": "v.wav", "sections": [sec("a", 0, 5)],
                 "exclude": [{"section": "zz", "metrics": ["balance_db"]}]}), r"exclude\[0\]\.section"),
    (json.dumps({"schema_version": 1, "original_vocal": "v.wav", "sections": [sec("a", 0, 5)],
                 "exclude": [{"section": "a", "metrics": ["loudness"]}]}), r"exclude\[0\]\.metrics"),
    (json.dumps({"schema_version": 1, "original_vocal": "v.wav", "original_delay_ms": 2500}),
     "original_delay_ms"),
])
def test_load_assess_rejects(tmp_path, raw, message):
    path = tmp_path / "assess.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_assess(path)


# ---------------------------------------------------------------- level helpers

def test_common_gain_pair_hits_the_target_and_keeps_the_balance():
    import pyloudnorm as pyln
    vocal = center(band_noise(6, 200, 6000, -30, 1))
    backing = center(band_noise(6, 60, 12000, -18, 2))
    v, b = common_gain_pair(vocal, backing, SR)
    assert v.dtype == np.float32 and b.dtype == np.float32
    assert pyln.Meter(SR).integrated_loudness(v.astype(np.float64) + b) == pytest.approx(-23.0, abs=0.05)
    assert 20 * np.log10(np.std(v) / np.std(b)) == pytest.approx(20 * np.log10(np.std(vocal) / np.std(backing)),
                                                              abs=0.01)


def test_to_psycho_mono_is_the_channel_mean_at_44100():
    t = np.arange(SR) / SR
    x = np.column_stack((np.sin(2 * np.pi * 1000 * t), np.zeros(SR))).astype(np.float32)
    y = to_psycho_mono(x, SR)
    assert y.dtype == np.float32 and len(y) == 44100
    assert np.sqrt(np.mean(y[2000:-2000] ** 2)) == pytest.approx(0.5 / np.sqrt(2), rel=0.01)


# ---------------------------------------------------------------- load_signals

def test_load_signals_reads_the_render_on_one_timeline(song):
    folder, run_dir = song
    ref = load_assess(folder / "assess.json")
    s = load_signals(run_dir, ref, folder / "assess.json")
    assert s.sr == 48000 and s.body_n == 8 * SR and s.song_dir == folder
    for name in ("cover_vocal", "cover_backing", "cover_mix", "raw_lead", "cover_lead_dry",
                 "original_vocal", "original_backing"):
        arr = getattr(s, name)
        assert arr.dtype == np.float32 and arr.shape == (s.body_n, 2), name
    assert s.notes == []
    assert s.hashes["mix.wav"] == hashlib.sha256((run_dir / "mix.wav").read_bytes()).hexdigest()
    assert s.hashes["original_vocal"] == hashlib.sha256((folder / "vocal.wav").read_bytes()).hexdigest()


def test_sections_only_reference_has_no_originals(song, tmp_path):
    _, run_dir = song
    path = tmp_path / "assess.json"
    path.write_text(json.dumps({"schema_version": 1, "sections": [sec("all", 0, 8)],
                                "locked_settings": ["sends.reverb.level_db"]}), encoding="utf-8")
    ref = load_assess(path)
    assert ref["original_vocal"] is None and ref["original_backing"] is None
    s = load_signals(run_dir, ref, path)
    assert s.original_vocal is None and s.original_backing is None and s.body_n == 8 * SR


def test_sends_off_render_with_a_non_millisecond_length(tmp_path):
    folder = tmp_path / "song"
    run_dir = build_song(folder, seconds=7.9996, sends={"reverb": None, "delay": None})
    n = sf.info(str(run_dir / "mix.wav")).frames
    assert n == 383980 and round(7.9996 * SR) == n + 1                  # the rounded length is longer
    s = load_signals(run_dir, None, None)
    assert s.body_n == n and s.cover_mix.shape == (n, 2) and s.raw_lead.shape == (n, 2)


def test_signals_without_a_reference_have_no_originals(song):
    folder, run_dir = song
    s = load_signals(run_dir, None, None)
    assert s.original_vocal is None and s.original_backing is None
    assert s.song_dir == folder and s.body_n == 8 * SR


def test_render_stems_are_not_shifted_again(tmp_path):
    folder = tmp_path / "song"
    run_dir = build_song(folder, inputs={"vocal": "vocal.wav", "backing": "mr.wav",
                                         "vocal_offset_ms": -200})
    s = load_signals(run_dir, None, None)
    a, b = s.raw_lead[:, 0].astype(np.float64), s.cover_lead_dry[:, 0].astype(np.float64)
    corr = correlate(a[:SR * 4], b[:SR * 4], mode="full", method="fft")
    assert abs(int(np.argmax(corr)) - (SR * 4 - 1)) <= 1
    first = int(np.argmax(np.abs(s.raw_lead[:, 0]) > 0.01))
    assert abs(first - round((0.4 - 0.2) * SR)) < 0.05 * SR              # the -200 ms shift is applied once


def test_original_at_44k_and_shorter_uses_the_common_body(song, tmp_path):
    _, run_dir = song
    sf.write(tmp_path / "vocal.wav", band_noise(7.0, 200, 6000, -20, 9, sr=44100), 44100, subtype="FLOAT")
    ref = write_ref(tmp_path / "assess.json")
    s = load_signals(run_dir, ref, tmp_path / "assess.json")
    assert s.body_n == round(7.0 * 48000)
    assert s.cover_mix.shape[0] == s.raw_lead.shape[0] == s.original_vocal.shape[0] == s.body_n


def test_run_without_lead_stem_is_noted(song, tmp_path):
    folder, run_dir = song
    copy = tmp_path / "run"
    shutil.copytree(run_dir, copy)
    (copy / "stems" / "lead.wav").unlink()
    s = load_signals(copy, None, None)
    assert s.cover_lead_dry is None
    assert "no stems/lead.wav (run predates it); re-render for dry-lead metrics" in s.notes
    assert s.song_dir == folder


def test_moved_song_folder_relinks_by_hash(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    build_song(a)
    shutil.copytree(a, b)
    shutil.rmtree(a)
    run_b = next((b / "runs").iterdir())
    ref = load_assess(b / "assess.json")
    s = load_signals(run_b, ref, b / "assess.json")
    assert s.song_dir == b and s.raw_lead.shape == (s.body_n, 2)
    sf.write(b / "vocal.wav", band_noise(8.0, 200, 6000, -20, 99), SR, subtype="PCM_24")
    with pytest.raises(ValueError, match="vocal.wav"):
        load_signals(run_b, ref, b / "assess.json")


# ---------------------------------------------------------------- phrases

def _mask(spans, n_frames=400):
    """Active mask from (start_s, end_s) spans; frame i starts at i * HOP_S."""
    m = np.zeros(n_frames, bool)
    for a, b in spans:
        m[int(round(a / HOP_S)):int(round(b / HOP_S))] = True
    return m


def test_phrases_split_at_300_ms_gaps():
    # window times: the first gap is 0.25 s (joins), the second 0.35 s (splits)
    active = _mask([(1.0, 1.95), (2.25, 3.0), (3.4, 4.0)])
    found = find_phrases(active)
    assert len(found) == 2
    assert found[0].start_s == pytest.approx(1.0)
    assert found[0].end_s == pytest.approx(3.05)
    assert found[1].start_s == pytest.approx(3.4)


def test_pairing_takes_the_largest_overlap_one_to_one():
    cover = [Phrase(1.0, 3.0), Phrase(3.5, 5.0)]
    original = [Phrase(1.2, 2.0), Phrase(2.8, 4.0), Phrase(20.0, 21.0)]
    pairs = pair_phrases(cover, original, 0.0, 10.0)
    assert pairs == [(cover[0], original[0]), (cover[1], original[1])]
    # only phrases that overlap the section are considered
    assert pair_phrases(cover, original, 3.4, 10.0) == [(cover[1], original[1])]
    assert pair_phrases(cover, [Phrase(6.0, 7.0)], 0.0, 10.0) == []


def test_split_long_cuts_a_long_phrase_into_the_fewest_equal_abutting_pieces():
    assert PHRASE_MAX_S == 4.0
    short, long_, exact = Phrase(0.0, 1.0), Phrase(2.0, 12.0), Phrase(13.0, 17.0)
    out = split_long([short, long_, exact])
    assert out[0] == short and out[-1] == exact                   # 4.0 s is not longer: kept
    pieces = out[1:-1]
    assert len(pieces) == 3
    assert [p.end_s - p.start_s for p in pieces] == pytest.approx([10 / 3] * 3)
    assert pieces[0].start_s == 2.0 and pieces[-1].end_s == 12.0
    assert all(a.end_s == b.start_s for a, b in zip(pieces, pieces[1:]))
    assert split_long([Phrase(0.0, 8.0)], max_len_s=8.0) == [Phrase(0.0, 8.0)]
    assert split_long([]) == []


def test_algorithm_version_names_the_parent_phrase_mask():
    # 2: long phrases paired in pieces; 3: original frames from the pieces' whole parent phrases
    assert ALGO_VERSION == "cover_assess/3"


def _tail_signal(seconds, ends, bump_at=None, silent_after=False):
    """Noise bursts ending at `ends`, each followed by a decaying tail (20 dB/s)."""
    n = int(seconds * SR)
    noise = np.random.default_rng(3).standard_normal((n, 2))
    t = np.arange(n) / SR
    env = np.full(n, 1e-5)
    for e in ends:
        env = np.maximum(env, np.where((t >= e - 1.0) & (t < e), 0.1, 0.0))
        if not silent_after:
            tail = np.where((t >= e) & (t < e + 1.5), 0.1 * 10 ** (-(t - e)), 0.0)
            env = np.maximum(env, tail)
    if bump_at is not None:
        env = np.where((t >= bump_at) & (t < bump_at + 0.15), 0.1, env)
    return (noise * env[:, None]).astype(np.float32)


def test_original_end_followed_by_a_word_within_600_ms_is_rejected():
    x = _tail_signal(12.0, [3.0, 9.0])
    far = [Phrase(2.0, 3.0), Phrase(8.0, 9.0)]
    assert valid_original_ends(x, SR, far) == [3.0, 9.0]
    near = [Phrase(2.0, 3.0), Phrase(3.5, 4.5), Phrase(8.0, 9.0)]
    ends = valid_original_ends(x, SR, near)
    assert 3.0 not in ends and 9.0 in ends


def test_original_end_with_an_echo_bump_is_rejected():
    phrases = [Phrase(2.0, 3.0), Phrase(8.0, 9.0)]
    x = _tail_signal(12.0, [3.0, 9.0], bump_at=3.3)
    assert valid_original_ends(x, SR, phrases) == [9.0]


def test_original_end_that_drops_to_silence_is_rejected():
    phrases = [Phrase(2.0, 3.0)]
    x = _tail_signal(12.0, [3.0], silent_after=True)
    assert valid_original_ends(x, SR, phrases) == []


def test_cover_phrase_ends_need_a_gap_after_them():
    ph = [Phrase(0.0, 1.0), Phrase(1.3, 2.0), Phrase(3.0, 4.0)]
    assert cover_phrase_ends(ph) == [2.0, 4.0]


def test_active_frames_use_the_masking_rule():
    loud = band_noise(1.0, 200, 6000, -20, 2)
    x = np.column_stack([place(3.0, [(1.0, loud)])] * 2).astype(np.float32)
    act = active_frames(x, SR)
    assert act.dtype == bool
    assert act[int(1.2 / HOP_S)] and not act[int(0.3 / HOP_S)]


def test_build_phrase_map_and_cache(song, tmp_path):
    folder, run_dir = song
    sig = load_signals(run_dir, load_assess(folder / "assess.json"), folder / "assess.json")
    pm = build_phrase_map(sig)
    assert len(pm.cover_phrases) == 4
    assert pm.cover_phrases[0].start_s == pytest.approx(0.4, abs=0.1)
    assert pm.original_active is not None and len(pm.original_phrases) == 4
    sig.original_vocal = None
    bare = build_phrase_map(sig)
    assert bare.original_active is None
    assert bare.original_phrases == [] and bare.original_ends == []

    key = cache_key("hash", "100", ALGO_VERSION)
    assert key != cache_key("hash", "0", ALGO_VERSION)
    assert cache_get(tmp_path, key) is None
    payload = {"active": pm.cover_active.tolist(), "ends": pm.cover_ends, "name": "신호등"}
    cache_put(tmp_path, key, payload)
    assert cache_get(tmp_path, key) == payload
    (tmp_path / f"{key}.json").write_text("{broken", encoding="utf-8")
    assert cache_get(tmp_path, key) is None
    cache_put(tmp_path, key, payload)
    assert cache_get(tmp_path, key) == payload


# ---------------------------------------------------------------- cover_assess (Task 7)

TOOL = Path(__file__).resolve().parents[1] / "tools" / "cover_assess.py"


def _copy_run(run_dir: Path, tmp_path: Path) -> Path:
    copy = tmp_path / run_dir.name
    shutil.copytree(run_dir, copy)
    return copy


def _abs_ref(path: Path, folder: Path, **fields) -> Path:
    """A reference elsewhere pointing at the song folder's files by absolute path."""
    ref = {"schema_version": 1, "original_vocal": str(folder / "vocal.wav"),
           "original_backing": str(folder / "mr.wav"), **fields}
    path.write_text(json.dumps(ref, ensure_ascii=False), encoding="utf-8")
    return path


def _cli(*args) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(TOOL), *map(str, args)], capture_output=True,
                          text=True, encoding="utf-8")


@pytest.fixture(scope="module")
def wsong(tmp_path_factory):
    """A song folder that tests may write assessments and a cache into."""
    folder = tmp_path_factory.mktemp("wsong")
    return folder, build_song(folder)


@pytest.fixture(scope="module")
def bare_song(tmp_path_factory):
    """Inputs and one render, no assess.json anywhere."""
    folder = tmp_path_factory.mktemp("bare")
    write_song_inputs(folder)
    return folder, run(write_config(folder))


@pytest.fixture(scope="module")
def louder(tmp_path_factory):
    """Base render's stems as the 'original'; a second render 6 dB louder in the vocal."""
    folder = tmp_path_factory.mktemp("louder")
    base = build_song(folder)
    shutil.copy(base / "vocal_post_fader.wav", folder / "orig_vocal.wav")
    shutil.copy(base / "backing_post_fader.wav", folder / "orig_backing.wav")
    (folder / "assess.json").write_text(json.dumps({
        "schema_version": 1, "original_vocal": "orig_vocal.wav", "original_backing": "orig_backing.wav",
        "sections": [{"name": "all", "start_s": 0, "end_s": 8, "key": True}]}), encoding="utf-8")
    return folder, run(write_config(folder, vocal={"gain_db": 6}))


def test_assess_writes_assessment_with_provenance(wsong):
    folder, run_dir = wsong
    result = assess_run(run_dir)
    assert result["schema"] == "cover_assessment/1"
    assert (run_dir / "assessment.json").is_file() and (run_dir / "assessment.txt").is_file()
    on_disk = json.loads((run_dir / "assessment.json").read_text(encoding="utf-8"))
    assert on_disk["status"] == "measurements only; listening pending"
    assert result["status"] == on_disk["status"]
    assert result["reference"]["sha256"] == hashlib.sha256((folder / "assess.json").read_bytes()).hexdigest()
    assert result["reference"]["original_delay_ms"] == 0
    assert result["inputs"]["original_vocal"] == hashlib.sha256((folder / "vocal.wav").read_bytes()).hexdigest()
    assert "lead_input:lead" in result["inputs"] and "original_backing" in result["inputs"]
    assert {"backing_input", "original_vocal", "mix.wav", "vocal_post_fader.wav",
            "stems/lead.wav", "assess.json"} <= set(result["inputs"])          # every digest load_signals made
    assert result["mix_sha256"] == hashlib.sha256((run_dir / "mix.wav").read_bytes()).hexdigest()
    assert result["run"] == run_dir.name and result["algorithm"] == ALGO_VERSION
    assert result["tolerances_version"] == TOLERANCES_VERSION == 2 and result["body_s"] == pytest.approx(8.0, abs=0.5)
    sec_all = result["sections"]["all"]
    assert (sec_all["start_s"], sec_all["end_s"], sec_all["key"]) == (0, 8, False)
    assert set(sec_all["metrics"]) == set(METRIC_IDS)
    assert "balance_db" in sec_all["classification"] and "tone_shift_db/body" in sec_all["classification"]
    assert sec_all["pairing"]["pairs"] >= 3 and sec_all["pairing"]["cover_active_s"] > 0
    assert "leakage_db" in sec_all
    assert result["processing"]["master"]["limiter_max_reduction_db"] is not None
    assert "vocal_chain" in result["processing"] and "duck" in result["processing"]["backing_chain"]
    assert result["cache"] == "built"
    assert list((folder / "assess_cache").glob("*.json"))
    assert len(result["cache_key"]) == 64
    assert (folder / "assess_cache" / f"{result['cache_key']}.json").is_file()
    for name in ("config.json", "report.json"):
        assert result["inputs"][name] == hashlib.sha256((run_dir / name).read_bytes()).hexdigest(), name
    again = assess_run(run_dir)
    assert again["cache"] == "hit" and again["cache_key"] == result["cache_key"]
    assert again["sections"] == result["sections"] and again["findings"] == result["findings"]
    text = (run_dir / "assessment.txt").read_text(encoding="utf-8")
    assert "approved" not in text.lower()
    assert "Status: measurements only; listening pending" in text


def test_cache_miss_when_the_lead_placement_changes(wsong, tmp_path):
    folder, run_dir = wsong
    assess_run(run_dir)
    copy = _copy_run(run_dir, tmp_path)
    config = json.loads((copy / "config.json").read_text(encoding="utf-8"))
    config["inputs"]["vocal_offset_ms"] = 100
    (copy / "config.json").write_text(json.dumps(config), encoding="utf-8")
    assert assess_run(copy, folder / "assess.json")["cache"] == "built"


def test_louder_vocal_render_tops_findings_with_balance(louder):
    folder, run_dir = louder
    result = assess_run(run_dir)
    assert result["findings"], result["sections"]["all"]["metrics"]["balance_db"]
    first = result["findings"][0]
    assert first["target"] == "balance_db/all"
    assert first["levers"][0] == "vocal.automation"
    assert first["locked"] is False and first["cover"] > first["original"] + 3
    text = (run_dir / "assessment.txt").read_text(encoding="utf-8")
    assert "balance_db/all" in text and "vocal.automation" in text and "locked" not in text


def test_findings_with_only_locked_levers_are_marked(louder, tmp_path):
    folder, run_dir = louder
    section = [{"name": "all", "start_s": 0, "end_s": 8}]
    ref = tmp_path / "assess.json"
    ref_files = {"original_vocal": str(folder / "orig_vocal.wav"),
                 "original_backing": str(folder / "orig_backing.wav")}
    ref.write_text(json.dumps({"schema_version": 1, **ref_files, "sections": section,
                               "locked_settings": ["vocal.automation", "vocal.gain_db", "vocal.rider"]}),
                   encoding="utf-8")
    result = assess_run(_copy_run(run_dir, tmp_path), ref)
    first = result["findings"][0]
    assert first["target"] == "balance_db/all" and first["locked"] is True
    assert "locked: report only" in (tmp_path / run_dir.name / "assessment.txt").read_text(encoding="utf-8")
    partly = tmp_path / "partly.json"
    partly.write_text(json.dumps({"schema_version": 1, **ref_files, "sections": section,
                                  "locked_settings": ["vocal.automation", "vocal.gain_db"]}),
                      encoding="utf-8")
    other = tmp_path / "b"
    other.mkdir()
    assert assess_run(_copy_run(run_dir, other), partly)["findings"][0]["locked"] is False


def test_lever_locks_match_on_dotted_prefixes():
    assert _is_locked(["vocal.compressor"], ["vocal"])
    assert _is_locked(["vocal.compressor"], ["vocal.compressor"])
    assert _is_locked(["vocal.automation"], ["vocal.automation"])
    assert not _is_locked(["vocal.gain_db"], ["vocal.gain"])
    assert not _is_locked(["vocal.compressor"], ["vocal.compressor.ratio"])
    assert not _is_locked(["a.b", "c.d"], ["a.b"])
    assert _is_locked(["a.b", "c.d"], ["a.b", "c"])
    assert not _is_locked(["a.b"], [])


def test_no_reference_gives_values_without_findings(bare_song):
    folder, run_dir = bare_song
    result = assess_run(run_dir)
    assert result["reference"] is None and result["cache"] == "none" and result["cache_key"] is None
    assert result["findings"] == [] and not (folder / "assess_cache").exists()
    assert list(result["sections"]) == ["w000"]          # 8 s body: one window, 5 s or longer
    section = result["sections"]["w000"]
    balance = section["metrics"]["balance_db"]
    assert balance["cover"] is not None and balance["original"] is None
    assert balance["comparable"] is False and balance["reason"] == "no original"
    assert section["key"] is False and section["pairing"]["original_active_s"] is None
    assert section["leakage_db"] is None
    assert "no reference" in (run_dir / "assessment.txt").read_text(encoding="utf-8").lower()


def test_windows_without_sections_follow_the_ten_second_rule(tmp_path):
    folder = tmp_path / "long"
    write_song_inputs(folder, 16)
    result = assess_run(run(write_config(folder)))
    assert list(result["sections"]) == ["w000", "w001"]       # 10 + 6 s partial
    last = result["sections"]["w001"]
    assert last["start_s"] == 10 and last["end_s"] == pytest.approx(16, abs=0.5)


def test_empty_section_is_null_with_reason(song, tmp_path):
    folder, run_dir = song
    ref = _abs_ref(tmp_path / "assess.json", folder, sections=[
        {"name": "gap", "start_s": 7.5, "end_s": 8.0}, {"name": "late", "start_s": 9.0, "end_s": 10.0}])
    result = assess_run(_copy_run(run_dir, tmp_path), ref)
    assert result["findings"] == []
    for name in ("gap", "late"):
        for metric, value in result["sections"][name]["metrics"].items():
            assert value["comparable"] is False and value["reason"], (name, metric)
            for band in value.get("bands", {}).values():
                assert band["comparable"] is False
        assert all(c["status"] == "n/a" for c in result["sections"][name]["classification"].values())
    cell = next(c for c in result["not_comparable"]
                if c["section"] == "gap" and c["metric"] == "balance_db")
    assert cell["reason"]


def test_old_run_still_assessed_without_dry_metrics(song, tmp_path):
    folder, run_dir = song
    copy = _copy_run(run_dir, tmp_path)
    (copy / "stems" / "lead.wav").unlink()
    result = assess_run(copy, folder / "assess.json")
    metrics = result["sections"]["all"]["metrics"]
    for metric in ("tone_shift_db", "dynamics_spread_db", "sibilance_db", "dry_balance_db"):
        assert metrics[metric]["comparable"] is False and "re-render" in metrics[metric]["reason"], metric
    assert metrics["balance_db"]["comparable"] is True and metrics["balance_db"]["cover"] is not None
    assert any("re-render" in note for note in result["notes"])


def test_sections_are_scored_after_the_signals_are_released(song, tmp_path, monkeypatch):
    import cover_assess
    folder, run_dir = song
    seen, real = [], cover_assess.section_metrics

    def spy(sig, pm, section, ref, psycho):
        seen.append({name: type(getattr(sig, name)).__name__ for name in
                     ("cover_mix", "cover_vocal", "cover_lead_dry", "raw_lead", "original_vocal")})
        return real(sig, pm, section, ref, psycho)
    monkeypatch.setattr(cover_assess, "section_metrics", spy)
    result = assess_run(_copy_run(run_dir, tmp_path), folder / "assess.json")
    assert seen and all(set(kinds.values()) == {"Released"} for kinds in seen)
    assert result["sections"]["all"]["metrics"]["balance_db"]["cover"] is not None


def test_sends_off_candidate_has_the_same_body(song, tmp_path):
    folder, run_dir = song
    on = assess_run(_copy_run(run_dir, tmp_path / "on"), folder / "assess.json")
    off_run = build_song(tmp_path / "off", sends={"reverb": None})
    assert assess_run(off_run)["body_s"] == on["body_s"]


def test_section_automation_replaces_points_and_ramps():
    points = [[10, 1.0], [20, -1.0]]
    out = section_automation(points, {"start_s": 12, "end_s": 18}, 2.0)
    v, v2 = 1.0 - 0.2 * 1.85, 1.0 - 0.2 * 8.15
    assert [p[0] for p in out] == pytest.approx([10, 11.85, 12.15, 17.85, 18.15, 20])
    assert [p[1] for p in out] == pytest.approx([1.0, v, 2.0, 2.0, v2, -1.0])
    assert points == [[10, 1.0], [20, -1.0]]                       # input untouched
    inside = [[10, 1.0], [12.1, 0.5], [15, -2.0], [18.1, 0.5], [20, -1.0]]
    out = section_automation(inside, {"start_s": 12, "end_s": 18}, 2.0)
    assert [p[0] for p in out] == pytest.approx([10, 11.85, 12.15, 17.85, 18.15, 20])
    again = section_automation(out, {"start_s": 12, "end_s": 18}, -1.0)   # replace, do not add on
    assert [p[1] for p in again][2:4] == [-1.0, -1.0] and len(again) == len(out)
    start = section_automation([], {"start_s": 0.1, "end_s": 5}, 1.5)
    assert start[0] == [0.0, 0.0] and start[1][0] == pytest.approx(0.25) and start[-1] == [5.15, 0.0]


def test_section_automation_limits():
    with pytest.raises(ValueError, match="3"):
        section_automation([], {"start_s": 1, "end_s": 5}, 3.5)
    with pytest.raises(ValueError, match="6"):
        section_automation([[50, 7.0]], {"start_s": 1, "end_s": 5}, 1.0)
    assert section_automation([], {"start_s": 1, "end_s": 5}, -3.0)[2][1] == -3.0
    with pytest.raises(ValueError, match="ramp"):
        section_automation([], {"start_s": 1, "end_s": 1.2}, 1.0)


def test_cli_prints_section_gain_json(song, tmp_path, capsys):
    folder, run_dir = song
    copy = _copy_run(run_dir, tmp_path)
    ref = folder / "assess.json"
    done = _cli(copy, "--reference", ref, "--section-gain", "all=2.0")
    assert done.returncode == 0, done.stderr
    points = json.loads(done.stdout)
    assert points[0] == [0.0, 0.0] and points[1][1] == 2.0 and points[-1][1] == 0.0
    assert not (copy / "assessment.json").exists()                 # prints, writes nothing
    assert cover_assess_main([str(copy), "--reference", str(ref), "--section-gain", "nope=1"]) == 2
    assert "nope" in capsys.readouterr().err
    locked = _abs_ref(tmp_path / "locked.json", folder, sections=[{"name": "all", "start_s": 0, "end_s": 8}],
                      locked_settings=["vocal.automation"])
    assert cover_assess_main([str(copy), "--reference", str(locked), "--section-gain", "all=1"]) == 2
    assert "vocal.automation" in capsys.readouterr().err


def test_section_gain_for_one_section_twice_is_an_error(song, tmp_path, capsys):
    folder, run_dir = song
    copy = _copy_run(run_dir, tmp_path)
    args = [str(copy), "--reference", str(folder / "assess.json")]
    assert cover_assess_main([*args, "--section-gain", "all=1", "--section-gain", "all=2"]) == 2
    err = capsys.readouterr().err
    assert "all" in err and "twice" in err


def test_section_gain_for_sections_whose_ramps_overlap_is_an_error(song, tmp_path, capsys):
    folder, run_dir = song
    copy = _copy_run(run_dir, tmp_path)
    ref = _abs_ref(tmp_path / "adjacent.json", folder,
                   sections=[{"name": "a", "start_s": 0, "end_s": 4}, {"name": "b", "start_s": 4.2, "end_s": 8}])
    args = [str(copy), "--reference", str(ref)]
    assert cover_assess_main([*args, "--section-gain", "a=1", "--section-gain", "b=-1"]) == 2
    err = capsys.readouterr().err
    assert "'a'" in err and "'b'" in err and "overlap" in err
    apart = _abs_ref(tmp_path / "apart.json", folder,
                     sections=[{"name": "a", "start_s": 0, "end_s": 3.5}, {"name": "b", "start_s": 4.2, "end_s": 8}])
    assert cover_assess_main([str(copy), "--reference", str(apart),
                              "--section-gain", "a=1", "--section-gain", "b=-1"]) == 0
    points = json.loads(capsys.readouterr().out)
    assert [p[1] for p in points] == pytest.approx([0.0, 1.0, 1.0, 0.0, 0.0, -1.0, -1.0, 0.0])


# ---------------------------------------------------------------- final fix wave (Y)

ALL_8 = [{"name": "all", "start_s": 0, "end_s": 8}]


@pytest.fixture(scope="module")
def split_song(tmp_path_factory):
    """One cover phrase (0.5-2.0 s) against an original line 0.5-6.0 s, split into two pieces of
    which only the first pairs, and an unrelated original phrase at 6.8-7.6 s."""
    folder = tmp_path_factory.mktemp("split")
    write_song_inputs(folder)                                         # mr.wav (vocal.wav replaced)
    sf.write(folder / "vocal.wav", place(8, [(0.5, band_noise(1.5, 200, 6000, -20, 21))]), SR,
             subtype="PCM_24")
    sf.write(folder / "orig.wav", place(8, [(0.5, band_noise(5.5, 200, 6000, -20, 22)),
                                            (6.8, band_noise(0.8, 200, 6000, -14, 23))]), SR,
             subtype="PCM_24")
    run_dir = run(write_config(folder))
    (folder / "assess.json").write_text(json.dumps({
        "schema_version": 1, "original_vocal": "orig.wav", "original_backing": "mr.wav",
        "sections": ALL_8}), encoding="utf-8")
    return folder, run_dir


def test_parent_phrase_frames_on_cache_build_and_hit(split_song):
    folder, run_dir = split_song
    sig = load_signals(run_dir, load_assess(folder / "assess.json"), folder / "assess.json")
    pm = build_phrase_map(sig)
    assert pm.original_parents == [0, 0, 1]                           # two pieces, then the unrelated line
    assert [t for p in pm.original_phrases for t in (p.start_s, p.end_s)] == pytest.approx(
        [0.45, 3.25, 3.25, 6.05, 6.75, 7.65])
    paired = [o for _, o in pair_phrases(pm.cover_phrases, pm.original_phrases, 0.0, 8.0)]
    assert paired == [pm.original_phrases[0]]
    built = assess_run(run_dir)
    hit = assess_run(run_dir)
    assert (built["cache"], hit["cache"]) == ("built", "hit")
    assert hit["sections"] == built["sections"]
    for result in (built, hit):
        # The whole parent line, 0.45-6.05 s: frames 9-119 at 50 ms = 111 active frames. The
        # paired piece alone (0.45-3.25 s) would give 55, the unrelated line adds none.
        assert result["sections"]["all"]["metrics"]["balance_db"]["n_original"] == 111
        assert result["sections"]["all"]["pairing"]["pairs"] == 1    # pieces still count the pairs


def test_cached_phrase_map_round_trips_the_parent_index(tmp_path):
    pm = PhraseMap(np.array([True, False, True]), np.array([True, True, False]), [Phrase(0.0, 1.0)],
                   [Phrase(0.0, 4.5), Phrase(4.5, 9.0), Phrase(10.0, 11.0)], [1.0], [9.0], [0, 0, 1])
    back = _phrase_map_from(json.loads(json.dumps(_phrase_map_json(pm))))
    assert back.original_parents == [0, 0, 1] and back.original_phrases == pm.original_phrases
    assert back.cover_phrases == pm.cover_phrases and back.original_ends == pm.original_ends
    assert np.array_equal(back.cover_active, pm.cover_active)
    assert np.array_equal(back.original_active, pm.original_active)
    stored = {"body_n": 10, "raw_lead_sha256": "x", "psycho": {}}
    cache_put(tmp_path, "k", {**stored, "phrase_map": _phrase_map_json(pm)})
    assert _load_cache(tmp_path, "k", 10, "x")[0].original_parents == [0, 0, 1]
    older = {k: v for k, v in _phrase_map_json(pm).items() if k != "original_parents"}
    cache_put(tmp_path, "k", {**stored, "phrase_map": older})
    assert _load_cache(tmp_path, "k", 10, "x") is None                # a map without parents is a miss
    broken = {**_phrase_map_json(pm), "original_parents": [0, 0]}
    cache_put(tmp_path, "k", {**stored, "phrase_map": broken})
    assert _load_cache(tmp_path, "k", 10, "x") is None


@pytest.fixture(scope="module")
def quieter(louder):
    """A third render in the louder folder: the vocal 9 dB below the base render (the original)."""
    folder, _ = louder
    return folder, run(write_config(folder, vocal={"gain_db": -9}))


def test_masking_finding_end_to_end(quieter):
    from cover_compare import _cells, _parse_target
    _, run_dir = quieter
    result = assess_run(run_dir)
    masking = [f for f in result["findings"] if f["metric"] == "masking_msr"]
    assert masking, result["sections"]["all"]["metrics"]["masking_msr"]
    finding = masking[0]
    assert finding["statistic"] in ("median", "p90")
    assert finding["target"] == f"masking_msr/all/{finding['statistic']}"
    assert finding["levers"] == ["backing.duck", "vocal.eq"]
    on_disk = json.loads((run_dir / "assessment.json").read_text(encoding="utf-8"))
    assert finding in on_disk["findings"]
    cell = _cells(on_disk)[_parse_target(finding["target"])]          # how cover_compare finds a target
    assert cell["status"] == "outside" and cell["signed"] > 0
    assert cell["distance"] == pytest.approx(finding["distance"])
    metric = on_disk["sections"]["all"]["metrics"]["masking_msr"]
    cover = metric["cover"] if finding["statistic"] == "median" else metric["cover_p90"]
    original = metric["original"] if finding["statistic"] == "median" else metric["original_p90"]
    assert cell["signed"] == pytest.approx(cover - original - 0.6)
    text = (run_dir / "assessment.txt").read_text(encoding="utf-8")
    line = next(ln for ln in text.splitlines() if finding["target"] in ln)
    assert "score" in line and "dB" not in line and "backing.duck" in line


def test_classification_signed_and_kind_survive_serialization(louder, tmp_path):
    from _assess_metrics import TOLERANCES
    from cover_assess import _classification, _plain
    _, run_dir = louder
    copy = _copy_run(run_dir, tmp_path)
    result = assess_run(copy)
    on_disk = json.loads((copy / "assessment.json").read_text(encoding="utf-8"))
    cell = on_disk["sections"]["all"]["classification"]["balance_db"]
    balance = on_disk["sections"]["all"]["metrics"]["balance_db"]
    assert cell == result["sections"]["all"]["classification"]["balance_db"]
    assert cell["status"] == "outside" and "kind" in cell and cell["kind"] is None
    assert cell["signed"] == pytest.approx(abs(balance["cover"] - balance["original"])
                                           - TOLERANCES["balance_db"][1])
    over = {"dynamics_spread_db": {"cover": 2.0, "original": 12.0, "raw": 12.0, "comparable": True}}
    cells = json.loads(json.dumps(_plain(_classification(over))))
    assert cells["dynamics_spread_db"]["kind"] == "over_processed"
    assert cells["dynamics_spread_db"]["signed"] == pytest.approx(12.0 - 3.8 - 2.0)


def test_l2pm_full_window_and_none_survive_the_cache(wsong, tmp_path, monkeypatch):
    import _assess_metrics
    monkeypatch.setattr(_assess_metrics, "L2PM_WINDOW_S", 5.0)       # 8 s: one full window, one partial
    folder, run_dir = wsong
    ref = _abs_ref(tmp_path / "assess.json", folder, sections=ALL_8,
                   locked_settings=["l2pm-cache-round-trip"])         # its own cache key
    copy = _copy_run(run_dir, tmp_path)
    built = assess_run(copy, ref)
    assert built["cache"] == "built"
    entry = json.loads((folder / "assess_cache" / f"{built['cache_key']}.json").read_text(encoding="utf-8"))
    scores = entry["psycho"]["l2pm:original"]
    assert scores["t"] == "list" and len(scores["v"]) == 2 and scores["v"][1] is None
    assert isinstance(scores["v"][0], float) and math.isfinite(scores["v"][0])
    hit = assess_run(copy, ref)
    assert hit["cache"] == "hit" and hit["sections"] == built["sections"]
    clarity = hit["sections"]["all"]["metrics"]["mix_clarity_l2pm"]
    assert clarity["original"] == pytest.approx(scores["v"][0]) and clarity["comparable"]


def test_cache_write_failure_keeps_the_results(wsong, tmp_path, monkeypatch):
    import cover_assess
    folder, run_dir = wsong
    ref = _abs_ref(tmp_path / "assess.json", folder, sections=ALL_8,
                   locked_settings=["cache-write-failure"])           # a key that is not cached yet

    def read_only(*_args, **_kwargs):
        raise PermissionError(13, "Access is denied", str(folder / "assess_cache"))
    monkeypatch.setattr(cover_assess, "cache_put", read_only)
    copy = _copy_run(run_dir, tmp_path)
    assert cover_assess_main([str(copy), "--reference", str(ref)]) == 0
    result = json.loads((copy / "assessment.json").read_text(encoding="utf-8"))
    assert result["cache"] == "built" and result["sections"]["all"]["metrics"]["balance_db"]["cover"] is not None
    assert any(note.startswith("cache not written") and "Access is denied" in note for note in result["notes"])
    assert not (folder / "assess_cache" / f"{result['cache_key']}.json").exists()


def _drop(path: Path, *keys) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in keys:
        data.pop(key, None)
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.mark.parametrize("damage, named", [
    (lambda run_dir: (run_dir / "report.json").write_text("{broken", encoding="utf-8"), "report.json"),
    (lambda run_dir: (run_dir / "mix.wav").write_bytes(b"not audio at all"), "mix.wav"),
])
def test_known_bad_inputs_are_named_exit_2_errors(song, tmp_path, capsys, damage, named):
    folder, run_dir = song
    copy = _copy_run(run_dir, tmp_path)
    damage(copy)
    assert cover_assess_main([str(copy), "--reference", str(folder / "assess.json")]) == 2
    assert named in capsys.readouterr().err
    assert not (copy / "assessment.json").exists()


def test_implementation_errors_still_surface(song, tmp_path, monkeypatch):
    import cover_assess
    folder, run_dir = song

    def broken(*_args, **_kwargs):
        raise KeyError("a bug, not a bad input")
    monkeypatch.setattr(cover_assess, "section_metrics", broken)
    with pytest.raises(KeyError, match="a bug"):
        cover_assess_main([str(_copy_run(run_dir, tmp_path)), "--reference", str(folder / "assess.json")])


def test_sections_only_reference_is_reported_as_cover_values(song, tmp_path):
    _, run_dir = song
    ref = tmp_path / "sections.json"
    ref.write_text(json.dumps({"schema_version": 1, "sections": ALL_8}), encoding="utf-8")
    copy = _copy_run(run_dir, tmp_path)
    result = assess_run(copy, ref)
    assert result["reference"] is not None and result["cache_key"] is None
    head = (copy / "assessment.txt").read_text(encoding="utf-8").splitlines()[0]
    assert "against the original" not in head and "cover values only" in head and "sections.json" in head


def _text_result(findings, **sections_extra) -> dict:
    metrics = {m: {"cover": -3.25, "original": -0.75, "unit": "dB"}
               for m in ("balance_db", "presence_balance_db", "tail_ratio_db", "dynamics_spread_db",
                         "sibilance_db", "dry_balance_db")}
    metrics["masking_msr"] = {"cover": 1.234, "original": 0.5, "unit": "masking score"}
    return {"run": "002-x", "reference": {"path": "C:/song/assess.json", "sha256": "0", "original_delay_ms": 0},
            "inputs": {"original_vocal": "0"}, "cache": "hit", "cache_key": "k",
            "processing": {"master": {"limiter_max_reduction_db": None, "limited_fraction_over_1db": None}},
            "findings": findings, "not_comparable": [], "notes": [], "algorithm": ALGO_VERSION,
            "tolerances_version": 2, "elapsed_s": 1.0,
            "sections": {"all": {"start_s": 0, "end_s": 8, "key": True, "metrics": metrics, **sections_extra}}}


def test_text_report_labels_units_per_metric():
    from cover_assess import _text
    common = {"section": "all", "raw": None, "locked": False, "band": None, "kind": None}
    masking = {**common, "score": 2.0, "distance": 0.6, "target": "masking_msr/all/p90",
               "metric": "masking_msr", "statistic": "p90", "cover": 1.6, "original": 0.4,
               "levers": ["backing.duck", "vocal.eq"]}
    balance = {**common, "score": 1.5, "distance": 1.05, "target": "balance_db/all",
               "metric": "balance_db", "statistic": None, "cover": -3.3, "original": -0.75,
               "levers": ["vocal.automation"]}
    lines = _text(_text_result([masking, balance])).splitlines()
    masking_line = next(ln for ln in lines if "masking_msr/all/p90" in ln)
    assert "(tol 0.6 score)" in masking_line and "dB" not in masking_line
    assert "cover 1.60" in masking_line and "original 0.40" in masking_line
    assert "(±1.5 dB)" in next(ln for ln in lines if "balance_db/all" in ln)
    table = next(ln for ln in lines if ln.startswith("  all*"))
    assert "masking 1.23|0.50 score" in table and "balance -3.2|-0.8 dB" in table
    assert "dry balance -3.2 dB" in table
    assert "against the original" in lines[0]
    cover_only = _text({**_text_result([]), "inputs": {}}).splitlines()[0]
    assert "against the original" not in cover_only and "cover values only" in cover_only
