"""Several vocal tracks in cover_mix: config, track DSP, groups, reports."""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cover_mix import default_config, load_config, run
from test_cover_mix import band_noise, write_config, write_inputs

SR = 48000


def write_noise(folder, name, seconds=1.0, seed=7, sr=SR):
    folder.mkdir(parents=True, exist_ok=True)
    sf.write(folder / name, band_noise(seconds, 200, 6000, -20, seed, sr), sr, subtype="PCM_24")


def write_multi(folder, tracks, groups=None, **sections):
    """cover.json with inputs.vocals; writes a short noise file for every missing path."""
    for i, t in enumerate(tracks):
        if not (folder / t["path"]).exists():
            write_noise(folder, t["path"], seed=10 + i)
    if not (folder / "mr.wav").exists():
        write_noise(folder, "mr.wav", seed=99)
    config = {"schema_version": 1, "inputs": {"backing": "mr.wav", "vocals": tracks}}
    if groups is not None:
        config["vocal_groups"] = groups
    config.update(sections)
    path = folder / "cover.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


LEAD_HARM = [{"name": "lead", "path": "lead.wav"},
             {"name": "harm", "path": "harm.wav", "group": "harmonies"}]


# ---------------------------------------------------------------- config

def test_legacy_resolved_config_gains_only_the_duck_key(tmp_path):
    write_inputs(tmp_path)
    config = load_config(write_config(tmp_path))
    assert set(config) == {"schema_version", "inputs", "vocal", "sends", "backing", "master", "output"}
    assert set(config["inputs"]) == {"vocal", "backing", "vocal_offset_ms"}
    assert "trim" not in config["vocal"]
    assert config["backing"]["duck"]["key"] == "lead"
    bypassed = load_config(write_config(tmp_path, backing={"duck": None}))
    assert bypassed["backing"]["duck"] is None


def test_multi_config_fills_track_and_group_defaults(tmp_path):
    config = load_config(write_multi(tmp_path, copy.deepcopy(LEAD_HARM), {"harmonies": {}}))
    harm = config["inputs"]["vocals"][1]
    assert harm == {"name": "harm", "path": "harm.wav", "group": "harmonies", "start_s": 0.0,
                    "offset_ms": 0.0, "gain_db": 0.0, "pan": 0.0, "eq": []}
    assert config["inputs"]["vocals"][0]["group"] == "lead"
    group = config["vocal_groups"]["harmonies"]
    assert group["gain_db"] == -6.0
    assert group["trim"] == "group"
    assert group["follow_lead_rider"] is True
    assert group["reverb_send_db"] == 0.0 and group["delay_send_db"] == 0.0
    assert "rider" not in group
    assert config["vocal"]["trim"] == "group"
    assert "vocal" not in config["inputs"]


def test_resolved_multi_config_reloads_to_itself(tmp_path):
    config = load_config(write_multi(tmp_path, copy.deepcopy(LEAD_HARM), {"harmonies": {}}))
    again = tmp_path / "again.json"
    again.write_text(json.dumps(config), encoding="utf-8")
    assert load_config(again) == config


@pytest.mark.parametrize("backing", [{}, {"duck": None}])
def test_resolved_legacy_config_reloads_to_itself(tmp_path, backing):
    write_inputs(tmp_path)
    config = load_config(write_config(tmp_path, backing=backing))
    again = tmp_path / "again.json"
    again.write_text(json.dumps(config), encoding="utf-8")
    assert load_config(again) == config


def test_same_file_on_two_tracks_is_accepted(tmp_path):
    tracks = [{"name": "lead", "path": "lead.wav"}, {"name": "fake_double", "path": "lead.wav"}]
    config = load_config(write_multi(tmp_path, tracks))
    assert [t["path"] for t in config["inputs"]["vocals"]] == ["lead.wav", "lead.wav"]


def _many(n):
    return [{"name": f"t{i}", "path": "lead.wav"} for i in range(n)]


INVALID = [
    ("both_forms", lambda c: c["inputs"].update(vocal="lead.wav"), "inputs: use either"),
    ("groups_with_legacy", None, r"vocal_groups: requires inputs\.vocals"),
    ("no_tracks", lambda c: c["inputs"].update(vocals=[]), r"inputs\.vocals"),
    ("too_many_tracks", lambda c: c["inputs"].update(vocals=_many(17)), r"inputs\.vocals"),
    ("upper_case_name", lambda c: c["inputs"]["vocals"][0].update(name="Lead"),
     r"inputs\.vocals\[0\]\.name"),
    ("duplicate_name", lambda c: c["inputs"]["vocals"][1].update(name="lead"),
     r"inputs\.vocals\[1\]\.name"),
    ("reserved_name", lambda c: c["inputs"]["vocals"][1].update(name="con"),
     r"inputs\.vocals\[1\]\.name"),
    ("unknown_track_key", lambda c: c["inputs"]["vocals"][1].update(volume=1),
     r"inputs\.vocals\[1\]\.volume"),
    ("unknown_group", lambda c: c["inputs"]["vocals"][1].update(group="harmony"),
     r"inputs\.vocals\[1\]\.group"),
    ("no_lead_track", lambda c: c["inputs"]["vocals"][0].update(group="harmonies"),
     r"inputs\.vocals: .*lead"),
    ("lead_as_group_key", lambda c: c["vocal_groups"].update(lead={}), r"vocal_groups\.lead"),
    ("unused_group", lambda c: c["vocal_groups"].update(extra={}), r"vocal_groups\.extra"),
    ("singleton_track_gain", lambda c: c["inputs"]["vocals"][1].update(gain_db=3),
     r"inputs\.vocals\[1\]\.gain_db"),
    ("null_group", lambda c: c["vocal_groups"].update(harmonies=None), r"vocal_groups\.harmonies"),
    ("non_bool_follow", lambda c: c["vocal_groups"]["harmonies"].update(follow_lead_rider="yes"),
     r"vocal_groups\.harmonies\.follow_lead_rider"),
    ("bad_trim_mode", lambda c: c["vocal_groups"]["harmonies"].update(trim="both"),
     r"vocal_groups\.harmonies\.trim"),
    ("rider_in_group", lambda c: c["vocal_groups"]["harmonies"].update(rider={}),
     r"vocal_groups\.harmonies\.rider"),
    ("pan_out_of_range", lambda c: c["inputs"]["vocals"][1].update(pan=2),
     r"inputs\.vocals\[1\]\.pan"),
    ("negative_start", lambda c: c["inputs"]["vocals"][1].update(start_s=-1),
     r"inputs\.vocals\[1\]\.start_s"),
    ("too_many_groups", lambda c: (c["inputs"]["vocals"].extend(
        {"name": f"g{i}", "path": "lead.wav", "group": f"g{i}"} for i in range(8)),
        c["vocal_groups"].update({f"g{i}": {} for i in range(8)})), r"vocal_groups: at most 8"),
    ("bad_duck_key", lambda c: c.update(backing={"duck": {"key": "harm"}}), r"backing\.duck\.key"),
]


@pytest.mark.parametrize("mutate, message", [i[1:] for i in INVALID], ids=[i[0] for i in INVALID])
def test_rejects_invalid_vocal_configs(tmp_path, mutate, message):
    path = write_multi(tmp_path, copy.deepcopy(LEAD_HARM), {"harmonies": {}})
    config = json.loads(path.read_text(encoding="utf-8"))
    if mutate is None:                                   # legacy form plus vocal_groups
        config["inputs"] = {"vocal": "lead.wav", "backing": "mr.wav"}
    else:
        mutate(config)
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_config(path)


def test_trim_mode_is_not_a_legacy_setting(tmp_path):
    write_inputs(tmp_path)
    with pytest.raises(ValueError, match=r"vocal\.trim"):
        load_config(write_config(tmp_path, vocal={"trim": "group"}))


def test_invalid_config_creates_no_run_folder(tmp_path):
    tracks = copy.deepcopy(LEAD_HARM)
    tracks[1]["group"] = "nowhere"
    with pytest.raises(ValueError):
        run(write_multi(tmp_path, tracks))
    assert not (tmp_path / "runs").exists()


def test_print_defaults_shows_tracks_and_groups():
    defaults = default_config()
    assert [t["group"] for t in defaults["inputs"]["vocals"]] == ["lead", "<group>"]
    assert defaults["vocal_groups"]["<group>"]["gain_db"] == -6.0
    assert defaults["vocal_groups"]["<group>"]["follow_lead_rider"] is True
    assert defaults["vocal"]["trim"] == "group"
    assert defaults["backing"]["duck"]["key"] == "lead"
    assert np.isfinite(defaults["master"]["target_lufs"])


# ---------------------------------------------------------------- track DSP and group bus

from _cover_vocals import offset_samples, pan_track  # noqa: E402
from cover_masking import _as_mix_stereo  # noqa: E402
from cover_mix import _group_bus  # noqa: E402
from test_cover_mix import k_level, place  # noqa: E402

TRACK_DEFAULTS = {"group": "lead", "start_s": 0.0, "offset_ms": 0.0, "gain_db": 0.0, "pan": 0.0,
                  "eq": []}


def track(name, path, **kw):
    return {"name": name, "path": path, **TRACK_DEFAULTS, **kw}


def write_phrases(folder, name, parts, seconds=5.0, sr=SR):
    """parts: [(start_s, length_s, rms_db, seed)] of 200-6000 Hz band noise."""
    folder.mkdir(parents=True, exist_ok=True)
    x = place(seconds, [(s, band_noise(n, 200, 6000, db, seed, sr)) for s, n, db, seed in parts], sr)
    sf.write(folder / name, x, sr, subtype="FLOAT")
    return x


def test_mono_pan_keeps_power_and_center_matches_legacy():
    m = band_noise(0.5, 200, 6000, -20, 1)[:, None]
    for p in (-1.0, -0.5, 0.0, 0.3, 1.0):
        out = pan_track(m, p)
        np.testing.assert_allclose((out ** 2).sum(axis=1), m[:, 0] ** 2, atol=1e-12)
    np.testing.assert_array_equal(pan_track(m, 0.0), _as_mix_stereo(m, "m"))
    assert not pan_track(m, -1.0)[:, 1].any()


def test_stereo_balance_never_mixes_channels():
    x = np.column_stack((band_noise(0.5, 200, 6000, -20, 1), band_noise(0.5, 200, 6000, -20, 2)))
    np.testing.assert_array_equal(pan_track(x, 0.0), x)
    out = pan_track(x, 0.5)
    np.testing.assert_array_equal(out[:, 1], x[:, 1])
    g = out[:, 0] / x[:, 0]
    assert 0 < g.min() and np.allclose(g, g[0]) and g[0] < 1
    np.testing.assert_allclose(pan_track(x, 1.0)[:, 0], 0.0, atol=1e-12)


def test_offsets_are_summed_before_rounding():
    assert offset_samples(48000, 0.0, 0.3 + 0.3) == 29
    assert offset_samples(48000, 2.0, 0.0) == 96000


@pytest.mark.parametrize("mode", ["group", "per_track"])
def test_group_bus_is_at_reference_loudness(tmp_path, mode):
    write_phrases(tmp_path, "a.wav", [(0.5, 1.5, -30, 1)])
    write_phrases(tmp_path, "b.wav", [(2.5, 1.5, -18, 2)])
    tracks = [track("a", "a.wav", group="harm"), track("b", "b.wav", group="harm", pan=0.4)]
    bus, infos, bus_info = _group_bus("harm", tracks, {"trim": mode}, SR, tmp_path, 0.0)
    import pyloudnorm as pyln
    assert pyln.Meter(SR).integrated_loudness(bus) == pytest.approx(-20.0, abs=0.01)
    assert bus_info["trim"] == mode and set(infos) == {"a", "b"}
    assert infos["b"]["group"] == "harm"


def test_group_trim_keeps_the_recorded_balance_and_per_track_evens_it(tmp_path):
    write_phrases(tmp_path, "quiet.wav", [(0.5, 1.5, -30, 1)])
    write_phrases(tmp_path, "loud.wav", [(3.0, 1.5, -15, 2)])
    tracks = [track("quiet", "quiet.wav"), track("loud", "loud.wav")]
    kept, _, _ = _group_bus("lead", tracks, {"trim": "group"}, SR, tmp_path, 0.0)
    evened, _, _ = _group_bus("lead", tracks, {"trim": "per_track"}, SR, tmp_path, 0.0)
    assert k_level(kept, 3.0, 4.5) - k_level(kept, 0.5, 2.0) == pytest.approx(15.0, abs=0.5)
    assert abs(k_level(evened, 3.0, 4.5) - k_level(evened, 0.5, 2.0)) < 0.5


def test_mixed_rate_tracks_and_non_ascii_path(tmp_path):
    write_phrases(tmp_path, "lead.wav", [(0.2, 1.5, -20, 1)], seconds=2.0)
    write_phrases(tmp_path, "화음.wav", [(0.5, 2.0, -20, 2)], seconds=3.0, sr=44100)
    tracks = [track("lead", "lead.wav"), track("harm", "화음.wav")]
    bus, infos, _ = _group_bus("lead", tracks, {"trim": "group"}, SR, tmp_path, 0.0)
    assert len(bus) == 3 * SR
    assert infos["harm"]["resampled_to"] == SR


def test_silent_group_is_reported_by_name(tmp_path):
    sf.write(tmp_path / "silent.wav", np.zeros(SR), SR, subtype="FLOAT")
    with pytest.raises(ValueError, match="harmonies"):
        _group_bus("harmonies", [track("harm", "silent.wav", group="harmonies")], {"trim": "group"},
                   SR, tmp_path, 0.0)


def test_track_cropped_to_nothing_is_reported(tmp_path):
    write_phrases(tmp_path, "clip.wav", [(0.0, 1.0, -20, 1)], seconds=1.0)
    with pytest.raises(ValueError, match=r"inputs\.vocals\[harm\]"):
        _group_bus("harmonies", [track("harm", "clip.wav", offset_ms=-2000)], {"trim": "group"},
                   SR, tmp_path, 0.0)


# ---------------------------------------------------------------- render with groups

from cover_mix import render  # noqa: E402

HARM = [{"name": "lead", "path": "lead.wav"},
        {"name": "harm", "path": "harm.wav", "group": "harmonies"}]


def write_song(folder, harm_parts=((0.1, 2.4, -22, 5), (4.0, 1.5, -22, 6)), seconds=6.0):
    """Lead sings 0.5-2.5 s; the harmony sings with it and again alone from 4.0 s."""
    write_phrases(folder, "lead.wav", [(0.5, 2.0, -20, 1)], seconds)
    write_phrases(folder, "harm.wav", list(harm_parts), seconds)
    left, right = band_noise(seconds, 60, 12000, -12, 3), band_noise(seconds, 60, 12000, -12, 4)
    sf.write(folder / "mr.wav", np.column_stack((left, right)), SR, subtype="FLOAT")


def render_multi(folder, tracks=HARM, groups=None, **sections):
    groups = {"harmonies": {}} if groups is None else groups
    path = write_multi(folder, copy.deepcopy(tracks), groups, **sections)
    return render(load_config(path), folder)


def wet_of(result):
    return result["vocal_post_fader"] - sum(s.astype(np.float64) for s in result["group_stems"].values())


def test_one_lead_track_list_form_matches_legacy(tmp_path):
    write_inputs(tmp_path)
    legacy = render(load_config(write_config(tmp_path)), tmp_path)
    listed = render(load_config(write_multi(tmp_path, [{"name": "lead", "path": "vocal.wav"}])),
                    tmp_path)
    for key in ("master", "vocal_post_fader", "backing_post_fader"):
        np.testing.assert_array_equal(listed[key], legacy[key])


def test_split_lead_matches_the_whole_take(tmp_path):
    p1, p2 = band_noise(2.0, 200, 6000, -26, 1), band_noise(2.0, 200, 6000, -14, 2)
    sf.write(tmp_path / "vocal.wav", place(6.0, [(0.5, p1), (3.5, p2)]), SR, subtype="FLOAT")
    sf.write(tmp_path / "verse.wav", place(6.0, [(0.5, p1)]), SR, subtype="FLOAT")
    sf.write(tmp_path / "chorus.wav", p2, SR, subtype="FLOAT")
    write_phrases(tmp_path, "mr.wav", [(0.0, 6.0, -12, 3)], 6.0)
    whole = render(load_config(write_config(tmp_path)), tmp_path)
    split = render(load_config(write_multi(tmp_path, [
        {"name": "verse", "path": "verse.wav"},
        {"name": "chorus", "path": "chorus.wav", "start_s": 3.5}])), tmp_path)
    np.testing.assert_array_equal(split["master"], whole["master"])


def test_group_fader_scales_only_that_group(tmp_path):
    write_song(tmp_path)
    a = render_multi(tmp_path, groups={"harmonies": {"gain_db": -6}})
    b = render_multi(tmp_path, groups={"harmonies": {"gain_db": -9}})
    np.testing.assert_array_equal(b["group_stems"]["lead"], a["group_stems"]["lead"])
    np.testing.assert_allclose(b["group_stems"]["harmonies"],
                               a["group_stems"]["harmonies"] * 10 ** (-3 / 20), rtol=1e-5, atol=1e-9)


def test_lead_fader_moves_every_group(tmp_path):
    write_song(tmp_path)
    a = render_multi(tmp_path, vocal={"rider": None, "gain_db": 0})
    b = render_multi(tmp_path, vocal={"rider": None, "gain_db": 2})
    for group in ("lead", "harmonies"):
        np.testing.assert_allclose(b["group_stems"][group],
                                   a["group_stems"][group] * 10 ** (2 / 20), rtol=1e-5, atol=1e-9)


def test_follower_takes_the_lead_ride_before_during_and_after(tmp_path):
    write_song(tmp_path)
    follow = render_multi(tmp_path, groups={"harmonies": {"follow_lead_rider": True}})
    alone = render_multi(tmp_path, groups={"harmonies": {"follow_lead_rider": False}})
    ride = follow["lead_ride_db"]
    assert np.ptp(ride) > 0.5                                  # the rider actually moved
    f = follow["group_stems"]["harmonies"][:, 0].astype(np.float64)
    a = alone["group_stems"]["harmonies"][:, 0].astype(np.float64)
    for t in (0.2, 1.5, 4.5):                                  # before, during, after the lead
        i = int(t * SR) + int(np.argmax(np.abs(a[int(t * SR):int(t * SR) + 200])))
        assert f[i] / a[i] == pytest.approx(10 ** (ride[i] / 20), rel=1e-4)


def test_send_offsets_weight_each_group_once(tmp_path):
    write_song(tmp_path)
    muted = render_multi(tmp_path, groups={"harmonies": {"reverb_send_db": None}})
    zero = render_multi(tmp_path, groups={"harmonies": {"reverb_send_db": 0}})
    plus6 = render_multi(tmp_path, groups={"harmonies": {"reverb_send_db": 6}})
    lead_only = render_multi(tmp_path, tracks=HARM[:1], groups={})
    lead_wet = lead_only["vocal_post_fader"] - muted["group_stems"]["lead"].astype(np.float64)
    np.testing.assert_allclose(wet_of(muted), lead_wet, atol=1e-6)
    harm_wet = wet_of(zero) - wet_of(muted)
    assert np.abs(harm_wet).max() > 1e-3
    np.testing.assert_allclose(wet_of(plus6) - wet_of(zero), (10 ** (6 / 20) - 1) * harm_wet,
                               atol=1e-5)


def test_duck_key_all_vocals_reacts_to_harmonies_alone(tmp_path):
    write_song(tmp_path)
    off = render_multi(tmp_path, backing={"duck": None})["backing_post_fader"]
    lead = render_multi(tmp_path, backing={"duck": {"key": "lead"}})["backing_post_fader"]
    both = render_multi(tmp_path, backing={"duck": {"key": "all_vocals"}})["backing_post_fader"]
    w = slice(int(4.2 * SR), int(5.3 * SR))                    # harmony sings, lead silent
    np.testing.assert_allclose(lead[w], off[w], atol=1e-6)
    assert np.abs(both[w] - off[w]).max() > 1e-4
    sung = slice(int(1.0 * SR), int(2.5 * SR))                 # both sing: both keys duck
    assert np.abs(lead[sung] - off[sung]).max() > 1e-4
    assert np.abs(both[sung] - off[sung]).max() > 1e-4


def test_group_stems_sum_to_the_dry_vocal(tmp_path):
    write_song(tmp_path)
    dry = render_multi(tmp_path, sends={"reverb": None})
    assert set(dry["group_stems"]) == {"lead", "harmonies"}
    assert all(s.dtype == np.float32 for s in dry["group_stems"].values())
    np.testing.assert_allclose(wet_of(dry), 0.0, atol=1e-6)
    wet = wet_of(render_multi(tmp_path))
    assert np.sqrt(np.mean(wet[int(6.0 * SR):] ** 2)) > 1e-5    # reverb tail after the song


def test_track_longer_than_backing_extends_the_song(tmp_path):
    write_song(tmp_path, harm_parts=((5.0, 2.5, -22, 5),), seconds=8.0)
    write_phrases(tmp_path, "mr.wav", [(0.0, 6.0, -12, 3)], 6.0)
    run_dir = run(write_multi(tmp_path, copy.deepcopy(HARM), {"harmonies": {}}))
    assert sf.info(run_dir / "mix.wav").frames >= 8 * SR
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    assert report["delivery"]["checks"]["duration_s"]["ok"] is True


# ---------------------------------------------------------------- reports and stem files

def test_vocal_masking_flags_a_harmony_covering_the_lead(tmp_path):
    lead = place(6.0, [(0.5, band_noise(2.0, 1000, 2000, -20, 1))])
    harm = place(6.0, [(0.8, band_noise(1.5, 1000, 2000, -20, 2))])
    sf.write(tmp_path / "lead.wav", lead, SR, subtype="FLOAT")
    sf.write(tmp_path / "harm.wav", harm, SR, subtype="FLOAT")
    write_phrases(tmp_path, "mr.wav", [(0.0, 6.0, -40, 3)], 6.0)
    result = render_multi(tmp_path, groups={"harmonies": {"gain_db": 10, "follow_lead_rider": False}},
                          vocal={"rider": None})
    vm = result["report"]["vocal_masking"]
    assert vm["event_count"] >= 1
    assert "lead_minus_others_db" in vm and "vocal_minus_backing_db" not in vm
    assert all("lead_minus_others_db" in w for w in vm["timeline"])
    assert vm["method"].startswith("lead vs other vocals")


def test_legacy_report_has_no_multi_fields(tmp_path):
    write_inputs(tmp_path)
    report = render(load_config(write_config(tmp_path)), tmp_path)["report"]
    assert "vocal_masking" not in report and "vocal_groups" not in report
    assert report["inputs"]["vocal"]["trim_db"] is not None
    assert report["backing_chain"]["duck"]["key"] == "lead"
    assert "after duck (key: lead)" in report["masking"]["note"]


def test_run_writes_group_stems_and_group_report(tmp_path):
    write_song(tmp_path)
    for name, seed in (("dbl_l.wav", 21), ("dbl_r.wav", 22)):
        write_phrases(tmp_path, name, [(0.5, 2.0, -21, seed)], 6.0)
    tracks = [{"name": "lead", "path": "lead.wav"},
              {"name": "dbl_l", "path": "dbl_l.wav", "group": "doubles", "pan": -0.7},
              {"name": "dbl_r", "path": "dbl_r.wav", "group": "doubles", "pan": 0.7},
              {"name": "harm", "path": "harm.wav", "group": "harmonies"}]
    run_dir = run(write_multi(tmp_path, tracks, {"doubles": {"gain_db": -9}, "harmonies": {}}))
    frames = sf.info(run_dir / "vocal_post_fader.wav").frames
    for group in ("lead", "doubles", "harmonies"):
        info = sf.info(run_dir / "stems" / f"{group}.wav")
        assert (info.subtype, info.frames) == ("FLOAT", frames)
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    assert report["vocal_groups"]["doubles"]["tracks"] == ["dbl_l", "dbl_r"]
    assert report["vocal_groups"]["lead"]["tracks"] == ["lead"]
    assert isinstance(report["vocal_groups"]["lead"]["bus_trim_db"], float)
    assert report["vocal_groups"]["harmonies"]["follows_lead_rider"] is True
    assert report["inputs"]["vocals"]["dbl_l"]["group"] == "doubles"
    assert report["inputs"]["vocals"]["dbl_r"]["pan"] == 0.7
    text = (run_dir / "report.txt").read_text(encoding="utf-8")
    assert "Group doubles" in text and "Vocal masking" in text


def test_one_vocal_run_writes_only_the_lead_stem(tmp_path):
    write_inputs(tmp_path)
    run_dir = run(write_config(tmp_path, sends={"reverb": None}))
    assert sorted(p.name for p in (run_dir / "stems").iterdir()) == ["lead.wav"]
    lead, _ = sf.read(run_dir / "stems" / "lead.wav")
    vocal, _ = sf.read(run_dir / "vocal_post_fader.wav")
    np.testing.assert_allclose(lead, vocal, atol=1e-7)          # no sends: dry lead == vocal stem


def test_report_records_song_duration(tmp_path):
    write_inputs(tmp_path)                                       # 8 s vocal and backing
    report = json.loads((run(write_config(tmp_path)) / "report.json").read_text(encoding="utf-8"))
    assert report["song_duration_s"] == 8.0


def test_reported_body_is_shorter_than_the_export_with_a_send_tail(tmp_path):
    write_inputs(tmp_path)                                       # 8 s; the reverb send is on by default
    sung_to_the_end = place(8.0, [(4.0, band_noise(4.0, 200, 6000, -14, 2))])
    sf.write(tmp_path / "vocal.wav", sung_to_the_end, SR, subtype="PCM_24")
    run_dir = run(write_config(tmp_path))
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    assert report["sends"]["reverb"] == "on"
    body = round(report["song_duration_s"] * SR)
    assert body == 8 * SR
    frames = sf.info(run_dir / "mix.wav").frames
    assert frames > body                                          # the export carries the send tail
    vocal, _ = sf.read(run_dir / "vocal_post_fader.wav")
    assert len(vocal) == frames
    tail = vocal[body:body + SR // 2]
    assert np.sqrt(np.mean(tail ** 2)) > 1e-4                     # and that tail is not silence


def test_lead_stem_equals_a_dry_control_when_a_send_is_active(tmp_path):
    write_inputs(tmp_path)
    control = run(write_config(tmp_path, sends={"reverb": None}))
    wet_run = run(write_config(tmp_path))                          # same settings, reverb send on
    report = json.loads((wet_run / "report.json").read_text(encoding="utf-8"))
    assert report["sends"]["reverb"] == "on"
    dry, _ = sf.read(control / "stems" / "lead.wav")
    lead, _ = sf.read(wet_run / "stems" / "lead.wav")
    vocal, _ = sf.read(wet_run / "vocal_post_fader.wav")
    body = len(dry)
    assert len(lead) == len(vocal) > body                        # padded to the export length
    np.testing.assert_array_equal(lead[:body], dry)
    np.testing.assert_array_equal(lead[body:], 0.0)
    assert np.abs(vocal - lead).max() > 1e-3                     # the send is in the vocal stem only


# ---------------------------------------------------------------- documentation

def test_readme_multi_example_is_valid(tmp_path):
    text = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    start = text.index("```json", text.index("<!-- multi-vocal-example -->")) + len("```json")
    example = json.loads(text[start:text.index("```", start)])
    paths = {t["path"] for t in example["inputs"]["vocals"]} | {example["inputs"]["backing"]}
    for i, path in enumerate(sorted(paths)):
        write_noise(tmp_path, path, seed=30 + i)
    (tmp_path / "cover.json").write_text(json.dumps(example), encoding="utf-8")
    config = load_config(tmp_path / "cover.json")
    assert len(config["inputs"]["vocals"]) == len(example["inputs"]["vocals"]) >= 4


def test_vocal_masking_balance_uses_only_frames_where_both_sing(tmp_path):
    # The lead sings alone for most of its phrase; the harmony joins for 1.5 s,
    # 6 dB under the lead. Lead-only frames must not enter the balance.
    noise = band_noise(4.0, 200, 6000, -20, 1)
    sf.write(tmp_path / "lead.wav", place(6.0, [(0.5, noise)]), SR, subtype="FLOAT")
    sf.write(tmp_path / "harm.wav", place(6.0, [(3.0, band_noise(1.5, 200, 6000, -20, 2))]), SR,
             subtype="FLOAT")
    write_phrases(tmp_path, "mr.wav", [(0.0, 6.0, -40, 3)], 6.0)
    result = render_multi(tmp_path, groups={"harmonies": {"gain_db": -6, "follow_lead_rider": False,
                                                          "compressor": None, "deesser": None}},
                          vocal={"rider": None, "compressor": None, "deesser": None})
    median = result["report"]["vocal_masking"]["lead_minus_others_db"]["median"]
    assert median == pytest.approx(6.0, abs=2.0)


# ---------------------------------------------------------------- Codex review fixes

@pytest.mark.parametrize("section", ["vocal", "sends", "backing", "master", "output"])
def test_a_whole_section_cannot_be_null(tmp_path, section):
    path = write_multi(tmp_path, copy.deepcopy(LEAD_HARM), {"harmonies": {}}, **{section: None})
    with pytest.raises(ValueError, match=rf"^{section}: "):
        load_config(path)
    write_inputs(tmp_path)
    with pytest.raises(ValueError, match=rf"^{section}: "):
        load_config(write_config(tmp_path, **{section: None}))


def test_duplicate_keys_are_rejected(tmp_path):
    write_multi(tmp_path, copy.deepcopy(LEAD_HARM), {"harmonies": {}})
    path = tmp_path / "cover.json"
    path.write_text('{"schema_version": 1, "inputs": {"backing": "mr.wav", "vocals": ['
                    '{"name": "lead", "path": "lead.wav"}, {"name": "harm", "path": "harm.wav", '
                    '"group": "harmonies"}]}, "vocal_groups": {"harmonies": {"gain_db": -12}, '
                    '"harmonies": {}}}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate key 'harmonies'"):
        load_config(path)


def test_a_group_too_short_to_measure_is_named(tmp_path):
    write_song(tmp_path)
    sf.write(tmp_path / "adlib.wav", band_noise(0.1, 200, 6000, -20, 9), SR, subtype="FLOAT")
    tracks = [*HARM[:1], {"name": "adlib", "path": "adlib.wav", "group": "adlibs"}]
    with pytest.raises(ValueError, match="group adlibs"):
        render_multi(tmp_path, tracks=tracks, groups={"adlibs": {}})


def test_delivery_minimum_is_the_rendered_song_not_the_backing(tmp_path):
    write_song(tmp_path, harm_parts=((5.0, 2.5, -22, 5),), seconds=8.0)
    write_phrases(tmp_path, "mr.wav", [(0.0, 6.0, -12, 3)], 6.0)
    run_dir = run(write_multi(tmp_path, copy.deepcopy(HARM), {"harmonies": {}}))
    check = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))["delivery"]["checks"]
    assert check["duration_s"]["minimum"] >= 8.0 and check["duration_s"]["ok"] is True


def test_vocal_masking_labels_its_joint_activity(tmp_path):
    write_song(tmp_path)
    vm = render_multi(tmp_path)["report"]["vocal_masking"]
    assert "both_active_fraction" in vm and "vocal_active_fraction" not in vm
    assert all("both_active_s" in w and "vocal_active_s" not in w for w in vm["timeline"])
    assert "both sing" in vm["method"]
    assert "together" in vm["note"]


# ---------------------------------------------------------------- phase check (warnings only)

def test_phase_check_warns_about_copied_or_inverted_doubles(tmp_path):
    write_song(tmp_path)
    lead, _ = sf.read(tmp_path / "lead.wav")
    sf.write(tmp_path / "flip.wav", -lead, SR, subtype="FLOAT")
    write_phrases(tmp_path, "real.wav", [(0.5, 2.0, -21, 31)], 6.0)
    tracks = [{"name": "lead", "path": "lead.wav"},
              {"name": "copy", "path": "lead.wav", "group": "doubles", "pan": -0.7},
              {"name": "flip", "path": "flip.wav", "group": "doubles", "pan": 0.7},
              {"name": "real", "path": "real.wav", "group": "harmonies"}]
    report = render_multi(tmp_path, tracks=tracks,
                          groups={"doubles": {}, "harmonies": {}})["report"]
    found = {tuple(w["tracks"]): w for w in report["phase_check"]["warnings"]}
    assert found[("lead", "copy")]["kind"].startswith("correlated")
    assert found[("lead", "copy")]["correlation"] > 0.9
    assert found[("lead", "flip")]["kind"].startswith("anti-correlated")
    assert found[("lead", "flip")]["correlation"] < -0.9
    assert not any("real" in pair for pair in found)


def test_phase_check_is_absent_for_one_vocal(tmp_path):
    write_inputs(tmp_path)
    assert "phase_check" not in render(load_config(write_config(tmp_path)), tmp_path)["report"]


def test_phase_check_lag_says_how_late_the_second_track_is():
    from cover_mix import PHASE_RATE, phase_check
    rng = np.random.default_rng(5)
    lead = rng.standard_normal(PHASE_RATE * 4).astype(np.float32)
    late = np.concatenate((np.zeros(18, np.float32), -lead))[: PHASE_RATE * 3]   # 3 ms late, flipped
    probes = {"lead": lead, "late": late, "noise": rng.standard_normal(PHASE_RATE * 5).astype(np.float32)}
    (w,) = phase_check(probes)["warnings"]
    assert w["tracks"] == ["lead", "late"]
    assert w["lag_ms"] == 3.0
    assert w["correlation"] < -0.99
    (back,) = phase_check({"late": late, "lead": lead})["warnings"]
    assert back["lag_ms"] == -3.0
    assert phase_check({"lead": lead, "short": lead[:100]})["warnings"] == []


def test_phase_report_line_names_the_late_track():
    from cover_mix import _phase_line
    w = {"tracks": ["lead", "dbl"], "correlation": -0.98, "lag_ms": 3.0,
         "kind": "anti-correlated: possibly a polarity-flipped copy"}
    assert _phase_line(w) == ("Phase check: lead / dbl r=-0.98, dbl 3.0 ms late "
                              "(anti-correlated: possibly a polarity-flipped copy)")
    assert "dbl 1.5 ms early" in _phase_line({**w, "lag_ms": -1.5})
    assert ", aligned (" in _phase_line({**w, "lag_ms": 0.0})
