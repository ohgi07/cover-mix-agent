"""cover_assess metrics: directions, comparability and findings on synthetic signals."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import uniform_filter1d
from scipy.signal import fftconvolve, lfilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from _assess_metrics import (DIRECTIONS, LEAKAGE_MIN_FRAMES, LEVERS, REGIONS, TOLERANCES, classify,
                             classify_cells,
                             findings, leakage_estimate, section_metrics)
import _assess_metrics
from _assess_metrics import _frame_mask, _psycho_select, _tail
from _assess_phrases import (HOP_S, Phrase, PhraseMap, _levels_db, build_phrase_map,
                             cover_phrase_ends, find_phrases, pair_phrases, parent_phrases,
                             split_long, split_long_parents, valid_original_ends)
from _assess_signals import METRIC_IDS, Signals
from cover_masking import _k_weighted

SR = 48000
BODY_S = 7.0
PHRASE_S = 0.6
STARTS_S = (1.0, 2.6, 4.2, 5.8)                 # 0.6 s phrases, 1.0 s gaps, 1.0 s intro
LEVELS_DB = (-26.0, -20.0, -14.0, -18.0)        # phrase RMS, dBFS
ALL = {"name": "all", "start_s": 0.0, "end_s": BODY_S, "key": True, "original_extra_vocals": False}
ORIGINAL_METRICS = ("balance_db", "masking_msr", "presence_balance_db", "tone_shift_db",
                    "tail_ratio_db", "dynamics_spread_db", "sibilance_db")
DRY_METRICS = ("tone_shift_db", "dynamics_spread_db", "sibilance_db", "dry_balance_db")


# --------------------------------------------------------------------------- fixtures

def noise(n, lo, hi, seed):
    """Unit-RMS white noise band-limited to lo..hi Hz (FFT mask)."""
    spec = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    spec[(f < lo) | (f > hi)] = 0
    y = np.fft.irfft(spec, n)
    return y / np.sqrt(np.mean(y ** 2))


def phrases(levels=LEVELS_DB, seed=1):
    """Mono vocal: band-noise phrases (100 Hz-16 kHz) at STARTS_S, silence between."""
    x = np.zeros(round(BODY_S * SR))
    n = round(PHRASE_S * SR)
    for k, (start, db) in enumerate(zip(STARTS_S, levels)):
        a = round(start * SR)
        x[a:a + n] = noise(n, 100, 16000, seed + k) * 10 ** (db / 20)
    return x


def backing(db=-10.0, seed=50):
    """Stereo backing: independent 60 Hz-12 kHz noise per channel."""
    n = round(BODY_S * SR)
    return np.column_stack([noise(n, 60, 12000, seed + ch) * 10 ** (db / 20) for ch in (0, 1)])


def st(x):
    """Mono -> centred stereo float32 (n, 2); stereo passes through."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = np.column_stack((x, x))
    return x.astype(np.float32)


V = phrases()
B = backing()


def base(**over):
    """Signals where cover, raw take and original are all V over B; override any part."""
    parts = {"cover_vocal": V, "cover_backing": B, "raw_lead": V, "cover_lead_dry": V,
             "original_vocal": V, "original_backing": B}
    parts.update(over)
    arrays = {k: None if x is None else st(x) for k, x in parts.items()}
    mix = arrays["cover_vocal"] + arrays["cover_backing"]
    return Signals(sr=SR, body_n=len(mix), cover_mix=mix, report={}, config={},
                   song_dir=Path("."), hashes={}, **arrays)


def measure(sig, section=ALL, ref=None):
    return section_metrics(sig, build_phrase_map(sig), section, ref, {})


@pytest.fixture(scope="module")
def base_run():
    """The base signals, their phrase map and one per-body cache shared by its sections."""
    sig = base()
    return sig, build_phrase_map(sig), {}


def measure_base(run, section=ALL, ref=None):
    sig, pm, cache = run
    return section_metrics(sig, pm, section, ref, cache)


def measure_cover(run, **over):
    """A render variant: only cover-side signals change, so the base phrase map still holds
    (it comes from the raw take and the original vocal)."""
    assert not {"raw_lead", "original_vocal"} & set(over)
    return section_metrics(base(**over), run[1], ALL, None, {})


@pytest.fixture(scope="module")
def base_metrics(base_run):
    return measure_base(base_run)


@pytest.fixture(scope="module")
def louder_metrics(base_run):
    return measure_cover(base_run, cover_vocal=V * 10 ** (6 / 20))


def band_gain(x, lo, hi, db):
    """Brick-wall gain of db on lo..hi Hz (FFT of the whole signal)."""
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    spec[(f >= lo) & (f < hi)] *= 10 ** (db / 20)
    return np.fft.irfft(spec, len(x))


def high_shelf(x, f0, db):
    """RBJ cookbook high shelf (S = 1)."""
    a = 10 ** (db / 40)
    w0 = 2 * np.pi * f0 / SR
    alpha = np.sin(w0) / 2 * np.sqrt(2)
    cw, sa = np.cos(w0), 2 * np.sqrt(a) * alpha
    b = [a * ((a + 1) + (a - 1) * cw + sa), -2 * a * ((a - 1) + (a + 1) * cw), a * ((a + 1) + (a - 1) * cw - sa)]
    den = [(a + 1) - (a - 1) * cw + sa, 2 * ((a - 1) - (a + 1) * cw), (a + 1) - (a - 1) * cw - sa]
    return lfilter(b, den, x)


def compress(x, threshold_db, ratio, window_s=0.01):
    """Feed-forward RMS compressor without makeup gain."""
    env = np.sqrt(np.maximum(uniform_filter1d(x ** 2, round(window_s * SR)), 0.0) + 1e-20)
    gain_db = np.minimum(0.0, (threshold_db - 20 * np.log10(env)) * (1 - 1 / ratio))
    return x * 10 ** (gain_db / 20)


def reverb(x, rt60_s=1.5, wet_db=-24.0, seed=9):
    """x plus a 1.5 s exponentially decaying noise tail."""
    n = round(rt60_s * SR)
    t = np.arange(n) / SR
    ir = np.random.default_rng(seed).standard_normal(n) * np.exp(-6.91 * t / rt60_s)
    ir *= 10 ** (wet_db / 20) / np.sqrt(np.sum(ir ** 2))
    return x + fftconvolve(x, ir)[:len(x)]


def mv(cover, original, raw=None, comparable=True, **extra):
    return {"cover": cover, "original": original, "raw": raw, "unit": "dB", "statistic": "test",
            "n": 10, "comparable": comparable, "reason": None if comparable else "test", **extra}


# --------------------------------------------------------------------------- tables

# The initial table (TOLERANCES_VERSION 1). The rule tests below are written in its numbers, so
# they keep testing the direction rules (including tone and tail, report-only since version 2).
V1_TOLERANCES = {
    "balance_db": (0.7, 1.5), "masking_msr": (None, None), "presence_balance_db": (1.5, 3.0),
    "mix_clarity_l2pm": (None, None), "tone_shift_db": (1.5, 3.0), "tail_ratio_db": (1.5, 3.0),
    "dynamics_spread_db": (1.5, 3.0), "sibilance_db": (1.5, 3.0), "dry_balance_db": (None, None)}


@pytest.fixture
def v1_table(monkeypatch):
    for metric, value in V1_TOLERANCES.items():
        monkeypatch.setitem(TOLERANCES, metric, value)


def test_tables_cover_every_metric():
    # calibrated on 신호등 (Task 9, 2026-12-09); see docs/knowledge/assessment.md
    assert _assess_metrics.TOLERANCES_VERSION == 2
    assert set(TOLERANCES) == set(DIRECTIONS) == set(METRIC_IDS)
    assert TOLERANCES == {
        "balance_db": (0.7, 1.5), "masking_msr": (0.3, 0.6), "presence_balance_db": (1.5, 3.0),
        "mix_clarity_l2pm": (None, None), "tone_shift_db": (None, None), "tail_ratio_db": (None, None),
        "dynamics_spread_db": (1.9, 3.8), "sibilance_db": (1.6, 3.2), "dry_balance_db": (None, None)}
    assert DIRECTIONS == {
        "balance_db": "two_sided", "tail_ratio_db": "two_sided", "masking_msr": "not_above",
        "presence_balance_db": "not_below", "tone_shift_db": "processing_shift",
        "dynamics_spread_db": "below_both", "sibilance_db": "sibilance",
        "mix_clarity_l2pm": "guard", "dry_balance_db": "guard"}
    assert LEVERS == {
        "balance_db": ["vocal.automation", "vocal.gain_db", "vocal.rider"],
        "masking_msr": ["backing.duck", "vocal.eq"],
        "presence_balance_db": ["backing.duck", "vocal.eq"],
        "tone_shift_db": ["vocal.eq", "vocal.highpass_hz"],
        "tail_ratio_db": ["sends.reverb.level_db", "sends.reverb.room_size", "sends.delay.level_db"],
        "dynamics_spread_db": ["vocal.compressor"],
        "sibilance_db": ["vocal.deesser", "vocal.eq"]}


# --------------------------------------------------------------------------- directions

def test_vocal_plus_6_db_moves_balance_by_6_and_lowers_masking(base_metrics, louder_metrics):
    before, after = base_metrics, louder_metrics
    assert after["balance_db"]["cover"] - before["balance_db"]["cover"] == pytest.approx(6.0, abs=0.01)
    assert after["masking_msr"]["cover"] < before["masking_msr"]["cover"]
    assert after["balance_db"]["original"] == before["balance_db"]["original"]
    assert before["balance_db"]["comparable"] and after["balance_db"]["comparable"]
    assert classify("balance_db", before["balance_db"])["status"] == "within"
    louder = classify("balance_db", after["balance_db"])
    assert louder["status"] == "outside"
    assert louder["distance"] == pytest.approx(4.5, abs=0.01)
    assert louder["signed"] == pytest.approx(4.5, abs=0.01)


def test_heavy_compression_lowers_dynamics_spread(base_run, base_metrics):
    m = measure_cover(base_run, cover_lead_dry=compress(V, -36.0, 10.0))
    spread = m["dynamics_spread_db"]
    assert spread["cover"] < spread["raw"] - 6
    assert spread["raw"] == pytest.approx(base_metrics["dynamics_spread_db"]["cover"], abs=1e-6)
    result = classify("dynamics_spread_db", spread)
    assert result["status"] == "outside" and result["kind"] == "over_processed"
    assert classify("dynamics_spread_db", base_metrics["dynamics_spread_db"])["status"] == "within"


def test_added_reverb_raises_tail_ratio(v1_table):
    wet = reverb(V)
    dry_sig = base(original_vocal=wet)
    pm = build_phrase_map(dry_sig)                                    # same raw take and original below
    dry = section_metrics(dry_sig, pm, ALL, None, {})["tail_ratio_db"]
    reverberant = section_metrics(base(cover_vocal=wet, original_vocal=wet), pm, ALL, None,
                                  {})["tail_ratio_db"]
    assert reverberant["cover"] > dry["cover"] + 20
    assert reverberant["n"] >= 3 and reverberant["comparable"]
    assert abs(reverberant["cover"] - reverberant["original"]) < abs(dry["cover"] - dry["original"])
    assert classify("tail_ratio_db", dry)["status"] == "outside"


def test_high_cut_on_processed_lead_is_a_tone_shift_in_air(v1_table, base_run):
    m = measure_cover(base_run, cover_lead_dry=high_shelf(V, 5000, -6.0))
    bands = m["tone_shift_db"]["bands"]
    assert set(bands) == set(REGIONS)
    assert bands["air"]["raw"] == pytest.approx(0.0, abs=1e-6)       # raw take equals the original
    assert bands["air"]["cover"] < -4
    assert classify("tone_shift_db", bands["air"])["status"] == "outside"
    for region in ("body", "mid"):
        assert classify("tone_shift_db", bands[region])["status"] == "within"
    assert classify_cells("tone_shift_db", m["tone_shift_db"])["air"]["status"] == "outside"


def test_level_change_alone_is_not_a_tone_shift(base_run):
    bands = measure_cover(base_run, cover_lead_dry=V * 2)["tone_shift_db"]["bands"]
    for region in REGIONS:
        assert bands[region]["cover"] == pytest.approx(0.0, abs=0.05)


def test_singer_difference_alone_is_not_a_tone_finding(v1_table):
    brighter = band_gain(V, 5000, 20000, 6.0)
    m = measure(base(original_vocal=brighter))
    air = m["tone_shift_db"]["bands"]["air"]
    assert air["raw"] < -4                                           # the singer differs from the original
    assert air["cover"] == pytest.approx(air["raw"], abs=1e-6)       # processing changed nothing
    assert classify("tone_shift_db", air)["status"] == "within"
    assert not [f for f in findings({"all": m}, {"all": ALL}) if f["metric"] == "tone_shift_db"]


def test_less_masked_than_original_is_not_a_finding(monkeypatch, base_run, louder_metrics):
    monkeypatch.setitem(TOLERANCES, "masking_msr", (0.05, 0.1))      # report-only until Task 9
    louder = louder_metrics                                           # cover vocal +6 dB
    quieter = measure_cover(base_run, cover_vocal=V * 10 ** (-6 / 20))
    assert louder["presence_balance_db"]["cover"] > louder["presence_balance_db"]["original"] + 3
    assert classify("presence_balance_db", louder["presence_balance_db"])["status"] == "within"
    assert classify("presence_balance_db", quieter["presence_balance_db"])["status"] == "outside"
    assert louder["masking_msr"]["cover"] < louder["masking_msr"]["original"]
    assert all(c["status"] == "within" for c in classify_cells("masking_msr", louder["masking_msr"]).values())
    assert classify_cells("masking_msr", quieter["masking_msr"])["median"]["status"] == "outside"
    better = [f["metric"] for f in findings({"all": louder}, {"all": ALL})]
    assert "balance_db" in better                                     # balance is two-sided
    assert "presence_balance_db" not in better and "masking_msr" not in better
    worse = [f["target"] for f in findings({"all": quieter}, {"all": ALL})]
    assert "presence_balance_db/all" in worse and "masking_msr/all/median" in worse


def test_over_processing_needs_both_references():
    even = phrases(levels=(-14.0, -14.0, -14.0, -14.0))
    wide = phrases(levels=(-30.0, -22.0, -6.0, -14.0))
    m = measure(base(cover_vocal=even, raw_lead=even, cover_lead_dry=even, original_vocal=wide))
    spread = m["dynamics_spread_db"]
    assert spread["cover"] < spread["original"] - 3                  # below the original ...
    assert spread["cover"] == pytest.approx(spread["raw"], abs=1e-6)  # ... but not below the raw take
    assert classify("dynamics_spread_db", spread)["status"] == "within"
    below_both = classify("dynamics_spread_db", {**spread, "cover": spread["raw"] - 4})
    assert below_both["status"] == "outside" and below_both["kind"] == "over_processed"


def test_deessing_below_both_is_over_deessed_and_a_boost_is_harsh(base_run):
    cut = measure_cover(base_run, cover_lead_dry=band_gain(V, 5000, 9000, -8.0))["sibilance_db"]
    assert cut["cover"] < cut["raw"] - 6
    result = classify("sibilance_db", cut)
    assert result["status"] == "outside" and result["kind"] == "over_deessed"
    boost = measure_cover(base_run, cover_lead_dry=band_gain(V, 5000, 9000, 8.0))["sibilance_db"]
    result = classify("sibilance_db", boost)
    assert result["status"] == "outside" and result["kind"] == "harsh"


@pytest.mark.parametrize("metric, cell, status, signed, kind", [
    ("balance_db", mv(-2.0, 0.0), "outside", 0.5, None),
    ("balance_db", mv(1.0, 0.0), "within", -0.5, None),
    ("tail_ratio_db", mv(-20.0, -15.0), "outside", 2.0, None),
    ("tail_ratio_db", mv(-10.0, -15.0), "outside", 2.0, None),         # too much reverb is outside too
    ("presence_balance_db", mv(-4.0, 0.0), "outside", 1.0, None),
    ("presence_balance_db", mv(10.0, 0.0), "within", -13.0, None),
    ("tone_shift_db", mv(-5.0, 0.0, -1.0), "outside", 1.0, None),
    ("tone_shift_db", mv(-5.0, 0.0, -5.0), "within", -3.0, None),
    ("tone_shift_db", mv(2.0, 0.0, -5.0), "within", -6.0, None),
    ("dynamics_spread_db", mv(5.0, 12.0, 9.0), "outside", 1.0, "over_processed"),
    ("dynamics_spread_db", mv(5.0, 20.0, 7.0), "within", -1.0, None),
    ("sibilance_db", mv(-6.0, 0.0, 0.0), "outside", 3.0, "over_deessed"),
    ("sibilance_db", mv(5.0, 0.0, 0.0), "outside", 2.0, "harsh"),
    ("sibilance_db", mv(8.0, 0.0, 6.0), "within", -1.0, None),        # the singer is more sibilant
    ("sibilance_db", mv(-4.5, 0.0, 1.0), "outside", 1.5, "over_deessed"),
])
def test_classify_rules(v1_table, metric, cell, status, signed, kind):
    result = classify(metric, cell)
    assert result["status"] == status
    assert result["signed"] == pytest.approx(signed)
    assert result["distance"] == pytest.approx(max(0.0, signed))
    assert result["kind"] == kind


def test_masking_is_one_sided_with_its_calibrated_tolerance():
    cells = classify_cells("masking_msr", mv(3.0, 1.0, cover_p90=6.0, original_p90=2.0))
    assert cells["median"]["signed"] == pytest.approx(1.4)          # (3 - 1) - 0.6
    assert cells["p90"]["signed"] == pytest.approx(3.4)
    assert classify("masking_msr", mv(-5.0, 1.0))["status"] == "within"


@pytest.mark.parametrize("metric", ["tone_shift_db", "tail_ratio_db", "mix_clarity_l2pm"])
def test_uncalibrated_metrics_are_report_only(metric):
    cell = {**mv(9.0, 0.0, 0.0), "bands": {r: mv(9.0, 0.0, 0.0) for r in REGIONS}}
    assert all(c["status"] == "n/a" for c in classify_cells(metric, cell).values())
    assert findings({"s": {metric: cell}}, {"s": {"key": True}}) == []


@pytest.mark.parametrize("metric, cell", [
    ("balance_db", mv(5.0, 0.0, comparable=False)),
    ("balance_db", mv(5.0, None)),
    ("tone_shift_db", mv(-5.0, 0.0, None)),
    ("dry_balance_db", mv(-30.0, None)),
    ("mix_clarity_l2pm", mv(3.0, 0.0)),
])
def test_classify_not_applicable(metric, cell):
    assert classify(metric, cell) == {"status": "n/a", "distance": 0.0, "kind": None, "signed": None}


# --------------------------------------------------------------------------- comparability

def test_not_comparable_reasons(base_run, base_metrics):
    for metric in ("balance_db", "presence_balance_db", "dynamics_spread_db", "sibilance_db",
                   "dry_balance_db"):
        assert base_metrics[metric]["comparable"], metric

    # the original sings only before 5.0 s
    half = V.copy()
    half[round(5.0 * SR):] = 0
    m = measure(base(original_vocal=half), {"name": "late", "start_s": 5.0, "end_s": BODY_S})
    for metric in ORIGINAL_METRICS:
        assert not m[metric]["comparable"] and "20%" in m[metric]["reason"], metric

    m = measure_base(base_run, {**ALL, "original_extra_vocals": True})
    for metric in ("balance_db", "presence_balance_db", "masking_msr", "tail_ratio_db", "tone_shift_db"):
        assert not m[metric]["comparable"] and "original_extra_vocals" in m[metric]["reason"], metric
    assert m["dynamics_spread_db"]["comparable"] and m["sibilance_db"]["comparable"]

    ref = {"exclude": [{"section": "all", "metrics": ["balance_db", "sibilance_db"]}]}
    m = measure_base(base_run, ALL, ref)
    for metric in ("balance_db", "sibilance_db"):
        assert not m[metric]["comparable"] and "excluded" in m[metric]["reason"], metric
    assert m["presence_balance_db"]["comparable"]

    quiet = backing(-24.0)
    bleed = st(V) + quiet * 10 ** (-27 / 20)                         # backing 27 dB down in the vocal stem
    sig = base(cover_backing=quiet, original_backing=quiet, original_vocal=bleed)
    pm = build_phrase_map(sig)
    assert leakage_estimate(sig, pm, ALL, {}) == pytest.approx(-27.0, abs=0.5)
    m = section_metrics(sig, pm, ALL, None, {})
    for metric in ORIGINAL_METRICS:
        assert not m[metric]["comparable"] and "leakage" in m[metric]["reason"], metric
    assert m["dry_balance_db"]["comparable"]

    m = measure_cover(base_run, cover_lead_dry=None)
    for metric in DRY_METRICS:
        assert not m[metric]["comparable"] and "re-render" in m[metric]["reason"], metric
        assert m[metric]["cover"] is None, metric
    assert m["balance_db"]["comparable"]


def test_reverb_tail_after_a_phrase_is_not_leakage():
    quiet = backing(-30.0)
    wet = reverb(V, wet_db=-6.0)
    sig = base(cover_backing=quiet, original_backing=quiet, original_vocal=wet)
    pm = build_phrase_map(sig)
    # the reverb tails in the inactive frames between phrases would read as leakage ...
    ov, ob = _levels_db(sig.original_vocal, SR), _levels_db(sig.original_backing, SR)
    t = np.arange(len(ov)) * 0.05
    gap = ~pm.original_active & (t > STARTS_S[0]) & (t < STARTS_S[-1])
    assert gap.sum() >= 10 and np.median(ov[gap] - ob[gap]) > -30
    # ... but they are within 1.0 s of a phrase, so only the silent intro is used
    estimate = leakage_estimate(sig, pm, ALL, {})
    assert estimate is not None and estimate < -60
    assert section_metrics(sig, pm, ALL, None, {})["balance_db"]["comparable"]


def test_no_original_still_reports_cover_values(base_metrics):
    m = measure(base(original_vocal=None, original_backing=None))
    for metric in ORIGINAL_METRICS:
        assert not m[metric]["comparable"] and m[metric]["reason"] == "no original", metric
    assert m["balance_db"]["cover"] == pytest.approx(base_metrics["balance_db"]["cover"])
    assert m["balance_db"]["original"] is None
    air = m["tone_shift_db"]["bands"]["air"]
    assert air["cover"] == pytest.approx(0.0, abs=1e-6) and air["raw"] is None   # processed minus raw
    assert m["dry_balance_db"]["comparable"]
    assert m["masking_msr"]["original_present_fraction"] is None
    assert findings({"all": m}, {"all": ALL}) == []


@pytest.mark.parametrize("start, end", [(1.8, 2.4), (7.5, 9.0)])   # between phrases; past the body
def test_empty_section_is_null_with_reasons(base_run, start, end):
    m = measure_base(base_run, {"name": "gap", "start_s": start, "end_s": end})
    for metric in METRIC_IDS:
        assert not m[metric]["comparable"] and m[metric]["reason"], metric
    assert m["balance_db"]["cover"] is None
    assert findings({"gap": m}, {"gap": {"key": True}}) == []


def test_mix_clarity_uses_complete_windows_half_inside_the_section(monkeypatch, base_run):
    monkeypatch.setattr(_assess_metrics, "L2PM_WINDOW_S", 2.0)       # 7 s body: windows 0-2, 2-4, 4-6
    sig, pm, _ = base_run
    cache = {}
    whole = section_metrics(sig, pm, ALL, None, cache)["mix_clarity_l2pm"]
    scores = cache["l2pm:cover"]
    assert len(scores) == 4 and scores[3] is None                     # 6-7 s is not a complete window
    assert whole["n"] == sum(s is not None for s in scores[:3]) > 0
    assert whole["cover"] == pytest.approx(float(np.median([s for s in scores[:3] if s is not None])))
    assert whole["original"] is not None and whole["comparable"]
    middle = section_metrics(sig, pm, {**ALL, "start_s": 1.5, "end_s": 4.5}, None,
                             cache)["mix_clarity_l2pm"]
    assert middle["n"] == (scores[1] is not None)                     # only 2-4 s is half inside
    assert classify("mix_clarity_l2pm", whole)["status"] == "n/a"     # a guard, never a finding


def test_clarity_claims_comparable_only_with_a_finite_original_score(monkeypatch, base_run):
    monkeypatch.setattr(_assess_metrics, "L2PM_WINDOW_S", 2.0)       # windows 0-2, 2-4, 4-6
    sig, pm, _ = base_run
    cache = {"l2pm:cover": [1.5, 2.0, 2.5, None], "l2pm:original": [None, None, None, None]}
    clarity = section_metrics(sig, pm, ALL, None, cache)["mix_clarity_l2pm"]
    assert (clarity["cover"], clarity["n"], clarity["original"]) == (2.0, 3, None)   # cover kept
    assert clarity["comparable"] is False and "original" in clarity["reason"]
    cache["l2pm:original"] = [1.0, 1.0, 1.0, None]
    assert section_metrics(sig, pm, ALL, None, cache)["mix_clarity_l2pm"]["comparable"] is True
    bare = base(original_vocal=None, original_backing=None)
    alone = section_metrics(bare, build_phrase_map(bare), ALL, None,
                            {"l2pm:cover": [1.5, 2.0, 2.5, None]})["mix_clarity_l2pm"]
    assert alone["cover"] == 2.0 and alone["original"] is None and alone["n_original"] is None
    assert alone["comparable"] is False and alone["reason"] == "no original"


# --------------------------------------------------------------------------- long lines

def _signals(**parts) -> Signals:
    arrays = {k: st(x) for k, x in parts.items()}
    mix = arrays["cover_vocal"] + arrays["cover_backing"]
    return Signals(sr=SR, body_n=len(mix), cover_mix=mix, report={}, config={},
                   song_dir=Path("."), hashes={}, **arrays)


LINE_BODY_S, LINE_S = 16.0, (2.0, 14.0)


@pytest.fixture(scope="module")
def long_line():
    """One continuous 12 s sung line on both sides (no 300 ms gap anywhere) over a backing."""
    n = round(LINE_BODY_S * SR)
    v = np.zeros(n)
    a, b = round(LINE_S[0] * SR), round(LINE_S[1] * SR)
    v[a:b] = noise(b - a, 100, 16000, 7) * 10 ** (-18 / 20)
    bk = np.column_stack([noise(n, 60, 12000, 60 + ch) * 10 ** (-10 / 20) for ch in (0, 1)])
    sig = _signals(cover_vocal=v, cover_backing=bk, raw_lead=v, cover_lead_dry=v,
                   original_vocal=v, original_backing=bk)
    return sig, build_phrase_map(sig)


def test_a_long_line_is_split_into_pieces_but_its_ends_are_not(long_line):
    sig, pm = long_line
    whole_c, whole_o = find_phrases(pm.cover_active), find_phrases(pm.original_active)
    assert len(whole_c) == len(whole_o) == 1
    assert len(pm.cover_phrases) >= 3 and len(pm.original_phrases) >= 3
    assert pm.cover_phrases == split_long(whole_c) and pm.original_phrases == split_long(whole_o)
    assert pm.cover_ends == cover_phrase_ends(whole_c)
    assert pm.original_ends == valid_original_ends(sig.original_vocal, SR, whole_o)
    inner = {p.end_s for p in pm.cover_phrases[:-1] + pm.original_phrases[:-1]}
    assert not inner & set(pm.cover_ends + pm.original_ends)          # a piece boundary is no end


def test_a_section_with_one_long_line_on_both_sides_is_comparable(long_line):
    sig, pm = long_line
    assert len(pair_phrases(pm.cover_phrases, pm.original_phrases, 0.0, LINE_BODY_S)) >= 3
    m = section_metrics(sig, pm, {"name": "line", "start_s": 0.0, "end_s": LINE_BODY_S, "key": True},
                        None, {})
    assert m["balance_db"]["comparable"], m["balance_db"]["reason"]


def test_the_split_leaves_each_section_s_cover_frames_unchanged(long_line):
    _, pm = long_line
    whole = find_phrases(pm.cover_active)
    n = len(pm.cover_active)
    for start, end in ((0.0, LINE_BODY_S), (3.3, 9.7), (5.0, 5.6)):
        assert np.array_equal(_frame_mask(pm.cover_active, split_long(whole), start, end, n),
                              _frame_mask(pm.cover_active, whole, start, end, n)), (start, end)


def test_split_records_the_parent_phrase_of_each_piece():
    short, long_, exact = Phrase(0.0, 1.0), Phrase(2.0, 12.0), Phrase(13.0, 17.0)
    pieces, parents = split_long_parents([short, long_, exact])
    assert pieces == split_long([short, long_, exact])
    assert parents == [0, 1, 1, 1, 2]
    assert split_long_parents([]) == ([], [])
    # the whole phrases behind chosen pieces: each once, in order, from first start to last end
    assert parent_phrases(pieces, parents, [pieces[3], pieces[2]]) == [long_]
    assert parent_phrases(pieces, parents, [pieces[4], pieces[1], pieces[0]]) == [short, long_, exact]
    assert parent_phrases(pieces, parents, []) == []


def test_phrase_map_keeps_the_original_parents(long_line):
    sig, pm = long_line
    whole = find_phrases(pm.original_active)
    assert (pm.original_phrases, pm.original_parents) == split_long_parents(whole)
    with pytest.raises(ValueError, match="original_parents"):
        PhraseMap(pm.cover_active, pm.original_active, pm.cover_phrases, pm.original_phrases,
                  pm.cover_ends, pm.original_ends, pm.original_parents[:-1])


SPLIT_BODY_S = 20.0


@pytest.fixture(scope="module")
def unequal_split():
    """Cover sings 2-14 s; the original 2-17 s (rising -24 -> -4 dB) and an unrelated 18-19 s line.

    Both long lines split into four pieces of different lengths, so one-to-one pairing leaves
    the original's last piece (about 13.3-17 s) unpaired although its phrase is paired.
    """
    n = round(SPLIT_BODY_S * SR)
    t = np.arange(n) / SR
    cover = noise(n, 100, 16000, 11) * np.where((t >= 2.0) & (t < 14.0), 10 ** (-18 / 20), 0.0)
    orig = noise(n, 100, 16000, 12) * np.select(
        [(t >= 2.0) & (t < 17.0), (t >= 18.0) & (t < 19.0)],
        [10 ** ((-24 + 20 * (t - 2.0) / 15) / 20), 10 ** (-6 / 20)], 0.0)
    bk = np.column_stack([noise(n, 60, 12000, 80 + ch) * 10 ** (-10 / 20) for ch in (0, 1)])
    sig = _signals(cover_vocal=cover, cover_backing=bk, raw_lead=cover, cover_lead_dry=cover,
                   original_vocal=orig, original_backing=bk)
    return sig, build_phrase_map(sig)


def test_original_frames_come_from_whole_parent_phrases(unequal_split):
    sig, pm = unequal_split
    whole = find_phrases(pm.original_active)
    assert len(whole) == 2 and pm.original_parents == [0, 0, 0, 0, 1]
    section = {"name": "s", "start_s": 0.0, "end_s": SPLIT_BODY_S, "key": True}
    pairs = pair_phrases(pm.cover_phrases, pm.original_phrases, 0.0, SPLIT_BODY_S)
    paired = [o for _, o in pairs]
    assert len(pairs) == 3 and pm.original_phrases[3] not in paired       # unequal split counts
    cache = {}
    m = section_metrics(sig, pm, section, None, cache)
    n = len(cache["level:original_vocal"])
    pieces_only = _frame_mask(pm.original_active, paired, 0.0, SPLIT_BODY_S, n)
    parents = _frame_mask(pm.original_active, [whole[0]], 0.0, SPLIT_BODY_S, n)
    centres = np.arange(n) * HOP_S + 0.05
    assert parents.sum() > pieces_only.sum() + 50                         # 13.3-17 s now included
    assert not parents[(centres >= 17.5)].any()                           # the unrelated line is not
    assert m["balance_db"]["n_original"] == parents.sum()
    ov, ob = cache["level:original_vocal"], cache["level:original_backing"]
    assert m["balance_db"]["original"] == pytest.approx(float(np.median(ov[parents] - ob[parents])))
    assert m["balance_db"]["original"] > float(np.median(ov[pieces_only] - ob[pieces_only])) + 1
    assert m["balance_db"]["comparable"], m["balance_db"]["reason"]
    # a later section pairs only the third piece; its phrase's frames up to the section end count
    late = section_metrics(sig, pm, {**section, "start_s": 12.0, "end_s": 17.5}, None, cache)
    in_late = (centres >= 12.0) & (centres < 17.5)
    assert late["balance_db"]["n_original"] == (parents & in_late).sum()
    assert (parents & in_late & (centres >= 13.5)).sum() > 50


def test_leakage_needs_two_seconds_of_the_section_s_own_frames():
    """Bleed 20 dB down in 8.5-12.5 s and 40 dB down elsewhere; the original sings only in 0-1 s."""
    seconds = 20.0
    n = round(seconds * SR)
    bk = np.column_stack([noise(n, 60, 12000, 70 + ch) * 10 ** (-20 / 20) for ch in (0, 1)])
    t = np.arange(n) / SR
    ov = bk * np.where((t >= 8.5) & (t < 12.5), 10 ** (-20 / 20), 10 ** (-40 / 20))[:, None]
    sig = _signals(cover_vocal=ov, cover_backing=bk, raw_lead=ov, cover_lead_dry=ov,
                   original_vocal=ov, original_backing=bk)
    act = np.zeros(round(seconds / HOP_S) - 1, bool)
    act[:20] = True                                   # frames starting at >= 2.05 s are eligible
    pm = PhraseMap(act, act, [], [], [], [], [])
    assert LEAKAGE_MIN_FRAMES == 40

    def leak(start, end):                             # bounds between frame centres (k * 0.05 s)
        return leakage_estimate(sig, pm, {"name": "s", "start_s": start, "end_s": end}, {})

    assert leak(9.975, 10.975) == pytest.approx(-40.0, abs=1.0)      # 20 own frames: whole body
    assert leak(9.475, 11.425) == pytest.approx(-40.0, abs=1.0)      # 39: still the whole body
    assert leak(9.475, 11.475) == pytest.approx(-20.0, abs=1.0)      # 40: the section's own


# --------------------------------------------------------------------------- frame selection

def test_each_section_uses_its_own_phrase_frames(base_run):
    first = measure_base(base_run, {**ALL, "start_s": 0.5, "end_s": 2.0})["balance_db"]   # -26 dB phrase
    third = measure_base(base_run, {**ALL, "start_s": 3.8, "end_s": 5.2})["balance_db"]   # -14 dB phrase
    assert 10 <= first["n"] <= 15 and third["n"] == first["n"]
    assert third["cover"] - first["cover"] == pytest.approx(12.0, abs=0.5)
    assert third["original"] - first["original"] == pytest.approx(12.0, abs=0.5)


def test_unpaired_original_phrases_are_left_out(base_metrics):
    extra = V.copy()
    a, b = round(0.1 * SR), round(0.5 * SR)
    extra[a:b] = noise(b - a, 100, 16000, 99) * 10 ** (-6 / 20)   # a loud original-only ad-lib
    sig = base(original_vocal=extra)
    pm = build_phrase_map(sig)
    assert len(pm.original_phrases) == 5 and len(pm.cover_phrases) == 4
    m = section_metrics(sig, pm, ALL, None, {})
    for metric in ("balance_db", "dynamics_spread_db", "sibilance_db"):
        assert m[metric]["n_original"] == base_metrics[metric]["n_original"], metric
        assert m[metric]["original"] == pytest.approx(base_metrics[metric]["original"], abs=1e-6), metric


def test_tail_uses_only_the_ends_inside_the_section(base_run):
    blocks = np.full(200, 1e-2)
    blocks[43:49] = 1e-4                                              # 2.15-2.45 s, after the end at 2.0 s
    assert _tail(blocks, [1.0, 2.0, 3.0], 1.5, 3.0) == [pytest.approx(-20.0, abs=1e-9)]
    first_half = measure_base(base_run, {**ALL, "end_s": 3.5})["tail_ratio_db"]
    assert first_half["n"] == 2 and "cover 2" in first_half["reason"]   # ends 1.65 and 3.25


def test_model2_frames_map_to_the_nearest_activity_cell():
    mask = np.zeros(20, bool)
    mask[10] = True                                                   # centre 0.55 s, cell 0.525-0.575 s
    assert np.flatnonzero(_psycho_select(mask, 100)).tolist() == [40, 41, 42, 43]
    mask[0] = True                                                    # centre 0.05 s, cell 0.025-0.075 s
    assert np.flatnonzero(_psycho_select(mask, 100)).tolist() == [2, 3, 4, 40, 41, 42, 43]
    # frames past the last cell (centre >= 1.025 s) are never selected and never index out of range
    assert np.flatnonzero(_psycho_select(np.ones(20, bool), 100)).tolist() == list(range(2, 78))


def test_masking_records_the_fraction_of_bands_that_can_be_scored(base_run):
    sig, pm, cache = base_run
    m = measure_base(base_run)["masking_msr"]
    vocal = cache["cover_vocal"]
    mask = _frame_mask(pm.cover_active, pm.cover_phrases, 0.0, BODY_S, len(cache["level:cover_vocal"]))
    sel = _psycho_select(mask, len(vocal.e))
    assert m["cover_present_fraction"] == pytest.approx(float(np.mean(vocal.e[sel] > vocal.qthr)))
    assert 0 < m["cover_present_fraction"] < 1                         # nothing above 16 kHz to score
    assert m["original_present_fraction"] == pytest.approx(m["cover_present_fraction"])
    quiet = measure_cover(base_run, cover_vocal=V * 10 ** (-20 / 20))["masking_msr"]
    assert quiet["cover_present_fraction"] < m["cover_present_fraction"]
    empty = section_metrics(sig, pm, {**ALL, "start_s": 1.8, "end_s": 2.4}, None, cache)["masking_msr"]
    assert empty["cover_present_fraction"] is None and empty["original_present_fraction"] is None


def test_shared_k_weighting_matches_one_float64_pass_across_pieces():
    rng = np.random.default_rng(4)
    t = np.arange(45 * SR) / SR                                       # pieces 0-20, 20-40, 40-45 s
    env = np.select([t < 10, t < 18, t < 30], [0.3, 0.0, 0.003], default=0.03 * (1 + np.sin(t)))
    x = (rng.standard_normal((len(t), 2)) * env[:, None]).astype(np.float32)
    y = _k_weighted(x.astype(np.float64), SR)                         # pyloudnorm, whole signal at once
    power = np.lib.stride_tricks.sliding_window_view(np.square(y).sum(axis=1), 4800)[::2400].mean(axis=1)
    expected = -0.691 + 10 * np.log10(power + 1e-20)
    got = _levels_db(x, SR)
    assert got.shape == expected.shape
    assert np.max(np.abs(got - expected)) < 1e-4


# --------------------------------------------------------------------------- memory

SIGNAL_NAMES = ("cover_vocal", "cover_backing", "cover_mix", "raw_lead", "cover_lead_dry",
                "original_vocal", "original_backing")


def test_precompute_releases_every_signal_and_keeps_the_metrics(monkeypatch, base_run):
    from _assess_metrics import precompute
    monkeypatch.setattr(_assess_metrics, "L2PM_WINDOW_S", 2.0)       # complete windows in 7 s
    sig, pm, _ = base_run
    sections = (ALL, {**ALL, "start_s": 1.5, "end_s": 4.5})
    lazy_cache = {}
    lazy = [section_metrics(sig, pm, s, None, lazy_cache) for s in sections]
    lazy_leak = leakage_estimate(sig, pm, ALL, lazy_cache)
    fresh, cache = base(), {}
    precompute(fresh, cache)
    for name in SIGNAL_NAMES:
        released = getattr(fresh, name)
        assert released is not None, name                             # "present" checks still hold
        with pytest.raises(RuntimeError, match=name):
            np.asarray(released)
    assert [section_metrics(fresh, pm, s, None, cache) for s in sections] == lazy
    assert leakage_estimate(fresh, pm, ALL, cache) == lazy_leak
    assert cache["l2pm:cover"] == lazy_cache["l2pm:cover"]


def test_precompute_keeps_missing_signals_missing():
    from _assess_metrics import precompute
    sig, cache = base(cover_lead_dry=None, original_vocal=None, original_backing=None), {}
    precompute(sig, cache)
    assert sig.cover_lead_dry is None and sig.original_vocal is None and sig.original_backing is None
    m = section_metrics(sig, build_phrase_map(base(original_vocal=None, original_backing=None)), ALL,
                        None, cache)
    assert "no dry lead stem" in m["dynamics_spread_db"]["reason"]
    assert m["balance_db"]["original"] is None and m["balance_db"]["cover"] is not None


# --------------------------------------------------------------------------- findings

def test_findings_rank_by_distance_over_delta_min_with_key_first(v1_table):
    tone = {**mv(None, None), "bands": {r: mv(0.0, 0.0, 0.0) for r in REGIONS}}
    tone["bands"]["air"] = mv(5.25, 0.0, 0.0)                         # distance 2.25 -> score 1.5
    sections = {
        "verse": {
            "balance_db": mv(3.0, 0.0),                               # 1.5 / 0.7
            "presence_balance_db": mv(-6.0, 0.0),                     # 3.0 / 1.5 = 2.0
            "dynamics_spread_db": mv(2.0, 12.0, 12.0),                # 7.0 / 1.5
            "masking_msr": mv(5.0, 0.0, cover_p90=9.0, original_p90=0.0),   # Δmin None
            "dry_balance_db": mv(-20.0, None),                        # guard
            "sibilance_db": mv(0.0, 0.0, 0.0),                        # within
        },
        "chorus": {
            "balance_db": mv(3.0, 0.0),                               # ties verse; key first
            "tail_ratio_db": mv(-30.0, 0.0, comparable=False),
            "sibilance_db": mv(-5.25, 0.0, 0.0),                      # 2.25 / 1.5 = 1.5, key
        },
        "bridge": {
            "balance_db": mv(2.55, 0.0),                              # 1.05 / 0.7 = 1.5
            "tone_shift_db": tone,                                    # 1.5, after balance
        },
    }
    meta = {"verse": {"key": False}, "chorus": {"key": True}, "bridge": {"key": False}}
    out = findings(sections, meta)
    assert [f["target"] for f in out] == [
        "dynamics_spread_db/verse", "balance_db/chorus", "balance_db/verse",
        "presence_balance_db/verse", "sibilance_db/chorus", "balance_db/bridge",
        "tone_shift_db/bridge/air"]
    first = out[0]
    assert first["score"] == pytest.approx(7.0 / 1.5)
    assert (first["metric"], first["section"], first["kind"]) == ("dynamics_spread_db", "verse", "over_processed")
    assert (first["cover"], first["original"], first["raw"]) == (2.0, 12.0, 12.0)
    assert first["levers"] == ["vocal.compressor"]
    assert out[1]["levers"] == ["vocal.automation", "vocal.gain_db", "vocal.rider"]
    assert out[1]["band"] is None and out[1]["statistic"] is None
    last = out[-1]
    assert (last["band"], last["cover"], last["raw"], last["original"]) == ("air", 5.25, 0.0, 0.0)
    assert last["levers"] == ["vocal.eq", "vocal.highpass_hz"]
