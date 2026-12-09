# cover_assess (measurement ear) and autonomous loop Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure every cover_mix render against the original song's separated stems (clarity/balance, tone, depth, over-processing), turn the gaps into ranked findings, let `cover_compare.py` pick a provisional leader between two renders, and document an autonomous render→measure→change loop.

**Architecture:**
- Three private modules do the DSP:
  - `_psycho2.py`: MPEG-1 Model II, Layer II style.
  - `_l2pm.py`: Driedger split plus L2PM mix clarity.
  - `_assess_signals.py` / `_assess_phrases.py`: reference file, timeline, signals, activity and phrase maps, cache.
- `_assess_metrics.py` computes the per-section metrics, comparability, direction rules and findings.
- `cover_assess.py` is the CLI and orchestrator. It writes `assessment.json` and `.txt` into the run folder.
- `cover_compare.py` gains the verdict.
- `cover_mix.py` changes only in what it writes: `stems/lead.wav` for every run, and `song_duration_s` in the report.

**Tech Stack:** Python 3.11+, numpy, scipy, soundfile, pyloudnorm, librosa (all already required). pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-12-07-cover-assess-design.md` (approved 2026-12-07). Section numbers below (§) refer to it.

## Global Constraints

**Environment**
- Interpreter: `C:\dev\cma\Scripts\python.exe`. Always set `PYTHONUTF8=1`.
- Work in a git worktree on branch `feat/cover-assess`. Another session works in the main checkout.
- Never add `covers/` to git. It holds the user's audio.
- No new dependencies.
- Commits only when the user asks. There are no commit steps below.

**Compatibility**
- Single-vocal renders: `mix.wav`, `vocal_post_fader.wav` and `backing_post_fader.wav` stay sample-identical to the base commit for the same inputs.
- `cover_mix_report/1` stays the report schema; fields are only added.

**Signal handling**
- Model II analyses run at 44100 Hz mono ((L+R)/2). Other metrics run at 48000 Hz. Bands go no higher than 20 kHz.
- Pair levels: one common gain per vocal/backing pair, so that the pair's sum over the main body is −23 LUFS. L2PM input is normalized to −23 LUFS.
- Activity: K-weighted 100 ms frames with a 50 ms hop. A frame is active when its level ≥ max(−70, p95 − 30 dB), the same rule as `cover_masking.masking_map`.
- Phrases split at ≥ 300 ms of inactivity.
- Main body: 0 to min(`song_duration_s`, original length). Tails are never judged.

**Judgement values**
- Initial (Δmin, tol) in dB:

  | Metric | Δmin | tol |
  |---|---|---|
  | `balance_db` | 0.7 | 1.5 |
  | `presence_balance_db`, `tone_shift_db`, `tail_ratio_db`, `dynamics_spread_db`, `sibilance_db` | 1.5 | 3.0 |
  | `masking_msr`, `mix_clarity_l2pm` | `None` until Task 9 (report-only) | `None` |

- Cumulative limits against the baseline: dry-lead balance may not drop ≥ 1.5 dB, duck mean cut may not rise ≥ 1.5 dB, limiter max reduction may not rise ≥ 1.0 dB.
- Section automation: |gain| ≤ 3 dB per section, every point within ±6 dB, ramp 0.3 s (centred on each boundary).

**Outputs and errors**
- Every verdict and assessment says `"decision": "pending"` and `"listening_review": "pending"` (or the status line "measurements only; listening pending"). Never write "approved".
- Validation errors are `ValueError` naming the path (e.g. `sections[1].end_s: ...`). Files are read and written as UTF-8, and paths may contain non-ASCII characters (`신호등`).

**Commands**
- Full suite: `PYTHONUTF8=1 C:/dev/cma/Scripts/python.exe -m pytest tests/ -q -p no:cacheprovider` (about 8 min).
- Lint: `... -m ruff check tools tests`.

## Review Focus

1. Original stems at 44.1 kHz that are shorter than the render: compare on the common body without crashing (test in Task 4).
2. A section where nobody sings, or that lies past the main body: every metric `null` with a reason, no finding, no crash (test in Task 7).
3. A run rendered before Task 1 (no `stems/lead.wav`): the dry-lead metrics are "not comparable: re-render", and the other metrics are still computed (tests in Tasks 4 and 7).
4. A song folder moved after rendering (stale `config_source`): inputs are relinked and checked by hash, or a `ValueError` names the missing or changed file (test in Task 4).
5. A candidate with sends off against a leader with sends on (different output lengths): both assessments have the same body length, and the tail cannot affect the verdict (test in Task 7).

---

### Task 1: cover_mix writes the dry lead stem for every run

**Files:**
- Modify: `tools/cover_mix.py` (`render()` stems block near line 812; report gains `song_duration_s`)
- Modify: `CLAUDE.md` (cover_mix row and output structure: "stems/lead.wav always; other groups' stems with two or more groups")
- Test: `tests/test_cover_vocals.py`

**Interfaces:**
- Produces: `run_dir/stems/lead.wav` (float32, same frame count as `vocal_post_fader.wav`, dry lead post-fader incl. rider and automation, no sends), and `report["song_duration_s"]` (float, `round(n / sr, 3)`, excluding the send tail).

- [ ] **Step 1: Replace `test_legacy_run_writes_no_stem_folder` with failing tests**

```python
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
```

- [ ] **Step 2:** Run `pytest tests/test_cover_vocals.py -k "lead_stem or song_duration" -q`. Expected: 2 FAIL.
- [ ] **Step 3:** In `render()`, always build `stems = {"lead": np.pad(lead, ((0, tail), (0, 0))).astype(np.float32), **stems}`. Add `report["song_duration_s"] = round(n / sr, 3)`. `run()` already writes whatever `group_stems` holds.
- [ ] **Step 4:** Run the two tests, then `tests/test_cover_vocals.py tests/test_cover_mix.py tests/test_doc_drift.py`. Expected: PASS.
- [ ] **Step 5: Sample identity against the base commit.**
  - In a scratch folder, write inputs with `test_cover_mix.write_inputs` and `write_config` (defaults, with sends on).
  - Render once with the main checkout's `tools/cover_mix.py` and once with the worktree's, each into its own `--output-dir`.
  - Compare sha256 of `mix.wav`, `vocal_post_fader.wav` and `backing_post_fader.wav`. Expected: all three equal.

---

### Task 2: `_psycho2.py`, MPEG-1 Psychoacoustic Model II (Layer II)

**Files:**
- Create: `tools/_psycho2.py`
- Test: `tests/test_psycho2.py`

**Interfaces:**
- Produces:
  - `PSYCHO_SR = 44100`, `FFT_N = 1024`, `HOP = 576`, `N_BANDS = 32`
  - `@dataclass(frozen=True) class Psycho2: e: np.ndarray  # (frames, 32) band energy; mt: np.ndarray  # (frames, 32) masking threshold; qthr: np.ndarray  # (32,) threshold in quiet, same scale`
  - `def analyze(x: np.ndarray, sr: int = PSYCHO_SR) -> Psycho2`: mono float, full scale ±1. Frame t is `x[t*HOP : t*HOP+FFT_N]`, zero-padded at the end. There are `ceil(len(x)/HOP)` frames. Raises `ValueError` if `sr != 44100`.
  - `def cross_masking(e_target: np.ndarray, mt_masker: np.ndarray, qthr: np.ndarray, tmax_db: float = 20.0) -> np.ndarray`: shape (frames,). Sum over bands where `e_target > qthr` (target present) and `mt_masker > e_target` of `10*log10(mt_masker/e_target)/tmax_db`. A frame with no present band gives `nan`.

Port from `oxideav-mp2` (MIT, Rust, Layer II Model 2) at a pinned version.
- Put the version and the MIT notice in the module docstring.
- Do not copy TwoLAME code (LGPL).
- Per §5-1:
  - Keep the predicted-spectrum state of the previous two frames.
  - Use the Model II spreading, the tonality from unpredictability, and the 44.1 kHz partition and threshold-in-quiet tables.
  - Aggregate to the 32 output bands the way the ported implementation does (low bands: minimum of the per-line thresholds times the line count; high bands: sum).
  - Record the hop and scaling in the docstring.

- [ ] **Step 1: Write failing tests**

```python
def test_silence_gives_the_threshold_in_quiet():
    p = analyze(np.zeros(44100))
    assert p.e.shape == p.mt.shape == (77, 32)                   # ceil(44100/576)
    np.testing.assert_allclose(p.mt, np.broadcast_to(p.qthr, p.mt.shape))

def test_rejects_other_rates():
    with pytest.raises(ValueError, match="44100"):
        analyze(np.zeros(48000), sr=48000)

def test_tone_masks_its_neighbour_band_far_more_than_a_distant_band():
    p = analyze(0.1 * np.sin(2 * np.pi * 1000 * np.arange(44100) / 44100))
    near, far = p.mt[5:, 2].mean(), p.mt[5:, 12].mean()          # bands 1378-2067 Hz vs 8269-8958 Hz
    assert 10 * np.log10(near / far) > 20

def test_noise_masks_more_than_a_tone_of_equal_energy():
    tone = 0.1 * np.sin(2 * np.pi * 1000 * np.arange(44100) / 44100)
    noise = band_limited_noise(700, 1300, rms=np.sqrt(np.mean(tone ** 2)))   # helper in the test file
    assert analyze(noise).mt[5:, 1].mean() > analyze(tone).mt[5:, 1].mean()

def test_cross_masking_counts_only_present_masked_bands():
    q = np.array([1e-6, 1e-6, 1e-6])
    e = np.array([[1.0, 1e-9, 1.0]]); mt = np.array([[10.0, 10.0, 0.1]])
    assert cross_masking(e, mt, q)[0] == pytest.approx(0.5)      # 10*log10(10)/20, band 0 only
    assert np.isnan(cross_masking(np.full((1, 3), 1e-9), mt, q)[0])
```

- [ ] **Step 2:** Run `pytest tests/test_psycho2.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3:** Implement `analyze` and `cross_masking` as above.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5: Reference check.**
  - If `cargo` is available: build the pinned `oxideav-mp2` and dump the per-frame E/MT for four fixtures (silence, 1 kHz tone, 700–1300 Hz noise, click train) to `tests/data/psycho2_reference.npz`. Add `test_matches_reference_implementation`, requiring |10·log10(ours/ref)| < 0.1 dB in every band of every frame after the first two.
  - Otherwise, write in the module docstring and in Task 10's knowledge.md entry that Model II is verified by property tests only.

---

### Task 3: `_l2pm.py`, Driedger split and L2PM mix clarity

**Files:**
- Create: `tools/_l2pm.py`
- Test: `tests/test_l2pm.py`

**Interfaces:**
- Consumes: `_psycho2.analyze`, `cross_masking`.
- Produces:
  - `def driedger_split(x: np.ndarray, sr: int = 44100) -> tuple[np.ndarray, np.ndarray]`: returns `(tss, residual)`, mono, same length as `x`.
    - STFT: 2048-point Hann window, hop 1024. Median filter length 17 (along time for H, along frequency for P).
    - Binary masks: `M_H = H/(P+1e-10) > 1.0`, `M_P = P/(H+1e-10) >= 1.75`, `M_R = ~(M_H | M_P)`.
    - `tss = istft((M_H | M_P) * X)`, `residual = istft(M_R * X)`.
  - `def l2pm_scores(x: np.ndarray, sr: int = 44100, window_s: float = 10.0) -> list[float | None]`: one value per back-to-back window from 0. `x` must already be normalized to −23 LUFS.
    - Per window: `M_TSS = cross_masking(e_tss, mt_res, qthr)` and `M_R = cross_masking(e_res, mt_tss, qthr)`.
    - Score: `10*log10(nanpercentile(M_TSS,5) / nanpercentile(M_R,95))`. Larger means less clear.
    - `None` for a window shorter than `window_s`, for a percentile that is 0, or for all-nan frames.

- [ ] **Step 1: Write failing tests**

```python
def test_split_parts_add_back_to_the_input():
    x = tones_and_clicks(10.0)                                   # helper: 220/440 Hz tones + click train
    tss, res = driedger_split(x)
    np.testing.assert_allclose((tss + res)[4096:-4096], x[4096:-4096], atol=1e-6)

def test_sustained_tone_is_tss():
    x = 0.1 * np.sin(2 * np.pi * 440 * np.arange(441000) / 44100)
    tss, _ = driedger_split(x)
    assert np.sum(tss ** 2) / np.sum(x ** 2) > 0.95

def test_white_noise_splits_roughly_evenly():
    tss, res = driedger_split(np.random.default_rng(0).standard_normal(441000) * 0.05)
    frac = np.sum(res ** 2) / (np.sum(res ** 2) + np.sum(tss ** 2))
    assert 0.2 < frac < 0.8

def test_adding_pink_noise_raises_the_score():
    clean = normalize_lufs(tones_and_clicks(10.0), -23)
    noisy = normalize_lufs(clean + pink(10.0, dbfs=-24), -23)
    assert l2pm_scores(noisy)[0] > l2pm_scores(clean)[0]

def test_a_short_last_window_is_none():
    assert l2pm_scores(normalize_lufs(tones_and_clicks(15.0), -23))[1] is None
```

Helpers `tones_and_clicks(seconds)`, `pink(seconds, dbfs)` and `normalize_lufs(x, target)` (pyloudnorm at 44100) live in the test file.

- [ ] **Step 2:** Run `pytest tests/test_l2pm.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement both functions with `scipy.signal.stft`/`istft` (2048-point, noverlap 1024) and `scipy.ndimage.median_filter`.
- [ ] **Step 4:** Run the tests. Expected: PASS.

---

### Task 4: `_assess_signals.py`, reference file, timeline and signals

**Files:**
- Create: `tools/_assess_signals.py`
- Test: `tests/test_cover_assess.py` (new; shared fixtures at the top)

**Interfaces:**
- Consumes: `cover_mix.vocal_plan`, `cover_mix._group_bus`, `cover_masking._as_mix_stereo`.
- Produces:
  - `METRIC_IDS = ("balance_db", "masking_msr", "presence_balance_db", "mix_clarity_l2pm", "tone_shift_db", "tail_ratio_db", "dynamics_spread_db", "sibilance_db", "dry_balance_db")`
  - `def load_assess(path: Path) -> dict`: validates §1. Returns a dict with defaults filled in: `original_delay_ms=0`, `sections=[]`, `exclude=[]`, `locked_settings=[]`, `key=False`, `original_extra_vocals=False`.
    - Section names match `^[a-z0-9_-]{1,32}$`, are unique, and have 0 ≤ start < end with no overlap.
    - `original_delay_ms` lies in −2000..2000.
    - `exclude[].section` must name a section; `exclude[].metrics` must come from `METRIC_IDS`.
    - Unknown keys and duplicate JSON keys raise `ValueError`.
  - `@dataclass class Signals`:
    - `sr: int` (48000), `body_n: int`
    - float32 (n, 2) arrays cropped to `body_n`: `cover_vocal`, `cover_backing`, `cover_mix`, `raw_lead`; `cover_lead_dry: np.ndarray | None`; `original_vocal`, `original_backing: np.ndarray | None`
    - `report: dict`, `config: dict`, `song_dir: Path`, `hashes: dict[str, str]`, `notes: list[str]`
  - `def load_signals(run_dir: Path, ref: dict | None, ref_path: Path | None) -> Signals`
    - `song_dir` is the parent of `report["config_source"]` if that file exists; otherwise the parent of `ref_path`; otherwise `run_dir.parent.parent`.
    - Lead inputs are verified against the sha256 in `report["inputs"]` (`vocal` or `vocals[name]`). A mismatch raises `ValueError` naming the file.
    - `raw_lead` is `_group_bus("lead", ...)` at the run's sample rate. Do not re-apply offsets to the render stems.
    - Originals are resampled to 48 kHz and shifted **earlier** by `original_delay_ms` (`place(x, -round(ms*sr/1000))`). A mono original becomes stereo. `original_backing` defaults to the cover's `inputs.backing` file (raw, untrimmed).
    - `body_n = min(round(report.get("song_duration_s", delivery minimum)*sr), original length)`.
    - A missing `stems/lead.wav` gives `None` plus the note `"no stems/lead.wav (run predates it); re-render for dry-lead metrics"`.
    - File hashes are read in 1 MiB chunks.
  - `def common_gain_pair(vocal: np.ndarray, backing: np.ndarray, sr: int, target_lufs: float = -23.0) -> tuple[np.ndarray, np.ndarray]`
  - `def to_psycho_mono(x: np.ndarray, sr: int) -> np.ndarray`: (L+R)/2, resampled to 44100.

- [ ] **Step 1: Write failing tests**
  - Fixture `song(tmp_path)`:
    - Inputs from `write_inputs`, rendered with `run(write_config(...))`.
    - `assess.json` with `original_vocal: "vocal.wav"`, `original_backing: "mr.wav"` and one section `{"name": "all", "start_s": 0, "end_s": 8}`.
  - `test_load_assess_fills_defaults`: the spec §1 example JSON loads with the defaults above.
  - `test_load_assess_rejects`: parametrized over unknown key, duplicate key, overlapping sections, `end_s <= start_s`, bad name, unknown exclude section, unknown metric, `original_delay_ms: 2500`. Each case gives `ValueError` matching the offending path.
  - `test_original_delay_moves_the_original_earlier`:
    - 48 kHz original with an impulse at 1.100 s and `original_delay_ms=100` → `argmax == 48000`.
    - With `-100` → `argmax == 57600`.
  - `test_render_stems_are_not_shifted_again`: config with `inputs.vocal_offset_ms=-200`. The cross-correlation peak between `raw_lead` and `cover_lead_dry` is at lag 0 (±1 sample).
  - `test_original_at_44k_and_shorter_uses_the_common_body` (Review Focus 1): original written at 44.1 kHz, 1 s shorter → `body_n == round(7.0 * 48000)`.
  - `test_run_without_lead_stem_is_noted` (Review Focus 3): delete `stems/lead.wav` → `cover_lead_dry is None` and the note is present.
  - `test_moved_song_folder_relinks_by_hash` (Review Focus 4): copy the song folder and delete the original.
    - `load_signals` on the copy works.
    - After overwriting the copied `vocal.wav`, it raises `ValueError` naming `vocal.wav`.
- [ ] **Step 2:** Run `pytest tests/test_cover_assess.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement `_assess_signals.py` per the interfaces.
- [ ] **Step 4:** Run the tests. Expected: PASS.

---

### Task 5: `_assess_phrases.py`, activity, phrases, pairing and cache

**Files:**
- Create: `tools/_assess_phrases.py`
- Test: `tests/test_cover_assess.py`

**Interfaces:**
- Consumes: `cover_masking._k_weighted`, `_frame_levels_db`; `Signals`.
- Produces:
  - `FRAME_S = 0.1`, `HOP_S = 0.05`, `ALGO_VERSION = "cover_assess/1"`
  - `def active_frames(x: np.ndarray, sr: int) -> np.ndarray`: bool, the cover_masking rule.
  - `@dataclass(frozen=True) class Phrase: start_s: float; end_s: float`
  - `def find_phrases(active: np.ndarray, min_gap_s: float = 0.3, min_len_s: float = 0.3) -> list[Phrase]`
  - `def pair_phrases(cover: list[Phrase], original: list[Phrase], start_s: float, end_s: float) -> list[tuple[Phrase, Phrase]]`: one-to-one, greedy by largest overlap; only phrases overlapping the section; overlap must be > 0.
  - `def cover_phrase_ends(phrases: list[Phrase], guard_s: float = 0.6) -> list[float]`: phrase ends whose next phrase starts ≥ end + `guard_s`.
  - `def valid_original_ends(x: np.ndarray, sr: int, phrases: list[Phrase], guard_s: float = 0.6) -> list[float]`. An end t is valid when all of these hold:
    - the next phrase starts ≥ t + 0.6;
    - no 100 ms frame in [t+0.1, t+0.6] is > 3 dB above the previous frame;
    - the level stays above (10th percentile of all frames + 3 dB) until t+0.45.
  - `@dataclass class PhraseMap: cover_active, original_active: np.ndarray | None; cover_phrases, original_phrases: list[Phrase]; cover_ends, original_ends: list[float]`
  - `def build_phrase_map(sig: Signals) -> PhraseMap`: the cover side comes from `sig.raw_lead`, the original side from `sig.original_vocal`.
  - `def cache_key(*parts: str) -> str`: sha256 of the parts joined with `\n`.
  - `def cache_get(cache_dir: Path, key: str) -> dict | None` and `def cache_put(cache_dir: Path, key: str, payload: dict) -> None`: JSON, with arrays stored as lists.

- [ ] **Step 1: Write failing tests**
  - `test_phrases_split_at_300_ms_gaps`: active mask with gaps of 0.25 s and 0.35 s → 2 phrases.
  - `test_pairing_takes_the_largest_overlap_one_to_one`
  - `test_original_end_followed_by_a_word_within_600_ms_is_rejected`
  - `test_original_end_with_an_echo_bump_is_rejected`
  - `test_cache_round_trip_and_key_changes_with_delay`: `cache_key(..., "100") != cache_key(..., "0")`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement per the interfaces.
- [ ] **Step 4:** Run. Expected: PASS.

---

### Task 6: `_assess_metrics.py`, metrics, comparability, direction rules and findings

**Files:**
- Create: `tools/_assess_metrics.py`
- Test: `tests/test_assess_metrics.py` (synthetic `Signals`/`PhraseMap` built directly; no rendering)

**Interfaces:**
- Consumes: Tasks 2–5.
- Produces:
  - `REGIONS = {"body": (100, 400), "mid": (400, 2000), "presence": (2000, 5000), "air": (5000, 16000)}`, `PRESENCE = (2000, 5000)`, `SIBILANCE = ((5000, 9000), (1000, 4000))`
  - `TOLERANCES: dict[str, tuple[float | None, float | None]]` (Δmin, tol) and `TOLERANCES_VERSION = 1`, values as in Global Constraints.
  - `DIRECTIONS`:

    | Metric | Direction |
    |---|---|
    | `balance_db`, `tail_ratio_db` | `"two_sided"` |
    | `masking_msr` | `"not_above"` |
    | `presence_balance_db` | `"not_below"` |
    | `tone_shift_db` | `"processing_shift"` |
    | `dynamics_spread_db` | `"below_both"` |
    | `sibilance_db` | `"sibilance"` |
    | `mix_clarity_l2pm`, `dry_balance_db` | `"guard"` |

  - `MetricValue` is a dict with keys `cover, original, raw` (float | None), `unit` (str), `statistic` (str), `n` (int), `comparable` (bool), `reason` (str | None).
    - `masking_msr` adds `cover_p90`, `original_p90`.
    - `tone_shift_db` holds `{"bands": {region: MetricValue}}`.
  - `def section_metrics(sig: Signals, pm: PhraseMap, section: dict, ref: dict | None, psycho: dict) -> dict[str, MetricValue]`. `psycho` caches the `Psycho2` results per signal name.
  - `def classify(metric: str, mv: MetricValue) -> dict`: returns `{"status": "within"|"outside"|"n/a", "distance": float, "kind": str | None}`. `distance` is how far beyond tol the value lies (≥ 0), by the §5-2 rules:
    - `two_sided`: |c−o| − tol
    - `not_above`: (c−o) − tol
    - `not_below`: (o−c) − tol
    - `processing_shift`: (|c| − |raw|) − tol, where c and raw are the processed and raw levels relative to the original
    - `below_both`: (min(o, raw) − tol) − c, kind `"over_processed"`
    - `sibilance`: low → kind `"over_deessed"`; processing-shift high → kind `"harsh"`
    - Δmin or tol `None`, or not comparable → `"n/a"`
  - `LEVERS`: the §5-3 table. `balance_db` → `["vocal.automation", "vocal.gain_db", "vocal.rider"]`.
  - `def findings(sections: dict[str, dict[str, MetricValue]], meta: dict[str, dict]) -> list[dict]`
    - Each item: `{"target": "metric/section[/band][/statistic]", "score": distance/Δmin, "metric", "section", "band", "statistic", "cover", "original", "raw", "kind", "levers"}`.
    - Sorted by score; ties go to `key` sections first, then `METRIC_IDS` order.
    - Guards and metrics with Δmin `None` never appear.

Computation (§5-2):
- Frames: cover-side frames are the cover phrases inside the section (from `pm.cover_active`); original-side frames are the paired original phrases.
- `masking_msr`: each vocal/backing pair goes through `common_gain_pair`, then `to_psycho_mono`, then `analyze`. The cover pair and the original pair are analyzed once per body, and frames are selected by time (psycho frame centre in an active 50 ms frame).
- Signals per metric:
  - `balance_db`, `presence_balance_db`, `masking_msr`: `cover_vocal` vs `cover_backing`, and `original_vocal` vs `original_backing`.
  - `dry_balance_db`: `cover_lead_dry` vs `cover_backing`.
  - `tone_shift_db`, `dynamics_spread_db`, `sibilance_db`: `cover_lead_dry` and `raw_lead` on cover frames, `original_vocal` on original frames.
  - `tail_ratio_db`: `cover_vocal` at `pm.cover_ends`, `original_vocal` at `pm.original_ends`. Window +0.15…+0.45 s minus −0.3…0 s. Not comparable with fewer than 3 ends on either side.
  - `mix_clarity_l2pm`: full-body 10 s windows from 0, keeping windows ≥ 50 % inside the section; median.
- Not comparable (reason recorded) when any of these holds:
  - the original is active for < 20 % of the section;
  - there are < 3 paired phrases;
  - `original_extra_vocals` is set (affects balance, presence, masking, tail and tone);
  - the section/metric is listed in `exclude`;
  - leakage: in the section's original-inactive frames, original vocal level − original backing level > −30 dB;
  - the dry lead is missing (affects the dry-lead metrics).

- [ ] **Step 1: Write failing tests** (§ verification 3)
  - `test_vocal_plus_6_db_moves_balance_by_6_and_lowers_masking`: `balance_db.cover` rises by 6.0 ± 0.01; `masking_msr.cover` falls.
  - `test_heavy_compression_lowers_dynamics_spread`
  - `test_added_reverb_raises_tail_ratio`: dry lead convolved with a 1.5 s exponentially decaying noise tail.
  - `test_high_cut_on_processed_lead_is_a_tone_shift_in_air`: raw equals the original; −6 dB shelf at 5 kHz → `classify` gives `outside` for `tone_shift_db` band `air`.
  - `test_singer_difference_alone_is_not_a_tone_finding`: raw differs from the original by 6 dB in air, processed = raw → `within`.
  - `test_less_masked_than_original_is_not_a_finding`
  - `test_over_processing_needs_both_references`: spread below the original but not below raw → `within`.
  - `test_not_comparable_reasons`: original silent in the section; `original_extra_vocals`; `exclude`; leakage; no dry lead. Each gives `comparable False` and a reason.
  - `test_findings_rank_by_distance_over_delta_min_with_key_first`
- [ ] **Step 2:** Run `pytest tests/test_assess_metrics.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement per the interfaces.
- [ ] **Step 4:** Run. Expected: PASS.

---

### Task 7: `cover_assess.py`, CLI, orchestration, provenance and section automation

**Files:**
- Create: `tools/cover_assess.py`
- Modify: `CLAUDE.md` (tool table row for `cover_assess.py`; `test_doc_drift` requires it and checks the flags)
- Test: `tests/test_cover_assess.py`

**Interfaces:**
- Consumes: Tasks 4–6.
- Produces:
  - `def assess_run(run_dir: Path, ref_path: Path | None = None) -> dict`
    - Writes `run_dir/assessment.json` and `assessment.txt` and returns the dict.
    - Schema `"cover_assessment/1"` with keys:
      - `run`, `mix_sha256`, `algorithm` (`ALGO_VERSION`), `tolerances_version`
      - `reference` (`path`, `sha256`, `original_delay_ms`; or `null`)
      - `inputs` (hashes), `body_s`
      - `sections` (`{name: {"start_s", "end_s", "key", "metrics": {...}, "classification": {...}}}`)
      - `processing` (copied from the report: `vocal_chain`, `backing_chain.duck`, `master.limiter_max_reduction_db`, `master.limited_fraction_over_1db`)
      - `findings`, `not_comparable` (`[{"section", "metric", "reason"}]`), `notes`
      - `cache` (`"hit"`, `"built"` or `"none"`), `elapsed_s`, `status: "measurements only; listening pending"`
    - Reference discovery: `--reference`, else `assess.json` next to `config_source`, else in the relinked song folder, else none. With no reference, original values are `None` and there are no findings.
    - Original-side values and the phrase map are cached in `song_dir/assess_cache/`. The key is `cache_key(original hashes, lead input hashes, assess.json sha256, ALGO_VERSION)`.
    - With no sections, use back-to-back 10 s windows named `w000`, `w001`, ...
    - Each finding gets `"locked": true` when every one of its levers starts with a `locked_settings` path (dotted-prefix match). Locked findings stay in the list and in the text output as "locked: report only".
  - `def section_automation(points: list, section: dict, gain_db: float, ramp_s: float = 0.3) -> list`
    - Removes points inside `[start − ramp/2, end + ramp/2]`.
    - Adds `[start − ramp/2, v_before]`, `[start + ramp/2, gain]`, `[end − ramp/2, gain]`, `[end + ramp/2, v_after]`. The outer values are the existing curve's values (0 if empty), and times are clamped at ≥ 0.
    - Raises `ValueError` if |gain| > 3 or any point ends up outside ±6.
  - CLI: `python tools/cover_assess.py RUN [--reference PATH] [--section-gain NAME=DB]`. `--section-gain` prints the new `vocal.automation` JSON for `cover.json`, built from the run's `config.json`, and writes nothing.
  - Text format as in §5-4.

- [ ] **Step 1: Write failing tests**
  - `test_assess_writes_assessment_with_provenance(song)`: files exist; `status` text; `reference.sha256`; `inputs` has the lead and original hashes; `cache == "built"`, then `"hit"` on a second call.
  - `test_louder_vocal_render_tops_findings_with_balance(song)`: a second render with `vocal.gain_db=+6`, referenced against the base render's stems as the "original" (copy the base run's `vocal_post_fader.wav` and `backing_post_fader.wav` as `orig_vocal.wav` and `orig_backing.wav`) → first finding target `balance_db/all`, levers start with `vocal.automation`.
  - `test_no_reference_gives_values_without_findings(song)`
  - `test_empty_section_is_null_with_reason(song)` (Review Focus 2): section 7.5–8.0 s (no singing) and a section past the body → every metric `comparable False`; no finding; no exception.
  - `test_old_run_still_assessed_without_dry_metrics(song)` (Review Focus 3): delete `stems/lead.wav` → `tone_shift_db`, `dynamics_spread_db`, `sibilance_db` and `dry_balance_db` are not comparable with reason `"re-render"`; `balance_db` is still computed.
  - `test_sends_off_candidate_has_the_same_body(song)` (Review Focus 5): render with `sends={"reverb": None}` → `body_s` equals the sends-on run's.
  - `test_section_automation_replaces_points_and_ramps`: points `[[10, 1.0], [20, -1.0]]`, section 12–18 s, gain 2.0 → `[[10, 1.0], [11.85, v], [12.15, 2.0], [17.85, 2.0], [18.15, v2], [20, -1.0]]`. `v` and `v2` are the old curve's values at 11.85 and 18.15.
  - `test_section_automation_limits`: gain 3.5 → `ValueError` naming ±3; an existing point `[50, 7.0]` outside the section → `ValueError` naming ±6; gain −3.0 → accepted.
  - `test_findings_with_only_locked_levers_are_marked(song)`: `locked_settings: ["vocal.automation", "vocal.gain_db", "vocal.rider"]` with a balance finding → the finding has `"locked": true`.
  - `test_cli_prints_section_gain_json(song)` via `subprocess`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement, and add the CLAUDE.md tool row with `cover.json`-style key args: `run_dir [--reference assess.json] [--section-gain NAME=DB]`.
- [ ] **Step 4:** Run `tests/test_cover_assess.py tests/test_doc_drift.py`. Expected: PASS.

---

### Task 8: `cover_compare.py` verdict

**Files:**
- Modify: `tools/cover_compare.py` (`compare_runs`, `_text`, `main`)
- Modify: `CLAUDE.md` (cover_compare row: new flags and verdict)
- Test: `tests/test_cover_compare.py`

**Interfaces:**
- Consumes: `assessment.json` (Task 7), `_assess_metrics.TOLERANCES`, `classify`.
- Produces:
  - `compare_runs(before, after, output_dir, *, start_s=None, duration_s=15.0, hypothesis=None, target: str | None = None, baseline: Path | None = None, declared_settings: list[str] | None = None) -> dict`
    - When both runs have `assessment.json`, `result["assessment"]` is the output of `assessment_verdict`. Otherwise the result is unchanged from today.
  - `def assessment_verdict(before: dict, after: dict, *, target: str | None, baseline: dict | None, declared: list[str] | None, changed: dict, after_delivery_passed: bool, reports: dict) -> dict`
    - `reports` holds the report.json dicts under `before`, `after` and `baseline`.
    - Returns `{"provisional_leader": "before"|"after", "withheld": bool, "reasons": [str], "target": {...}|None, "improved": [ids], "regressed": [ids], "changed": [ids], "cumulative": {...}, "decision": "pending", "listening_review": "pending"}`.
  - Constants: `CUM_DRY_BALANCE_DROP_DB = 1.5`, `CUM_DUCK_CUT_RISE_DB = 1.5`, `CUM_LIMITER_RISE_DB = 1.0`.
  - CLI flags: `--target`, `--baseline RUN`, `--declared-settings PATH [PATH ...]`.

Rules (§7):
- **Withheld → "before"** when any of these holds:
  - an assessment is missing, or `algorithm`, `tolerances_version`, `reference.sha256` or the section maps differ;
  - some changed setting path has no declared prefix (prefix match on dotted paths; `vocal.automation` matches itself);
  - the after-delivery check failed.
- **Target achieved** when the target cell goes from outside to within, or its distance to the original shrinks by ≥ Δmin. It is not achieved if the target section becomes non-comparable after the change.
- **Vetoes:**
  1. a `key` section cell goes from within to outside;
  2. any cell's distance grows ≥ 2×Δmin;
  3. against the baseline: `dry_balance_db` drops ≥ 1.5 dB in any comparable section; `backing_chain.duck.mean_cut_when_active_db` (0 if no duck) rises ≥ 1.5; `master.limiter_max_reduction_db` rises ≥ 1.0; `mix_clarity_l2pm` worsens by ≥ tol (skipped while tol is `None`);
  4. a new `over_processed`, `over_deessed` or `harsh` classification.
- **"after"** only when the target is achieved and there is no veto. Other within-tolerance moves are listed under `changed`.

- [ ] **Step 1: Write failing tests** (assessment dicts built by a helper, not by rendering)
  - `test_target_entering_tolerance_keeps_after`
  - `test_small_improvement_still_outside_keeps_before`
  - `test_key_section_leaving_tolerance_vetoes`
  - `test_non_key_move_within_tolerance_is_listed_not_vetoed`
  - `test_any_cell_worse_by_twice_delta_min_vetoes`
  - `test_dry_balance_drop_against_baseline_vetoes`
  - `test_deeper_duck_against_baseline_vetoes`
  - `test_new_over_compression_vetoes`
  - `test_withheld_when_algorithms_differ`
  - `test_withheld_when_an_undeclared_setting_changed`
  - `test_withheld_when_delivery_failed`
  - `test_target_section_unmeasurable_after_is_not_achieved`
  - `test_without_assessments_compare_is_unchanged(two_runs)`: no `"assessment"` key; the existing tests still pass.
  - `test_cli_flags_reach_the_verdict` (subprocess with `--target --baseline --declared-settings`)
- [ ] **Step 2:** Run `pytest tests/test_cover_compare.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3:** Implement, and update the CLAUDE.md cover_compare row.
- [ ] **Step 4:** Run `tests/test_cover_compare.py tests/test_doc_drift.py`. Expected: PASS.

---

### Task 9: Calibration and performance on 신호등 (measurements only)

**Files:**
- Create (user data, untracked): `covers/신호등/assess.json`
  - Sections from `covers/신호등/analysis/alignment.md`'s map. Verse 1 and the choruses are `key: true`.
  - `original_vocal` and `original_backing` are the 이무진 stems, `original_delay_ms: 0`.
- Modify: `tools/_assess_metrics.py` (`TOLERANCES`, `TOLERANCES_VERSION = 2`)
- Modify: `docs/knowledge.md` (calibration observation)
- Scratch (not committed): the calibration script and variant runs under the session scratchpad.

- [ ] **Step 0:** Write `covers/신호등/assess.json` as listed under Files and check that `load_assess` accepts it.
- [ ] **Step 1: Base run.** `python tools/cover_mix.py covers/신호등/cover.json --output-dir <scratch>/calib-runs`. This gives a run with `stems/lead.wav`. Tell the user first that it takes about 3 minutes.
- [ ] **Step 2: Variant runs from the base stems.**
  - Each variant is a copy of the run folder whose stems are modified, and whose `mix.wav` is rebuilt as the vocal plus backing sum normalized to −14 LUFS.
  - Direction variants: vocal ±2 dB and ±6 dB; heavy compression on the lead (pedalboard Compressor −36 dB, 10:1); extra reverb (pedalboard Reverb, wet 0.35); a −6 dB high shelf at 5 kHz on the lead.
  - Adversarial variants: vocal muted; wet only +6 dB; the backing's 2–5 kHz band cut 6 dB in vocal-active frames; clipped at the same LUFS; dry lead −3 dB with wet +6 dB.
  - Noise: re-assess the base run twice (expect identical results), and with every section shifted +1.0 s and +2.5 s (alternate `assess.json`).
- [ ] **Step 3: Measure.**
  - Write a table per metric with three columns: noise (max |Δ| over the shifts), sensitivity (Δ for each direction variant) and direction correct (yes/no).
  - Set Δmin for `masking_msr` and `mix_clarity_l2pm` to ≥ 2× noise, with tol = 2×Δmin. Raise any other Δmin that is below 2× noise.
  - A metric with the wrong direction, or one that moves less than its noise, gets Δmin `None` (report-only).
  - Bump `TOLERANCES_VERSION`.
- [ ] **Step 4: Adversarial verdicts.**
  - For each adversarial variant, run `cover_compare base variant --target <the metric it would fake> --baseline base --declared-settings <plausible path>`.
  - Expected: `provisional_leader == "before"` for every one.
  - If one passes, add or tighten the guard in Task 8's rules, add a unit test for it, and repeat.
- [ ] **Step 5: Performance.**
  - Run `assess_run` on the base run twice (cache built, then hit) inside a wrapper that prints elapsed time and the Windows peak working set (ctypes `K32GetProcessMemoryInfo`).
  - Targets: second run ≤ 120 s and ≤ 1.5 GB.
  - If over target: switch the large arrays to float32, process signals one at a time and free them, then measure again.
  - If still over: add `--sections-only` (10 s windows at each section start only), document it, and measure that.
- [ ] **Step 6:** Record the table, the chosen values, the timings and the scope (one song, stem-built variants, no listening, 2026-12-07) in `docs/knowledge.md` as a session observation.

---

### Task 10: Loop procedure, documentation and a two-iteration trial

**Files:**
- Modify: `CLAUDE.md`
  - Output structure: `assess.json`, `assess_cache/`, `assessment.json/.txt`, `loop.json`, `loop/final-*`.
  - Workflow: new "Autonomous improvement loop" subsection.
  - Decision tree: row "User asks for autonomous improvement".
  - Session start checklist step 3: note `assess.json`.
- Modify: `docs/knowledge.md` (metric definitions, Δmin/tol table, levers table as heuristics dated 2026-12-07; L2PM, Ronan and Audiobox sources and test result)
- Modify: `README.md` (short "Measurement ear and improvement loop" section)
- User data (untracked): `covers/신호등/assess.json`, `covers/신호등/loop.json`

The loop text must state, from §8:
- **Budget:** N renders (default 5; the user may set it).
- **Attempt ID:** target + setting group + values. A finding may be retried once with a different setting group.
- **Locks:** `locked_settings` paths are never changed. Section balance uses `cover_assess.py --section-gain`.
- **One iteration:**
  1. Render.
  2. Run `cover_assess`.
  3. Run `cover_compare leader new --target --baseline <first run> --declared-settings --hypothesis`.
  4. On "before", copy the leader's `config.json` over `cover.json`.
  5. Log a render failure separately from a rejection; both use up the iteration.
- **`loop.json` entries:** `iteration`, `attempt_id`, `run`, `leader_before`, `hypothesis`, `target`, `declared_settings`, `verdict`, `reasons`, `key_deltas`, `technical_failure`.
- **Early stop:** only when no eligible attempt remains.
- **Final comparison:**
  - `cover_compare first-run leader --output-dir covers/<song>/loop/final-<YYYYMMDD-HHMM>`.
  - `--start` is the start of the section whose distance to the original fell most; `--duration` is that section's length, at most 20 s.
  - Skip it when the leader is the first run, and report "no change kept".
- **Report:** kept changes, rejected attempts with reasons, remaining findings and limits. Status: "rendered for review; listening pending".
- **Never:** pitch or timing edits, changes unrelated to findings, editing inputs, overwriting approved runs, declaring approval.
- **After the user listens:** record the feedback under the listening-evidence rules with its narrow scope. Add any stated preference (e.g. "keep this reverb") to `locked_settings`.
- **Timing:** about 4–6 min per iteration. Announce it before starting.

- [ ] **Step 1:** Write the docs.
- [ ] **Step 2:** Run `tests/test_doc_drift.py`, the full suite and ruff. Expected: all pass (the earlier baseline was 239 passed, 1 skipped; the new tests add to it).
- [ ] **Step 3: Before the trial, ask the user** which 신호등 sections of the original have harmonies, choruses or ad-libs the cover lacks. Record them as `original_extra_vocals` in `covers/신호등/assess.json`.
- [ ] **Step 4: Trial.** Following the new CLAUDE.md text, run the loop on 신호등 with a budget of 2, writing to the real `covers/신호등/runs/`. Announce about 10–12 minutes first.
  - Check that `loop.json` has two entries with verdict reasons.
  - Check that each iteration has its compare folder.
  - Check that the final comparison folder exists, or that "no change kept" is reported.
- [ ] **Step 5:** Report to the user: kept or reverted changes, the final candidate, the excerpt path, and the status "rendered for review; listening pending". Musical judgement is theirs.
