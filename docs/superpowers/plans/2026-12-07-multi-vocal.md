# Multi-vocal cover_mix Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let `tools/cover_mix.py` mix any number of vocal tracks (lead, doubles, harmonies, ad-libs, split leads, duets) over one backing, grouped into processing buses, while the single `inputs.vocal` form renders exactly as before.

**Architecture:** Config validation stays in `cover_mix.py` (it owns `_resolve`); a new private module `tools/_cover_vocals.py` holds per-track DSP (load, place, pan, sum). `render()` normalizes both input forms to `(tracks, groups)`, builds the lead group first with the legacy operation order, then processes the other groups one at a time into running sums (all-vocal dry, other-vocal dry, reverb input, delay input) plus float32 group stems.

**Tech Stack:** Python 3.11+, numpy, scipy, pyloudnorm, soundfile, pedalboard (no new dependencies). pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-12-07-multi-vocal-design.md`

## Global Constraints

- Interpreter: `C:\dev\msa\Scripts\python.exe`; always set `PYTHONUTF8=1` for tests and tools.
- No new dependencies.
- Legacy `inputs.vocal` configs: identical master and stem samples to commit `9ae8905` for the same inputs and dependency versions. The resolved legacy config gains only `backing.duck.key: "lead"` (and nothing when `backing.duck` is null).
- Reference level `REFERENCE_LUFS = -20.0` for every group bus at chain input.
- Names (tracks and groups): `^[a-z0-9_-]{1,32}$`, unique across tracks, not in `{con, prn, aux, nul, com1..com9, lpt1..lpt9}`; `lead` is not a `vocal_groups` key.
- Limits: 1–16 tracks, at most 8 groups including `lead`.
- Track ranges: `start_s` 0..3600 (default 0), `offset_ms` -2000..2000 (0), `gain_db` -24..12 (0), `pan` -1..1 (0), `eq` like `vocal.eq`.
- Group ranges: `gain_db` -24..12 (default -6, relative to `vocal.gain_db`), `trim` `"group"|"per_track"` (default `"group"`, also `vocal.trim` in the multi form only), `follow_lead_rider` bool (true), `reverb_send_db`/`delay_send_db` nullable -24..12 (0); other keys as `vocal` (no `rider`).
- `backing.duck.key`: `"lead"` (default) | `"all_vocals"`.
- Report schema string stays `cover_mix_report/1`; only additive fields.
- All validation errors are `ValueError` naming the setting path, raised inside `load_config` (before any run folder exists).
- Commits only when the user asks; no commit steps below.

## Review Focus

1. A group mixing a 44.1 kHz and a 48 kHz track → both resampled, summed without length errors (test in Task 3).
2. A track path with non-ASCII characters (e.g. `화음.wav`) on Windows → loads (test in Task 3).
3. A group whose only track is silent, or whose tracks cancel → `ValueError` naming the group (test in Task 3).
4. A vocal track longer than the backing → song length grows to the longest track, delivery duration still passes (test in Task 3).
5. The same file used by two tracks (fake double) → allowed, summed normally (test in Task 2, validation accepts it).

---

### Task 1: Reference-comparison harness (verification only)

**Files:**
- Create: `C:\Users\ohgi0\AppData\Local\Temp\claude\s\221354562799\scratchpad\refcheck\refcheck.py` (outside the repo)

**Interfaces:**
- Produces: `python refcheck.py <ref_tools_dir> <new_tools_dir> <work_dir>` → prints one line per case `case: IDENTICAL|DIFFERENT (max abs diff)` and exits 1 on any difference.

- [ ] **Step 1:** Export the pre-change tools: `git archive 9ae8905 tools | tar -x -C <scratch>/refcheck/ref`.
- [ ] **Step 2:** Write `refcheck.py`: build fixtures with the helpers' approach from `tests/test_cover_mix.py` (band noise phrases) and render each case by running `<tools>/cover_mix.py cover.json --output-dir <dir>` in a subprocess for both trees; compare `mix.wav`, `vocal_post_fader.wav`, `backing_post_fader.wav` with `numpy.array_equal`. Cases: mono vocal ending 2 s before the backing; stereo vocal; `vocal_offset_ms` +37.3 and -120; 44.1 kHz inputs; reverb and delay sends on; duck on and `backing.duck: null`.
- [ ] **Step 3:** Run it with both trees pointing at the reference export. Expected: every case IDENTICAL (proves the harness is deterministic).

### Task 2: Config schema and validation

**Files:**
- Modify: `tools/cover_mix.py` (schema section, `_resolve`, `load_config`, `default_config`)
- Test: `tests/test_cover_vocals.py` (new; imports helpers `band_noise`, `place`, `center`, `write_inputs` from `test_cover_mix`)

**Interfaces:**
- Produces:
  - `SCHEMA` (legacy) with `backing.duck.key = ("text", "lead", ("lead", "all_vocals"))`.
  - `MULTI_SCHEMA`: `SCHEMA` with `inputs = {"backing", "vocal_offset_ms"}` and `vocal.trim = ("text", "group", ("group", "per_track"))`.
  - `TRACK_SCHEMA`, `GROUP_SCHEMA` per Global Constraints; new leaf kinds `("bool", default)`, `("text", default, choices)`, `("name",)`.
  - `load_config(path) -> dict`: legacy dict (unchanged shape) or multi dict with `inputs.vocals: list[dict]` (every track field filled, `group` defaulted to `"lead"`) and `vocal_groups: dict[str, dict]`.
  - `vocal_plan(config) -> tuple[list[dict], dict[str, dict]]`: tracks in config order and groups keyed by name in order of first track appearance, `lead` first; legacy → one track `{"name": "lead", "path": inputs.vocal, "group": "lead", "start_s": 0.0, "offset_ms": 0.0, "gain_db": 0.0, "pan": 0.0, "eq": []}` and `groups["lead"] = {**config["vocal"], "trim": "group"}`.
  - `default_config() -> dict`: the multi form with tracks `lead` (group `lead`) and `<track>` (group `<group>`), `vocal_groups = {"<group>": GROUP_SCHEMA defaults}`, `vocal.trim` shown.

- [ ] **Step 1: Write the failing tests** in `tests/test_cover_vocals.py`. Helper `write_multi(folder, tracks, **sections)` writes `lead.wav`, `harm.wav` etc. and a `cover.json` with `inputs.vocals`.
  - `test_legacy_resolved_config_gains_only_the_duck_key`: legacy → top-level keys `{"schema_version","inputs","vocal","sends","backing","master","output"}`, `inputs` keys `{"vocal","backing","vocal_offset_ms"}`, `"trim" not in config["vocal"]`, `config["backing"]["duck"]["key"] == "lead"`; with `backing={"duck": None}` → `config["backing"]["duck"] is None`.
  - `test_multi_config_fills_track_and_group_defaults`: two tracks (`lead`, `harm` in `harmonies`), `vocal_groups={"harmonies": {}}` → `tracks[1]` has `pan == 0.0, start_s == 0.0, gain_db == 0.0`; group `gain_db == -6.0`, `trim == "group"`, `follow_lead_rider is True`, `reverb_send_db == 0.0`; `config["vocal"]["trim"] == "group"`.
  - `test_resolved_multi_config_reloads_to_itself`: `load_config` → dump to `again.json` in the same folder → `load_config` equal.
  - `test_same_file_on_two_tracks_is_accepted` (Review Focus 5).
  - `test_rejects_invalid_vocal_configs` parametrized `(inputs_patch, groups, message)`: both `vocal` and `vocals` → `inputs`; `vocal_groups` with legacy form → `vocal_groups`; `[]` → `inputs.vocals`; 17 tracks → `inputs.vocals`; name `"Lead"` → `inputs.vocals[0].name`; duplicate name → `inputs.vocals[1].name`; name `"con"`; unknown group → `inputs.vocals[1].group`; no lead track → `inputs.vocals`; key `lead` in groups → `vocal_groups.lead`; unused group → `vocal_groups.extra`; singleton `gain_db: 3` → `inputs.vocals[1].gain_db`; group `null` → `vocal_groups.harmonies`; `follow_lead_rider: "yes"` → `vocal_groups.harmonies.follow_lead_rider`; `trim: "both"` → `.trim`; `pan: 2` → `inputs.vocals[1].pan`; `start_s: -1` → `.start_s`; 9 groups → `vocal_groups`; `backing.duck.key: "harm"` → `backing.duck.key`.
  - `test_invalid_config_creates_no_run_folder`: `run()` raises `ValueError`, `not (tmp_path / "runs").exists()`.
  - `test_print_defaults_shows_tracks_and_groups`: `default_config()` has `inputs.vocals` (2 items), `vocal_groups["<group>"]["gain_db"] == -6.0`.
- [ ] **Step 2:** Run `PYTHONUTF8=1 C:\dev\msa\Scripts\python.exe -m pytest tests/test_cover_vocals.py -q`. Expected: FAIL (import or assertion errors).
- [ ] **Step 3: Implement** in `tools/cover_mix.py`: input-form dispatch in `load_config` before `_resolve`; `_resolve_vocals(raw_inputs, raw_groups, base_dir) -> tuple[list, dict]`; new kinds in `_resolve` (bool and text without numeric coercion; `name` checks the regex and reserved set); `vocal_plan`; `default_config` multi form. Group objects are structural: `null` is an error, processors inside a group stay bypassable.
- [ ] **Step 4:** Run the new tests and `tests/test_cover_mix.py`. Expected: PASS.

### Task 3: Track DSP and group bus

**Files:**
- Create: `tools/_cover_vocals.py`
- Modify: `tools/cover_mix.py` (`_load` delegates to `load_raw`; new `_group_bus`)
- Test: `tests/test_cover_vocals.py`

**Interfaces:**
- Produces (`_cover_vocals.py`):
  - `load_raw(path: Path, sr: int) -> tuple[np.ndarray, dict]` — `(n, 1|2)` float64 at `sr`; info keys exactly as today's `_load` (`path, sha256, sample_rate, channels, duration_s[, resampled_to]`).
  - `offset_samples(sr: int, start_s: float, offset_ms: float) -> int` — `round((start_s * 1000 + offset_ms) * sr / 1000)`; `offset_ms` is global + track.
  - `placed_frames(path: Path, sr: int, offset: int) -> int` — from `sf.info`, resampled length `ceil(frames * up / down)`, plus offset (negative crops).
  - `place(x: np.ndarray, offset: int) -> np.ndarray` — pad front or crop; `ValueError("nothing left after placement")` when empty.
  - `pan_track(x: np.ndarray, pan: float) -> np.ndarray` — `(n, 2)`; mono: pan 0 returns `_as_mix_stereo(x)` exactly, else `θ = (pan + 1)·π/4`, `L = m·cos θ`, `R = m·sin θ`; stereo: pan 0 returns `x` unchanged, else `gL = min(1, √2·cos θ)`, `gR = min(1, √2·sin θ)` per channel.
  - `add_into(bus: np.ndarray | None, x: np.ndarray) -> np.ndarray` — returns `x` itself when `bus is None`, else the zero-padded sum.
- Produces (`cover_mix.py`): `_group_bus(name: str, tracks: list[dict], group: dict, sr: int, base_dir: Path, global_offset_ms: float) -> tuple[np.ndarray, dict, dict]` → `(bus at -20 LUFS before the chain, {track_name: info}, {"trim": mode, "loudness_lufs", "trim_db"})`. Per track: load → place → pan → (`per_track`: `_trim`) → track EQ (skip when empty) → track gain (skip when 0) → `add_into`. Then `_trim` the sum. Errors name the track (`inputs.vocals[<name>]`) or group (`group <name>`). Multi-form track info adds `group, start_sample, level_lufs` (loudness after placement), `pan, gain_db`.

- [ ] **Step 1: Write the failing tests:**
  - `test_mono_pan_keeps_power_and_center_matches_legacy`: for `p` in `(-1, -0.5, 0, 0.3, 1)`, `L² + R²` ≈ `m²` (atol 1e-12); `pan_track(m, 0)` `array_equal` `_as_mix_stereo(m)`; `p = -1` → right channel all zero.
  - `test_stereo_balance_never_mixes_channels`: independent noise L/R; `pan 0.5` → right unchanged, left = `g·L_in` with `0 < g < 1`; `pan 0` → unchanged.
  - `test_offsets_are_summed_before_rounding`: `offset_samples(48000, 0.0, 0.3 + 0.3) == 29`; `offset_samples(48000, 2.0, 0) == 96000`.
  - `test_group_bus_is_at_reference_loudness` (two tracks, both modes): `pyln.Meter(SR).integrated_loudness(bus) ≈ -20.0` (abs 0.01).
  - `test_group_trim_keeps_the_recorded_balance_and_per_track_evens_it`: phrases at -30 and -15 dBFS RMS in two tracks; `group` mode → level difference in the bus ≈ 15 dB (abs 0.5); `per_track` → < 0.5 dB.
  - `test_mixed_rate_tracks_and_non_ascii_path` (Review Focus 1, 2): `harm` at 44.1 kHz named `화음.wav` plus a 48 kHz track → bus length equals the longer placed length.
  - `test_silent_group_is_reported_by_name` (Review Focus 3): group whose only track is zeros → `ValueError` matching `group harmonies` (or the track name).
  - `test_track_cropped_to_nothing_is_reported`: `offset_ms: -2000` on a 1 s clip → `ValueError` matching `inputs.vocals[harm]`.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement `_cover_vocals.py` and `_group_bus`; make `cover_mix._load` = `load_raw` + `_as_mix_stereo` (same values as today).
- [ ] **Step 4:** Run `tests/test_cover_vocals.py tests/test_cover_mix.py`. Expected: PASS.

### Task 4: Render with groups (fader, rider, sends, duck, stems)

**Files:**
- Modify: `tools/cover_mix.py` (`render`)
- Test: `tests/test_cover_vocals.py`

**Interfaces:**
- Consumes: `vocal_plan`, `_group_bus`, `placed_frames`, `offset_samples`.
- Produces: `render(config, base_dir) -> dict` with existing keys plus `"group_stems": dict[str, np.ndarray]` (float32, `(n + tail, 2)`, empty unless ≥ 2 groups) and `"lead_ride_db": np.ndarray` (zeros when the rider is off).

Order (spec "신호 흐름"): song length `n = max(backing, every placed_frames)`; lead bus → chain at its own length → pad to `n` → rider and the exact legacy expression `vocal * _db(ride + _automation(...) + vc["gain_db"])[:, None]`; then each other group in first-appearance order: bus → chain → pad → `bus * _db(vocal.gain_db + g.gain_db + (ride if follow) + automation_g)[:, None]`, added into running sums; reverb/delay inputs weight each group by `10 ** (send_db / 20)` (skip when null, skip the multiply when 0); duck key selected in `render` (`key` removed before calling `duck_backing`); sends get the summed inputs and apply `level_db` once (unchanged helpers). Legacy path allocates no extra sums (single group: the lead array is the all-vocal sum and the send input).

- [ ] **Step 1: Write the failing tests** (6 s fixtures; lead phrase 0.5–2.5 s, harmony phrase 1.0–2.5 s and 4.0–5.5 s unless stated):
  - `test_one_lead_track_list_form_matches_legacy`: legacy vs `inputs.vocals=[{"name": "lead", "path": "vocal.wav"}]` → `render()` masters `array_equal`.
  - `test_split_lead_matches_the_whole_take`: whole file vs two files (first phrase file + clip of the second phrase with `start_s`) in the lead group → masters `array_equal`.
  - `test_group_fader_scales_only_that_group`: harmonies `gain_db` -6 vs -9 → harmony stem ratio `10 ** (-3 / 20)` (rtol 1e-5), lead stem `array_equal`.
  - `test_lead_fader_moves_every_group`: `vocal.rider: null`, `vocal.gain_db` 0 vs 2 → lead and harmony stems both scale by `10 ** (2 / 20)` (rtol 1e-5).
  - `test_follower_takes_the_lead_ride_before_during_and_after`: follow true vs false → ratio of harmony stems equals `10 ** (lead_ride_db / 20)` at 0.2 s, 1.5 s and 4.5 s (rtol 1e-4).
  - `test_send_offsets_weight_each_group_once`: reverb on; wet = `vocal_post_fader − Σ group_stems`; harmonies `reverb_send_db: null` → wet equals the lead-only config's wet (atol 1e-6); `+6` vs `0` → `wet6 − wet0 ≈ (10**(6/20) − 1)·(wet0 − wet_lead_only)` (atol 1e-5).
  - `test_duck_key_all_vocals_reacts_to_harmonies_alone`: backing stem in 4.2–5.3 s: `lead` key ≈ duck-off backing (atol 1e-6); `all_vocals` differs (max abs > 1e-4).
  - `test_group_stems_sum_to_the_dry_vocal`: sends off → `Σ stems ≈ vocal_post_fader` (atol 1e-6); with reverb on the difference has energy after the last phrase.
  - `test_track_longer_than_backing_extends_the_song` (Review Focus 4): harmony 2 s longer than the backing → master length ≥ that track; `delivery_checks` duration ok via `run`.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Restructure `render` as above.
- [ ] **Step 4:** Run the whole `tests/test_cover_vocals.py tests/test_cover_mix.py tests/test_cover_compare.py`. Expected: PASS. Then run Task 1's harness against the working tree. Expected: all IDENTICAL.

### Task 5: Reports, vocal masking, stem files

**Files:**
- Modify: `tools/cover_mix.py` (`render` report, `run`, `_text_summary`)
- Test: `tests/test_cover_vocals.py`

**Interfaces:**
- Produces report fields (additive):
  - `inputs.vocals: {name: info}` (multi form only; legacy keeps `inputs.vocal` = track info merged with lead `loudness_lufs`, `trim_db` exactly as today).
  - `vocal_groups: {group: {"tracks": [names], "trim": mode, "bus_loudness_lufs", "bus_trim_db", "compressor"?, "deesser"?, "follows_lead_rider"}}` (multi only; includes `lead`).
  - `backing_chain.duck.key`: the duck key string.
  - `vocal_masking` (only with ≥ 1 non-lead group): `masking_map(lead_dry, others_dry)` relabelled by `_others_view(m) -> dict` (`vocal_minus_backing_db` → `lead_minus_others_db` at top level and in each timeline window; `method` prefixed `"lead vs other vocals: "`).
  - `masking["note"]`: `"lead dry vs backing after duck (key: <key>); sends excluded; channels summed"`.
- `run` writes `stems/<group>.wav` (subtype `FLOAT`) when `group_stems` is non-empty; `_text_summary` adds one line per group and a vocal-masking line plus its top 3 events.

- [ ] **Step 1: Write the failing tests:**
  - `test_vocal_masking_flags_a_harmony_covering_the_lead`: lead 1–2 kHz band noise at -30 dBFS RMS for 2 s; harmony same band at -16 dBFS RMS overlapping 1.5 s, harmonies `gain_db: 0`, `follow_lead_rider: false`, `vocal.rider: null` → `report["vocal_masking"]["event_count"] >= 1`, `"lead_minus_others_db" in report["vocal_masking"]`, `"vocal_minus_backing_db" not in report["vocal_masking"]`.
  - `test_legacy_report_has_no_multi_fields`: no `vocal_masking`, no `vocal_groups`, `inputs.vocal.trim_db` present, `backing_chain.duck.key == "lead"`.
  - `test_run_writes_group_stems_and_group_report`: three groups → `stems/lead.wav`, `stems/doubles.wav`, `stems/harmonies.wav` exist, FLOAT, frames equal `vocal_post_fader.wav`; `report["vocal_groups"]["doubles"]["tracks"] == ["dbl_l", "dbl_r"]`; `report.txt` contains `Group doubles`.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement the report fields, `_others_view`, stem writing and text lines.
- [ ] **Step 4:** Run the three cover test files. Expected: PASS.

### Task 6: cover_compare for tracks and groups

**Files:**
- Modify: `tools/cover_compare.py` (`_flatten`/`_changed`/`_get`, `_metrics`, `_excerpt` reason)
- Test: `tests/test_cover_compare.py`

**Interfaces:**
- Produces: `_comparable(config: dict) -> dict` — copy where `inputs.vocals` becomes `{"order": [names], <name>: track_without_name}`; `_changed(before, after)` reports each added, removed or null↔object switch once at the first path where both sides are not dicts; metric `vocal_masking_event_count` (null when absent); fallback reason text `"longest vocal-active window (no masking events in the earlier run)"`.

- [ ] **Step 1: Write the failing tests** (pure-dict tests on `_changed(_comparable(a), _comparable(b))`, no rendering):
  - `test_track_change_is_reported_by_name`: pan of `dbl_l` 0.5 → 0.7 → `{"inputs.vocals.dbl_l.pan": [0.5, 0.7]}`.
  - `test_added_group_and_track_are_reported_once`: adding group `alto` with a compressor and track `alto1` → keys exactly `{"vocal_groups.alto", "inputs.vocals.alto1", "inputs.vocals.order"}`.
  - `test_null_switch_is_reported_once`: `vocal.deesser` null → object → keys exactly `{"vocal.deesser"}`.
  - `test_reorder_and_rename_are_visible`: swapping two tracks → `inputs.vocals.order` only; renaming → old name removed, new name added, order changed.
  - `test_legacy_and_multi_configs_compare`: legacy vs multi config → no exception; `inputs.vocal` and `inputs.vocals` both appear.
  - Update `test_default_excerpt...` fallback assertion to `startswith("longest vocal-active window")`.
- [ ] **Step 2:** Run `tests/test_cover_compare.py`. Expected: new tests FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `tests/test_cover_compare.py`. Expected: PASS.

### Task 7: Documentation and capacity measurement

**Files:**
- Modify: `CLAUDE.md` (cover_mix row, workflow, output structure, vocal-masking audition via `--start`), `README.md` (multi-track example preceded by the line `<!-- multi-vocal-example -->`), `docs/knowledge.md` (cover section: group heuristics labelled as heuristics, ad-lib `follow_lead_rider: false`, duet in the lead group, measured capacity), `tools/cover_mix.py` module docstring.
- Create: `C:\Users\ohgi0\AppData\Local\Temp\claude\s\221354562799\scratchpad\refcheck\capacity.py`
- Test: `tests/test_cover_vocals.py`

- [ ] **Step 1: Write the failing test** `test_readme_multi_example_is_valid`: find the first ```` ```json ```` block after `<!-- multi-vocal-example -->` in README.md, write 1 s noise files for every path in it, `load_config` succeeds.
- [ ] **Step 2:** Run it. Expected: FAIL (marker missing).
- [ ] **Step 3:** Update the docs.
- [ ] **Step 4:** Write `capacity.py` (4-minute synthetic inputs; cases "16 tracks / 2 groups" and "8 groups, 8 tracks"), run each render through PowerShell `Start-Process -PassThru -Wait` and record `PeakWorkingSet64` and wall time; write the numbers into `docs/knowledge.md`.
- [ ] **Step 5:** Run `tests/test_doc_drift.py tests/test_cover_vocals.py`. Expected: PASS.

### Task 8: Full verification

- [ ] **Step 1:** `PYTHONUTF8=1 C:\dev\msa\Scripts\python.exe -m ruff check tools tests` → `All checks passed!`
- [ ] **Step 2:** Full suite `-m pytest tests/ -q` (background, about 8 minutes) → all pass, skip count unchanged (1).
- [ ] **Step 3:** Task 1 harness against the working tree → every case IDENTICAL.
- [ ] **Step 4:** E2E: lead + 2 doubles + 2 harmonies synthetic song through `tools/cover_mix.py` CLI → exit 0, delivery PASSED, `stems/` present; print `report.txt`.
