# Current policy

Follow the current workflow below and `docs/knowledge.md` before historical
session examples. Recipes, presets and relevance thresholds are heuristics,
not industry requirements or evidence of perceived quality. Never let a green
score replace listening approval. Project/user instructions take precedence
over this guidance.

# cover-mix-agent — agent instructions

## What this project is

AI-assisted mixing and mastering of **one recorded lead vocal over one finished
stereo backing track** (karaoke/MR, usually already mastered), for delivery
such as a YouTube upload. The agent analyzes the inputs, edits one declarative
config, renders numbered versions, compares them and reports. All processing
happens via Python CLI tools in `tools/`; the agent orchestrates them via Bash.

This is a fork of cseti007/music-studio-agent with the multitrack, DAW-session
and drum/bass/guitar tooling removed.

## Session start checklist

1. Read `docs/knowledge.md`. Distinguish requirements, recommendations,
   heuristics, preferences, and observations from an earlier session.
2. Declare listening capability: direct audition available, external human
   feedback available, or measurements only. A playback link or an audio file
   on disk does not mean the agent heard it. Record the tool and excerpts when
   direct audition succeeds; report failures accurately.
3. Establish the inputs (which vocal take, which backing file), artistic intent,
   reference versions, and requested deliverables. Carry forward existing
   approvals within their scope. When the user wants measurement against the
   original song, also establish `assess.json`: the original's separated stems,
   the section map, the sections where the original has vocals the cover lacks
   (`original_extra_vocals`; ask the user) and the locked settings (existing
   approvals and stated preferences).
4. Check the inputs before processing: sample rates, durations, channel
   counts, and that every vocal track and the backing share one timeline (same
   start; a clip exported without its leading silence needs `start_s`). Run
   `tools/analyze.py` on each vocal track for clipping, noise floor, sibilance,
   plosives and pitch. A clipped or noisy recording cannot be fixed by mixing;
   say so instead of hiding it.
5. Never modify the input files. Level trims, offsets and edits are settings in
   the config and must have a stated purpose.
6. Make a section map with actual timestamps: intro, verses, choruses, bridge,
   ending, and where the vocal is exposed or dense. Mark labels inferred from
   activity as provisional.
7. Render the default chain as the first draft. Presets and defaults are
   starting hypotheses; they cannot demonstrate genre authenticity or quality.

## Listening, evidence, and completion

- Separate three evidence types in every decision: measured observation,
  inferred cause, and heard/user-reported result. Never describe an inference
  as something heard. Tests verify software behavior, not musical success.
- Without direct audition, use the user's listening feedback to guide musical
  revisions. Continue independent analysis and render reviewable alternatives;
  do not stall authorized work, but keep subjective conclusions provisional.
- Compare versions at matched loudness with `tools/cover_compare.py` (it calls
  `tools/prepare_audition.py`). State offsets when comparing trimmed versions.
  Excerpts use linear gain and common peak attenuation, with no limiting.
- For each consequential change, record the problem, timestamp, hypothesis,
  intervention, measurements, matched comparison, feedback, and keep/revert
  decision. Change one coherent group of settings per comparison. A technical
  repair may proceed on objective evidence; an unreviewed creative move stays
  provisional. Do not stack effects just because a metric suggests relevance.
- Judge vocal phrase consistency, consonants, breaths, sibilance, depth and
  the vocal/backing balance in context. Full-song LUFS cannot resolve these.
- A comment such as "balance feels right" approves that balance in the heard
  excerpt. It does not approve timbre, dynamics, the full song, or a later
  master. Renew audio approval when the actual render changes. Record
  criticism as a revision request.
- First renders are drafts. Use `tools/review_delivery.py` on the exact export
  before reporting delivery readiness. Technical reports always leave listening
  pending; only scoped, externally supplied human feedback can satisfy the
  listening portion of delivery review. Direct agent audition remains useful
  evidence for decisions but cannot impersonate user/engineer sign-off.
- Exporting drafts is allowed while feedback is pending. Say "rendered for
  review" or "technical checks passed; listening pending" as appropriate.
  Never claim professional quality, commercial success, or artist equivalence
  from a preset, score, export, or test suite.

Listening evidence is a JSON list, oldest first. Each record has `artifact_hash`
(from the reviewed source), `reviewer` (the actual person), `source` (message or
session-note identifier), `quote` (their actual words), `scope`, and `decision`.
Scopes are `vocal_balance`, `section`, `full_song`, and `codec_roundtrip`.
Decisions are `approved` or `revision_requested`. No default positive answer is
allowed. Feedback on an excerpt is associated with its source hash from
`audition.json` and stays narrow. Whole-song approval applies to the full file.
The tool validates scope and version, not whether the evidence is authentic;
never manufacture a quote, reviewer, or approval source to pass the check.

## Python environment

Use Python 3.11+ with `requirements.txt` installed (venv, uv or conda) and run
the tools with that interpreter:

```bash
python tools/cover_mix.py covers/song/cover.json
```

On Windows:

- With a non-UTF-8 system code page (e.g. Korean cp949), set `PYTHONUTF8=1` for
  the session; the test suite reads reports without an explicit encoding and
  fails otherwise.
- If the checkout path is long, create the virtual environment in a short path
  (for example `uv venv C:\venvs\cma`); pip's deep package paths can exceed the
  Windows path limit inside a long project path.

A full-song render takes a few minutes (a 4-minute song with one vocal took about
2-4 minutes on the development laptop; several vocal groups can double that,
see `docs/knowledge.md`); say so before starting.

## Available tools

| Tool | What it does | Key args |
|---|---|---|
| `tools/cover_mix.py` | **Vocal(s) + stereo backing (cover) renderer.** One declarative JSON config with bounded settings (out-of-range or unknown keys are rejected with the setting's name, before any run folder exists). One vocal (`inputs.vocal`) or up to 16 tracks (`inputs.vocals`) in up to 8 groups: each track has `name`, `path`, `group` (default `lead`), `start_s`, `offset_ms`, `gain_db`, `pan` (constant power for mono, balance for stereo) and `eq`; a group's tracks are summed and the sum trimmed to -20 LUFS (`trim: group` keeps the recorded balance between them, `per_track` evens out takes first), then the group runs the vocal chain. The lead group uses `vocal`; other groups use `vocal_groups.<name>` (same chain without the rider; `gain_db` relative to `vocal.gain_db`, default -6; `follow_lead_rider`; `reverb_send_db`/`delay_send_db`, null = no send). `backing.duck.key` is `lead` or `all_vocals`. Chain: vocal offset -> trim to -20 LUFS -> HPF -> EQ -> compressor -> de-esser (self-keyed dynamic bell) -> rider (keeps K-weighted vocal-minus-backing near its median; does not move the overall balance) -> manual automation -> fader; reverb/delay sends from the post-fader vocal; backing trim -> EQ -> fader -> vocal-keyed dynamic bell duck; master EQ -> optional glue -> loudness gain -> true-peak limiter (4x verified; if limiting leaves it short of the target, pre-limiter gain rises by at most +2 dB, reported). The exported mix.wav is measured once at 8x and trimmed if it overshoots (export_trim_db). `null` bypasses a processor; `sends.delay` and `master.glue` are off unless configured. Inputs at another rate are resampled to `output.sample_rate`. Each render writes a new `runs/NNN-<hash>/` with the resolved `config.json`, 24-bit `mix.wav`, float post-fader stems (plus `stems/lead.wav` always, the dry lead after rider and automation without sends, and `stems/<group>.wav` for the other groups with two or more groups), `report.json`/`report.txt` (`song_duration_s`, input trims, per-group bus trims and processor activity, limiter reduction, post-fader masking map of the lead against the ducked backing, `vocal_masking` of the lead against the other vocals, `phase_check` warnings for track pairs that look like copies or polarity-flipped copies (|r| >= 0.4 within 10 ms; nothing is changed), delivery checks). Exit 1 when delivery checks fail. Listening stays pending. | `cover.json [--output-dir DIR] [--print-defaults]` |
| `tools/cover_masking.py` | Time-local, post-fader masking map for one vocal over one stereo backing. No normalization: compares the inputs at the levels they will be summed (`--vocal-gain-db` / `--backing-gain-db`, or analyze processed stems). 100 ms frames, 1/3-octave band power, vocal-active frames only; flags cells where the backing exceeds the vocal by more than `--gap-threshold-db` in a band where the vocal has content, merged into timestamped events. Also a per-window vocal-minus-backing timeline and per-band summary. Candidates to audition, not proof of inaudibility. Outputs cover_masking.json/.txt (and .png with `--plot`). | `vocal.wav backing.wav --output-dir DIR [--vocal-gain-db N] [--backing-gain-db N] [--gap-threshold-db N] [--window-s N] [--plot]` |
| `tools/cover_compare.py` | Compare two cover_mix runs: exact settings diff (vocal tracks keyed by name; an added, removed or switched-on object is listed once; track order changes show as `inputs.vocals.(order)`), before/after measurement deltas, and matched-loudness excerpts of both masters via prepare_audition. Default excerpt starts 1 s before the earlier run's worst masking event. Decision stays pending until listening. When either run has an `assessment.json` (`tools/cover_assess.py`), compare.json also carries a verdict: which run is the provisional leader by the assessment cells. The later run leads only when the `--target` cell (`metric/section[/suffix]`) was outside tolerance in the earlier run and moved toward the original by at least its Δmin (entering tolerance by less is not counted; a report-only metric cannot be a target), and there is no veto: a key-section cell leaving tolerance, any cell worse by 2×Δmin against the earlier run or the baseline, a new over-processed, over-de-essed or harsh cell, or a cumulative limit against `--baseline` (dry-lead balance down 1.5 dB, wet contribution up 0.3 dB, duck mean cut up 1.5 dB, limiter max reduction up 1.0 dB). The baseline-to-later pass is separate from the earlier-run pass: it covers every cell the baseline and the later run both measured, also where the earlier run could not measure it. The verdict is withheld (leader "before") when an assessment is missing (every cumulative row then reads skipped); the assessments of the two runs, or of the baseline and the later run, are incompatible (algorithm, tolerance version, reference hash, section map, the set of classification cells, or an input digest: the original's stems, the cover's lead take(s), its other vocal tracks and MR, which differ or are recorded on one side only; the original's stems recorded on neither side also withhold once a cell is scored against an original); an assessment does not describe its own run as it stands (its `mix_sha256` differs from `mix.wav`'s hash, report.json records no `mix_sha256` or another one, the run's config.json or report.json changed after the assessment, or a cover input in the run's config.json (each lead take, each other vocal track, the MR) has no digest in the assessment or not the one the run's report.json recorded); a changed setting is not covered by `--declared-settings` (prefix match; omitted = nothing declared, so any change withholds) or is not a lever of the target metric; the baseline lacks an assessment, report or `mix.wav`; the dry-lead guard cannot be evaluated; or delivery failed. `--baseline` defaults to the earlier run. Every file is read and checked, the verdict computed and the excerpt checked before anything is written: a missing or unreadable `mix.wav`, report.json or config.json in either compared run, an invalid JSON file, or a malformed field the comparison reads (an assessment cell whose `status` is not within/outside/n/a, a within/outside cell without a finite `signed` or an n/a cell with one, a missing section field, a digest that is not SHA-256 hex, a config's inputs without a string vocal/backing path or track name, a report reading that is not a finite number, an active duck or limiter without its reading), exits 2 naming the file and the field, which is an input error, not a withheld verdict; the same output folder can be used again after the fix. A measurement, not an approval (listening stays pending). | `before_run after_run [--output-dir DIR] [--start S] [--duration S] [--hypothesis TEXT] [--target METRIC/SECTION[/SUFFIX]] [--baseline RUN] [--declared-settings PATH ...]` |
| `tools/cover_assess.py` | **Measurement ear: one cover_mix run against the original song's stems** (measurement only; listening stays pending). The reference is `assess.json` (`--reference`, else next to the render's `config_source`, else in the run's song folder; without one only cover values are written, per 10 s window, and there are no findings): original vocal/backing stems (the render's MR when `original_backing` is omitted; the MR defines time zero and is never moved by `original_delay_ms`), `original_delay_ms`, named sections (`key`, `original_extra_vocals`), `exclude`, `locked_settings`. The cover's raw inputs (lead take(s), MR) are read from the run's song folder (the folder of `config_source`, else the folder that holds `runs/`, never the reference's folder) and must match the digests the render recorded; a run whose report.json has no input digests must be re-rendered. Per section (or 10 s windows) it measures vocal-minus-backing balance, 2-5 kHz presence balance, Model II masking (median and p90), tone shift of the processed dry lead against the raw take and the original, phrase-end tail ratio, dynamics spread, sibilance, an L2PM mix-clarity value and the dry-lead balance guard, always inside time-paired phrases of the cover and the original (phrases split at gaps of 300 ms or more; a phrase longer than 4 s is paired as equal pieces of at most 4 s, while phrase ends stay on whole phrases; the original side uses the whole phrases its paired pieces belong to). A cell the original cannot support (original active under 20 % of the section, fewer than 3 paired phrases, extra vocals, backing leakage, excluded, no dry `stems/lead.wav`; tail also needs 3 phrase ends on each side; L2PM needs a defined original score) is `comparable: false` with the reason. Scored metrics (`TOLERANCES_VERSION` 2): balance, presence, masking, dynamics and sibilance; tone shift, tail ratio and L2PM are report only (values written, never findings or targets). Values are in dB except masking, a score (a sum of band ratios, not a level); assessment.txt prints each metric's unit. Findings are scored cells outside their direction rule, ranked by distance beyond tolerance / minimum change (Δmin), each with candidate settings (levers); a finding whose levers are all in `locked_settings` is marked locked (report only). Tolerances are heuristics calibrated on one song, not perceptual thresholds (`docs/knowledge.md`). About 1 minute per run with a cache hit, about 2 minutes when it builds the cache (4-minute song). Writes `assessment.json`/`assessment.txt` into the run folder with the hashes of every file read (the run's stems, `mix.wav` as `mix_sha256`, config.json, report.json, the cover's inputs, the original stems, assess.json) and, for each vocal track outside the lead group, the digest the render recorded (`vocal_input:<name>`; that take is not read), the algorithm version (`cover_assess/3`; assessments made by an earlier version are incompatible, so re-assess both runs) and tolerance version, and `cache_key` (null without original stems); original-side work is cached in `<song>/assess_cache/` under that key. A cache that cannot be written leaves a note and the values are complete. `--section-gain NAME=DB` (repeatable, each section at most once, and never two sections whose ramps overlap) prints the whole `vocal.automation` list for `cover.json`: the run's own points with the named section's points replaced by a plateau at DB (DB is the absolute automation gain there, not added to the points it replaces; ±3 dB per section, 0.3 s ramps centred on the section edges, all points within ±6 dB; refused when `vocal.automation` is locked) and writes nothing. Exit 2 on invalid input (an invalid reference, report.json or config.json, a song duration that is not a finite positive number of seconds up to 86400, a JSON number too large for a float, a changed or missing input, unreadable audio, a section named twice or two sections whose ramps overlap). | `run_dir [--reference assess.json] [--section-gain NAME=DB]` |
| `tools/analyze.py` | Analyze one audio file (vocal, backing or mix): LUFS, LRA, per-channel sample/true peak and crest factor, transient density, spectral centroid, stereo balance/correlation/M-S width, 1/3-octave freq response (mono downmix), hum detection (narrow persistent mains lines in the quietest passages), vocal sibilance/pitch/plosive metrics, 10-band text spectrogram + RMS waveform + PNG. Unmeasurable values are null; files with non-finite samples are rejected. | `<file> --output-dir DIR` |
| `tools/compare_reference.py` | Compare target mix against reference: 1/3-octave spectral delta (level-matched on the median band delta, `level_match_method`), LUFS/LRA/crest factor delta, worst-channel dBTP, spectral balance by region, ASCII two-sided bar chart, EQ hypotheses for bands above --threshold. Optional `--apply WAV` bakes an inverse-delta EQ (adjacent same-sign bands merged into one filter, max 6 filters, each and the combined response capped at ±6 dB; the set is scaled down (`auto_eq_scale`) rather than worsen any band). The corrected WAV is float and not peak-normalized (`apply_output_peak_dbfs`). Unmeasurable values are null. Outputs comparison.json + comparison.txt. | `reference.wav target.wav --output-dir DIR [--threshold DB] [--apply OUT.wav] [--apply-phase minimum\|zero]` |
| `tools/prepare_audition.py` | Export paired excerpts with matched loudness and source hashes; linear gain only, no audition performed. | `before.wav after.wav --output-dir NEW_DIR [--start S] [--after-start S] [--duration S]` |
| `tools/codec_roundtrip.py` | Encode an export with the local ffmpeg (AAC 256k, Vorbis 320k, Opus 160k, MP3 320k — whichever encoders the build has), decode to float WAV and measure sample peak, 8x true peak, overs, loudness and the time of the worst peak against `--tp-ceiling`. Keeps the decoded files for a codec listening review; exit 1 when any decoded TP exceeds the ceiling. One local encoder build, not the platforms' encoders. | `master.wav --output-dir DIR [--codecs aac,vorbis,opus,mp3] [--tp-ceiling -1.0]` |
| `tools/review_delivery.py` | Check exact export plus scoped human feedback; missing/stale/narrow approval cannot complete delivery. Exit 1 means review is incomplete or failed. `--bit-depth 32` accepts 32-bit PCM or float. `codec_roundtrip` evidence carries the hash of the reviewed WAV export, not of the decoded codec file. | `audio.wav --output-dir DIR --tp-ceiling N [--sample-rate N] [--bit-depth N] [--evidence records.json] [--target-lufs CONTRACTUAL_N] [--require-codec-review]` |
| `tools/apply_eq.py` | Apply EQ filter chain to one file: notch, HP, LP, bandpass, peak, lowshelf, highshelf. Vocal presets (`eq_vocal_*`; `--list-presets` lists only presets with EQ filters; a non-EQ preset is an error). Notches from analysis hum detection via `--from-analysis` — check the hum finding first. | `<file> --output-dir DIR [--preset NAME] [--filter JSON]... [--from-analysis analysis.json]` |
| `tools/apply_dynamic_eq.py` | Blend a bounded bell cut under a linked RMS detector. External sidechain must match the input timeline; no trigger means dry bypass. Use for an auditioned frequency-overlap hypothesis, not automatic spectral matching. | `input.wav --output-dir DIR --frequency-hz N [--sidechain-path trigger.wav] [--max-cut-db N] [--threshold-db N]` |
| `tools/apply_compression.py` | Apply dynamic range compression (pedalboard/JUCE). Parallel compression via --mix. Stereo channels share one linked gain curve. Sidechain compression via --sidechain (custom envelope follower; the sidechain must match the input sample rate and length). Explicit CLI values override preset values. Vocal presets (`comp_vocal_*`). | `<file> --output-dir DIR [--preset NAME] [--threshold DB] [--ratio N] [--attack MS] [--release MS] [--mix 0-1] [--sidechain FILE] [--sc-hp HZ] [--sc-lp HZ]` |
| `tools/apply_deesser.py` | Frequency-specific sidechain compressor for vocal sibilance control. Detection band is 5-8 kHz (5500-8500 default), gain reduction is full-band. Chain placement: AFTER compression (the comp amplifies sibilance peaks, so the de-esser catches them at the comp's output). Presets: deesser_smooth, deesser_aggressive, deesser_male_lead, deesser_female_lead. `relevance_check` skips when the sibilance band peak is below -25 dBFS (nothing to de-ess). | `<file> --output-dir DIR [--preset NAME] [--threshold DB] [--ratio N] [--attack MS] [--release MS] [--detect-low HZ] [--detect-high HZ] [--force]` |
| `tools/apply_reverb.py` | Apply reverb to one file. Two engines: **algorithmic** Freeverb (presets: hall_ambient, vocal_plate, vocal_chamber, vocal_hall_wide) or **convolution** via `--ir <wav>` / `--ir-preset NAME` (built-in IR pack: plate_short, plate_long, room_tight, room_live, hall_concert, spring_guitar). Pre-delay can be tempo-synced via `--bpm + --pre-delay-division`. Sidechain ducking on the reverb tail via `--sidechain trigger.wav`. Insert mode (dry+wet) or send mode (--send, wet only). The convolution return is level-matched to Freeverb at the same room_size/damping/width (`convolution_makeup_db` in the report), so preset `wet` values mean the same for both engines. Sidechain must match input length and rate. `--output-dir` is required. | `<file> --output-dir DIR [--preset NAME \| --ir-preset NAME \| --ir WAV] [--send] [--pre-delay MS] [--bpm BPM --pre-delay-division eighth\|sixteenth\|...] [--wet 0-1] [--hp HZ] [--lp HZ] [--sidechain WAV] [--sc-depth DB] [--sc-hp HZ] [--sc-lp HZ]` |
| `tools/generate_irs.py` | Generates the IR pack into `tools/irs/` (six synthetic impulse responses — plate_short, plate_long, room_tight, room_live, hall_concert, spring_guitar). Synthetic so no licensing friction, ships with the repo. Run once at project setup. | `python tools/generate_irs.py` (no args) |
| `tools/apply_delay.py` | Delay/echo: normal (slapback, single echo, multi-tap with feedback) and pingpong (alternating L/R, mono→stereo). BPM-synced via --bpm + --division. HP/LP filter the summed wet signal once (repeats do not darken progressively). Send mode (--send) for return routing. Explicit CLI values override preset values. Presets: delay_pingpong_send, delay_pre_delay (wet-only send). | `<file> --output-dir DIR [--preset NAME] [--mode normal\|pingpong] [--delay-ms MS] [--feedback 0-0.95] [--mix 0-1] [--bpm BPM] [--division eighth\|dotted-eighth\|...] [--hp HZ] [--lp HZ] [--send]` |
| `tools/apply_saturation.py` | Harmonic saturation: tape (symmetric tanh, odd harmonics), tube (asymmetric tanh, even + odd harmonics, DC-blocked at 10 Hz), clipper (cubic soft clip, odd harmonics). RMS-normalized output. Parallel mode via --mix. Explicit CLI values override preset values. Presets: sat_tape_subtle, sat_clipper_parallel. | `<file> --output-dir DIR [--preset NAME] [--mode tape\|tube\|clipper] [--drive 0-1] [--asymmetry 0-1] [--mix 0-1]` |
| `tools/apply_pitch_correct.py` | Vocal pitch correction to a scale (monophonic vocal). Praat (parselmouth) pitch points every 10 ms; librosa.pyin is a second opinion, and a point moves only where pYIN calls it voiced with probability >= `--min-confidence` (default 0.5) and both trackers agree within 50 cents (breaths, consonants and octave errors are left alone). Target: nearest scale pitch in continuous MIDI (ties to the lower note); `strength` scales the distance in cents (0=none, 1=full Auto-Tune snap) and is applied to the singer's own curve. Praat overlap-add (TD-PSOLA) resynthesis on the original pulses. strength 0 or nothing to correct copies the input samples unchanged (`bypassed`). Stereo: identical channels stay dual mono; different channels are refused unless `--downmix` (writes mono). The report gives requested shifts, the measured achieved-minus-requested error (median, p95), skipped points and a `range_warning` when the pitch touches `--fmin`/`--fmax` (default 65-1100 Hz). 7 modes: major, minor, harmonic_minor, dorian, mixolydian, chromatic (nearest semitone), natural_minor. Presets: pitch_correct_subtle, pitch_correct_pop, pitch_correct_hard_tune. Pitch correction is the user's choice. | `<file> --output-dir DIR --scale-root NOTE --scale-mode MODE [--strength 0-1] [--preset NAME] [--fmin HZ] [--fmax HZ] [--min-confidence 0-1] [--downmix]` |
| `tools/apply_automation.py` | Apply explicit channel-linked gain rides with linear interpolation in dB, preserving timing and floating-point headroom. Records replay metadata. | `<input.wav> --output-dir DIR --points curve.json` |
| `tools/apply_plugin.py` | Process one file through an external VST3 (or macOS AU) plugin via pedalboard: optional saved state, parameters by name, offline render with the plugin's reported latency compensated, dry/wet `--mix`, `--tail-sec` padding for reverb/delay tails, float output. Records plugin path, identity/version, binary or bundle hash, full parameter snapshot and the raw state (`<output>.plugin_state.bin`); a changed plugin binary shows as a different dependency hash. Ableton's built-in devices are not plugins and cannot be hosted. | `<file> --plugin PATH.vst3 --output-dir DIR [--plugin-name NAME] [--params params.json] [--param NAME=VALUE]... [--state FILE] [--mix 0-1] [--tail-sec S] [--suffix NAME]` or `--plugin PATH --list-params` |
| `tools/run_plan.py` | Run a declarative JSON plan of tool steps instead of an ad-hoc driver script: `vars` with `${name}` expansion (`--var` overrides), per-file `foreach` globs with `${file}`/`${dir}`/`${name}`/`${stem}`, `parallel` workers, `allow_exit_codes`. Only public tools/*.py run (no shell). Validates everything before running, stops at the first failing step, and writes `<plan>.run.json` (commands, exit codes, durations, plan hash, git commit) and `<plan>.run.log`. Each tool still writes its own operation records. | `plan.json [--dry-run] [--only ID]... [--from ID] [--var NAME=VALUE]...` |

The standalone processing tools (`apply_*`) are for experiments on a single
file, for example auditioning a plugin or a preset on the vocal before moving
the chosen setting into `cover.json`. The delivered mix always comes from
`tools/cover_mix.py`.

### Optional creative tool - measurement prompt, audition required

`tools/apply_exciter.py` adds high-frequency harmonics (HP + 4x-oversampled
symmetric tanh, mixed back in). **It is not a default processing step.** Its
built-in `relevance_check` refuses already-bright sources (air band > -40 dBFS
or centroid > 4 kHz) and low-frequency-dominant ones, writing a report instead
of audio unless `--force` is passed. Presets: exciter_vocal_air,
exciter_dull_mix. Respect the skip by default; an override needs a documented
reason.

| Tool | What it does | Key args |
|---|---|---|
| `tools/apply_exciter.py` | HF harmonic generator with a relevance check (see above). | `<file> --output-dir DIR --preset NAME [--hp-hz HZ] [--drive N] [--mix 0-1] [--force]` |

## Output structure

```
covers/
└── <song>/
    ├── vocal.wav, mr.wav              <- inputs, never modified (or several vocal files)
    ├── <original>_vocals.wav, ...     <- the original song's separated stems (when measuring against it), never modified
    ├── cover.json                     <- working config (the only render config the agent edits)
    ├── assess.json                    <- cover_assess reference: original stems, sections, extra vocals, exclusions, locked settings
    ├── assess_cache/                  <- cover_assess original-side cache (keyed by file hashes and the algorithm version; rebuilt when missing)
    ├── loop.json                      <- improvement loop log, one entry per iteration or ineligible finding
    ├── loop/final-<YYYYMMDD-HHMM>/    <- the loop's final cover_compare: first run -> final leader, with audition/ excerpts
    ├── analysis/                      <- analyze / cover_masking / compare_reference on the inputs
    └── runs/
        ├── 001-<config hash>/
        │   ├── config.json            <- resolved settings of this render (restore point)
        │   ├── mix.wav                <- 24-bit master: the delivery candidate
        │   ├── vocal_post_fader.wav   <- float stem: dry vocal + sends at mix level
        │   ├── backing_post_fader.wav <- float stem: backing after EQ, fader and duck
        │   ├── stems/lead.wav         <- float dry lead stem, always; other groups' stems/<group>.wav with two or more groups
        │   ├── report.json/.txt       <- trims, processor activity, master, masking, delivery
        │   ├── assessment.json/.txt   <- cover_assess output (when run): cells, findings, not comparable, input hashes, cache key
        │   ├── codec/                 <- codec_roundtrip output (when run)
        │   └── compare-<earlier run>/ <- cover_compare output with audition/ excerpts (and the verdict with assessments)
        └── 002-<config hash>/ ...
```

## Workflow

1. Check that all files share one timeline (same start). Set
   `inputs.vocal_offset_ms` (all vocals) or a track's `offset_ms` only for a
   measured latency offset.
2. Write a minimal `cover.json` (`schema_version`, `inputs.vocal` or
   `inputs.vocals`, `inputs.backing`); `python tools/cover_mix.py
   --print-defaults` lists every setting and its default (in the several-tracks
   form). With several tracks, put tracks that get the same treatment in one
   group (lead, doubles, harmonies, ad-libs); split a group only when its
   tracks need different compression or EQ. Render the default chain as the
   baseline draft.
3. Read `runs/NNN-*/report.txt`: delivery checks, input trims, compressor and
   de-esser activity, rider spread, duck depth, limiter reduction and the
   masking events (timestamps, band, gap). Treat masking events as places to
   audition, not as proof the vocal is inaudible.
4. Change one coherent group of settings per render, then run
   `tools/cover_compare.py` on the two runs with a `--hypothesis` and review the
   matched excerpts. Keep or revert by listening; to revert, copy the earlier
   run's `config.json` back over `cover.json`.
5. Typical levers: `vocal.gain_db` sets the overall balance; `vocal.rider`
   evens out phrases; `backing.duck` frees the vocal's presence band while it
   sings (start at the masking report's `largest_masking_band_hz`, 1-3 dB);
   `vocal.deesser` (raise `threshold_db` when it is active most of the time)
   and `vocal.eq` address timbre; sends add space. With several groups, a
   group's `gain_db`, track `pan` and the group's send offsets set the blend;
   `vocal_masking` events point at places where another vocal covers the lead
   (audition them with `tools/cover_compare.py --start <event start>`).
6. `master.target_lufs` defaults to -14 LUFS and `master.tp_ceiling_dbtp` to
   -1 dBTP (YouTube-oriented house targets, not a platform contract). Lossy
   encoding can raise decoded peaks a little above the ceiling; lower the
   ceiling (for example -1.5) if the codec round trip must stay under -1 dBTP.
7. For an upload, run `tools/codec_roundtrip.py` on the final `mix.wav`, then
   `tools/review_delivery.py` with the agreed ceiling, format requirements and
   the actual listening records. Full-song human approval must match the export
   hash.

When investigating a click or distortion, compare the input file, the
post-fader stems and the master at the same timestamp before blaming a
processor. Many artifacts are in the source recording.

### Autonomous improvement loop

Run the loop only when the user asks for it, and only for a song with the
original's separated stems. It searches settings by measurement:
`tools/cover_assess.py` measures each render against the original, and
`tools/cover_compare.py` names the provisional leader. A verdict is a
measurement, never an approval; the user's listening decides what is kept.
Read the metric rules and limits in `docs/knowledge.md` ("The measurement
ear") first. `cover_compare` does not read `locked_settings`; keeping locked
settings unchanged is the loop's job.

**Before the first iteration**

1. Check the original stems and write `covers/<song>/assess.json`: the section
   map of checklist step 6 (`key: true` for sections that must not get worse),
   `original_extra_vocals` for sections where the original has harmonies,
   choruses or ad-libs the cover lacks (ask the user), `exclude`,
   `original_delay_ms` when the stems are offset from the MR, and
   `locked_settings` (approved settings and stated preferences).
2. Agree the budget: N iterations of one render each, default 5; the user may
   set it. Announce the time before starting: about 4-6 minutes per iteration
   on the development laptop (render 2-4 min, assessment about 1 min, compare
   tens of seconds), plus about 2 minutes for the first assessment, which
   builds `assess_cache/`.
3. Render the current `cover.json` (or reuse an existing run with the same
   `config.json`) and run `cover_assess.py` on it. This first run of the loop
   is the first leader and the `--baseline` of every compare; it does not use
   the budget. If it has no finding, stop and report why (all within
   tolerance, or the `not_comparable` reasons).

**One iteration** (keep the progress checklist visible, one line per step)

1. Start from the recorded leader: copy the leader run's `config.json` over
   `cover.json`, so every attempt changes the leader's settings and nothing
   left over from a failed or rejected attempt.
2. Choose the attempt: the highest-ranked finding of the leader's
   `assessment.json` that is outside tolerance in the current leader, not
   locked, eligible, and has an untried setting group. The attempt ID is target +
   setting group + values (for example `balance_db/verse2 | vocal.automation |
   verse2 +2 dB`). A finding may be retried once with a different setting
   group; never repeat an attempt ID. Judge eligibility on the step you would
   take, not on the full correction: a partial step that moves the target cell
   by at least its Δmin inside every guard is eligible, even if the cell then
   stays outside tolerance. A finding is not eligible only when every step
   large enough to move it by its Δmin would necessarily trip a veto or
   cumulative limit against the baseline, known before rendering (for example
   a vocal cut when the dry-lead balance has already dropped more than 0.8 dB
   against the baseline, so even the 0.7 dB balance Δmin would pass the 1.5 dB
   guard: see Limits). Append a `loop.json` entry for it with the reason in
   `ineligible` (no render; it does not use the budget) and take the next
   finding.
3. Write the hypothesis and the target cell, then change one setting group in
   `cover.json`: levers of the target metric only (`docs/knowledge.md`), never
   a path in `locked_settings`. For a section-local balance finding, run
   `tools/cover_assess.py <leader run> --section-gain NAME=DB` and put the
   printed list into `vocal.automation`. Use a song-wide setting
   (`vocal.gain_db`, EQ, compressor, duck) only when the cover differs from
   the original in the same direction in every comparable section.
4. Render, then run `cover_assess.py` on the new run.
5. Compare against the leader. `--baseline` is always the first run of the
   loop; the declared settings are the one setting group changed in this
   iteration (dotted paths or prefixes):

   ```bash
   python tools/cover_compare.py runs/<leader> runs/<new> --target <metric/section[/suffix]> --baseline runs/<first run> --declared-settings <paths> --hypothesis "<text>"
   ```

6. "after": the new run becomes the leader. "before": copy the leader's
   `config.json` back over `cover.json`.
7. A technical failure (the render, `cover_assess.py` or `cover_compare.py`
   ends with an error, or no usable run folder exists) is logged separately
   from a rejection: copy the leader's `config.json` back over `cover.json`,
   keep the failed run folder (never delete it) and record what failed and its
   error. Both use up the iteration. A render that fails its delivery checks
   (cover_mix exit 1) is not a technical failure: it is still assessed and
   compared, and its verdict is withheld.
8. Append the entry to `loop.json`.

`covers/<song>/loop.json` is a JSON list, oldest first. Each entry has
`iteration` (null for an ineligible finding), `attempt_id`, `run` (the new run
folder; null when no render was made or the render left no folder),
`leader_before` (the leader at the start of the iteration, whose `config.json`
the attempt started from), `hypothesis`, `target`, `declared_settings`,
`verdict` (compare.json's `assessment.provisional_leader`; null on a technical
failure), `reasons` (compare.json's `assessment.reasons`, vetoes included),
`key_deltas`, `technical_failure` (null, or what failed and its error) and
`ineligible` (null, or why the finding cannot be corrected inside the guards).
`key_deltas` copies from compare.json the target cell's `signed` value before
and after, and each cumulative row's change against the baseline: per section
for the dry-lead and wet rows (their `delta`), one number for the others, and
the skip reason for a skipped row:

```json
"key_deltas": {"target": {"before": 1.2, "after": -0.6},
               "dry_balance_db": {"verse1": 0.0, "verse2": 1.8},
               "wet_contribution_db": {"verse1": 0.0, "verse2": -0.04},
               "duck_mean_cut_db": 0.0, "limiter_max_reduction_db": 0.3,
               "limited_fraction_over_1db": 0.0012,
               "mix_clarity_l2pm": {"skipped": "report-only (no tolerance yet)"}}
```

**Early stop** only when no eligible attempt remains: every scored cell of the
leader is within tolerance (no findings), or every remaining finding is locked,
not eligible, or has had every setting group of its levers tried (at most two
per finding). Otherwise use the whole budget.

**Final comparison.** If the leader is still the first run, make no
self-comparison and report "no change kept". Otherwise:

```bash
python tools/cover_compare.py runs/<first run> runs/<leader> --output-dir covers/<song>/loop/final-<YYYYMMDD-HHMM> --start S --duration D
```

`S` is the start of the section whose distance to the original fell most: the
largest drop of a scored cell's `distance` (its distance beyond tolerance,
which is 0 inside tolerance) from the first run's assessment to the leader's;
`D` is that section's length, at most 20 s. This compare spans several
changes with no single target, so its verdict block reads "before" (no target,
undeclared settings); use its settings diff, measurement deltas and excerpts.

**Report** the changes the loop kept provisionally (target, setting group,
measured move), the rejected attempts with their reasons, technical failures, the remaining
findings (locked and ineligible ones included) and not-comparable cells, the limits below,
the final run folder and the excerpt path. Status: "rendered for review;
listening pending".

**Never** in the loop: pitch or timing edits; changes unrelated to a finding;
changing a locked setting or an input file; overwriting an approved run (every
render is a new folder); declaring approval or completion, or presenting a
verdict as a listening result.

**After the user listens**, record the feedback under the listening-evidence
rules with its narrow scope (an excerpt belongs to its source hash in
`audition.json`). Add any stated preference (for example "keep this reverb":
`sends.reverb`) to `locked_settings`. An edited `assess.json` has a new hash:
re-run `cover_assess.py` on the runs you compare next, or their verdicts are
withheld (reference hash differs).

**Limits** (state the relevant ones in the report):

- Clipping is invisible to every assessment metric; only the limiter figures
  in report.json catch it (the limiter guard).
- A vocal cut of 1.5 dB or more against the baseline trips the dry-lead
  guard, and a cut can also trip the "worse by 2×Δmin" veto on masking (Δmin
  0.3; on 신호등 a 2 dB cut did). Correct a too-loud vocal in steps of at least
  the 0.7 dB balance Δmin that stay below the guard; once the room left
  against the baseline is smaller than such a step, the finding is not
  eligible (iteration step 2): report it for listening instead.
- Backing changes other than `backing.duck` (`backing.eq`, `backing.gain_db`)
  are not levers of any metric, so the lever rule withholds their verdict.
- The wet-contribution limit (0.3 dB) was calibrated on a single-vocal render.
  With several vocal groups `vocal_post_fader` also holds the other groups, so
  a lead-only change can move it.
- Tone shift, tail ratio and L2PM are report only, so the loop never targets
  timbre, depth or mix clarity; their values go to the report for listening.
  `tail_ratio_db` also needs 3 valid original phrase ends per section; on dense
  songs it is not comparable.
- Vocals only the original has must be declared (`original_extra_vocals`), or
  the balance against the original is biased.

## Analysis interpretation — what to say after reading analysis.json

After reading analysis, always give a recommendation. The recommendation may
be "no action needed" — that is a valid and useful answer. Never leave analysis
results without a verdict.

| Field | Location in JSON | Typical range | Action if outside range |
|---|---|---|---|
| integrated_lufs | loudness.integrated_lufs | vocal take: -30 to -16 LUFS; finished backing: -14 to -7 LUFS | cover_mix trims both to -20 LUFS, so this informs headroom, not balance. null = not measurable (silent/too short). |
| headroom_verdict | loudness.headroom_verdict | `[OK]` (peak < -6 dBFS) | On the vocal input, `[CLIP]` (≥ -1 dBFS or TP ≥ -1 dBTP) is a reason to check the recording for actual clipped samples before mixing. A finished backing usually reads `[CLIP]`; that is expected. |
| loudness_range_lu | loudness.loudness_range_lu | vocal 5–16 LU; mix 3–12 LU | Very high vocal LRA: phrases vary a lot (the rider and compressor address it). Very low backing LRA: it is already heavily limited; avoid more master compression. |
| crest_factor_db | loudness.crest_factor_db | 10–18 dB (vocal) | Peak and RMS of the loudest channel. < 8 dB: heavily limited source. > 20 dB: very dynamic — compression is one option, not a requirement. |
| stereo.balance_db | stereo.balance_db | ±1.5 dB | > ±3 dB on the backing: check channel assignment. null = one channel silent. |
| stereo.lr_correlation | stereo.lr_correlation | +0.6 to +0.95 | Negative: out-of-phase (check mono compatibility). |
| spectral_centroid_hz | spectral_centroid_hz | varies | Use to confirm EQ changes had the expected effect. |
| hum_detection.hum_detected | hum_detection.hum_detected | false | Requires narrow persistent lines within ±0.5 Hz of at least 2 mains harmonics in the quietest passages ("Not analysed" under 8 s of audio). true: audition candidate notches from hum_detection.harmonics in a quiet passage before applying them. |
| frequency_bands_crest_db.* | frequency_bands_crest_db (per band, mono downmix) | 8-15 dB typical | < 6 dB: band is already squashed. > 18 dB: band is very dynamic. |
| pumping.pumping_detected | pumping.pumping_detected | false | true is a **suspicion, not a verdict** — see "Interpreting pumping_detected" below. |
| vocal.sibilance.peak_db | vocal.sibilance.peak_db (vocals only) | -25 to -35 dBFS typical | > -25 dBFS: sibilance may be loud — listen; the de-esser is a candidate. < -35: little sibilance content. |
| vocal.pitch.cents_std | vocal.pitch.cents_std (vocals only) | < 15 cents (well intoned) | RMS cents from per-note targets after removing the global tuning offset (`tuning_offset_cents`); vibrato and tracker jitter are smoothed out; random notes would give about 29. 15-25: noticeable — listen to the flagged phrases. > 25: surface to the user; pitch correction is their choice. Also read `fraction_over_25_cents` and `cents_mad`. |
| vocal.plosive.events_per_minute | vocal.plosive.events_per_minute (`events_count` is the total) | 0-3 per minute | Low-frequency bursts within 12 dB of the stem's loud level. > 10 per minute: many p/b bursts — audition a higher vocal HP (100-120 Hz) or clip-gain automation on the worst ones. |

Transient metrics (transient density, transient_profile) describe percussive
sources; ignore them for vocals.

**Rule:** if all metrics are within range and the spectrogram looks normal,
say so explicitly ("analysis looks clean — no action needed before the first
render"). Do not invent problems. Do not recommend processing without a
specific reason from the data.

### Interpreting pumping_detected

The detector measures envelope modulation and can flag vocal phrasing,
repeating patterns in the backing, or compression artifacts. It cannot
distinguish those from statistics alone. A new flag after processing is a
threshold crossing, not proof that processing introduced an audible defect.

Compare the same passage before/after at matched loudness. Examine the gain
envelope and release behavior. Use direct listening or actual human feedback
to decide whether to keep, soften, or revert the change. If listening is
unavailable, report the candidate cause and the excerpt to review without
declaring an artifact or a clean result.

## Analysis tool decision tree - when to run what

Use analysis to answer a specific question. Numerical thresholds generate
hypotheses; they do not authorize automatic corrective processing.

| Trigger | Check | Decision |
|---|---|---|
| New song | `tools/analyze.py` on vocal and backing, timeline check | Confirm usable inputs, recording problems and the section map. |
| User supplies a reference | `tools/compare_reference.py` on corresponding passages at matched loudness | Establish intended tone and balance; account for arrangement differences. |
| Vocal sounds buried in places | Masking events and timeline in the run report (or `tools/cover_masking.py`); with several tracks also `vocal_masking` | Audition the flagged passages; try the duck, rider or vocal EQ as one change; for `vocal_masking` events try the other group's level, pan or EQ. |
| Suspected sibilance, pitch or pumping issue | Relevant analysis plus audition | Process only an identified audible problem; preserve intentional effects. |
| Settings changed | `tools/cover_compare.py` on the two runs | Keep, revise or revert according to the stated goal and listening. |
| User asks for autonomous improvement | Original stems and `assess.json`; `tools/cover_assess.py` on the baseline, then the "Autonomous improvement loop" (render, assess, compare per iteration) | Run it within the agreed budget; a new render becomes the provisional leader only on an "after" verdict; report the final candidate as "rendered for review; listening pending". |
| Master exported for upload | `tools/codec_roundtrip.py`, then `tools/review_delivery.py` | Verify file properties, peaks and any contracted loudness requirement. |

## Progress reporting during long operations

Renders and analyses take tens of seconds to a few minutes. Keep the user
informed: announce what you are running and on which file, report the key
result in one line when it finishes, and say upfront when a step is slow
(a full-song render). Never run a batch silently.

When executing a plan of three or more steps, keep a visible checklist and
reprint it after each step:

```
[x] analyze vocal.wav — sibilance -28 dBFS, pitch 12 cents
[>] render 002 — duck 2500 Hz -3 dB (running...)
[ ] compare 001 -> 002
```

## Reference comparison workflow

Use a user-provided or otherwise authorized reference when available. Record
its exact version, comparison passage, and what it demonstrates (for example,
vocal presence or depth). Research articles cannot replace audio references.
If no reference is available, state that limitation; do not invent one.

`tools/compare_reference.py` measures loudness and spectral differences.
Compare similar musical sections at matched loudness. Differences can come
from arrangement, tuning, the singer, or production intent. Its suggested EQ
filters are hypotheses: do not apply inverse spectral matching automatically.
A quieter mix is not inherently worse, and playback normalization does not
establish an artistic loudness target.

## Session end summary

Report the current state clearly: draft, technically checked with listening
pending, revision requested, or approved for the specified delivery. Include:

- Input and take decisions, applied settings, and retained preferences.
- Links to the exact run folders and any matched audition excerpts.
- Measured results and contractual checks, separately from artistic judgments.
- Direct audition performed, human feedback and its scope, and unresolved issues.

Do not automatically create a narrative document unless the user requested one.
Keep the run folders, comparison records and delivery-review records with the
song. Show test results as software verification, never as a sound-quality score.

## Creative processing decision rules

Start from a stated listening problem or artistic intention. Relevance checks
are conservative tool safeguards, not evidence that an effect improves music.
A documented override may be justified within existing user authorization;
never force a process solely to pass a score or a downstream tool's guard.

Compare before/after metrics and matched audio for each consequential change.
Without listening, describe candidate causes and keep the choice provisional.
Keep chains as simple as the job permits; processing should not be added to
satisfy a genre recipe. If further processing is needed, review the earlier
choices before stacking another effect.

Do not quantize, tune, or remove breaths solely because the user named a genre.
Duck or shorten the vocal reverb if it interferes with active words, keeping
the dry vocal and letting tails emerge in gaps; compare at the same dry/wet
balance before claiming better intelligibility.

## Reproducibility

Each cover_mix run folder holds the resolved `config.json`, and `report.json`
records the config hash, the input files' hashes and the git commit. Rendering
the same config from the same inputs with the same code yields identical audio.
Never overwrite an approved run; every render gets a new folder.

The standalone processing tools save `<output-stem>.operation.json` next to
their WAV (schema 2): complete callable arguments with resolved defaults, data
`dependencies` (inputs, presets, plugin binaries), `engine` hashes of the tool
modules loaded, and the decoded-audio hash of the output. To reproduce one,
re-run the recorded call and compare the output hash.

## Ground rules

- State observations, uncertainty and the intended audible improvement.
- Preserve the user's artistic decisions and existing approvals.
- Diagnose missing inputs, nonfinite samples, timeline mismatches and export
  clipping before musical work.
- Check every exported master against the agreed specification. LUFS, LRA,
  spectral similarity and masking heuristics do not replace listening.
- Add knowledge only with source, scope, evidence type and verification date.
  Internet research must not silently modify an approved song's decisions.
