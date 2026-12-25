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

1. Read `docs/knowledge.md` (a short index), then only the topic files in
   `docs/knowledge/` that the task needs. Distinguish requirements,
   recommendations, heuristics, preferences, and observations from an earlier
   session.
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

Experiment preferences are a different record. `tools/blind_round.py --reveal`
writes one per judged clip with scope `engine_experiment_excerpt`, `artifact`,
`artifact_hash` (the clip file's SHA-256), `engine` (the candidate), `reviewer`,
`source`, `quote` (their words, empty when they only picked) and `preference`
(`best`, `tied_best`, `worst`), and one per phrase for its comment or
`undecided`. They have no `decision`: a blind "best" is never turned into
`approved`. When one ledger holds both kinds, pass `tools/review_delivery.py`
the output of `blind_round.py --delivery-evidence`, not the ledger. Do not open
a round's key, or say what is in it, before the user has answered.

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
see `docs/knowledge/cover-mixing.md`); say so before starting.

## Available tools

Read the tool's row in `docs/tools.md` (arguments, behaviour, outputs) before
running a tool you have not used in this session. Add or change a tool's
details there; keep one line per tool here.

Mixing and comparison:
- `tools/cover_mix.py` — the renderer: one `cover.json` -> a new `runs/NNN-<hash>/` (mix, stems, report). `--print-defaults` lists every setting.
- `tools/cover_compare.py` — settings diff, measurement deltas and matched-loudness excerpts of two runs; with assessments, a provisional verdict (a measurement, never an approval).
- `tools/cover_assess.py` — measures one run against the original song's separated stems per section; findings with candidate settings (measurement only).
- `tools/cover_masking.py` — time-local masking map of one vocal over the backing at mix levels.
- `tools/prepare_audition.py` — paired loudness-matched excerpts with source hashes (linear gain only).
- `tools/blind_round.py` — blind rounds of several candidates per phrase: anonymous level-matched clips, key, `LISTEN.md`, offline `listen.html`; `--reveal` records the answers as experiment preferences (never an approval).
- `tools/compare_reference.py` — spectral and loudness comparison against a reference; EQ hypotheses.

Analysis:
- `tools/analyze.py` — loudness, peaks, stereo, spectrum, hum, vocal sibilance/pitch/plosive metrics.
- `tools/vocal_notes.py` — RMVPE note analysis of one vocal (needs the ONNX model; slow, about 1.1 GB; never alongside a render).
- `tools/vocal_reference.py` — aligns a cover vocal to the original's vocal (two vocal_notes outputs) and proposes per-note pitch targets (a proposal, not an edit); with `--backing`, semitone targets for vocal_edit checked against listening expectations.

Delivery:
- `tools/codec_roundtrip.py` — encode/decode with the local ffmpeg and measure decoded peaks.
- `tools/review_delivery.py` — checks the exact export plus scoped human listening records.

Standalone processing (experiments on one file; the delivered mix always comes from `cover_mix.py`):
- `tools/apply_eq.py`, `tools/apply_dynamic_eq.py`, `tools/apply_compression.py`, `tools/apply_deesser.py`
- `tools/apply_reverb.py` (IR pack from `tools/generate_irs.py`), `tools/apply_delay.py`, `tools/apply_saturation.py`
- `tools/apply_pitch_correct.py` — pitch correction is the user's choice.
- `tools/vocal_edit.py` — note-level pitch edits from an edits.json (Praat, spliced into the dry take); its edited.wav becomes cover_mix's vocal input. Edits are the user's choice.
- `tools/apply_automation.py`, `tools/apply_plugin.py` (VST3 via pedalboard)
- `tools/apply_exciter.py` — optional creative tool, not a default step; respect its relevance-check skip.
- `tools/run_plan.py` — runs a declarative JSON plan of tool steps instead of an ad-hoc script.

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

Run it only when the user asks for it, for a song with the original's separated
stems, and follow `docs/knowledge/improvement-loop.md` step by step (read
`docs/knowledge/assessment.md` first). `tools/cover_assess.py` measures each render
against the original and `tools/cover_compare.py` names the provisional leader. A
verdict is a measurement, never an approval; the user's listening decides what is
kept, and the final candidate is reported as "rendered for review; listening pending".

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
| User asks for autonomous improvement | Original stems and `assess.json`; `tools/cover_assess.py` on the baseline, then the improvement loop (`docs/knowledge/improvement-loop.md`: render, assess, compare per iteration) | Run it within the agreed budget; a new render becomes the provisional leader only on an "after" verdict; report the final candidate as "rendered for review; listening pending". |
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
