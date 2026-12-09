# Domain Knowledge - Vocal Over Backing: Mixing and Mastering

Policy revision: 2026-09-09; cover-edition revision: 2026-12-07 (multitrack,
DAW-session and drum/bass/guitar material removed). This document separates
measurements, delivery requirements, engineering heuristics, and personal
taste. Session recipes below are historical examples unless explicitly labeled
otherwise. They must not be promoted to universal rules or used to override the
user's listening decisions.

## Evidence and research policy

Use local knowledge first. Research when a delivery specification is stale, a
technique is unfamiliar, or sources conflict. Prefer standards bodies and the
platform's own delivery documentation. Record the source URL, revision, date
verified, scope, confidence, and whether the claim is a requirement,
recommendation, heuristic, preference, or session observation. Save the evidence
used with the song so future research does not silently change a decision.

| Topic | Classification | Verified source and scope |
|---|---|---|
| Integrated loudness and true peak | Measurement specification | [ITU-R BS.1770-5 (2023)](https://www.itu.int/rec/R-REC-BS.1770-5-202311-I/en), verified 2026-09-09 |
| EBU R128 programme loudness | Broadcast recommendation / requirement when contracted | [EBU R128 (2023)](https://tech.ebu.ch/publications/r128), -23 LUFS; does not define musical quality, verified 2026-09-09 |
| Spotify playback and mastering | Platform recommendation | [Spotify](https://support.spotify.com/us/artists/article/loudness-normalization/): normal playback -14 LUFS; recommended maximum -1 dBTP, or below -2 dBTP for masters louder than -14 LUFS; verified 2026-09-09 |
| Apple stereo assets | Delivery requirements | [Apple asset guide](https://help.apple.com/itc/videoaudioassetguide/en.lproj/static.html): source resolution and format rules; -16 LUFS is not a universal stereo acceptance condition; verified 2026-09-09 |
| Reference matching | Engineering technique | [iZotope](https://www.izotope.com/en/learn/13-tips-for-using-references-while-mixing): level-match references for listening comparisons; verified 2026-09-09 |

The project's default YouTube-oriented target (-14 LUFS integrated, -1 dBTP) is
a house choice, not a verified platform requirement. Reverify current platform
documentation for each delivery brief that depends on it.

The repo's polyphase true-peak meter is an estimate; passing synthetic regressions
is not a certification. Validate against the [EBU test set](https://tech.ebu.ch/publications/ebu_loudness_test_set)
before claiming standards conformance. Oversampling the waveform does not simulate
AAC, Vorbis, or any other codec. Actual codec audition remains a separate step.

## Listening evidence and review policy

Classification: project workflow policy, revised 2026-09-09. This is a safeguard
against unsupported conclusions, not an industry delivery specification.

Declare whether the agent can actually audition audio. Distinguish direct
listening, externally supplied human feedback, and numerical inference. A
playback widget, spectral plot, or successful decoder does not establish hearing.
Without direct audition, create matched excerpts and use focused human feedback;
continue objective work while leaving subjective judgments provisional.

First renders are drafts. Preserve approval scope and file identity: approving
vocal balance in one passage does not approve the full mix or a later master.
A criticism reopens the relevant decision. Store actual feedback, source, person,
scope, decision, and reviewed audio hash. Never manufacture listening records.
`tools/review_delivery.py` validates these records against the current export;
its readiness result covers only the supplied specification and human approval.
It cannot authenticate a reviewer or certify professional quality.

`tools/prepare_audition.py` (used by `tools/cover_compare.py`) matches excerpts
with linear gain only. Both receive any additional attenuation needed for peak
headroom. Use the same section and explicit source offsets. Do not compare a
loud chorus with a quiet verse, or treat a louder option as an improvement
without checking at matched loudness.

For every consequential creative change, retain the intended improvement,
timestamp, hypothesis, parameters, measurements, comparison, human/direct
listening evidence, and decision. Review intro, quiet and dense sections, key
transitions, exposed vocal lines, and the ending. Preserve useful contrasts
instead of minimizing every metric difference. No amount of green scoring or
passing software tests establishes commercial success or artist equivalence.

## Knowledge maintenance

Use this curated repository guidance for stable concepts and repeatable review
procedures. Search primary sources for unfamiliar techniques, conflicting claims,
and current delivery rules. Reverify time-sensitive requirements for each new
delivery brief. Record URL, publication/revision, verification date, claim type,
scope, confidence, and exceptions. Vendor tutorials describe techniques and may
promote products; they do not establish universal targets.

Keep session observations and numerical recipes labeled as historical. An old
song's settings are not evidence that another performance needs those settings.
New research informs a proposed comparison; it must not silently change an
approved mix, a saved preference, or an earlier run.

## Decision policy

- Preserve the input recordings, the performance and the backing's character.
  Input trims are reported calibration, not balance decisions.
- Propose a specific audible improvement; retain it only after measurement and
  level-matched audition. A treatment that raises a score may still sound worse.
- LUFS measures programme loudness. LRA measures longer-term loudness variation;
  low LRA does not prove overcompression and high LRA does not prove good punch.
- Spectral overlap is a masking hypothesis, not a mandate to cut EQ.
- A green report means only that the stated measured checks passed. Listening
  approval, required formats and any contractual delivery checks remain separate.
- Use floating-point intermediates. Quantize at export; read back the resulting
  WAV and measure its actual loudness and true peak. Peak safety takes precedence
  when a requested loudness is unattainable without unwanted processing.

---

## Cover mixing: vocals over a finished backing

Classification: project engineering heuristics for `tools/cover_mix.py`,
written 2026-12-07. Numbers are starting points, not requirements.

### The backing is a finished product

A karaoke/MR backing is usually already mixed and mastered: dense, limited and
loud. Fit the vocal to it instead of re-mastering it. Static EQ on the backing
changes the whole arrangement everywhere; prefer the vocal-keyed dynamic cut
(`backing.duck`), which acts only while the vocal sings. Start with 1-3 dB at
the band the masking report names, listen for audible holes or pumping in the
backing, and compare at matched loudness.

### Input trims

`cover_mix` trims the backing and each vocal group (one vocal, or the sum of
a group's tracks) to -20 LUFS integrated before processing and reports the
trims. Purpose: compressor and de-esser thresholds, fader values
and the duck threshold mean the same thing for any recording level. The trims
do not decide the balance; `vocal.gain_db`, the groups' `gain_db` and
`backing.gain_db` do.

### Balance and the rider

The rider measures the K-weighted vocal-minus-backing level in 400 ms windows
over sung frames and moves the vocal toward the median of that difference
(plus `offset_db`). It evens out phrases without moving the overall balance.
K-weighting boosts the 2 kHz-and-up presence region, where much of a vocal's
energy sits, so a bright vocal can read louder against the backing than it
sounds; trust listening over the number. Bounded rides are candidates, not a
substitute for word-by-word review; important words must stay clear without
leveling away the expression.

### Reading the masking map

The map compares 1/3-octave band power of the vocal and the backing at their
actual mix levels, only on frames where the vocal sings and only in bands
where the vocal has content. Treat events as places to audition:

- Gaps in the presence region (roughly 1-5 kHz) matter most for intelligibility.
- Low-band events (below ~500 Hz) usually describe the backing's body under the
  vocal's fundamentals; they rarely justify cutting the backing.
- Band power ignores spectral fine structure, temporal masking and lyric
  context, so a flagged passage can sound clear and an unflagged one can not.

### Several vocal tracks (groups)

Classification: project engineering heuristics for `inputs.vocals`, written
2026-12-07; starting points to audition, not measured preferences.

- Put tracks that get the same treatment in one group: lead (one or more
  files), doubles, harmonies, ad-libs. A group has one chain; split it only
  when its tracks need different compression or EQ.
- `trim: "group"` (default) sums a group's tracks and trims the sum once, so
  the recorded balance between them stays: right for a lead split into verse
  and chorus files, and for parts recorded at one input gain.
  `"per_track"` evens out takes recorded at unrelated levels first.
- The -20 LUFS group bus is level calibration, not identical compressor
  behaviour: the detector follows the loudest channel, so a hard-panned mono
  part is compressed about 3 dB earlier than the same part in the centre.
  Read each group's gain reduction in the report.
- Starting points: doubles 6-12 dB under the lead, either panned apart
  (about ±0.7) or tucked in the centre; harmonies 3-9 dB under, panned
  symmetrically, often with more reverb send than the lead; ad-libs off
  centre with `follow_lead_rider: false`, because they sing in the lead's
  gaps, where the lead's ride is only an interpolation between phrases.
- Duets: put both singers in the lead group so the rider rides both; match
  their timbres with track EQ.
- `vocal_masking` events mark places where other vocals cover the lead in a
  band. They ignore stereo separation (channels are summed), so audition them
  (`cover_compare.py --start <event start>`) before lowering or moving a part.
  Its balance figure (`lead_minus_others_db`) uses only frames where the lead
  and the other vocals both sing. Neither map sees the backing and the other
  vocals covering the lead together, so listen to dense passages even when
  both maps are quiet.

Session observation (2026-12-07, development laptop, 4-minute synthetic song at
48 kHz, two runs; timing varied with machine load): one vocal took 129-230 s
and peaked at about 2.6 GB of private (committed) memory; 16 tracks in 2
groups took 232-404 s and 3.6 GB; 8 groups of one track each took 363-462 s
and 4.4 GB. The peak working set read about 2.1 GB in all three runs.
Memory grows mainly with the number of groups. Each track also costs about
6 s for its reported loudness (`level_lufs`) in `group` trim mode. The
`phase_check` added afterwards was timed on its own (same laptop, 4-minute
noise tracks): about 1 s per track for its probe and 12.5 s for the 120 pairs
of 16 tracks, about 33 s and 0.2 GB in all; the runs above do not include it.

### Observations carried over from upstream sessions

Classification: historical session observations from the upstream project
(cseti007/music-studio-agent, branch `feat/snare-match`), recorded there on
2026-10-22 and carried over here on 2026-12-07. They come from layering
library snare samples under a recorded snare in a band multitrack, judged by
one listener. Applying them to vocal groups is an analogy to audition, not
evidence about vocals.

- **Set layer levels by blind listening, not by metrics.** A snare layer 6 dB
  under the close microphone was inaudible in the full mix. In a blind,
  loudness-matched comparison (one listener, one excerpt) the reference's
  character was heard only with the layer about 12 dB above the listener's
  first blend level, and neither the reference measurements nor the
  descriptor distance predicted that level. For doubles and harmonies, choose
  a group's `gain_db` with a blind, loudness-matched level sweep in the full
  mix rather than from `vocal_masking` or a typical range. (Upstream
  `docs/knowledge.md`, commits 2402530, 447556f, c589404.)
- **Judge polarity and timing in the full mix, not on one track.** Aligning a
  layer on the close microphone alone picked the polarity opposite to the one
  that reinforced the full kit. When a "double" is a copy or a processed
  version of the lead, check its polarity and offset against the whole mix.
  `cover_mix` warns about such pairs (`phase_check` in the report) but
  changes nothing. (Upstream `docs/knowledge.md`, commit
  2402530.)
- **Deliver audition clips where the listener is.** Send loudness-matched,
  lossless clips (for example FLAC to a phone) and reveal which clip is which
  only after the listener answers. `cover_compare.py` already writes matched
  WAV excerpts, but names them `before.wav` and `after.wav` and has no blind
  mode: for a blind comparison, rename them (for example A and B), keep the
  key, and reveal it after the answer. (Upstream
  `skills/mix-engineering/SKILL.md`, commit ebb1fdb.)

### The measurement ear (`cover_assess`) and its verdict

Classification: project engineering heuristics for `tools/cover_assess.py` and
the verdict of `tools/cover_compare.py`; heuristic, 2026-12-07; calibrated on
one song 2026-12-09 (next entry); current algorithm `cover_assess/3`, tolerances
v2 (2026-12-09). The original song is the centre of a
tolerance range, not a target: a cover that is clearer or more present than
the original has no finding. Every value is a measurement to audition, not a
perceptual threshold or a quality score.

**Timeline and levels.** Everything is compared on the MR timeline over the
main body, 0 to the shorter of `song_duration_s` and the original stems; send
tails are never judged. The original stems are moved earlier by
`original_delay_ms`. Without `original_backing` the render's own MR stands in
for it and is not moved: the MR defines time zero. The cover's raw inputs (lead
take(s), MR) are read from the run's song folder (the folder of the render's
config, else the folder holding `runs/`) and must match the digests the render
recorded. Each vocal/backing pair gets one common gain so that its
sum measures -23 LUFS, which keeps the balance. Model II analyses run on
(L+R)/2 at 44.1 kHz, the other metrics at 48 kHz.

**Frames and phrases.** A K-weighted 100 ms frame (50 ms hop) is active when
its level is at least max(-70, p95 - 30) dB, the `cover_masking` rule. Cover
activity comes from the raw lead take, placed as the renderer places it, once
per song, so every render is scored on the same syllables. Phrases split at
gaps of 300 ms or more; phrases shorter than 0.3 s are dropped; a phrase
longer than 4 s is cut into the fewest equal pieces of at most 4 s. Cover and
original pieces that overlap inside a section are paired one to one, largest
overlap first; the pair count (minimum 3) counts piece pairs. The cover side
uses the active frames inside the section's cover phrases. The original side
uses the active frames inside the whole original phrases that the paired pieces
belong to: a piece left over by one-to-one pairing of unequal splits still
counts when another piece of its phrase is paired, and a phrase with no paired
piece (a line only the original sings) stays out. Before `cover_assess/3` only
the paired pieces counted, which dropped original frames wherever the two
singers' phrases split differently. Phrase ends (for the tail) come from whole phrases: a cover end needs
the next phrase 0.6 s or more later; an original end also needs no rise of
more than 3 dB from +0.1 to +0.6 s and a level above the stem's 10th
percentile + 3 dB until +0.45 s.

**Metrics.** c = cover, o = original, raw = the raw take on the cover frames.
"Dry lead" is `stems/lead.wav`; "vocal" is `vocal_post_fader.wav` (with sends).

| Metric | Measure | Finding when (direction) | v2 (Δmin, tol) | Levers |
|---|---|---|---|---|
| `balance_db` | median over frames of K-weighted vocal minus backing level | two-sided: \|c - o\| > tol | 0.7, 1.5 dB | `vocal.automation`, `vocal.gain_db`, `vocal.rider` |
| `masking_msr` (median, p90) | cross-masking of the vocal by the backing per Model II frame (Ronan); median and 90th percentile | more masked: c - o > tol | 0.3, 0.6 (a score: a sum of band ratios, not a level) | `backing.duck`, `vocal.eq` |
| `presence_balance_db` | median over frames of 2-5 kHz vocal minus backing band level | less present: o - c > tol | 1.5, 3.0 dB | `backing.duck`, `vocal.eq` |
| `dynamics_spread_db` | P95 - P10 of the active frame levels of the dry lead | over-processed: c < min(o, raw) - tol | 1.9, 3.8 dB | `vocal.compressor` |
| `sibilance_db` | median over frames of 5-9 kHz minus 1-4 kHz level of the dry lead | over-de-essed: c < min(o, raw) - tol; harsh: c > o and \|c - o\| - \|raw - o\| > tol | 1.6, 3.2 dB | `vocal.deesser`, `vocal.eq` |
| `tone_shift_db` (body 100-400 Hz, mid 400-2000, presence 2-5 kHz, air 5-16 kHz) | long-term 1/3-octave spectrum of the dry lead minus the original's, level-matched on the median band difference, mean per region; raw = the raw take minus the original's | processing moved it away: \|c - o\| - \|raw - o\| > tol | report only | `vocal.eq`, `vocal.highpass_hz` |
| `tail_ratio_db` | median over phrase ends of the vocal's level(+0.15..+0.45 s) minus level(-0.3..0 s) | two-sided | report only | `sends.reverb.level_db`, `sends.reverb.room_size`, `sends.delay.level_db` |
| `mix_clarity_l2pm` | median L2PM score of the complete 10 s windows at least half inside the section; mix.wav, and the original stems' sum, each at -23 LUFS | guard, no rule | report only | none |
| `dry_balance_db` | as `balance_db` with the dry lead; no original side | guard for the cumulative limit | none | none |

Each cell's `signed` value is how far it lies beyond its tolerance (negative
inside); its distance is max(0, signed). Findings are ranked by distance / Δmin,
then key sections, then the code's metric order. Report-only metrics are
written but never become findings or targets.

**Comparability.** A cell is not comparable, with the reason, when there is no
original; the section has `original_extra_vocals` (balance, presence, masking,
tail, tone); the metric is in `exclude`; the original is active for under 20 %
of the section; there are fewer than 3 paired phrases; the original vocal stem
leaks backing; the dry lead stem is missing (tone, dynamics, sibilance, dry
balance); the section has no cover phrase; for the tail, there are fewer
than 3 phrase ends on either side; or, for L2PM, the original has no defined
(finite) score in the section's windows. Leakage is the median of original vocal
minus original backing level over frames where the original vocal has been
silent for 1 s or more and the backing is above -70 dB (the section's own
frames when there are 40 or more, else the whole body's); above -30 dB is
leakage.

**Verdict rules** (`cover_compare`; heuristics with the same status). A target
is achieved only when its cell was outside tolerance and its `signed` value
falls by Δmin or more. Vetoes: a key-section cell leaving tolerance by any
amount; any cell whose `signed` value rises by 2 × Δmin or more against the
earlier run or the baseline; a new over-processed, over-de-essed or harsh cell;
and these cumulative limits against the baseline: dry-lead balance down
1.5 dB, wet contribution (`balance_db` minus `dry_balance_db`) up 0.3 dB, duck
mean cut up 1.5 dB, limiter max reduction up 1.0 dB. The baseline pass runs on
its own: it covers every cell the baseline and the later run both measured,
also one the earlier run could not measure. The limiter's limited
fraction and L2PM are reported without a limit. Every changed setting must be
declared and be a lever of the target metric (dotted-prefix match).

The verdict is withheld (leader "before") unless the assessments measure the
same thing from the files actually in the run folders. Two assessments (earlier
and later run, and baseline and later run) must share the algorithm version,
tolerance version, `assess.json` hash, section map, the set of classification
cells (one algorithm emits the same cells for every run, so a missing one is
damage and must not drop its veto) and input digests: the original's stems
and the cover's lead take(s), other vocal tracks (the digests the render
recorded, `vocal_input:<name>`) and MR, recorded on both sides.
Neither side recording the original's stems is consistent only when no cell is
scored against an original (a cover-only assessment). Within each run, the
assessment must describe the run as it stands: its `mix_sha256` equals the
hash of `mix.wav`, report.json records that same hash, the config.json and
report.json digests it recorded are those files now, and every cover input in
the run's config.json (each lead take, each other vocal track, the MR) has its
digest in the assessment, equal to the one the run's report.json recorded, so a
stale digest copied from an earlier assessment is caught. The config and
report digests are never compared between runs, whose configs and reports
differ by design. All of these files are read and checked, and the verdict
computed, before `cover_compare` writes anything. A missing or unreadable
`mix.wav`, report.json or config.json in either compared run, or a malformed
field the comparison reads (a cell status outside within/outside/n/a, a
scored cell without a finite `signed`, a digest that is not SHA-256 hex, a
missing limiter or active-duck reading), is an input error (exit 2), not a
withheld verdict; only a
baseline without its `mix.wav`, report.json or config.json withholds. An
assessment made by an earlier `cover_assess` version is therefore never
compared with a new one; re-assess.

**Sources and evidence** (read or tested 2026-12-07 for the design; recorded
2026-12-09):

- **L2PM**: Parker & Fenton, mix clarity,
  [arXiv 2103.12152](https://arxiv.org/abs/2103.12152)
  (doi:10.3390/app11209578, CC BY 4.0). Published listening study. The mix is
  split into tonal + steady-state + percussive (TSS) and residual parts
  (Driedger binary masks: 2048-point Hann window, hop 1024, median filters of
  17, thresholds 1 harmonic and 1.75 percussive), Model II measures how each
  part masks the other, and a 10 s window scores
  10·log10(P5(M_TSS) / P95(M_R)); larger is less clear. Rank correlation -0.84
  with 15 listeners over 16 stimuli; the authors note that so few stimuli may
  overfit. Scope here: `tools/_l2pm.py` uses P95 / P95, a deviation. In this
  Model II port M_TSS is exactly 0 in about 91 % of the frames of a real mix
  (신호등 run 001, 20-40 s) and of synthetic tones, clicks and noise, so P5 is
  0 and the paper's score is undefined. The variant was not compared with the
  authors' implementation, and on one song it went the wrong way (next entry):
  report only.
- **Cross-masking**: Ronan et al.,
  [arXiv 1803.09960](https://arxiv.org/abs/1803.09960). Published masking
  measure; not checked against listeners here. Per frame, the sum over bands
  where the masker's threshold MT exceeds the target's energy E of
  10·log10(MT / E) / 20 dB. Here the target is the vocal and the masker the
  backing, and only bands where the vocal is above the threshold in quiet
  count (`cover_present_fraction` records the share). On one song it followed
  the vocal fader in the expected direction (next entry).
- **MPEG-1 Psychoacoustic Model II** (ISO/IEC 11172-3 Annex D, Layer II style,
  44.1 kHz tables) in `tools/_psycho2.py`: a port of the Model 2 path of the
  MIT-licensed Rust crate oxideav-mp2 0.0.11. Verified by property tests only
  (`tests/test_psycho2.py`, including a frame-by-frame transcription of the
  crate's steps); it was not compared with a run of a reference
  implementation. The threshold in quiet follows the ISO anchor (0 dB is
  96 dB below a sine of amplitude ±32760), 5.69 dB lower than the crate's
  code. Output bands 0-11 use 16 × their smallest line threshold, bands 12-31
  the sum; at -23 LUFS the top bands are rarely above the threshold in quiet,
  so they seldom count.
- **Audiobox Aesthetics** (learned aesthetic scores, local ONNX): session
  observation on 신호등 run 001's stems, 2026-12-07, one song, no listening.
  PQ kept rising as the vocal got louder, and CE rose as it got quieter;
  removing the vocal did not lower PQ, and heavy clipping moved it by only
  -0.1. Rejected as a judge.
- **Audio language models as judges**: Sony's Agentic Music Post-Production
  ([arXiv 2610.29093](https://arxiv.org/abs/2610.29093)) reports that
  instruction-only audio models (Gemini, GPT-4o-audio, Qwen3-Omni) often made
  mixes worse. Published report, read 2026-12-07; not used.

### Calibrating the measurement ear (`cover_assess`)

Classification: session observation, measured 2026-12-09 on one song (신호등,
one lead take over its MR, compared with the original's separated stems), with
variants built from the base run's stems (no new renders). Nobody listened;
measurements only. The values below set `TOLERANCES_VERSION` 2. They were
measured under `cover_assess/2` and rechecked the same day under
`cover_assess/3` (parent-phrase original mask, input-digest and mix-binding
checks): no cover or original value changed, the shifted-map noise is the
same, and v2 stands. They are initial heuristics, not perceptual thresholds.

- **Long lines are paired in pieces.** Breaths and the stem's reverb fill the
  300 ms gaps, so the original stem split into only 12 phrases and no section
  reached 3 paired phrases (`MIN_PAIRS`): nothing was comparable. A phrase
  longer than 4 s is now cut into the fewest equal abutting pieces of at most
  4 s for pairing, pair counts and the cover's frame mask (since
  `cover_assess/3` the original's frame mask uses the whole phrases of its
  paired pieces: previous entry); phrase ends still come from the
  unsplit phrases. Result: 5-13 pairs per section and every metric except
  `tail_ratio_db` comparable in all six sections, on the canonical map and on
  maps shifted by +1.0 and +2.5 s. Tail stays non-comparable here (0-2
  original phrase ends per section). Cover values are unchanged by the split.
  The verse1 original values moved (presence 12.708 → 11.364 dB, balance
  8.673 → 8.226 dB) because a third whole phrase, unpaired before the split,
  now pairs; an earlier note blamed an unpaired piece, which was wrong. Why
  that phrase could not pair before was not established.
- **Parent-phrase mask** (`cover_assess/3`): it changed no original value in
  any section. verse1 stays at balance 8.226 dB, presence 11.364 dB, masking
  median 0.000 and p90 1.022, as under `cover_assess/2`. Every piece of each
  paired whole phrase was already paired, and the one unpaired piece (in
  final_chorus) belongs to a phrase with no paired piece, so the mask is a
  no-op on this song. It is untested on real audio with a partly paired
  phrase.
- **Leakage needs 2 s of the section's own frames** (40 frames), else the whole
  body's: with a few frames at a section boundary one section read −28.8 dB on
  one map and −97 on the shifted ones.
- **Noise** = largest section-wise change when the section map moves by +1.0
  and +2.5 s (same run, c−o; cover where larger): balance 0.34, masking p90
  0.14 (median 0.03), presence 0.49, L2PM 0.54, tone 0.3-0.75 by region,
  dynamics 0.90, sibilance 0.76, dry balance 0.29, wet contribution 0.14.
- **Direction** (vocal ±2/±6 dB, 10:1 compression at −36 dB, more reverb,
  −6 dB shelf at 5 kHz): balance, presence and dry balance followed the fader
  exactly, masking in the expected direction. Dynamics responded only to compression (−7.7), sibilance
  only to the shelf (−4.5). L2PM went the wrong way (louder vocal read less
  clear, a muted vocal the clearest; blind to hard clipping). Tone shift moved
  2-4 dB in body/mid/presence under compression and the wrong way in presence
  under the shelf, through its median level match.
- **Sensitivity** (measurements on stem-built variants, no listening): median
  over the six sections of the change of the cover value against the rebuilt
  base, in the metric's unit. Variants: the lead fader ±2/±6 dB; 10:1
  compression at −36 dB, level-matched; more reverb (a wet-only reverb added to
  the vocal); a −6 dB high shelf at 5 kHz on the dry lead. Tail had no
  comparable cell. Wet contribution is the range over sections.

  | Metric | +2 dB | −2 dB | +6 dB | −6 dB | 10:1 comp | more reverb | 5 kHz shelf |
  |---|---|---|---|---|---|---|---|
  | `balance_db` | +2.00 | −2.00 | +6.00 | −6.00 | +1.52 | +2.19 | −0.33 |
  | `dry_balance_db` | +2.00 | −2.00 | +6.00 | −6.00 | +1.63 | 0.00 | −0.34 |
  | `masking_msr` median | −0.09 | +0.11 | −0.21 | +0.41 | −0.03 | −0.16 | +0.13 |
  | `masking_msr` p90 | −0.44 | +0.46 | −1.25 | +1.39 | −0.33 | −0.87 | +0.49 |
  | `presence_balance_db` | +2.00 | −2.00 | +6.00 | −6.00 | +1.67 | +3.45 | −0.81 |
  | `dynamics_spread_db` | 0.00 | 0.00 | 0.00 | 0.00 | −7.65 | 0.00 | +0.61 |
  | `sibilance_db` | 0.00 | 0.00 | 0.00 | 0.00 | +0.35 | 0.00 | −4.47 |
  | `tone_shift_db` body | 0.00 | 0.00 | 0.00 | 0.00 | +4.04 | 0.00 | +1.89 |
  | `tone_shift_db` mid | 0.00 | 0.00 | 0.00 | 0.00 | −3.34 | 0.00 | +1.87 |
  | `tone_shift_db` presence | 0.00 | 0.00 | 0.00 | 0.00 | −1.98 | 0.00 | +1.16 |
  | `tone_shift_db` air | 0.00 | 0.00 | 0.00 | 0.00 | −0.01 | 0.00 | −3.14 |
  | `mix_clarity_l2pm` | +0.34 | −0.41 | +1.19 | −1.86 | −0.44 | −0.53 | −0.82 |
  | wet contribution | 0.00 | 0.00 | 0.00 | 0.00 | −0.22..+0.12 | +2.07..+2.24 | −0.09..+0.09 |

- **Rule used:** Δmin = 2 × noise rounded up to 0.1, tol = 2 × Δmin, never
  below the earlier value. Result (Δmin, tol): balance (0.7, 1.5), presence
  (1.5, 3.0), masking (0.3, 0.6), dynamics (1.9, 3.8), sibilance (1.6, 3.2).
  Report only: tone and L2PM, because they went the wrong way or moved where
  they should not (above); tail, because no cell was comparable on this song
  (0-2 valid original phrase ends per section), so it could not be calibrated
  at all.
- **A target counts only when it moves by at least its Δmin**, whether it ends
  within tolerance or not; a smaller crossing into tolerance is measurement
  noise ("not counted"), and a report-only metric cannot be a target. Before
  this rule a backing 2-5 kHz cut with an unchanged report.json led: its
  target, 0.115 dB outside, moved 0.18 dB into tolerance. Vetoes are
  unchanged: a key-section cell leaving tolerance by any amount still vetoes.
- **Wet contribution** (balance minus dry balance): doubling the wet raised it
  0.48-0.64 dB per section, below the balance Δmin it used as its limit. It
  now has its own limit, 0.3 dB = 2 × max(its section-shift noise 0.135, the
  largest rise caused by a variant that left the sends alone, compression's
  +0.12), rounded up. Scope: one render with a single lead vocal. With several
  vocal groups `vocal_post_fader` also holds the other groups, which then
  count as wet, so a lead-only change (a lead fader or EQ cut, or a rider the
  other groups do not follow) can move it; the limit is not calibrated there.
- **Adversarial verdicts** under the production rules, against the base: muted
  vocal (vetoes, dry-lead guard), wet +6 dB (target not counted, wet guard),
  backing 2-5 kHz cut 6 dB with and without its report (target not counted;
  duck guard when the report shows it), clipped at the same loudness with and
  without its report (target not achieved; limiter guard when the report shows
  it), dry −3 dB with wet +6 dB (dry-lead and wet guards): all "before". Vocal
  +2 dB against the base's too-low balance finding (verse2, 2.83 → 0.83 dB
  outside) led. Rechecked under `cover_assess/3` with the final verdict code:
  the five adversarial variants and both copies without a report "before",
  vocal +2 dB "after" (verse2 2.83 → 0.83), vocal −2 dB "before", none
  withheld. Each stem-built variant's report.json had first been pointed at
  its own mix.wav (`mix_sha256`); without that the mix-binding check withholds
  every such verdict, as it should.
- **Limits.** No assessment metric sees a clipped mix; only the limiter
  figures in report.json do. The dry-lead guard (1.5 dB drop) also stops a
  correct vocal cut of 1.5 dB or more. So does the "worse by 2 × Δmin" veto
  on masking (2 × 0.3): vocal −2 dB raised masking p90 by 0.63-0.83 in
  chorus1, chorus2 and final_chorus while it stayed within tolerance.
  Relaxing the dry-lead guard alone would not let a correct cut of about 2 dB
  through. The base had no too-loud finding, so neither block was tested
  against a real target. A backing change other than the duck (`backing.eq`,
  `backing.gain_db`) is withheld by the lever rule, so the duck and its guard
  are the only backing change that reaches a verdict.
- **Performance** (development laptop): one assessment of a 233 s song under
  `cover_assess/3` took 54.4-55.8 s with a cache hit, peak working set at most
  1218 MiB (a batch under normal load; 56-58 s under `cover_assess/2`). Two
  single second runs under another session's concurrent tests took 72-79 s
  at 876-1142 MiB. A cache build took 116.6-120.9 s (98.7-107.8 s under
  `cover_assess/2`); the likely cause is the new input-digest hashing, which
  was not profiled. Freeing each signal once its per-body arrays were cached
  lowered the peak working set from about 1470 to 1216 MiB (private memory
  1676 to 1393 MiB) with identical results (`cover_assess/2`).

### Loudness and peaks for delivery

With a loud, limited backing, the master limiter often has little left to do;
`limiter_max_reduction_db` and `limited_fraction_over_1db` in the run report
show how hard it worked. If reaching the loudness target needs heavy limiting,
prefer a quieter master over audible damage; normalization on playback makes
extra loudness pointless for most listeners.

Session observation (2026-12-07, synthetic test material, local ffmpeg build,
not a platform measurement): a master exported at -1.01 dBTP decoded at
-0.93 dBTP after AAC 256k and -0.96 dBTP after Opus 160k, with no samples
above 0 dBFS. If decoded peaks must stay below -1 dBTP, lower
`master.tp_ceiling_dbtp` (for example to -1.5) and re-run the codec round trip.

### What mixing cannot fix

Clipped recordings, strong room reflections, background noise and timing or
pitch problems in the take are recording issues. Report them with timestamps.
Pitch and timing correction are the singer's choice, never a default step.

---

## Vocal Mixing

Preserve the approved take and intended expression. Review phrase levels,
breaths, consonants, sibilance, pitch/timing intent, and effect tails in quiet
and dense sections. Do not substitute whole-file loudness for this review.

### Chain choices

Use gain rides, EQ, compression, and de-essing only where they serve a stated
purpose. Compression can change the prominence of sibilance, but does not
universally amplify it. De-essing before compression can prevent sibilants from
driving the detector; de-essing afterward can control what the chain emphasizes.
Choose placement by comparing the actual problem at matched loudness.
`cover_mix` places its de-esser after the compressor.

EQ placement also affects compressor detection. Neither subtractive-before nor
additive-after is mandatory. Check whether a proposed EQ change is fixing the
vocal or compensating for the backing masking it. Preserve the approved
balance while evaluating tone and consistency separately.

### Genre-specific aesthetics (starting points)

| Genre | Comp ratio | EQ shape | Reverb | Saturation |
|---|---|---|---|---|
| **Pop** | 6:1 (heavy) | bright + heavy presence | plate (short) + slap delay | optional, light |
| **Rock** | 4:1 (moderate) | present, controlled top | room + small plate | tape, subtle |
| **Ballad** | 3:1 (gentle) | natural, intimate | lush hall, longer | none — preserve intimacy |
| **Hip-hop** | 6:1 + serial 4:1 (very heavy) | pitched-up + bright | chamber + delay throws | tube, audible |
| **Jazz** | 3:1 (gentle) | natural, full body | small chamber or room | none |

These are conventions to try, not targets. The genre of the backing does not
oblige the vocal treatment.

### Reading the vocal analyse fields

`analyze.py` writes a `vocal` block into `analysis.json` for any file (the
metrics only carry meaning for monophonic tonal material such as a vocal).

| Field | Meaning | Action |
|---|---|---|
| `sibilance.peak_db` | 5-8 kHz transient peak in dBFS | > -25 dBFS: listen for harsh esses; a de-esser is a candidate. -25 to -35: borderline. < -35: little sibilance content. |
| `sibilance.density_per_sec` | sibilant events per second | > 4/sec is dense; sparse takes need little de-essing. |
| `plosive.events_per_minute` | sub-100 Hz bursts (20 ms envelope) within 12 dB of the stem's loud level, 150 ms refractory; `events_count` is the total | > 10 per minute: audition a tighter HP (100-120 Hz) or gain automation on the worst bursts. |
| `pitch.mean_hz` | average fundamental | < 200 Hz typically male (sibilance often 4-7 kHz); > 250 Hz typically female (often 6-9 kHz). Set the de-esser frequency from listening, not from this alone. |
| `pitch.cents_std` | RMS cents from per-note semitone targets after removing the global tuning offset (`tuning_offset_cents`); notes split at > 80-cent jumps and smoothed over 200 ms; random notes give about 29 | < 15: well intoned. 15-25: noticeable — listen to the phrases with high `fraction_over_25_cents`. > 25: surface to the user; the take may have intentional bends. Correction is the artist's choice. |
| `vibrato.rate_hz` / `vibrato.extent_cents` | 4-7 Hz pitch modulation per sustained note (>= 0.5 s); extent is the semi-extent (± cents) | Extent under ~10 cents: no meaningful vibrato. Rate and extent describe the performance; whether they suit the song is a listening judgment. |
| `breath.silence_ratio` | fraction of frames below -45 dBFS | > 0.4: a lot of breaths/silence between phrases — accept it as part of the character or address specific breaths with automation. |

### Space: sends and returns

`cover_mix` feeds its reverb and delay from the post-fader vocal and returns
them wet only, so the dry vocal level and the amount of space are separate
settings (`sends.reverb.level_db`, `sends.delay.level_db`). Pre-delay keeps
consonants clear before the tail starts; filtering the return (high-pass a few
hundred Hz, low-pass below the sibilance region) keeps the tail from adding
mud or hiss. If the tail interferes with active words, reduce or shorten it and
let tails emerge in gaps; compare at the same dry level before claiming better
intelligibility.

### Pitch correction philosophy

Treat pitch correction as an aesthetic decision. Follow existing user intent
and authorization; when the intended correction is unclear, clarify it before
changing the performance. Keep the original and compare specific phrases.
A cents-deviation statistic can reflect bends, vibrato, tuning, or tracking
errors; it cannot prove an out-of-tune performance by itself.

Strength values are tool settings, not universal subtle/pop standards. The pitch
tracker and scale quantization can make wrong decisions. Review note transitions,
consonants, vibrato, and artifacts, and keep unreviewed correction provisional.

### De-esser behavior

The standalone `apply_deesser.py` skips processing when the sibilance band
peak is below -25 dBFS, because running a de-esser on material without
sibilance only adds detector artifacts. The `cover_mix` de-esser is a
self-keyed dynamic bell without that skip; read its `active_fraction` in the
run report instead. If it is active for a large share of the song, the
threshold is probably catching ordinary voiced content; raise
`vocal.deesser.threshold_db` and compare.

### Sources

Researched against the 2026 vocal-mixing consensus:

- [Music Guy Mixing — Vocal Chain Order](https://www.musicguymixing.com/vocal-chain/)
- [iZotope — Crafting a basic vocal chain](https://www.izotope.com/en/learn/crafting-a-basic-vocal-chain)
- [Sonarworks — Chaining vocal effects plugins](https://www.sonarworks.com/blog/learn/how-to-chain-multiple-vocal-effects-plugins-effectively)
- [Universal Audio — Top vocal chains](https://www.uaudio.com/blogs/ua/top-uad-vocal-chains)
- [Patrik Skoog — How to Mix Vocals](https://www.patrikskoogmusic.com/guides/how-to-mix-vocals-eq-compression-saturation)
- [PSOLA algorithm explanation (TCNJ Autotuner project)](https://engprojects.tcnj.edu/autotuner16/2016/04/11/the-psola-algorithm/)
- [JanWilczek/python-auto-tune — PYIN + PSOLA reference implementation](https://github.com/JanWilczek/python-auto-tune)

---

## LUFS vs. Perceived Loudness

Two signals can sit at the same integrated LUFS yet sound different in
loudness. This is a known limitation of the BS.1770 K-weighting model on
spectrally dissimilar content, not a measurement bug. When the user says the
vocal sounds louder or quieter than the numbers suggest, **trust the ear**.

| Factor | Mechanism |
|---|---|
| **K-weighting low-frequency rolloff** | BS.1770 applies a 12 dB/octave high-pass at ~100 Hz. Low-frequency energy (the backing's bass and kick) is *under-counted* by the meter. |
| **K-weighting high shelf** | A ~4 dB high-shelf boost above 2 kHz over-emphasises the presence band. A bright vocal's LUFS reading is *inflated* relative to its perceived contribution. |
| **Consumer headphone bias** | Many consumer headphones boost 50–100 Hz by +3 to +6 dB vs flat, so the backing's low end can sound heavier on headphones than on speakers or the meter. |
| **Sustained vs transient content** | Sustained content is perceived louder than transient content with the same integrated LUFS. |

Sources:

- iZotope, ["What Are LUFS?"](https://www.izotope.com/en/learn/what-are-lufs) — K-weighting filter shape
- Mastering.to, ["What is LUFS"](https://mastering.to/blog/what-is-lufs) — explicit "12 dB/octave HP at 100 Hz" filter description
- Yurii Arefyev, ["LUFS Is Not Loudness: What Artists Still Don't Understand"](https://medium.com/@arefyevstudio/lufs-is-not-loudness-what-artists-still-dont-understand-d539b1bffdf6) (March 2026) — perceptual-vs-measured loudness gap
- Harman target curve — published research on consumer headphone bass bias

---

## Reading the Analysis Metrics

`analyze.py` produces several metrics beyond loudness and peaks. Here is how to
read them.

### frequency_bands_crest_db

Peak-to-RMS within each 5-band region (sub/low/mid/high/air). Tells you which
bands are dynamic and which are already squashed.

| Band crest | Meaning |
|---|---|
| > 18 dB | Loose / transient-rich |
| 8-15 dB | Healthy, normal range |
| < 6 dB | Squashed — more compression there will smear rather than control |

### pumping (pumping_detected, pump_rate_hz, modulation_depth_db, lf_excess_db, active_frame_ratio)

Detects 1-5 Hz envelope modulation. Two criteria both must trigger for `pumping_detected: true`:

1. `modulation_depth_db ≥ 5` — the envelope swings by 5+ dB peak-to-trough on active frames (RMS > -40 dBFS), so silent gaps between phrases do not hide or fake pumping.
2. `lf_excess_db ≥ 6` — the 1-5 Hz peak in the envelope's spectrum exceeds the 5-15 Hz reference by 6+ dB. Synthetic continuous pumping signals show excess > 20 dB; real-world musical content typically shows 5-15 dB.

When `pumping_detected: true`, disambiguate before reverting any step:

1. **Did the flag appear AFTER a compressor/limiter change?** Compare the analysis before and after. False to true means a detector threshold crossing; audition before attributing an audible artifact.
2. **Is `pump_rate_hz` close to song-tempo quarters/eighths?** At 120 BPM: quarter = 2.0 Hz, eighth = 4.0 Hz. If pump_rate matches the groove pulse, it is likely **musical rhythm in the backing**, not a compression artifact.
3. **What file is it on?** A rhythmic backing → typically musical pulse. A vocal or the master over a sustained passage → compression artifact more likely.
4. **Depth vs excess profile.** High depth + moderate excess (depth 18 dB, excess 5 dB) = musical pulse. High depth + high excess (depth 8 dB, excess 30 dB) = compression artifact.

If the conclusion is "musical pulse, not artifact": **say so explicitly and do NOT revert**.

### true_peak_dbfs vs sample_peak_dbfs

`analyze.py` reports both:
- `sample_peak_dbfs` — the raw maximum sample value, naive
- `true_peak_dbfs` — 4×-oversampled, ITU-R BS.1770-4 style

The difference is the inter-sample peak (ISP). For low-frequency signals they
are nearly identical. For HF content (sibilants, cymbals in the backing) the true
peak can sit 0.5-3 dB above the sample peak. After codec encoding the decoded
signal's peaks can climb further. `cover_mix` limits with 4x true-peak detection
and measures the exported file at 8x, trimming it if the ceiling is exceeded;
actual codec playback still needs `codec_roundtrip.py`.

### onsets_sec, tempo_bpm, estimated_key (rhythm & tonal context)

| Field | Type | What it is | When to use |
|---|---|---|---|
| `onsets_sec` | list of float seconds | Onset times from librosa onset detection. | Identify phrase starts and rhythmic structure. |
| `tempo_bpm` | float (or `null`) | librosa `beat_track` estimate. Returns `null` for clips shorter than ~4 s or when the estimate is unstable / out of range (30–300 BPM). | Pick a tempo-synced delay or pre-delay. Sanity-check against the known tempo of the backing. |
| `estimated_key` | `{key, mode, confidence}` | Krumhansl-Schmuckler key estimation on `chroma_stft`. Confidence is the Pearson correlation (-1..1) with the best reference profile; white noise scores about 0.25. | Choose the scale for `apply_pitch_correct.py` when the user wants correction; `< 0.5` means "no reliable key", ignore. |

### envelopes (RMS / LUFS short-term / spectral flux per second)

Three time-series at 1-second resolution stored under `analysis.envelopes`:

| Subfield | Unit | What it is |
|---|---|---|
| `rms_db_per_second` | dBFS | RMS level of each 1-second slice. Quick "section loudness map". |
| `lufs_short_term` | LUFS | BS.1770 short-term loudness (3 s window, 1 s step). |
| `spectral_flux_per_second` | arbitrary | Energy change in the spectrum per second. Peaks at section boundaries where the instrumentation changes. |

Use the backing's envelopes to build the section map: sustained shifts of 3 dB
or more and spectral-flux peaks usually mark verse/chorus/bridge boundaries.

### Giving recommendations from analysis

Read all metrics together and give a verdict — one of:

1. **Everything within normal range — no action needed.** State which metrics confirm this and why.
2. **One specific problem identified.** Name the metric, the observed value, the expected range, and the single most likely fix.
3. **Multiple issues — prioritize.** Address the most audible or most likely root cause first; one change at a time.

Never recommend a change just because a value is "not ideal". The ear is the
final arbiter. Always note when a value could have multiple explanations (e.g.
low LRA could be over-limiting or simply a dense, steady arrangement).

---

## EQ — Filter Types

| Type | Shape | Use case |
|---|---|---|
| `highpass` | cuts below cutoff | remove rumble, plosive thumps, sub-sonic content |
| `lowpass` | cuts above cutoff | roll off harsh highs, noise |
| `bandpass` | passes only the band | isolation, detector filtering |
| `notch` | deep narrow cut | electrical hum removal, narrow resonances |
| `peak` | bell boost or cut | tonal shaping, presence, mud reduction |
| `lowshelf` | boosts/cuts all below hz | body/warmth control |
| `highshelf` | boosts/cuts all above hz | air/sparkle, high-end rolloff |

**Phase mode:** minimum phase (`sosfilt`) is the default. `--phase zero` runs the filter forward and backward with half the dB gain per pass, so the magnitude matches the requested filter with no phase shift. Zero-phase filtering is non-causal and therefore pre-rings ahead of transients; minimum-phase filtering does not pre-ring but shifts phase. Neither is universally better: compare on transient-rich material.

**Parameter notation:**
- `q` — bandwidth control. High Q (20-50) = narrow/surgical. Low Q (0.5-2) = broad/musical.
- `slope` — shelf steepness (1.0 = maximum, default).
- `order` — HP/LP filter order (2 = 12 dB/oct, 4 = 24 dB/oct).

## Frequency Regions (reference)

| Region | Range | Vocal over backing |
|---|---|---|
| SUB | 20–60 Hz | backing only; nothing useful in a vocal (rumble, handling noise) |
| LOW | 60–250 Hz | backing bass and kick; vocal plosives and proximity boom |
| MID | 250–2000 Hz | vocal fundamentals and body; the backing's chords and guitars |
| PRESENCE | 2000–5000 Hz | consonants and intelligibility; most vocal/backing competition |
| HIGH | 5000–10000 Hz | sibilance; cymbals and bright synths in the backing |
| AIR | 10000–20000 Hz | breath and "air"; recording noise becomes audible here when boosted |

## True Peak vs Peak

Sample peak measures stored samples; reconstructed waveform peaks may be higher.
Use the agreed delivery ceiling and current platform recommendations from the
source table. A single -2 dBTP rule does not apply to every platform, format,
and loudness choice.

Measure decoded output and, when applicable, actual codec round trips. An
oversampled WAV peak estimate does not test an encoder or prove audible clarity.

## Reverb engines

The algorithmic Freeverb engine (the default for `apply_reverb` and the one in
`cover_mix`) is fast, parameter-driven, and gives a coloured, characterful
tail that works well for plates. It can sound metallic on long halls though.

The convolution engine (`--ir` for a custom IR, or `--ir-preset` for the
built-in pack) is slower but more transparent. Use it when:

- You need a long hall tail without metallic ringing (`--ir-preset hall_concert`)
- The song asks for a specific room character (`--ir-preset room_live`)
- The artist hands you a custom IR they recorded

The shipped IR pack (`tools/irs/`) is synthetic — generated by
`tools/generate_irs.py` from noise + decay envelopes + spectral shaping.
Six IRs cover the common cases: plate_short, plate_long, room_tight,
room_live, hall_concert, spring_guitar. Preset names such as plate and hall
are tonal starting points, not physical models.

### Tempo-synced pre-delay

Pre-delay rhythmically aligned to the song tempo locks the reverb into
the groove. `apply_reverb --bpm 120 --pre-delay-division sixteenth` sets
the pre-delay to one sixteenth note at 120 BPM = 125 ms. Useful values:

| Tempo | Eighth | Sixteenth | Triplet-eighth |
|---|---|---|---|
| 80 BPM | 375 ms | 187.5 ms | 250 ms |
| 120 BPM | 250 ms | 125 ms | 166.7 ms |
| 140 BPM | 214 ms | 107 ms | 143 ms |

Do not claim tempo sync without a verified tempo.

## Delivery checks

`codec_roundtrip.py` encodes with the local ffmpeg build, decodes, and
measures the decoded peaks and loudness; listening to its decoded files is
still a separate, human codec review. Overshoot confined to the first or last
milliseconds usually comes from an abrupt full-scale file start or end.

| Check | Role | Interpretation |
|---|---|---|
| File format and peak ceiling | Technical check | Correct violations of the agreed delivery specification. |
| Integrated loudness | Requirement only when contracted; otherwise advisory | Playback normalization is not rejection of the master. |
| Codec behavior | Measured by `codec_roundtrip.py` on a local encoder build | Waveform oversampling cannot certify encoded playback; platform encoders differ from the local build. |
| Reference spectrum | Tonal guide | Arrangement, the singer, instrumentation and era can explain differences. |

The run report's delivery checks cover the implemented technical checks. They
do not certify standards conformance, codec safety, or listening approval.

## Creative processing - relevance and audition

Effects can change weight, density, width, texture, and space. Choose them for
an identified problem or creative intention, not a promise of a hit or an
assumption that more processing creates professionalism. Retain a minimally
processed baseline for comparisons.

A tool's `relevance_check` is a conservative project heuristic. It may skip a
process, but passing it does not establish benefit. Refer to the current tool
report for its actual thresholds. An override needs a documented reason and
matched listening review; existing user authorization applies.

Compare the same passage before and after each consequential intervention.
Measurements show what changed. Listening or actual human feedback establishes
whether that change served the intention. A pumping flag that appears after
processing only means a detector threshold was crossed. It cannot distinguish
an artifact from a musical pulse by itself.

Keep processing purposeful. No fixed effect count or minimum LRA guarantees a
good result. If a change produces no intended benefit, revert it; if listening
is unavailable, keep it provisional instead of inventing an audible verdict.

`apply_dynamic_eq.py` and the `cover_mix` duck use a linked RMS detector to
interpolate between dry audio and a fixed minimum-phase bell cut. The depth is
bounded, and a silent detector means dry bypass. This is a specific
implementation, not an emulation of a named commercial equalizer. Check actual
activity and cut statistics; they describe processing, not its benefit.
