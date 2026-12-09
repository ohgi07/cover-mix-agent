# The measurement ear: cover_assess, its verdict and its calibration

Part of the project knowledge base; the index is `docs/knowledge.md`. The loop that
uses these measurements is `docs/knowledge/improvement-loop.md`.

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
