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
