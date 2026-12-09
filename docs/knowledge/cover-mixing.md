# Cover mixing: vocals over a finished backing

Part of the project knowledge base; the index is `docs/knowledge.md`.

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

### What mixing cannot fix

Clipped recordings, strong room reflections, background noise and timing or
pitch problems in the take are recording issues. Report them with timestamps.
Pitch and timing correction are the singer's choice, never a default step.
