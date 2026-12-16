# Vocal mixing

Part of the project knowledge base; the index is `docs/knowledge.md`.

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

### Note edits against the original's melody (one song's listening rounds)

Source: the user's full-song listening of stage-6 rounds 1-5 on 신호등 (one
song, one singer; `covers/신호등/experiments/stage6/*/listening_feedback.json`)
and the measurements behind each round. Evidence type: user-reported listening
plus measurement. Scope: observations from one song, carried into
`tools/vocal_reference.py --backing` as rules to re-test on the next song, not
established practice. Recorded 2026-12-11, last updated 2026-12-16: the user
settled on round 5 for the pitch edit, without notes on single spots and without
stating a preference over the dry take.

- Per-note cent targets taken from the original's stem left many notes between
  semitones and were heard as worse than the dry take ("틀린 부분이 확실히
  들림").
- Phrase-level cent offsets made the key seem to drift ("키가 자꾸 바뀜") and
  raised whole phrases ("1:23 음 높음").
- One semitone per note (the nearest, or the original's where the backing
  supports it) resolved most earlier complaints. The remaining ones were all
  wrong target semitones:
  - a note with no clear original reference, about half a semitone off, put on
    a semitone the original does not sing in that passage (C natural in a
    B-major line) -> choose among the semitones the original sings nearby;
  - a 120 c limit measured to the original's semitone instead of its pitch
    blocked a move the backing supported -> measure to the nearer of the two;
  - a passage sung a semitone under the original over several notes, where a
    per-note backing check moved some notes to the original's line and left the
    rest on the singer's, heard as "matched to another part" -> inside such a
    run, follow the original.
- A long note the original sings unsteadily (no clear target) stayed on the
  singer's semitone although the original leaned to the neighbouring one and
  the backing held that one but not the singer's (2:20, "번갈아가며") -> when the
  backing all but rejects the chosen semitone and strongly supports the one the
  original leans to, take that one.
- One shift per note cannot follow movement inside a long note: the singer's
  rise at the end of a 0.78 s note (2:10, "건반처럼") was pushed down with the
  rest of the note. Splitting notes is left for when the same complaint
  recurs; no splitting rule from this one case was general enough (it changed
  spots heard as fine).
- First syllables that started half-shifted were heard as unstable first words
  -> the full shift from the first sound after silence (`vocal_edit`
  `curve.hold_ms`).
- The run thresholds (2 s, 60 %, 4 notes) were chosen on this song's feedback:
  they move two of the three notes that differ from the original in the flagged
  passage (the third has only three paired notes within 2 s) and none in the six
  spots heard as fine. Check them against the next listening round and the next
  song before trusting them.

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
