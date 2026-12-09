# Domain Knowledge - Vocal Over Backing: Mixing and Mastering

Policy revision: 2026-09-09; cover-edition revision: 2026-12-07 (multitrack,
DAW-session and drum/bass/guitar material removed). This document separates
measurements, delivery requirements, engineering heuristics, and personal
taste. Session recipes below are historical examples unless explicitly labeled
otherwise. They must not be promoted to universal rules or used to override the
user's listening decisions.

Read this index at session start, then only the topic files a task needs.
Each topic file keeps its own classification and dates.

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

## Topics

| File | Contents | Read when |
|---|---|---|
| `docs/knowledge/policy.md` | Research policy and the verified-source table (BS.1770, R128, Spotify, Apple), listening-evidence and review policy, knowledge maintenance | researching, adding knowledge, citing a platform rule, preparing listening records |
| `docs/knowledge/cover-mixing.md` | Finished backing, input trims, rider, masking map, vocal groups, render time and memory observations, upstream observations, what mixing cannot fix | editing `cover.json` or reading a run report |
| `docs/knowledge/vocal.md` | Vocal chain choices, genre starting points, the `analyze.py` vocal fields, sends, pitch correction, de-esser behaviour, sources | changing the vocal chain or reading vocal analysis |
| `docs/knowledge/analysis-metrics.md` | LUFS vs perceived loudness, band crest, pumping, true vs sample peak, tempo/key, envelopes and the section map, giving recommendations | interpreting `analyze.py` output |
| `docs/knowledge/processing.md` | EQ filter types and phase mode, frequency regions, reverb engines and tempo-synced pre-delay, creative processing and relevance checks | choosing or auditioning a processor |
| `docs/knowledge/delivery.md` | Limiting with a loud backing, codec peak observation, true peak vs peak, delivery checks | exporting, codec round trip, delivery review |
| `docs/knowledge/assessment.md` | The measurement ear: `cover_assess` metrics, tolerances and direction rules, the `cover_compare` verdict and its guards, the calibration on one song and its limits | running `cover_assess`, reading a verdict, the improvement loop |
| `docs/knowledge/improvement-loop.md` | The autonomous improvement loop: preparation, one change per iteration, verdict handling and rollback, `loop.json`, the final comparison and report | the user asks for the improvement loop |
