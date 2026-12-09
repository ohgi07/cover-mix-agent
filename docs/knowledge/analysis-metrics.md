# Reading the analysis metrics

Part of the project knowledge base; the index is `docs/knowledge.md`.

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
