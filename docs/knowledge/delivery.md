# Delivery: loudness, peaks and codecs

Part of the project knowledge base; the index is `docs/knowledge.md`.

## Loudness and peaks for delivery

Classification: project engineering heuristics for `tools/cover_mix.py`,
written 2026-12-07.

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

## True Peak vs Peak

Sample peak measures stored samples; reconstructed waveform peaks may be higher.
Use the agreed delivery ceiling and current platform recommendations from the
source table in `policy.md`. A single -2 dBTP rule does not apply to every platform, format,
and loudness choice.

Measure decoded output and, when applicable, actual codec round trips. An
oversampled WAV peak estimate does not test an encoder or prove audible clarity.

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
