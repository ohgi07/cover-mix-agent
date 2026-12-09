# Evidence, listening and knowledge policy

Part of the project knowledge base; the index is `docs/knowledge.md`.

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
