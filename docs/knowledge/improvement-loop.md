# The autonomous improvement loop

Part of the project knowledge base; the index is `docs/knowledge.md`.

Classification: project procedure for `tools/cover_assess.py` and the verdict of
`tools/cover_compare.py`, written 2026-12-07, revised 2026-12-09. `CLAUDE.md` says when
to start it; this file is the procedure.

Run the loop only when the user asks for it, and only for a song with the
original's separated stems. It searches settings by measurement:
`tools/cover_assess.py` measures each render against the original, and
`tools/cover_compare.py` names the provisional leader. A verdict is a
measurement, never an approval; the user's listening decides what is kept.
Read the metric rules and limits in `docs/knowledge/assessment.md` ("The measurement
ear") first. `cover_compare` does not read `locked_settings`; keeping locked
settings unchanged is the loop's job.

**Before the first iteration**

1. Check the original stems and write `covers/<song>/assess.json`: the section
   map of the `CLAUDE.md` session-start checklist step 6 (`key: true` for sections that must not get worse),
   `original_extra_vocals` for sections where the original has harmonies,
   choruses or ad-libs the cover lacks (ask the user), `exclude`,
   `original_delay_ms` when the stems are offset from the MR, and
   `locked_settings` (approved settings and stated preferences).
2. Agree the budget: N iterations of one render each, default 5; the user may
   set it. Announce the time before starting: about 4-6 minutes per iteration
   on the development laptop (render 2-4 min, assessment about 1 min, compare
   tens of seconds), plus about 2 minutes for the first assessment, which
   builds `assess_cache/`.
3. Render the current `cover.json` (or reuse an existing run with the same
   `config.json`) and run `cover_assess.py` on it. This first run of the loop
   is the first leader and the `--baseline` of every compare; it does not use
   the budget. If it has no finding, stop and report why (all within
   tolerance, or the `not_comparable` reasons).

**One iteration** (keep the progress checklist visible, one line per step)

1. Start from the recorded leader: copy the leader run's `config.json` over
   `cover.json`, so every attempt changes the leader's settings and nothing
   left over from a failed or rejected attempt.
2. Choose the attempt: the highest-ranked finding of the leader's
   `assessment.json` that is outside tolerance in the current leader, not
   locked, eligible, and has an untried setting group. The attempt ID is target +
   setting group + values (for example `balance_db/verse2 | vocal.automation |
   verse2 +2 dB`). A finding may be retried once with a different setting
   group; never repeat an attempt ID. Judge eligibility on the step you would
   take, not on the full correction: a partial step that moves the target cell
   by at least its Δmin inside every guard is eligible, even if the cell then
   stays outside tolerance. A finding is not eligible only when every step
   large enough to move it by its Δmin would necessarily trip a veto or
   cumulative limit against the baseline, known before rendering (for example
   a vocal cut when the dry-lead balance has already dropped more than 0.8 dB
   against the baseline, so even the 0.7 dB balance Δmin would pass the 1.5 dB
   guard: see Limits). Append a `loop.json` entry for it with the reason in
   `ineligible` (no render; it does not use the budget) and take the next
   finding.
3. Write the hypothesis and the target cell, then change one setting group in
   `cover.json`: levers of the target metric only (`docs/knowledge/assessment.md`), never
   a path in `locked_settings`. For a section-local balance finding, run
   `tools/cover_assess.py <leader run> --section-gain NAME=DB` and put the
   printed list into `vocal.automation`. Use a song-wide setting
   (`vocal.gain_db`, EQ, compressor, duck) only when the cover differs from
   the original in the same direction in every comparable section.
4. Render, then run `cover_assess.py` on the new run.
5. Compare against the leader. `--baseline` is always the first run of the
   loop; the declared settings are the one setting group changed in this
   iteration (dotted paths or prefixes):

   ```bash
   python tools/cover_compare.py runs/<leader> runs/<new> --target <metric/section[/suffix]> --baseline runs/<first run> --declared-settings <paths> --hypothesis "<text>"
   ```

6. "after": the new run becomes the leader. "before": copy the leader's
   `config.json` back over `cover.json`.
7. A technical failure (the render, `cover_assess.py` or `cover_compare.py`
   ends with an error, or no usable run folder exists) is logged separately
   from a rejection: copy the leader's `config.json` back over `cover.json`,
   keep the failed run folder (never delete it) and record what failed and its
   error. Both use up the iteration. A render that fails its delivery checks
   (cover_mix exit 1) is not a technical failure: it is still assessed and
   compared, and its verdict is withheld.
8. Append the entry to `loop.json`.

`covers/<song>/loop.json` is a JSON list, oldest first. Each entry has
`iteration` (null for an ineligible finding), `attempt_id`, `run` (the new run
folder; null when no render was made or the render left no folder),
`leader_before` (the leader at the start of the iteration, whose `config.json`
the attempt started from), `hypothesis`, `target`, `declared_settings`,
`verdict` (compare.json's `assessment.provisional_leader`; null on a technical
failure), `reasons` (compare.json's `assessment.reasons`, vetoes included),
`key_deltas`, `technical_failure` (null, or what failed and its error) and
`ineligible` (null, or why the finding cannot be corrected inside the guards).
`key_deltas` copies from compare.json the target cell's `signed` value before
and after, and each cumulative row's change against the baseline: per section
for the dry-lead and wet rows (their `delta`), one number for the others, and
the skip reason for a skipped row:

```json
"key_deltas": {"target": {"before": 1.2, "after": -0.6},
               "dry_balance_db": {"verse1": 0.0, "verse2": 1.8},
               "wet_contribution_db": {"verse1": 0.0, "verse2": -0.04},
               "duck_mean_cut_db": 0.0, "limiter_max_reduction_db": 0.3,
               "limited_fraction_over_1db": 0.0012,
               "mix_clarity_l2pm": {"skipped": "report-only (no tolerance yet)"}}
```

**Early stop** only when no eligible attempt remains: every scored cell of the
leader is within tolerance (no findings), or every remaining finding is locked,
not eligible, or has had every setting group of its levers tried (at most two
per finding). Otherwise use the whole budget.

**Final comparison.** If the leader is still the first run, make no
self-comparison and report "no change kept". Otherwise:

```bash
python tools/cover_compare.py runs/<first run> runs/<leader> --output-dir covers/<song>/loop/final-<YYYYMMDD-HHMM> --start S --duration D
```

`S` is the start of the section whose distance to the original fell most: the
largest drop of a scored cell's `distance` (its distance beyond tolerance,
which is 0 inside tolerance) from the first run's assessment to the leader's;
`D` is that section's length, at most 20 s. This compare spans several
changes with no single target, so its verdict block reads "before" (no target,
undeclared settings); use its settings diff, measurement deltas and excerpts.

**Report** the changes the loop kept provisionally (target, setting group,
measured move), the rejected attempts with their reasons, technical failures, the remaining
findings (locked and ineligible ones included) and not-comparable cells, the limits below,
the final run folder and the excerpt path. Status: "rendered for review;
listening pending".

**Never** in the loop: pitch or timing edits; changes unrelated to a finding;
changing a locked setting or an input file; overwriting an approved run (every
render is a new folder); declaring approval or completion, or presenting a
verdict as a listening result.

**After the user listens**, record the feedback under the listening-evidence
rules with its narrow scope (an excerpt belongs to its source hash in
`audition.json`). Add any stated preference (for example "keep this reverb":
`sends.reverb`) to `locked_settings`. An edited `assess.json` has a new hash:
re-run `cover_assess.py` on the runs you compare next, or their verdicts are
withheld (reference hash differs).

**Limits** (state the relevant ones in the report):

- Clipping is invisible to every assessment metric; only the limiter figures
  in report.json catch it (the limiter guard).
- A vocal cut of 1.5 dB or more against the baseline trips the dry-lead
  guard, and a cut can also trip the "worse by 2×Δmin" veto on masking (Δmin
  0.3; on 신호등 a 2 dB cut did). Correct a too-loud vocal in steps of at least
  the 0.7 dB balance Δmin that stay below the guard; once the room left
  against the baseline is smaller than such a step, the finding is not
  eligible (iteration step 2): report it for listening instead.
- Backing changes other than `backing.duck` (`backing.eq`, `backing.gain_db`)
  are not levers of any metric, so the lever rule withholds their verdict.
- The wet-contribution limit (0.3 dB) was calibrated on a single-vocal render.
  With several vocal groups `vocal_post_fader` also holds the other groups, so
  a lead-only change can move it.
- Tone shift, tail ratio and L2PM are report only, so the loop never targets
  timbre, depth or mix clarity; their values go to the report for listening.
  `tail_ratio_db` also needs 3 valid original phrase ends per section; on dense
  songs it is not comparable.
- Vocals only the original has must be declared (`original_extra_vocals`), or
  the balance against the original is biased.
