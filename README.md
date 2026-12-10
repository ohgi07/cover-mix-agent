# cover-mix-agent

AI-assisted mixing and mastering of **one recorded vocal over one finished
stereo backing track** (karaoke/MR), for example for a YouTube cover upload.
An LLM agent analyzes the inputs, edits one JSON config, renders numbered
versions with Python CLI tools, compares them at matched loudness and reports.
You stay in control: the agent proposes, you listen and approve.

Works with any LLM agent that can run shell commands: Claude Code, Codex,
others. Shared instructions are in `CLAUDE.md`, with `AGENTS.md` as the agent
entry point.

Rendered audio starts as a draft. Agents must disclose whether they can directly
audition it, compare changes at matched loudness, and preserve the scope of user
feedback. Measurements and test results never certify musical quality.

This is a fork of [cseti007/music-studio-agent](https://github.com/cseti007/music-studio-agent),
a multitrack band-mixing pipeline. The multitrack, DAW-session and
drum/bass/guitar tooling was removed; the analysis, single-file processing and
delivery-review tools were kept, and the cover tools were added.

---

## Requirements

- Python 3.11+
- All dependencies in `requirements.txt` (`pedalboard>=0.9.25` provides the
  true-peak brickwall limiter; `praat-parselmouth` is needed only by
  `apply_pitch_correct.py` and `vocal_notes.py`; `onnxruntime` and the RMVPE
  ONNX model file are needed only by `vocal_notes.py`)
- `ffmpeg` on the PATH for codec round-trip checks (optional but recommended
  before an upload)

## Installation

```bash
git clone https://github.com/ohgi07/cover-mix-agent.git
cd cover-mix-agent

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

On Windows: set `PYTHONUTF8=1` when the system code page is not UTF-8 (for
example Korean cp949), and create the virtual environment in a short path if
the checkout path is long (`uv venv C:\venvs\cma`), because deep package paths
can exceed the Windows path limit.

Verify:

```bash
python -c "import pedalboard, librosa, pyloudnorm; print('OK')"
```

---

## Usage

Put the two files in a song folder and write a minimal config:

```
covers/my-song/
├── vocal.wav      # the recorded vocal (mono or stereo), same start as the backing
├── mr.wav         # the finished stereo backing track
└── cover.json
```

```json
{"schema_version": 1, "inputs": {"vocal": "vocal.wav", "backing": "mr.wav"}}
```

Then let the agent work from `CLAUDE.md` (Claude Code reads it automatically:
run `claude` in the project root), or run the tools yourself:

```bash
python tools/cover_mix.py --print-defaults              # every setting and its default
python tools/cover_mix.py covers/my-song/cover.json     # renders runs/001-<hash>/
python tools/cover_compare.py covers/my-song/runs/001-aaaa covers/my-song/runs/002-bbbb --hypothesis "vocal too low in the chorus"
python tools/codec_roundtrip.py covers/my-song/runs/002-bbbb/mix.wav --output-dir covers/my-song/runs/002-bbbb/codec
```

Each render lands in a new numbered folder with the resolved config, a 24-bit
48 kHz master at -14 LUFS / -1 dBTP by default, post-fader stems, a time-local
masking map (where and in which band the backing covers the vocal) and
delivery checks. `cover_compare.py` lists the changed settings and metric
deltas and writes matched-loudness excerpts for listening. To go back to an
earlier version, copy its `config.json` over `cover.json`.

### Several vocal tracks

Doubles, harmonies, ad-libs, a lead split into several files or a duet: list
the tracks in `inputs.vocals` and give each a group. Tracks carry only level,
pan, timing and corrective EQ; each group gets one processing chain. The lead
group uses the `vocal` section; other groups are defined in `vocal_groups`.

<!-- multi-vocal-example -->
```json
{
  "schema_version": 1,
  "inputs": {
    "backing": "mr.wav",
    "vocals": [
      {"name": "lead_verse", "path": "lead_verse.wav"},
      {"name": "lead_chorus", "path": "lead_chorus.wav", "start_s": 62.5},
      {"name": "dbl_l", "path": "double_1.wav", "group": "doubles", "pan": -0.7},
      {"name": "dbl_r", "path": "double_2.wav", "group": "doubles", "pan": 0.7},
      {"name": "harm_hi", "path": "harm_hi.wav", "group": "harmonies", "pan": -0.35, "gain_db": -2},
      {"name": "harm_lo", "path": "harm_lo.wav", "group": "harmonies", "pan": 0.35},
      {"name": "adlib", "path": "adlib.wav", "group": "adlibs", "pan": 0.5}
    ]
  },
  "vocal": {"gain_db": 0},
  "vocal_groups": {
    "doubles": {"gain_db": -9, "highpass_hz": 150},
    "harmonies": {"gain_db": -6, "reverb_send_db": 4},
    "adlibs": {"gain_db": -4, "follow_lead_rider": false}
  }
}
```

- Files start at song time 0 like the backing; a clip exported without its
  leading silence is placed with `start_s`.
- `vocal.gain_db` moves every vocal against the backing; a group's `gain_db`
  is relative to it (default -6 dB).
- By default each group's tracks are summed and the sum is trimmed once, so
  the recorded balance between them stays; `"trim": "per_track"` evens out
  takes recorded at unrelated levels.
- Other groups follow the lead's rider unless `follow_lead_rider` is false.
- `backing.duck.key: "all_vocals"` lets any vocal trigger the backing duck.
- With two or more groups, the run adds `stems/<group>.wav` and a second
  masking map, `vocal_masking`, for places where other vocals cover the lead.
- With two or more tracks, the report's `phase_check` warns about pairs that
  look like a copy of one take or a polarity-flipped copy (correlation
  |r| >= 0.4 within 10 ms, with how late the second track is). Nothing is
  changed: whether to drop, offset or flip a track is decided by listening in
  the full mix.

### What the chain does

- **Vocal:** trim to a -20 LUFS reference, high-pass, EQ, compressor,
  de-esser, a rider that evens out phrase levels against the backing,
  optional manual automation, fader, reverb and delay sends. With several
  tracks this chain runs once per group.
- **Backing:** trim to the same reference, EQ, fader, and a dynamic cut in the
  vocal's presence band only while the vocal sings.
- **Master:** loudness gain and a true-peak limiter; the exported file is
  measured at 8x and trimmed if it overshoots.

Every setting is bounded; an out-of-range or unknown setting is rejected with
its name, so an agent cannot render something absurd by accident.

### Measurement ear and improvement loop

When you have the original song's separated stems (vocal and instrumental),
`cover_assess.py` measures a render against them, section by section and
inside time-paired phrases: vocal/backing balance, presence, masking of the
vocal by the backing, and the dynamics and sibilance of the processed lead,
plus tone, reverb-tail and mix-clarity values that are reported only. The
original is the centre of a tolerance range, not a target. A value outside
the range becomes a finding, with the settings that could address it.
`cover_compare.py` then names a provisional leader between two assessed runs.
The reference is `assess.json` in the song folder:

```json
{
  "schema_version": 1,
  "original_vocal": "original_vocals.wav",
  "original_backing": "original_inst.wav",
  "sections": [
    {"name": "verse1", "start_s": 22.0, "end_s": 39.0, "key": true},
    {"name": "chorus1", "start_s": 60.0, "end_s": 103.0, "original_extra_vocals": true}
  ],
  "locked_settings": ["sends.reverb.level_db"]
}
```

```bash
python tools/cover_assess.py covers/my-song/runs/001-aaaa    # writes assessment.json/.txt into the run
python tools/cover_assess.py covers/my-song/runs/002-bbbb
python tools/cover_compare.py covers/my-song/runs/001-aaaa covers/my-song/runs/002-bbbb --target balance_db/verse1 --declared-settings vocal.automation
```

Both runs need an assessment made by the same tool version from the same
reference and inputs, and from the `mix.wav`, config.json and report.json now
in each run folder (re-assess a run after any of them changes); otherwise the
verdict is withheld. A section marked `original_extra_vocals` (chorus1
above) is not compared for balance, presence or masking, so it cannot be a
target for those metrics.

On request, the agent runs a bounded improvement loop (5 iterations of one
render each by default): each render starts from the current leader's
settings, changes one setting group aimed at one finding, and becomes the new
leader only when the verdict names it; a failed or rejected attempt is logged
and its run folder kept. It ends with matched-loudness
excerpts of the first run against the final candidate for you to listen to.
The measurements never replace listening: every verdict stays "listening
pending", and nothing is approved until you have heard it. The tolerances are
heuristics calibrated on one song. `docs/knowledge/improvement-loop.md`
has the procedure and its limits, `docs/knowledge/assessment.md` the metric rules.

---

## Tools

| Purpose | Tools |
|---|---|
| Cover mix | `cover_mix.py`, `cover_masking.py`, `cover_compare.py`, `cover_assess.py` |
| Analysis | `analyze.py`, `compare_reference.py`, `vocal_notes.py` (RMVPE notes), `vocal_reference.py` (cover-to-original note targets) |
| Delivery | `codec_roundtrip.py`, `review_delivery.py`, `prepare_audition.py` |
| Single-file experiments | `apply_eq.py`, `apply_dynamic_eq.py`, `apply_compression.py`, `apply_deesser.py`, `apply_reverb.py`, `apply_delay.py`, `apply_saturation.py`, `apply_exciter.py`, `apply_pitch_correct.py`, `vocal_edit.py` (note pitch edits from edits.json), `apply_automation.py`, `apply_plugin.py` (VST3/AU) |
| Utilities | `run_plan.py`, `generate_irs.py` |

`docs/tools.md` documents every tool's arguments; `CLAUDE.md` indexes them and
says how to read their output.

---

## Project structure

```
tools/              CLI tools (cover_*, analysis, processing, delivery)
tools/presets/      vocal EQ/compression presets, delay and saturation presets
tools/irs/          synthetic impulse responses for convolution reverb
tests/              pytest suite (software behavior, not musical quality)
docs/knowledge.md   index of the evidence policy and mixing knowledge
docs/knowledge/     topic files the agent reads when a task needs them
docs/tools.md       tool arguments, behaviour and outputs
CLAUDE.md           agent instructions; AGENTS.md points other agents to it
config.toml         project defaults
```

---

## Tests

The pytest suite verifies software behavior (DSP math, regressions, operation
records, listening-evidence workflow), not musical quality:

```bash
pytest tests/ -v
ruff check tools tests
```

---

## Configuration

`config.toml` in the project root:

```toml
[analyze]
default_target_lufs = -18.0      # reference for analyze.py's recommended_gain_db
```

Mix settings live in each song's `cover.json`, not here.

---

## License

MIT (see `LICENSE`), as in the original project.
