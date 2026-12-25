"""Blind listening rounds: anonymous level-matched clips, an offline page, and the key.

Build a round from a JSON config, reveal the listener's answers, or take the
delivery evidence out of a mixed ledger:

  blind_round.py round.json --output-dir DIR
  blind_round.py DIR --reveal responses.json --reviewer NAME
  blind_round.py ledger.json --delivery-evidence evidence.json

Config (paths relative to the config file; the listener reads round_id, title,
question, the phrase name/title/note and the reference name/label):

  {"schema_version": 1, "round_id": "splice-2", "title": "...", "question": "...",
   "target_lufs": -23, "tp_ceiling": -3, "seed": 7,
   "phrases": [{"name": "p1", "title": "...", "note": "...", "song_start_s": 111.6,
     "start_s": 0, "duration_s": 9.7, "judge": {"start_s": 2, "end_s": 4.5},
     "candidates": [{"name": "dry", "source": "dry.wav"},
                    {"name": "praat_r2", "fixed": "r2/clip_B.wav", "sha256": "..."}],
     "references": [{"name": "singer", "label": "...", "source": "ref.wav"}]}]}

start_s/duration_s cut each source (default: all of it; a candidate may have its
own start_s). `judge` is the span to judge, in clip time; without it the whole
clip is judged. Without `seed` one is drawn and kept in the key.

Within a phrase every clip has the same loudness, and one common attenuation is
set by the highest true peak among them (linear gain only, as prepare_audition).
`fixed` WAVs and references are copied byte for byte. The page and LISTEN.md
hold no candidate name or source path.

Revealed answers become experiment preference records. They never carry a
`decision`: a blind "best" is not an approval, and review_delivery.py must only
be given the output of --delivery-evidence when a ledger also holds experiments.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
import re
import secrets
import shutil
import string
from collections import Counter
from pathlib import Path
from urllib.parse import quote

import numpy as np
import soundfile as sf

from _dsp import worst_channel_true_peak_dbfs
from _recall import file_hash
from prepare_audition import common_trim_db, matching_gain_db, read_excerpt
from review_delivery import SCOPES, listening_status

KEY_NAME = "KEY_do_not_open_before_listening.json"
LEDGER_NAME = "listening_feedback.json"
RECEIPTS_NAME = "revealed.json"
EXPERIMENT_SCOPE = "engine_experiment_excerpt"
RESPONSE_FORMAT = "blind_round_responses"
FIXED_TOLERANCE_LU = 0.1

CONFIG_KEYS = {"schema_version", "round_id", "title", "question", "target_lufs", "tp_ceiling", "seed", "phrases"}
PHRASE_KEYS = {"name", "title", "note", "seed", "start_s", "duration_s", "judge", "song_start_s", "candidates",
               "references"}
CANDIDATE_KEYS = {"name", "source", "start_s", "fixed", "sha256"}
ANSWER_KEYS = {"best", "worst", "undecided", "comment", "clips"}
# Letters of any script, digits, "_", "-", "."; no leading or trailing dot, so it is a safe folder name.
SAFE_NAME = re.compile(r"[\w-](?:[\w.-]*[\w-])?")


# --- config -----------------------------------------------------------------------------------

def _keys(entry, allowed: set, required: tuple, where: str) -> None:
    if not isinstance(entry, dict):
        raise ValueError(f"{where} must be an object")
    unknown = sorted(set(entry) - allowed)
    if unknown:
        raise ValueError(f"{where}: unknown setting {', '.join(unknown)}")
    missing = [k for k in required if k not in entry]
    if missing:
        raise ValueError(f"{where}: missing {', '.join(missing)}")


def _number(value, where: str, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{where} must be a finite number")
    if minimum is not None and value < minimum:
        raise ValueError(f"{where} must be at least {minimum}")
    return value


def _text(value, where: str, optional: bool = False) -> str:
    if optional and value is None:
        return ""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} must be nonempty text")
    return value.strip()


def _seed(value, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{where} must be a nonnegative integer")
    return value


def _unique(names: list[str], where: str) -> None:
    repeated = [n for n, count in Counter(n.casefold() for n in names).items() if count > 1]
    if repeated:
        raise ValueError(f"{where} used twice (letter case is ignored): {', '.join(repeated)}")


def _check_config(config: dict) -> None:
    _keys(config, CONFIG_KEYS, ("schema_version", "round_id", "title", "question", "target_lufs", "phrases"), "config")
    if config["schema_version"] != 1:
        raise ValueError("config schema_version must be 1")
    if not isinstance(config["round_id"], str) or not SAFE_NAME.fullmatch(config["round_id"]):
        raise ValueError("round_id may hold only letters, digits, '_', '-' and '.'")
    _text(config["title"], "title")
    _text(config["question"], "question")
    _number(config["target_lufs"], "target_lufs")
    if _number(config.get("tp_ceiling", -3.0), "tp_ceiling") > 0:
        raise ValueError("tp_ceiling must be <= 0 dBTP")
    if "seed" in config:
        _seed(config["seed"], "seed")
    if not isinstance(config["phrases"], list) or not config["phrases"]:
        raise ValueError("phrases must be a nonempty list")
    for index, phrase in enumerate(config["phrases"]):
        _keys(phrase, PHRASE_KEYS, ("name", "candidates"), f"phrase {index + 1}")
        name = phrase["name"]
        if not isinstance(name, str) or not SAFE_NAME.fullmatch(name):
            raise ValueError(f"phrase {index + 1}: the name may hold only letters, digits, '_', '-' and '.'")
        where = f"phrase {name}"
        for key in ("title", "note"):
            _text(phrase.get(key), f"{where} {key}", optional=True)
        if "seed" in phrase:
            _seed(phrase["seed"], f"{where} seed")
        for key, minimum in (("start_s", 0), ("duration_s", 0.4), ("song_start_s", 0)):
            if key in phrase:
                _number(phrase[key], f"{where} {key}", minimum)
        if "judge" in phrase:
            _keys(phrase["judge"], {"start_s", "end_s"}, ("start_s", "end_s"), f"{where} judge")
            if _number(phrase["judge"]["start_s"], f"{where} judge start_s", 0) >= \
                    _number(phrase["judge"]["end_s"], f"{where} judge end_s"):
                raise ValueError(f"{where}: judge must end after it starts")
        candidates = phrase["candidates"]
        if not isinstance(candidates, list) or not 2 <= len(candidates) <= len(string.ascii_uppercase):
            raise ValueError(f"{where} needs between two and {len(string.ascii_uppercase)} candidates")
        for candidate in candidates:
            _keys(candidate, CANDIDATE_KEYS, ("name",), f"{where} candidate")
            _text(candidate["name"], f"{where} candidate name")
            label = f"{where} candidate {candidate['name']}"
            if ("source" in candidate) == ("fixed" in candidate):
                raise ValueError(f"{label} needs either source or fixed")
            _text(candidate.get("source", candidate.get("fixed")), f"{label} path")
            if "fixed" in candidate and "start_s" in candidate:
                raise ValueError(f"{label}: a fixed WAV is used whole, without start_s")
            if "sha256" in candidate:
                _text(candidate["sha256"], f"{label} sha256")
                if "fixed" not in candidate:
                    raise ValueError(f"{label}: sha256 is the expected hash of a fixed WAV")
            if "start_s" in candidate:
                _number(candidate["start_s"], f"{label} start_s", 0)
        _unique([c["name"] for c in candidates], f"{where}: candidate name")
        references = phrase.get("references", [])
        if not isinstance(references, list):
            raise ValueError(f"{where} references must be a list")
        for reference in references:
            _keys(reference, {"name", "label", "source"}, ("name", "label", "source"), f"{where} reference")
            if not isinstance(reference["name"], str) or not SAFE_NAME.fullmatch(reference["name"]):
                raise ValueError(f"{where}: a reference name may hold only letters, digits, '_', '-' and '.'")
            _text(reference["label"], f"{where} reference label")
            _text(reference["source"], f"{where} reference source")
        _unique([r["name"] for r in references], f"{where}: reference name")
    _unique([p["name"] for p in config["phrases"]], "phrase name")


def _refuse_leaks(config: dict) -> None:
    """Everything the listener reads comes from these texts; none may name a candidate or a source."""
    public = [config["round_id"], config["title"], config["question"]]
    words = set()
    for phrase in config["phrases"]:
        references = phrase.get("references", [])
        public += [phrase["name"], phrase.get("title") or "", phrase.get("note") or ""]
        public += [text for r in references for text in (r["name"], r["label"])]
        for candidate in phrase["candidates"]:
            source = candidate.get("source", candidate.get("fixed"))
            words |= {candidate["name"], source, Path(source).name}
            words |= {part for part in re.split(r"[\W_]+", candidate["name"]) if len(part) >= 3}
        words |= {text for r in references for text in (r["source"], Path(r["source"]).name)}
    for word in sorted(words):
        for text in public:
            if word.casefold() in text.casefold():
                raise ValueError(f"The listener would read {word!r} in {text!r}, which names a candidate or a "
                                 "source; reword the public text or rename the candidate")


def label_order(names: list[str], seed: int | list[int]) -> dict[str, str]:
    """{label: name} in label order. The same shuffle as the hand-built engine-stage1 rounds 2 and 3."""
    labels = list(string.ascii_uppercase[:len(names)])
    np.random.default_rng(seed).shuffle(labels)
    return dict(sorted(zip(labels, names)))


# --- building ---------------------------------------------------------------------------------

def _measure(candidate: dict, phrase: dict, base: Path, target_lufs: float) -> dict:
    """Level, gain and format of one candidate; one clip in memory at a time (full songs fit)."""
    fixed = "fixed" in candidate
    path = (base / candidate.get("source", candidate.get("fixed"))).resolve()
    if not path.is_file():
        raise ValueError(f"file not found: {path}")
    start = 0.0 if fixed else candidate.get("start_s", phrase.get("start_s", 0.0))
    data, sr, _ = read_excerpt(path, start, None if fixed else phrase.get("duration_s"))
    if len(data) < 0.4 * sr:
        raise ValueError("A clip must last at least 0.4 seconds")
    loudness, gain = matching_gain_db(data, sr, target_lufs)
    if fixed:
        info = sf.info(path)
        if (info.format, info.subtype) != ("WAV", "PCM_24"):
            raise ValueError(f"a fixed WAV must be PCM_24 like the other clips, not {info.format} {info.subtype}; "
                             "its file size would give it away")
        if candidate.get("sha256", file_hash(path)).lower() != file_hash(path):
            raise ValueError(f"{path.name} does not have the expected sha256")
        if abs(gain) > FIXED_TOLERANCE_LU:
            raise ValueError(f"a fixed WAV cannot be re-levelled and is at {loudness:.2f} LUFS, not {target_lufs:g}; "
                             "use its level as target_lufs, or make it a source")
        gain = 0.0
    return {"name": candidate["name"], "fixed": fixed, "source": str(path), "source_sha256": file_hash(path),
            "start_s": start, "input_lufs": loudness, "gain_db": gain,
            "peak": worst_channel_true_peak_dbfs(data.T) + gain, "format": (sr, data.shape[1], len(data))}


def _build_phrase(phrase: dict, index: int, seed: int | None, base: Path, output_dir: Path,
                  target_lufs: float, tp_ceiling: float) -> tuple[dict, dict]:
    """Write one phrase's clips; returns its key entry and what the listener may see."""
    clips = {c["name"]: _measure(c, phrase, base, target_lufs) for c in phrase["candidates"]}
    if len({c["format"] for c in clips.values()}) > 1:
        listed = ", ".join(f"{n} {f[0]} Hz/{f[1]} ch/{f[2]} frames" for n, f in ((n, c["format"]) for n, c in clips.items()))
        raise ValueError(f"every clip needs the same sample rate, channels and length ({listed})")
    sr, _, frames = next(iter(clips.values()))["format"]
    length = frames / sr
    judge = phrase.get("judge")
    if judge and judge["end_s"] > length + 1e-6:
        raise ValueError(f"judge ends at {judge['end_s']} s but the clip lasts {length:.3f} s")
    if judge and judge["start_s"] == 0 and judge["end_s"] >= length - 1e-6:
        judge = None                            # no context around it: the whole clip
    trim = common_trim_db([c["peak"] for c in clips.values()], tp_ceiling)
    if trim < 0 and any(c["fixed"] for c in clips.values()):
        raise ValueError(f"the clips need {trim:.2f} dB to stay under the {tp_ceiling:g} dBTP ceiling, but a fixed WAV "
                         "cannot be attenuated; raise tp_ceiling or make it a source")
    phrase_seed = phrase["seed"] if "seed" in phrase else [seed, index]
    order = label_order([c["name"] for c in phrase["candidates"]], phrase_seed)
    folder = output_dir / phrase["name"]
    folder.mkdir()
    entries = {}
    for label, name in order.items():           # written in label order, so file times tell nothing
        clip = clips[name]
        path = folder / f"clip_{label}.wav"
        if clip["fixed"]:
            shutil.copyfile(clip["source"], path)
        else:
            data, _, _ = read_excerpt(Path(clip["source"]), clip["start_s"], length)
            # Through float32, like the hand-built rounds: their clips are reproduced bit for bit.
            data *= 10 ** ((clip["gain_db"] + trim) / 20)
            sf.write(path, data.astype(np.float32), sr, subtype="PCM_24")
        entries[label] = {"name": name, "file": f"{phrase['name']}/{path.name}", "sha256": file_hash(path),
                          "fixed": clip["fixed"], "source": clip["source"], "source_sha256": clip["source_sha256"],
                          "start_s": clip["start_s"], "input_lufs": clip["input_lufs"],
                          "gain_db": clip["gain_db"] + (0.0 if clip["fixed"] else trim),
                          "output_true_peak_dbtp": clip["peak"] + trim}
        if clip["fixed"] and entries[label]["sha256"] != clip["source_sha256"]:
            raise ValueError(f"the copy of {clip['source']} differs from the original")
    references = []
    for reference in phrase.get("references", []):
        source = (base / reference["source"]).resolve()
        if not source.is_file():
            raise ValueError(f"file not found: {source}")
        path = folder / f"ref_{reference['name']}{source.suffix.lower()}"
        shutil.copyfile(source, path)
        references.append({"file": f"{phrase['name']}/{path.name}", "label": reference["label"].strip(),
                           "sha256": file_hash(path), "source": str(source)})
    key = {"seed": phrase_seed, "length_s": length, "judge": judge, "common_trim_db": trim, "clips": entries,
           "references": references}
    public = {"name": phrase["name"], "title": (phrase.get("title") or "").strip(),
              "note": (phrase.get("note") or "").strip(), "length_s": length, "judge": judge,
              "song_start_s": phrase.get("song_start_s"),
              "clips": [{"label": k, "file": e["file"]} for k, e in entries.items()],
              "references": [{"label": r["label"], "file": r["file"]} for r in references]}
    return key, public


def _round_id(name: str, phrases: dict) -> str:
    """The public ID ends in a digest of every clip, so answers fit only the exact files heard."""
    clips = [[p, label, clip["sha256"]] for p, entry in sorted(phrases.items())
             for label, clip in sorted(entry["clips"].items())]
    return f"{name}-{hashlib.sha256(json.dumps(clips, ensure_ascii=False).encode()).hexdigest()[:10]}"


def build_round(config_path: Path, output_dir: Path) -> dict:
    """Write the clips, key, LISTEN.md and listen.html. The report names no candidate per label."""
    config = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
    _check_config(config)
    _refuse_leaks(config)
    output_dir = Path(output_dir)
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"{output_dir} is not empty; use a new folder for every round")
    seed = config.get("seed")
    if seed is None and not all("seed" in p for p in config["phrases"]):
        seed = secrets.randbits(32)
    target, ceiling = config["target_lufs"], config.get("tp_ceiling", -3.0)
    base = Path(config_path).resolve().parent
    keys, public = {}, []
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        for index, phrase in enumerate(config["phrases"]):
            try:
                keys[phrase["name"]], shown = _build_phrase(phrase, index, seed, base, output_dir, target, ceiling)
            except ValueError as exc:
                raise ValueError(f"phrase {phrase['name']}: {exc}") from None
            public.append(shown)
        round_id = _round_id(config["round_id"], keys)
        page = {"round_id": round_id, "title": config["title"].strip(), "question": config["question"].strip(),
                "phrases": public}
        _write_json(output_dir / KEY_NAME, {
            "format": "blind_round_key", "schema_version": 1, "round_id": round_id, "round_name": config["round_id"],
            "seed": seed, "target_lufs": target, "tp_ceiling": ceiling, "phrases": keys})
        (output_dir / "LISTEN.md").write_text(_guide(page), encoding="utf-8")
        (output_dir / "listen.html").write_text(_page(page), encoding="utf-8")
    except BaseException:
        shutil.rmtree(output_dir, ignore_errors=True)       # it was empty or absent before this call
        raise
    warnings = [f"phrase {n}: the clip files differ in size (extra header data in a fixed WAV), which could give one away"
                for n, k in keys.items() if len({(output_dir / c["file"]).stat().st_size for c in k["clips"].values()}) > 1]
    return {"round_id": round_id, "warnings": warnings, "page": str((output_dir / "listen.html").resolve()),
            "guide": str((output_dir / "LISTEN.md").resolve()), "key": str((output_dir / KEY_NAME).resolve()),
            "phrases": {n: {"clips": len(k["clips"]), "fixed": sum(c["fixed"] for c in k["clips"].values()),
                            "common_trim_db": round(k["common_trim_db"], 2)} for n, k in keys.items()},
            "assessment_scope": "Audition preparation only; no listening was performed"}


def _write_json(path: Path, value) -> None:
    """Replace the file in one step, so an interrupted write cannot damage a ledger."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


# --- what the listener reads (Korean) ---------------------------------------------------------

def _clock(seconds: float) -> str:
    whole = round(seconds)
    return f"{whole // 60}:{whole % 60:02d}"


def _judged_span(phrase: dict) -> str:
    """The one sentence that says which part of the clip is judged; always shown."""
    length, judge = phrase["length_s"], phrase["judge"]
    long = length >= 60
    if judge is None:
        return f"클립 전체({_clock(length) if long else f'{length:.1f}초'})를 판정합니다"
    span = f"{_clock(judge['start_s'])}–{_clock(judge['end_s'])}" if long else \
        f"{judge['start_s']:.1f}–{judge['end_s']:.1f}초"
    return f"클립의 {span}만 판정합니다. 앞뒤는 맥락이니 판정에 넣지 마세요"


def _song_position(phrase: dict) -> str:
    start = phrase["song_start_s"]
    return "" if start is None else f"곡에서는 {_clock(start)}–{_clock(start + phrase['length_s'])}"


def _guide(page: dict) -> str:
    def cell(text):
        return text.replace("|", "\\|").replace("\n", " ")

    rows, references = [], []
    for phrase in page["phrases"]:
        labels = [c["label"] for c in phrase["clips"]]
        about = ". ".join(t for t in (phrase["title"], _song_position(phrase), phrase["note"]) if t)
        rows.append(f"| `{phrase['name']}` | {cell(about)} | {labels[0]}–{labels[-1]} ({len(labels)}개) "
                    f"| **{_judged_span(phrase)}** |")
        references += [f"- `{r['file']}`: {r['label']}" for r in phrase["references"]]
    text = f"""# {page['title']}: 블라인드 청취 안내

**판정 기준:** {page['question']}

| 구절 | 내용 | 클립 | 판정할 곳 |
|---|---|---|---|
{chr(10).join(rows)}

한 구절 안의 클립은 모두 같은 음량입니다. 음량은 선형 이득으로만 맞췄고 리미터는 쓰지 않았습니다. 클립 순서는 구절마다 무작위입니다.

## 듣는 방법

1. `listen.html`을 더블클릭해 브라우저로 엽니다. 인터넷 연결은 필요 없습니다.
2. 헤드폰이나 이어폰으로, 재생 볼륨을 바꾸지 말고 듣습니다.
3. 클립마다 들리는 문제를 적고, 구절마다 베스트와 워스트를 고릅니다. 비슷하게 좋으면 베스트를 여러 개 고르고(공동 1위), 정하기 어려우면 "판단 유보"를 누릅니다. 일부만 듣고 답해도 됩니다.
4. "응답 저장"을 누르면 JSON 파일이 내려받아집니다. 그 파일을 대화에 알려 주세요. 채팅에 구절마다 베스트, 워스트, 들린 문제를 적어 주셔도 됩니다.
5. `{KEY_NAME}`(정답 파일)은 답을 다 보낸 뒤에만 엽니다.
"""
    if references:
        text += "\n참고 파일 (판정하지 않습니다. 음량이 클립과 다를 수 있습니다):\n\n" + "\n".join(references) + "\n"
    return text + "\n이 청취는 후보를 비교하기 위한 것이며, 고른 클립이 납품 승인이 되지는 않습니다.\n"


def _page(page: dict) -> str:
    esc = html.escape

    def audio(file):
        return f'<audio controls preload="metadata" src="{esc(quote(file))}"></audio>'

    sections = []
    for phrase in page["phrases"]:
        judge = phrase["judge"]
        span = "" if judge is None else f' data-start="{judge["start_s"]}" data-end="{judge["end_s"]}"'
        clips = "\n".join(f"""<article class="clip" data-label="{c['label']}">
<div class="head"><h3>{c['label']}</h3>
<span class="picks"><button type="button" data-pick="best" aria-pressed="false">베스트</button>
<button type="button" data-pick="worst" aria-pressed="false">워스트</button></span></div>
{audio(c['file'])}
{'' if judge is None else '<button type="button" class="span">판정할 곳만 듣기</button>'}
<label>들리는 문제나 느낌<textarea rows="2" class="memo"></textarea></label>
</article>""" for c in phrase["clips"])
        references = "".join(f'<div class="ref"><p>참고: {esc(r["label"])} (판정하지 않습니다. 음량이 다를 수 있습니다)</p>'
                             f'{audio(r["file"])}</div>' for r in phrase["references"])
        about = " · ".join(t for t in (_song_position(phrase), phrase["note"]) if t)
        sections.append(f"""<section class="phrase" data-phrase="{esc(phrase['name'])}"{span}>
<h2>{esc(phrase['title'] or phrase['name'])}</h2>
{f'<p class="about">{esc(about)}</p>' if about else ''}
<p class="judge">판정할 곳: <strong>{esc(_judged_span(phrase))}</strong></p>
{references}
<div class="clips">
{clips}
</div>
<div class="verdict"><p class="summary" aria-live="polite"></p>
<button type="button" class="undecided" aria-pressed="false">판단 유보</button></div>
<label>이 구절에 대해 더 적을 것<textarea rows="2" class="comment"></textarea></label>
</section>""")
    return f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(page['title'])}</title>
<style>{PAGE_STYLE}</style>
</head>
<body data-round="{esc(page['round_id'])}" data-format="{RESPONSE_FORMAT}">
<main>
<header>
<h1>{esc(page['title'])}</h1>
<p class="question"><strong>판정 기준:</strong> {esc(page['question'])}</p>
<p>헤드폰이나 이어폰으로, 재생 볼륨을 바꾸지 말고 들어 주세요. 한 구절 안의 클립은 모두 같은 음량입니다.
비슷하게 좋으면 베스트를 여러 개 고르고, 정하기 어려우면 "판단 유보"를 누르세요. 일부만 답해도 됩니다.</p>
</header>
{chr(10).join(sections)}
<footer>
<button type="button" id="save">응답 저장</button>
<p id="status" role="status"></p>
<p class="round">라운드 {esc(page['round_id'])}</p>
</footer>
</main>
<script>{PAGE_SCRIPT}</script>
</body>
</html>
"""


PAGE_STYLE = """
:root { color-scheme: light dark; --bg: #f6f5f2; --card: #fff; --ink: #22252a; --soft: #646a73; --line: #dcdad4;
  --accent: #1f6f5c; --on-accent: #fff; --worst: #a8442f; }
@media (prefers-color-scheme: dark) { :root { --bg: #17191c; --card: #202327; --ink: #e8e6e1; --soft: #a2a7ae;
  --line: #363a40; --accent: #6cc3ab; --on-accent: #10201b; --worst: #e38b75; } }
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink); font: 16px/1.6 "Malgun Gothic", system-ui, sans-serif;
  word-break: keep-all; overflow-wrap: anywhere; }
main { max-width: 760px; margin: 0 auto; padding: 32px 20px 64px; }
h1 { font-size: 1.6rem; line-height: 1.3; margin: 0 0 12px; }
h2 { font-size: 1.2rem; margin: 0; }
h3 { font-size: 1.2rem; margin: 0; }
p { margin: 8px 0; }
.question { font-size: 1.05rem; }
.about, .round, .ref p { color: var(--soft); font-size: .9rem; }
.phrase { margin-top: 40px; padding-top: 24px; border-top: 1px solid var(--line); }
.judge { border: 1px solid var(--accent); border-radius: 8px; padding: 10px 14px; }
.judge strong { color: var(--accent); }
.clip { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; margin: 12px 0; }
.head, .verdict { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }
.picks { display: flex; gap: 8px; }
audio { width: 100%; margin: 10px 0 4px; }
label { display: block; color: var(--soft); font-size: .9rem; margin-top: 8px; }
textarea { display: block; width: 100%; margin-top: 4px; padding: 8px 10px; border: 1px solid var(--line);
  border-radius: 6px; background: var(--bg); color: var(--ink); font: inherit; resize: vertical; }
button { font: inherit; font-size: .95rem; padding: 6px 14px; border: 1px solid var(--line); border-radius: 6px;
  background: var(--card); color: var(--ink); cursor: pointer; }
button:hover { border-color: var(--accent); }
button:focus-visible, textarea:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
button[aria-pressed=true] { background: var(--accent); border-color: var(--accent); color: var(--on-accent); }
button[data-pick=worst][aria-pressed=true] { background: none; border-color: var(--worst); color: var(--worst);
  font-weight: 700; }
footer { margin-top: 40px; padding-top: 24px; border-top: 1px solid var(--line); }
#save { background: var(--accent); border-color: var(--accent); color: var(--on-accent); padding: 10px 24px;
  font-size: 1.05rem; }
"""

PAGE_SCRIPT = """
"use strict";
const round = document.body.dataset.round;
const store = "blind_round:" + round;
const status = document.getElementById("status");
const sections = [...document.querySelectorAll(".phrase")];
const pressed = (button) => button.getAttribute("aria-pressed") === "true";
const press = (button, on) => button.setAttribute("aria-pressed", String(on));
let unsaved = false;    // true when the browser cannot keep the answers for a later visit

function answer(section) {
  const picked = (kind) => [...section.querySelectorAll(".clip")]
    .filter((clip) => pressed(clip.querySelector(`[data-pick=${kind}]`))).map((clip) => clip.dataset.label);
  const clips = {};
  for (const clip of section.querySelectorAll(".clip")) {
    const memo = clip.querySelector(".memo").value.trim();
    if (memo) clips[clip.dataset.label] = memo;
  }
  return { best: picked("best"), worst: picked("worst"), undecided: pressed(section.querySelector(".undecided")),
    comment: section.querySelector(".comment").value.trim(), clips };
}
const answered = (a) => a.best.length + a.worst.length > 0 || a.undecided || a.comment !== "" ||
  Object.keys(a.clips).length > 0;

function summarize(section) {
  const a = answer(section), parts = [];
  if (a.undecided) parts.push("판단 유보");
  if (a.best.length) parts.push((a.best.length > 1 ? "공동 1위: " : "베스트: ") + a.best.join(", "));
  if (a.worst.length) parts.push("워스트: " + a.worst.join(", "));
  section.querySelector(".summary").textContent = parts.join(" · ") || "아직 고르지 않았습니다";
}

function collect() {
  const phrases = {};
  for (const section of sections) {
    const a = answer(section);
    if (answered(a)) phrases[section.dataset.phrase] = a;
  }
  return phrases;
}

function changed(section) {
  summarize(section);
  try { localStorage.setItem(store, JSON.stringify(collect())); } catch (error) { unsaved = true; }
}

function restore() {
  let saved = null;
  try { saved = JSON.parse(localStorage.getItem(store)); } catch (error) { /* start empty */ }
  for (const section of sections) {
    const a = saved && saved[section.dataset.phrase];
    if (a) {
      for (const clip of section.querySelectorAll(".clip")) {
        const label = clip.dataset.label;
        press(clip.querySelector("[data-pick=best]"), a.best.includes(label));
        press(clip.querySelector("[data-pick=worst]"), a.worst.includes(label));
        clip.querySelector(".memo").value = a.clips[label] || "";
      }
      press(section.querySelector(".undecided"), a.undecided);
      section.querySelector(".comment").value = a.comment;
    }
    summarize(section);
  }
}

let stopAt = null;      // set while only the judged span is playing
setInterval(() => { if (stopAt && stopAt.audio.currentTime >= stopAt.end) stopAt.audio.pause(); }, 20);
for (const section of sections) {
  const undecided = section.querySelector(".undecided");
  section.addEventListener("input", () => changed(section));
  undecided.addEventListener("click", () => {
    press(undecided, !pressed(undecided));
    if (pressed(undecided)) section.querySelectorAll("[data-pick]").forEach((button) => press(button, false));
    changed(section);
  });
  for (const clip of section.querySelectorAll(".clip")) {
    const audio = clip.querySelector("audio");
    for (const button of clip.querySelectorAll("[data-pick]")) {
      button.addEventListener("click", () => {
        const on = !pressed(button);
        clip.querySelectorAll("[data-pick]").forEach((other) => press(other, false));
        press(button, on);
        if (on) press(undecided, false);
        changed(section);
      });
    }
    const span = clip.querySelector(".span");
    if (span) span.addEventListener("click", () => {
      audio.currentTime = Number(section.dataset.start);
      stopAt = { audio, end: Number(section.dataset.end) };
      audio.play();
    });
  }
}
const players = [...document.querySelectorAll("audio")];
for (const audio of players) {
  audio.addEventListener("play", () => {
    players.forEach((other) => { if (other !== audio) other.pause(); });
    if (stopAt && stopAt.audio !== audio) stopAt = null;
  });
  audio.addEventListener("pause", () => { if (stopAt && stopAt.audio === audio) stopAt = null; });
  audio.addEventListener("error", () => {
    status.textContent = "클립을 재생할 수 없습니다. listen.html을 원래 폴더에서 여세요.";
  });
}

document.getElementById("save").addEventListener("click", () => {
  const phrases = collect(), count = Object.keys(phrases).length;
  if (!count) { status.textContent = "아직 적은 답이 없습니다."; return; }
  const response = { format: document.body.dataset.format, schema_version: 1, round_id: round,
    exported_at: new Date().toISOString(), phrases };
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([JSON.stringify(response, null, 1)], { type: "application/json" }));
  link.download = `responses-${round}.json`;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 60000);
  unsaved = false;
  status.textContent = `구절 ${sections.length}개 중 ${count}개의 답을 ${link.download} 파일로 저장했습니다. ` +
    "내려받은 파일을 대화에 알려 주세요.";
});
addEventListener("beforeunload", (event) => { if (unsaved) event.preventDefault(); });
restore();
"""


# --- ledgers and delivery evidence ------------------------------------------------------------

def load_ledger(path: Path) -> tuple[list | dict, list]:
    """The parsed file and its record list, untouched: a JSON list, or an object with `records`."""
    container = json.loads(Path(path).read_text(encoding="utf-8"))
    records = container.get("records") if isinstance(container, dict) else container
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        raise ValueError(f"{path} is not a listening ledger: expected a list of records or an object with `records`")
    return container, records


def delivery_evidence(records: list[dict]) -> tuple[list[dict], dict[str, int]]:
    """Only the records review_delivery.py accepts, oldest first, and the number left out per scope.

    Left out: experiment preferences, and approvals of a scope that cannot approve a delivery.
    Anything whose loss could hide a problem (a revision request under an unknown scope, a delivery
    record with a missing field, an experiment record with a decision) is an error.
    """
    evidence, excluded = [], Counter()
    for number, record in enumerate(records, 1):
        if not isinstance(record, dict):
            raise ValueError(f"record {number} is not a listening record")
        scope, decision = record.get("scope"), record.get("decision")
        if not isinstance(scope, str) or not scope.strip():
            raise ValueError(f"record {number} has no scope")
        if scope in SCOPES:
            try:
                listening_status("", [record])
            except ValueError as exc:
                raise ValueError(f"record {number} ({scope}): {exc}") from None
            evidence.append(record)
        elif scope == EXPERIMENT_SCOPE and "decision" in record:
            raise ValueError(f"record {number} is an experiment preference but carries a decision")
        elif scope == EXPERIMENT_SCOPE or decision == "approved":
            excluded[scope] += 1
        else:
            raise ValueError(f"record {number} has the unknown scope {scope!r} and is not an approval; correct it or "
                             "move it out before reviewing a delivery")
    return evidence, dict(excluded)


# --- revealing answers ------------------------------------------------------------------------

def _normal_answer(answer, labels: set[str], where: str) -> dict | None:
    """The answer with memos trimmed and picks sorted; None when nothing was answered."""
    _keys(answer, ANSWER_KEYS, (), where)
    picks = {}
    for kind in ("best", "worst"):
        chosen = answer.get(kind, [])
        if not isinstance(chosen, list) or not all(isinstance(c, str) for c in chosen) or len(set(chosen)) < len(chosen):
            raise ValueError(f"{where}: {kind} must be a list of different labels")
        picks[kind] = sorted(chosen)
    memos = answer.get("clips", {})
    if not isinstance(memos, dict):
        raise ValueError(f"{where}: clips must map labels to text")
    unknown = sorted({*picks["best"], *picks["worst"], *memos} - labels)
    if unknown:
        raise ValueError(f"{where}: no clip {', '.join(unknown)} in this round")
    if set(picks["best"]) & set(picks["worst"]):
        raise ValueError(f"{where}: a clip is both best and worst")
    undecided = answer.get("undecided", False)
    if not isinstance(undecided, bool):
        raise ValueError(f"{where}: undecided must be true or false")
    if undecided and (picks["best"] or picks["worst"]):
        raise ValueError(f"{where}: undecided together with a best or worst")
    if not all(isinstance(text, str) for text in (*memos.values(), answer.get("comment", ""))):
        raise ValueError(f"{where}: comments must be text")
    normal = {**picks, "undecided": undecided, "comment": answer.get("comment", "").strip(),
              "clips": {k: memos[k].strip() for k in sorted(memos) if memos[k].strip()}}
    return normal if any(normal.values()) else None


def _load_key(round_dir: Path) -> dict:
    key = json.loads((round_dir / KEY_NAME).read_text(encoding="utf-8"))
    if key.get("format") != "blind_round_key" or key.get("schema_version") != 1:
        raise ValueError(f"{round_dir / KEY_NAME} is not a blind_round key")
    if _round_id(key["round_name"], key["phrases"]) != key["round_id"]:
        raise ValueError("The key was edited after the round was built: its clip hashes do not match its round ID")
    return key


def _records(phrase: str, entry: dict, answer: dict, digest: str, common: dict) -> list[dict]:
    """One record per clip the listener judged or wrote about, then one for the phrase."""
    shared = {**common, "phrase": phrase, "answer_sha256": digest}
    records = []
    for label, clip in sorted(entry["clips"].items()):
        preference = "worst" if label in answer["worst"] else None
        if label in answer["best"]:
            preference = "tied_best" if len(answer["best"]) > 1 else "best"
        if preference or label in answer["clips"]:
            records.append({"artifact": clip["file"], "artifact_hash": clip["sha256"], "engine": clip["name"],
                            "quote": answer["clips"].get(label, ""), **shared,
                            **({"preference": preference} if preference else {})})
    if answer["comment"] or answer["undecided"]:
        records.append({"artifact": phrase, "quote": answer["comment"], **shared,
                        **({"preference": "undecided"} if answer["undecided"] else {})})
    return records


def reveal(round_dir: Path, response_path: Path, reviewer: str, source: str | None = None,
           ledger: Path | None = None) -> dict:
    """Check the answers against the key and the files, then append preference records to the ledger."""
    round_dir, response_path = Path(round_dir), Path(response_path)
    reviewer = _text(reviewer, "reviewer")
    key = _load_key(round_dir)
    response = json.loads(response_path.read_text(encoding="utf-8-sig"))
    if not isinstance(response, dict) or response.get("format") != RESPONSE_FORMAT or response.get("schema_version") != 1:
        raise ValueError(f"{response_path} is not a blind_round response file")
    if response.get("round_id") != key["round_id"]:
        raise ValueError(f"The answers are for round {response.get('round_id')}, not {key['round_id']}")
    if not isinstance(response.get("phrases"), dict):
        raise ValueError("The response has no phrases")
    answers = {}
    for phrase, answer in response["phrases"].items():
        if phrase not in key["phrases"]:
            raise ValueError(f"The round has no phrase {phrase}")
        normal = _normal_answer(answer, set(key["phrases"][phrase]["clips"]), f"phrase {phrase}")
        if normal:
            answers[phrase] = normal
    if not answers:
        raise ValueError("The response holds no answer")
    for phrase in answers:
        for clip in key["phrases"][phrase]["clips"].values():
            path = round_dir / clip["file"]
            if not path.is_file() or file_hash(path) != clip["sha256"]:
                raise ValueError(f"{clip['file']} is missing or changed since the round was built; the answers may "
                                 "describe other audio")

    ledger = round_dir / LEDGER_NAME if ledger is None else Path(ledger)
    if ledger.exists():
        container, records = load_ledger(ledger)
    else:
        container = records = []
    receipts_path = round_dir / RECEIPTS_NAME
    receipts = json.loads(receipts_path.read_text(encoding="utf-8")) if receipts_path.exists() else {}
    earlier = {r.get("phrase"): r.get("answer_sha256") for r in records if r.get("round_id") == key["round_id"]}
    earlier |= {p: receipt["answer_sha256"] for p, receipt in receipts.items()}
    digests = {p: hashlib.sha256(json.dumps([key["round_id"], p, a], ensure_ascii=False, sort_keys=True).encode())
               .hexdigest() for p, a in answers.items()}
    altered = sorted(p for p in answers if p in earlier and earlier[p] != digests[p])
    if altered:
        raise ValueError(f"The key is already open for {', '.join(altered)}, so changed answers there are no longer "
                         "blind; take those phrases out of the response file to record the rest")
    new = [p for p in key["phrases"] if p in answers and p not in earlier]
    if not new:
        raise ValueError("These answers are already recorded")

    source = _text(source, "source") if source is not None else \
        f"listen.html answers in {response_path.name}, round {key['round_id']}"
    common = {"reviewer": reviewer, "source": source, "scope": EXPERIMENT_SCOPE, "round_id": key["round_id"]}
    added = [r for p in new for r in _records(p, key["phrases"][p], answers[p], digests[p], common)]
    records.extend(added)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    _write_json(ledger, container)
    receipts |= {p: {"answer_sha256": digests[p], "ledger": str(ledger.resolve())} for p in new}
    _write_json(receipts_path, receipts)
    return {"round_id": key["round_id"], "ledger": str(ledger.resolve()), "records": added,
            "unanswered_phrases": [p for p in key["phrases"] if p not in answers and p not in earlier],
            "assessment_scope": "Experiment preferences only; not delivery evidence and not an approval"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path, help="Round config; with --reveal the round folder; "
                                                "with --delivery-evidence a listening ledger")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output-dir", type=Path, help="Build the round in this new folder")
    mode.add_argument("--reveal", type=Path, metavar="RESPONSES", help="Record the answers saved by listen.html")
    mode.add_argument("--delivery-evidence", type=Path, metavar="NEW_FILE",
                      help="Write only the ledger's delivery records, for review_delivery.py --evidence")
    parser.add_argument("--reviewer", help="With --reveal: who listened (never assumed)")
    parser.add_argument("--source", help="With --reveal: where the answers came from, e.g. a chat message and date")
    parser.add_argument("--ledger", type=Path,
                        help=f"With --reveal: ledger to append to (default: {LEDGER_NAME} in the round folder)")
    args = parser.parse_args()
    if args.reveal is None and (args.reviewer, args.source, args.ledger) != (None, None, None):
        parser.error("--reviewer, --source and --ledger belong to --reveal")
    if args.reveal is not None and args.reviewer is None:
        parser.error("--reveal needs --reviewer: the person who listened")
    try:
        if args.output_dir is not None:
            result = build_round(args.path, args.output_dir)
        elif args.reveal is not None:
            result = reveal(args.path, args.reveal, args.reviewer, args.source, args.ledger)
        else:
            evidence, excluded = delivery_evidence(load_ledger(args.path)[1])
            if args.delivery_evidence.exists():
                raise FileExistsError(f"{args.delivery_evidence} exists; name a new file")
            _write_json(args.delivery_evidence, evidence)
            result = {"evidence": str(args.delivery_evidence.resolve()), "delivery_records": len(evidence),
                      "left_out_by_scope": excluded}
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
