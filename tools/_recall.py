"""Record file-processing calls without losing resolved arguments or dependencies.

Each processed WAV gets a <output>.operation.json (schema 2) with the complete
call arguments, data dependencies (inputs, presets, plugin binaries) kept
separate from "engine" hashes of the local tool modules loaded when the call
ran, and a hash of the decoded output audio.
"""

import functools
import hashlib
import inspect
import json
import sys
from pathlib import Path


TOOLS_DIR = Path(__file__).resolve().parent
SCHEMA_VERSION = 2

CALLS = {
    "apply_dynamic_eq": ("apply_dynamic_eq",),
    "apply_automation": ("apply_automation",),
    "compare_reference": ("_apply_eq_to_target",),
    "apply_eq": ("apply_eq",),
    "apply_compression": ("apply_compression",),
    "apply_reverb": ("apply_reverb",),
    "apply_saturation": ("apply_saturation",),
    "apply_delay": ("apply_delay",),
    "apply_deesser": ("apply_deesser",),
    "apply_pitch_correct": ("apply_pitch_correct",),
    "apply_exciter": ("apply_exciter",),
    "apply_plugin": ("apply_plugin",),
}

# Plugin bundles are directories on macOS/Linux; they are hashed as a whole.
PLUGIN_BUNDLE_SUFFIXES = {".vst3", ".component", ".vst"}


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bundle_hash(path):
    """Hash every file of a plugin bundle directory by relative path and content."""
    digest = hashlib.sha256()
    root = Path(path)
    for item in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(str(item.relative_to(root)).encode())
        digest.update(file_hash(item).encode())
    return "bundle-sha256:" + digest.hexdigest()


def content_hash(path):
    """Hash audio samples and format without container timestamps or tags."""
    if Path(path).is_dir():
        return bundle_hash(path)
    if Path(path).suffix.lower() not in {".wav", ".wave", ".aif", ".aiff", ".flac", ".ogg"}:
        return file_hash(path)
    import soundfile as sf
    with sf.SoundFile(path) as stream:
        digest = hashlib.sha256(json.dumps({"sample_rate": stream.samplerate,
            "channels": stream.channels, "frames": stream.frames,
            "subtype": stream.subtype}, sort_keys=True).encode())
        for block in stream.blocks(blocksize=65536, dtype="float64", always_2d=True):
            digest.update(block.astype("<f8", copy=False).tobytes())
    return "audio-sha256:" + digest.hexdigest()


def _engine_hashes():
    """Hash local tool modules loaded in this process, including lazy imports.

    Over-inclusive when several tools share one interpreter (tests), exact for
    a single CLI run.
    """
    files = {Path(module.__file__).resolve() for module in list(sys.modules.values())
             if isinstance(getattr(module, "__file__", None), str)}
    return {str(path): file_hash(path) for path in sorted(files)
            if path.parent == TOOLS_DIR and path.suffix == ".py"}


def _is_path_parameter(parameter):
    annotation = parameter.annotation
    return "Path" in (annotation if isinstance(annotation, str) else repr(annotation))


def record_operation(module, resolve=None):
    """Capture complete callable arguments and per-output recall metadata.

    Human-readable report aliases remain available. Operation files are
    attached to individual outputs, so a second EQ cannot erase the first.
    `resolve(arguments)` may replace config or mode-dependent defaults in the
    bound arguments, so the record holds the values actually used.
    """
    def decorate(function):
        if function.__name__ not in CALLS[module]:
            raise ValueError("Unregistered audio operation")
        signature = inspect.signature(function)
        path_parameters = {name for name, parameter in signature.parameters.items()
                           if _is_path_parameter(parameter)}

        @functools.wraps(function)
        def wrapped(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            # Path-annotated parameters given as str are paths too: hash and restore them.
            for key in path_parameters:
                if isinstance(bound.arguments.get(key), str):
                    bound.arguments[key] = Path(bound.arguments[key])
            if resolve is not None:
                resolve(bound.arguments)
            values = dict(bound.arguments)
            path_keys = [k for k, v in values.items() if isinstance(v, Path)]
            for key in path_keys:
                values[key] = str(Path(values[key]).resolve())
            # Validate serializability before processing or writing audio.
            for key, value in values.items():
                try:
                    json.dumps(value, allow_nan=False)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Argument {key!r} of {function.__name__} cannot be "
                                     f"recorded for recall (non-finite or non-JSON value): {exc}") from None
            dependencies = {}
            for key in path_keys:
                if key in ("output_dir", "output_path"):
                    continue
                path = Path(values[key])
                if path.is_file() or (path.is_dir() and path.suffix.lower() in PLUGIN_BUNDLE_SUFFIXES):
                    dependencies[values[key]] = content_hash(values[key])
            # Presets may supply defaults inside the callable.
            preset = values.get("preset") or values.get("preset_name")
            preset_path = TOOLS_DIR / "presets" / f"{preset}.json"
            if preset and preset_path.is_file():
                dependencies[str(preset_path)] = file_hash(preset_path)
            result = function(*bound.args, **bound.kwargs)
            reports = [r for r in (result if isinstance(result, list) else [result])
                       if r and r.get("output")]
            engine = _engine_hashes() if reports else {}
            inputs = [values[k] for k in ("input_path", "file_path", "target_path") if k in values]
            for report in reports:
                output = Path(report["output"]).resolve()
                operation = {
                    "schema_version": SCHEMA_VERSION,
                    "step": "recorded_call",
                    "input": inputs[0] if inputs else None,
                    "output": str(output),
                    "args": {"module": module, "function": function.__name__,
                             "kwargs": values, "path_keys": path_keys},
                    "dependencies": dependencies,
                    "engine": engine,
                    "output_hash": content_hash(output),
                }
                output.with_suffix(".operation.json").write_text(
                    json.dumps(operation, indent=2, allow_nan=False), encoding="utf-8")
            return result
        return wrapped
    return decorate
