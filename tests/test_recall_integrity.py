"""Recall must preserve operations and fail before partial processing."""

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))


def test_recall_hash_ignores_wav_peak_timestamp(tmp_path):
    import struct
    from _recall import content_hash, file_hash
    source = tmp_path / "source.wav"
    sf.write(source, np.ones(48000) * .1, 48000, subtype="FLOAT")
    expected_audio, original_file = content_hash(source), file_hash(source)
    data = bytearray(source.read_bytes())
    offset = 12
    while data[offset:offset + 4] != b"PEAK":
        size = struct.unpack_from("<I", data, offset + 4)[0]
        offset += 8 + size + size % 2
        assert offset < len(data)
    timestamp = struct.unpack_from("<I", data, offset + 12)[0]
    struct.pack_into("<I", data, offset + 12, timestamp + 1)
    source.write_bytes(data)
    assert file_hash(source) != original_file
    assert content_hash(source) == expected_audio
