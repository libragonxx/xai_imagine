import base64
from pathlib import Path

import pytest

from xai_imagine.file_handler import enforce_mp4_extension, file_to_base64, save_output


def test_enforce_mp4_already_mp4(tmp_path):
    f = tmp_path / "video.mp4"
    f.write_bytes(b"data")
    result = enforce_mp4_extension(f)
    assert result == f


def test_enforce_mp4_copies_non_mp4(tmp_path):
    f = tmp_path / "video.mov"
    f.write_bytes(b"video-data")
    result = enforce_mp4_extension(f)
    assert result.suffix == ".mp4"
    assert result.read_bytes() == b"video-data"
    assert result != f


def test_file_to_base64(tmp_path):
    f = tmp_path / "data.bin"
    data = b"hello world"
    f.write_bytes(data)
    encoded = file_to_base64(f)
    assert base64.b64decode(encoded) == data


def test_save_output(tmp_path, monkeypatch):
    import xai_imagine.file_handler as fh
    monkeypatch.setattr(fh.settings, "output_dir", tmp_path / "out")
    path = save_output(b"image-data", "test.png")
    assert path.exists()
    assert path.read_bytes() == b"image-data"
    assert path.name == "test.png"
