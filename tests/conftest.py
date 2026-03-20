import pytest
from pathlib import Path
from unittest.mock import MagicMock


@pytest.fixture
def mock_settings(monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "test-key-123")
    monkeypatch.setenv("OUTPUT_DIR", "/tmp/grok_test_output")


@pytest.fixture
def tmp_output_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("xai_imagine.file_handler.settings.output_dir", tmp_path)
    return tmp_path


@pytest.fixture
def sample_png(tmp_path) -> Path:
    p = tmp_path / "sample.png"
    # Minimal 1x1 PNG bytes
    p.write_bytes(
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01"
        b"\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00\x00"
        b"\x00\x0cIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05\x18"
        b"\xd8N\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    return p


@pytest.fixture
def sample_mp4(tmp_path) -> Path:
    p = tmp_path / "sample.mp4"
    p.write_bytes(b"\x00" * 100)  # dummy content
    return p


@pytest.fixture
def mock_sdk_client():
    client = MagicMock()
    client.video.generate.return_value = MagicMock(url="https://example.com/out.mp4")
    client.image.sample_batch.return_value = [MagicMock(url="https://example.com/img.png")]
    return client
