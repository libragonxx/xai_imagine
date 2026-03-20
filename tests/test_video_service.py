import pytest
from unittest.mock import MagicMock, AsyncMock, patch

import httpx

from xai_imagine.services.video import VideoService, _GRPC_SAFE_BYTES
from xai_imagine.models import VideoGenerationRequest


FAKE_MP4 = b"\x00" * 200
VIDEO_URL = "https://example.com/video.mp4"


@pytest.fixture
def mock_sdk(tmp_path, monkeypatch):
    import xai_imagine.file_handler as fh_mod
    monkeypatch.setattr(fh_mod.settings, "output_dir", tmp_path)
    client = MagicMock()
    client.video.generate.return_value = MagicMock(url=VIDEO_URL)
    return client


@pytest.mark.asyncio
async def test_generate_video(mock_sdk):
    with patch("xai_imagine.services.video.download_url_async", new=AsyncMock(return_value=FAKE_MP4)):
        svc = VideoService(mock_sdk)
        req = VideoGenerationRequest(prompt="test video")
        result = await svc.generate(req)

    assert result.url == VIDEO_URL
    assert result.local_path is not None
    mock_sdk.video.generate.assert_called_once_with(
        "test video",
        req.model,
        image_url=None,
        video_url=None,
        aspect_ratio=None,
        resolution=None,
    )


@pytest.mark.asyncio
async def test_edit_from_url(mock_sdk):
    with patch("xai_imagine.services.video.download_url_async", new=AsyncMock(return_value=FAKE_MP4)):
        svc = VideoService(mock_sdk)
        result = await svc.edit_from_url("Add a hat", "https://example.com/source.mp4")

    assert result.url == VIDEO_URL
    assert result.local_path is not None
    call_kwargs = mock_sdk.video.generate.call_args[1]
    assert call_kwargs["video_url"] == "https://example.com/source.mp4"
    assert call_kwargs["image_url"] is None


@pytest.mark.asyncio
async def test_edit_from_local_file(mock_sdk, sample_mp4):
    with patch("xai_imagine.services.video.download_url_async", new=AsyncMock(return_value=FAKE_MP4)):
        svc = VideoService(mock_sdk)
        result = await svc.edit("Make it dramatic", sample_mp4)

    assert result.url == VIDEO_URL
    call_kwargs = mock_sdk.video.generate.call_args[1]
    assert call_kwargs["video_url"].startswith("data:video/mp4;base64,")


@pytest.mark.asyncio
async def test_generate_from_image(mock_sdk, sample_png):
    with patch("xai_imagine.services.video.download_url_async", new=AsyncMock(return_value=FAKE_MP4)):
        svc = VideoService(mock_sdk)
        result = await svc.generate_from_image("Animate this", sample_png)

    assert result.url == VIDEO_URL
    call_kwargs = mock_sdk.video.generate.call_args[1]
    assert call_kwargs["image_url"].startswith("data:image/png;base64,")
    assert call_kwargs["video_url"] is None


@pytest.mark.asyncio
async def test_edit_large_file_uploads_and_deletes(mock_sdk, tmp_path, monkeypatch):
    """Large files (> 3 MiB) are uploaded via the Files REST API and deleted after use."""
    import xai_imagine.file_handler as fh_mod
    monkeypatch.setattr(fh_mod.settings, "output_dir", tmp_path)

    # Create a fake large video file (just over the inline limit)
    large_video = tmp_path / "big.mp4"
    large_video.write_bytes(b"\x00" * (_GRPC_SAFE_BYTES + 1))

    upload_response = MagicMock(spec=httpx.Response)
    upload_response.raise_for_status = MagicMock()
    upload_response.json.return_value = {"id": "file-abc123", "url": "https://cdn.x.ai/file-abc123.mp4"}

    mock_http_client = AsyncMock()
    mock_http_client.__aenter__ = AsyncMock(return_value=mock_http_client)
    mock_http_client.__aexit__ = AsyncMock(return_value=False)
    mock_http_client.post = AsyncMock(return_value=upload_response)

    with (
        patch("xai_imagine.services.video.httpx.AsyncClient", return_value=mock_http_client),
        patch("xai_imagine.services.video.download_url_async", new=AsyncMock(return_value=FAKE_MP4)),
        patch("xai_imagine.services.video.settings") as mock_settings,
    ):
        mock_settings.xai_api_key = "test-key"
        mock_settings.default_model_video = "grok-imagine-video"
        svc = VideoService(mock_sdk)
        result = await svc.edit("Add sparkles", large_video)

    assert result.url == VIDEO_URL
    call_kwargs = mock_sdk.video.generate.call_args[1]
    assert call_kwargs["video_url"] == "https://cdn.x.ai/file-abc123.mp4"
    mock_sdk.files.delete.assert_called_once_with("file-abc123")


@pytest.mark.asyncio
async def test_edit_large_file_fallback_url(mock_sdk, tmp_path, monkeypatch):
    """When REST response has no URL field, falls back to /content endpoint."""
    import xai_imagine.file_handler as fh_mod
    monkeypatch.setattr(fh_mod.settings, "output_dir", tmp_path)

    large_video = tmp_path / "big.mp4"
    large_video.write_bytes(b"\x00" * (_GRPC_SAFE_BYTES + 1))

    upload_response = MagicMock(spec=httpx.Response)
    upload_response.raise_for_status = MagicMock()
    upload_response.json.return_value = {"id": "file-xyz789"}  # no URL fields

    mock_http_client = AsyncMock()
    mock_http_client.__aenter__ = AsyncMock(return_value=mock_http_client)
    mock_http_client.__aexit__ = AsyncMock(return_value=False)
    mock_http_client.post = AsyncMock(return_value=upload_response)

    with (
        patch("xai_imagine.services.video.httpx.AsyncClient", return_value=mock_http_client),
        patch("xai_imagine.services.video.download_url_async", new=AsyncMock(return_value=FAKE_MP4)),
        patch("xai_imagine.services.video.settings") as mock_settings,
    ):
        mock_settings.xai_api_key = "test-key"
        mock_settings.default_model_video = "grok-imagine-video"
        svc = VideoService(mock_sdk)
        result = await svc.edit("Add sparkles", large_video)

    assert result.url == VIDEO_URL
    call_kwargs = mock_sdk.video.generate.call_args[1]
    assert call_kwargs["video_url"] == "https://api.x.ai/v1/files/file-xyz789/content"
    mock_sdk.files.delete.assert_called_once_with("file-xyz789")
