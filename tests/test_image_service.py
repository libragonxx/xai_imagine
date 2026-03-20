import pytest
from pathlib import Path
from unittest.mock import MagicMock, AsyncMock, patch

from xai_imagine.models import ImageGenerationRequest, ImageEditRequest
from xai_imagine.services.image import ImageService


FAKE_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 50
IMAGE_URL = "https://example.com/img.png"


@pytest.fixture
def mock_sdk(tmp_path, monkeypatch):
    import xai_imagine.file_handler as fh_mod
    monkeypatch.setattr(fh_mod.settings, "output_dir", tmp_path)
    client = MagicMock()
    client.image.sample_batch.return_value = [MagicMock(url=IMAGE_URL)]
    return client


@pytest.mark.asyncio
async def test_generate_image(mock_sdk):
    with patch("xai_imagine.services.image.download_url_async", new=AsyncMock(return_value=FAKE_PNG)):
        svc = ImageService(mock_sdk)
        req = ImageGenerationRequest(prompt="test prompt", n=1)
        results = await svc.generate(req)

    assert len(results) == 1
    assert results[0].url == IMAGE_URL
    assert results[0].local_path is not None
    mock_sdk.image.sample_batch.assert_called_once_with(
        "test prompt", req.model, 1, image_format="url"
    )


@pytest.mark.asyncio
async def test_generate_image_batch(mock_sdk):
    mock_sdk.image.sample_batch.return_value = [
        MagicMock(url=f"https://example.com/img{i}.png") for i in range(3)
    ]
    with patch("xai_imagine.services.image.download_url_async", new=AsyncMock(return_value=FAKE_PNG)):
        svc = ImageService(mock_sdk)
        req = ImageGenerationRequest(prompt="batch test", n=3)
        results = await svc.generate(req)

    assert len(results) == 3
    mock_sdk.image.sample_batch.assert_called_once_with(
        "batch test", req.model, 3, image_format="url"
    )


@pytest.mark.asyncio
async def test_edit_image(mock_sdk, sample_png):
    with patch("xai_imagine.services.image.download_url_async", new=AsyncMock(return_value=FAKE_PNG)):
        svc = ImageService(mock_sdk)
        req = ImageEditRequest(prompt="make it blue", image_path=sample_png, n=1)
        results = await svc.edit(req)

    assert len(results) == 1
    assert results[0].local_path is not None
    call_kwargs = mock_sdk.image.sample_batch.call_args[1]
    assert call_kwargs["image_url"].startswith("data:image/png;base64,")
    assert call_kwargs["image_format"] == "url"
