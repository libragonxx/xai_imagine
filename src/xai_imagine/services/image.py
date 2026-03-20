import asyncio
import logging
from pathlib import Path

import xai_sdk

from xai_imagine.config import settings
from xai_imagine.file_handler import download_url_async, file_to_base64, save_output
from xai_imagine.models import GeneratedImage, ImageEditRequest, ImageGenerationRequest

_log = logging.getLogger(__name__)


class ImageService:
    def __init__(self, client: xai_sdk.Client) -> None:
        self._client = client

    async def generate(self, request: ImageGenerationRequest) -> list[GeneratedImage]:
        _log.debug("Generating %d image(s): model=%s prompt=%r", request.n, request.model, request.prompt[:80])
        responses = await asyncio.to_thread(
            lambda: self._client.image.sample_batch(
                request.prompt,
                request.model,
                request.n,
                image_format="url",
            )
        )
        return await self._materialize(responses)

    async def edit(self, request: ImageEditRequest) -> list[GeneratedImage]:
        _log.debug("Editing image %s: model=%s prompt=%r", request.image_path.name, request.model, request.prompt[:80])
        b64 = file_to_base64(Path(request.image_path))
        image_url = f"data:image/png;base64,{b64}"
        responses = await asyncio.to_thread(
            lambda: self._client.image.sample_batch(
                request.prompt,
                request.model,
                request.n,
                image_url=image_url,
                image_format="url",
            )
        )
        return await self._materialize(responses)

    async def _materialize(self, responses: list) -> list[GeneratedImage]:
        """Download each URL result immediately so temporary URLs don't expire."""
        materialized: list[GeneratedImage] = []
        for i, resp in enumerate(responses):
            url = resp.url
            data = await download_url_async(url)
            local = save_output(data, f"image_{i}.png")
            _log.info("Image saved → %s", local)
            materialized.append(GeneratedImage(url=url, local_path=local))
        return materialized
