import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import xai_sdk

from xai_imagine.config import settings
from xai_imagine.file_handler import download_url_async, enforce_mp4_extension, file_to_base64, save_output
from xai_imagine.models import GeneratedVideo, VideoGenerationRequest

_log = logging.getLogger(__name__)

# gRPC max message size is 4 MiB; base64 expands by ~33%, so cap raw input at 3 MiB.
# Files larger than this are uploaded via the Files REST API instead.
_GRPC_SAFE_BYTES = 3 * 1024 * 1024  # 3 MiB


class VideoService:
    def __init__(self, client: xai_sdk.Client) -> None:
        self._client = client

    async def generate(self, request: VideoGenerationRequest) -> GeneratedVideo:
        _log.debug("Generating video: model=%s prompt=%r", request.model, request.prompt[:80])
        response = await asyncio.to_thread(
            lambda: self._client.video.generate(
                request.prompt,
                request.model,
                image_url=request.image_url,
                video_url=request.video_url,
                aspect_ratio=request.aspect_ratio,
                resolution=request.resolution,
            )
        )
        url = response.url
        data = await download_url_async(url)
        local = save_output(data, _video_filename(url))
        _log.info("Video saved → %s", local)
        return GeneratedVideo(url=url, local_path=local)

    async def generate_from_image(self, prompt: str, image_path: Path) -> GeneratedVideo:
        b64 = file_to_base64(image_path)
        image_url = f"data:image/png;base64,{b64}"
        request = VideoGenerationRequest(
            prompt=prompt,
            model=settings.default_model_video,
            image_url=image_url,
        )
        return await self.generate(request)

    async def edit(self, prompt: str, video_path: Path, video_url: str | None = None) -> GeneratedVideo:
        if video_url is not None:
            return await self.edit_from_url(prompt, video_url)
        async with self._prepared_url(video_path) as url:
            return await self.edit_from_url(prompt, url)

    async def edit_from_url(self, prompt: str, video_url: str) -> GeneratedVideo:
        request = VideoGenerationRequest(
            prompt=prompt,
            model=settings.default_model_video,
            video_url=video_url,
        )
        return await self.generate(request)

    @asynccontextmanager
    async def _prepared_url(self, path: Path) -> AsyncIterator[str]:
        """Yield a usable video URL for *path*, cleaning up any uploaded file on exit.

        Small files (≤ 3 MiB) are base64-inlined; larger files are uploaded via the
        Files REST API and deleted in the finally block regardless of success or failure.
        """
        safe = enforce_mp4_extension(path)
        if safe.stat().st_size <= _GRPC_SAFE_BYTES:
            yield _inline_video_url(safe)
            return

        _log.debug("File %s exceeds inline limit (%d MiB), uploading via Files API", path.name, _GRPC_SAFE_BYTES // (1024 * 1024))
        url, file_id = await self._upload_and_get_url(safe)
        try:
            yield url
        finally:
            if file_id:
                _log.debug("Deleting uploaded file %s", file_id)
                await asyncio.to_thread(lambda: self._client.files.delete(file_id))

    async def _upload_and_get_url(self, path: Path) -> tuple[str, str | None]:
        """Upload a local video file via the Files REST API and return (video_url, file_id).

        Uses the REST endpoint (not gRPC) so the full JSON response can be inspected
        for any URL fields the proto does not expose. file_id is returned so the
        caller can delete the file after use.
        """
        async with httpx.AsyncClient() as http:
            with path.open("rb") as fh:
                response = await http.post(
                    "https://api.x.ai/v1/files",
                    headers={"Authorization": f"Bearer {settings.xai_api_key}"},
                    files={"file": (path.name, fh, "video/mp4")},
                    data={"purpose": "assistants"},
                )
            response.raise_for_status()
        body = response.json()
        file_id = body["id"]
        _log.debug("Uploaded %s → file_id=%s", path.name, file_id)
        # Check for any public URL field the REST response provides
        url = body.get("url") or body.get("download_url") or body.get("content_url")
        if url:
            return url, file_id
        # Fall back to the standard content endpoint — will fail if not publicly accessible
        return f"https://api.x.ai/v1/files/{file_id}/content", file_id


def _inline_video_url(path: Path) -> str:
    """Encode a local video file as a base64 data URI (no size check — caller must guard)."""
    b64 = file_to_base64(path)
    return f"data:video/mp4;base64,{b64}"


def _video_filename(url: str) -> str:
    """Derive a filename from the URL, always with .mp4 extension."""
    name = url.rstrip("/").rsplit("/", 1)[-1].split("?")[0]
    if not name or "." not in name:
        name = "video.mp4"
    if not name.lower().endswith(".mp4"):
        name = name.rsplit(".", 1)[0] + ".mp4"
    return name
