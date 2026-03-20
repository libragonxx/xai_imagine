from pathlib import Path

from pydantic import BaseModel, Field


# ── Image ────────────────────────────────────────────────────────────────────


class ImageGenerationRequest(BaseModel):
    prompt: str
    model: str = "grok-imagine-image"
    n: int = Field(default=1, ge=1, le=10)
    quality: str | None = None


class ImageEditRequest(BaseModel):
    prompt: str
    image_path: Path
    model: str = "grok-imagine-image"
    n: int = Field(default=1, ge=1, le=10)


class GeneratedImage(BaseModel):
    url: str | None = None
    b64_json: str | None = None
    local_path: Path | None = None
    revised_prompt: str | None = None


# ── Video ────────────────────────────────────────────────────────────────────


class VideoGenerationRequest(BaseModel):
    prompt: str
    model: str = "grok-imagine-video"
    resolution: str | None = None     # "480p" or "720p"; None = API default
    aspect_ratio: str | None = None   # "1:1", "16:9", etc.; None = API default
    image_url: str | None = None      # URL for image-to-video
    video_url: str | None = None      # URL for video editing


class GeneratedVideo(BaseModel):
    url: str | None = None
    local_path: Path | None = None
