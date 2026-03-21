from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    xai_api_key: str
    output_dir: Path = Path("output")
    default_model_image: str = "grok-imagine-image"
    default_model_video: str = "grok-imagine-video"
    default_model_text: str = "grok-3"
    default_resolution: str = "1k"
    default_aspect_ratio: str = "1:1"
    max_concurrent_requests: int = 5
    max_video_chunk_duration: float = 8.0
    video_crossfade_duration: float = 0.5
    keep_intermediates: bool = False
    use_original_audio: bool = False
    beat_aligned_split: bool = False

    @field_validator("max_video_chunk_duration")
    @classmethod
    def _positive_duration(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("max_video_chunk_duration must be positive")
        return v

    @field_validator("max_concurrent_requests")
    @classmethod
    def _positive_concurrency(cls, v: int) -> int:
        if v < 1:
            raise ValueError("max_concurrent_requests must be at least 1")
        return v

    @field_validator("video_crossfade_duration")
    @classmethod
    def _non_negative_crossfade(cls, v: float) -> float:
        if v < 0:
            raise ValueError("video_crossfade_duration must be non-negative")
        return v


settings = Settings()
