import asyncio
import logging
from pathlib import Path

import xai_sdk

from xai_imagine.config import settings
from xai_imagine.models import (
    GeneratedImage,
    GeneratedVideo,
    ImageEditRequest,
    ImageGenerationRequest,
    VideoGenerationRequest,
)
from xai_imagine.file_handler import enforce_mp4_extension
from xai_imagine.services.batch import BatchService
from xai_imagine.services.image import ImageService
from xai_imagine.services.video import VideoService

_log = logging.getLogger(__name__)

_ANCHOR_PROMPT_PREFIX = (
    "The first frame of this video is a visual anchor from the preceding scene. "
    "Begin your edit by matching its visual style and color, then apply this edit: "
)


class GrokGenerator:
    """Public facade that owns the client lifecycle."""

    def __init__(self, api_key: str | None = None) -> None:
        self._api_key = api_key
        self._sdk_client: xai_sdk.Client | None = None
        self._image_service: ImageService | None = None
        self._video_service: VideoService | None = None
        self._batch_service: BatchService = BatchService()

    async def __aenter__(self) -> "GrokGenerator":
        self._sdk_client = xai_sdk.Client(api_key=self._api_key or settings.xai_api_key)
        self._image_service = ImageService(self._sdk_client)
        self._video_service = VideoService(self._sdk_client)
        return self

    async def __aexit__(self, *args: object) -> None:
        pass

    # ── helpers ──────────────────────────────────────────────────────────────

    def _images(self) -> ImageService:
        if self._image_service is None:
            raise RuntimeError("Use GrokGenerator as an async context manager")
        return self._image_service

    def _videos(self) -> VideoService:
        if self._video_service is None:
            raise RuntimeError("Use GrokGenerator as an async context manager")
        return self._video_service

    # ── public API ───────────────────────────────────────────────────────────

    async def generate_image(
        self,
        prompt: str,
        n: int = 1,
        model: str | None = None,
    ) -> list[GeneratedImage]:
        request = ImageGenerationRequest(
            prompt=prompt,
            model=model or settings.default_model_image,
            n=n,
        )
        return await self._images().generate(request)

    async def edit_image(
        self,
        prompt: str,
        image_path: Path,
        n: int = 1,
    ) -> list[GeneratedImage]:
        request = ImageEditRequest(
            prompt=prompt,
            image_path=image_path,
            n=n,
        )
        return await self._images().edit(request)

    async def generate_video(
        self,
        prompt: str,
        resolution: str | None = None,
        aspect_ratio: str | None = None,
    ) -> GeneratedVideo:
        request = VideoGenerationRequest(
            prompt=prompt,
            resolution=resolution,
            aspect_ratio=aspect_ratio,
        )
        return await self._videos().generate(request)

    async def image_to_video(self, prompt: str, image_path: Path) -> GeneratedVideo:
        return await self._videos().generate_from_image(prompt, image_path)

    async def edit_video(self, prompt: str, video_path: Path, video_url: str | None = None) -> GeneratedVideo:
        return await self._videos().edit(prompt, video_path, video_url=video_url)

    async def batch_edit_videos(
        self,
        source: str | Path,
        prompts: list[str],
        use_original_audio: bool | None = None,
        beat_aligned: bool | None = None,
    ) -> list[GeneratedVideo]:
        """Apply each prompt to the same source video, concurrently.

        Local files longer than ``max_video_chunk_duration`` are automatically split
        into chunks. Each prompt's chunks are edited concurrently and stitched into a
        single output video, so the return list still has one entry per prompt.
        URL sources are passed through without duration checking.

        *use_original_audio* and *beat_aligned* behave as in ``chunk_edit_video``.
        """
        import tempfile

        from xai_imagine.video_utils import (
            beat_aligned_split_video,
            inject_anchor_frames,
            mux_audio,
            split_video,
            stitch_videos,
            trim_clip_start,
        )

        orig_audio = use_original_audio if use_original_audio is not None else settings.use_original_audio
        do_beat = beat_aligned if beat_aligned is not None else settings.beat_aligned_split
        crossfade = 0.0 if orig_audio else settings.video_crossfade_duration

        source_path = Path(source)
        if source_path.exists():
            safe = enforce_mp4_extension(source_path)

            with tempfile.TemporaryDirectory() as _tmp:
                tmp_dir = Path(_tmp)
                _split = beat_aligned_split_video if do_beat else split_video
                chunk_paths = _split(safe, settings.max_video_chunk_duration, tmp_dir=tmp_dir, strip_audio=orig_audio)

                if len(chunk_paths) > 1:
                    # Long video: inject anchors, run (N prompts × K chunks) edits, trim, stitch.
                    # asyncio.gather preserves submission order, so results[i*K:(i+1)*K] maps
                    # exactly to prompt i's chunks.
                    anchor_durations = inject_anchor_frames(chunk_paths)
                    K = len(chunk_paths)
                    _log.info(
                        "batch_edit_videos: %d prompts × %d chunks = %d edits",
                        len(prompts), K, len(prompts) * K,
                    )
                    coros = [
                        self._videos().edit(
                            p if j == 0 else _ANCHOR_PROMPT_PREFIX + p,
                            chunk_paths[j],
                        )
                        for p in prompts
                        for j in range(K)
                    ]
                    all_results = await self._batch_service.run_concurrent(coros)

                    settings.output_dir.mkdir(parents=True, exist_ok=True)
                    stitched: list[GeneratedVideo] = []
                    for i, _p in enumerate(prompts):
                        prompt_results = all_results[i * K : (i + 1) * K]
                        final_paths: list[Path] = []
                        for j, result in enumerate(prompt_results):
                            if result.local_path is None:
                                continue
                            if anchor_durations[j] > 0:
                                trimmed = trim_clip_start(
                                    result.local_path,
                                    anchor_durations[j],
                                    tmp_dir / f"p{i}_trimmed_{j:03d}.mp4",
                                )
                                final_paths.append(trimmed)
                            else:
                                final_paths.append(result.local_path)
                        out = settings.output_dir / f"{safe.stem}_prompt{i}_stitched.mp4"
                        if orig_audio:
                            silent_out = tmp_dir / f"{safe.stem}_prompt{i}_silent.mp4"
                            stitch_videos(final_paths, silent_out, crossfade_duration=0.0)
                            mux_audio(silent_out, safe, out)
                            stitched.append(GeneratedVideo(local_path=out))
                        else:
                            stitched.append(GeneratedVideo(
                                local_path=stitch_videos(final_paths, out, crossfade_duration=crossfade)
                            ))

                    if settings.keep_intermediates:
                        for r in all_results:
                            if r.local_path:
                                _log.info("batch_edit_videos: keeping intermediate %s", r.local_path)
                    else:
                        for r in all_results:
                            if r.local_path and r.local_path.exists():
                                r.local_path.unlink()

                    return stitched

            # Short video: upload once, fan out all prompts, delete once.
            _log.info("batch_edit_videos: %d prompts on short video %s", len(prompts), safe.name)
            async with self._videos()._prepared_url(safe) as video_url:
                coros = [self._videos().edit_from_url(p, video_url) for p in prompts]
                return await self._batch_service.run_concurrent(coros)

        # URL source: no duration info available, proceed as-is.
        _log.info("batch_edit_videos: %d prompts on URL source", len(prompts))
        video_url = str(source)
        coros = [self._videos().edit_from_url(p, video_url) for p in prompts]
        return await self._batch_service.run_concurrent(coros)

    def _merge_prompts(self, prompts: list[str]) -> str:
        """Merge *prompts* into one coherent video-edit instruction via the xAI chat API."""
        from xai_sdk.chat import system, user

        system_msg = system(
            "You are an expert video editing prompt engineer. "
            "Given a list of video editing instructions, combine them into a single, "
            "clear, and concise prompt optimised for a video generation model. "
            "Output only the combined prompt, with no preamble or explanation."
        )
        numbered = "\n".join(f"{i + 1}. {p}" for i, p in enumerate(prompts))
        user_msg = user(f"Combine these video editing instructions into one prompt:\n{numbered}")

        chat = self._sdk_client.chat.create(settings.default_model_text, messages=[system_msg, user_msg])
        return chat.sample().content

    async def chain_edit_video(self, source: str | Path, prompts: list[str]) -> GeneratedVideo:
        """Merge *prompts* into a single optimised instruction via the xAI chat API, then
        delegate to ``chunk_edit_video`` for a single pass over the source video.

        Multiple prompts incur one text API call to produce the merged prompt, then
        K video API calls (one per chunk). A single prompt skips the merge step entirely.
        URL sources with a merged/single prompt are edited directly without chunking.
        """
        if not prompts:
            raise ValueError("prompts must not be empty")

        if len(prompts) == 1:
            merged = prompts[0]
        else:
            _log.debug("chain_edit_video: merging %d prompts via chat API", len(prompts))
            merged = await asyncio.to_thread(lambda: self._merge_prompts(prompts))

        source_path = Path(source)
        if source_path.exists():
            return await self.chunk_edit_video(source_path, merged)

        return await self._videos().edit_from_url(merged, str(source))

    async def chunk_edit_video(
        self,
        video_path: Path,
        prompt: str,
        max_chunk_duration: float | None = None,
        use_original_audio: bool | None = None,
        beat_aligned: bool | None = None,
    ) -> GeneratedVideo:
        """Edit *video_path* with *prompt*, auto-splitting if it exceeds the duration limit.

        Videos within the limit are edited directly (no split/stitch overhead).
        Long videos are split into chunks, all chunks edited concurrently, then stitched.
        Intermediate per-chunk edited files are deleted after stitching.

        When *use_original_audio* is ``True`` (or ``USE_ORIGINAL_AUDIO=true`` in settings):
        - Audio is stripped from chunks before sending to the API, reducing payload size.
        - The original audio track is remuxed onto the stitched output in post-processing.
        - Crossfade is disabled (hard cuts) so the audio timeline stays intact.

        Set *beat_aligned* (or ``BEAT_ALIGNED_SPLIT=true``) to snap chunk boundaries to
        the nearest audio onset, making seams less perceptible even with hard cuts.
        """
        import tempfile

        from xai_imagine.video_utils import (
            beat_aligned_split_video,
            inject_anchor_frames,
            mux_audio,
            split_video,
            stitch_videos,
            trim_clip_start,
        )

        max_dur = max_chunk_duration if max_chunk_duration is not None else settings.max_video_chunk_duration
        orig_audio = use_original_audio if use_original_audio is not None else settings.use_original_audio
        do_beat = beat_aligned if beat_aligned is not None else settings.beat_aligned_split
        crossfade = 0.0 if orig_audio else settings.video_crossfade_duration

        with tempfile.TemporaryDirectory() as _tmp:
            tmp_dir = Path(_tmp)
            _split = beat_aligned_split_video if do_beat else split_video
            chunk_paths = _split(video_path, max_dur, tmp_dir=tmp_dir, strip_audio=orig_audio)

            if len(chunk_paths) == 1:
                return await self._videos().edit(prompt, chunk_paths[0])

            # 1. Inject anchor frames; get per-chunk anchor durations
            anchor_durations = inject_anchor_frames(chunk_paths)
            _log.info("chunk_edit_video: editing %d chunks for %s", len(chunk_paths), video_path.name)

            # 2. Build per-chunk prompts (chunks > 0 get the anchor prefix)
            chunk_prompts = [
                prompt if i == 0 else _ANCHOR_PROMPT_PREFIX + prompt
                for i in range(len(chunk_paths))
            ]

            # 3. Edit all chunks concurrently
            # asyncio.gather preserves submission order, so edited_results[i] maps to chunk_paths[i].
            coros = [self._videos().edit(p, c) for p, c in zip(chunk_prompts, chunk_paths)]
            edited_results: list[GeneratedVideo] = await self._batch_service.run_concurrent(coros)

            # 4. Trim injected anchor frames; anchor_durations[i] is the exact frame duration
            final_paths: list[Path] = []
            for i, result in enumerate(edited_results):
                if result.local_path is None:
                    continue
                if anchor_durations[i] > 0:
                    trimmed = trim_clip_start(
                        result.local_path,
                        anchor_durations[i],
                        tmp_dir / f"trimmed_{i:03d}.mp4",
                    )
                    final_paths.append(trimmed)
                else:
                    final_paths.append(result.local_path)

            # 5. Stitch (and optionally remux original audio)
            settings.output_dir.mkdir(parents=True, exist_ok=True)
            base_stem = video_path.stem.removesuffix("_stitched")
            out = settings.output_dir / f"{base_stem}_stitched.mp4"
            if orig_audio:
                silent_out = tmp_dir / f"{base_stem}_silent.mp4"
                stitch_videos(final_paths, silent_out, crossfade_duration=0.0)
                mux_audio(silent_out, video_path, out)
                stitched = out
            else:
                stitched = stitch_videos(final_paths, out, crossfade_duration=crossfade)
            _log.info("chunk_edit_video: stitched → %s", stitched)

            # 6. Clean up intermediate edited files from output_dir
            if settings.keep_intermediates:
                for r in edited_results:
                    if r.local_path:
                        _log.info("chunk_edit_video: keeping intermediate %s", r.local_path)
            else:
                for r in edited_results:
                    if r.local_path and r.local_path.exists():
                        r.local_path.unlink()

        return GeneratedVideo(local_path=stitched)

    async def batch_generate_images(
        self,
        prompts: list[str],
        n_per_prompt: int = 1,
    ) -> list[list[GeneratedImage]]:
        coros = [self.generate_image(p, n=n_per_prompt) for p in prompts]
        return await self._batch_service.run_concurrent(coros)

    # ── sync entry point ─────────────────────────────────────────────────────

    @staticmethod
    def run(coro: object) -> object:
        return asyncio.run(coro)  # type: ignore[arg-type]
