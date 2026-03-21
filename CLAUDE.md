# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

The venv is at `.grok/`. Always use `uv` — never bare `pip` or `python`.

```bash
make install          # install package + dev deps into .grok/
make test             # run all tests with -v
make test-cov         # run tests with coverage report

# Run a single test file or test function
uv run --python .grok/bin/python pytest tests/test_video_service.py -v
uv run --python .grok/bin/python pytest tests/test_video_service.py::test_edit_large_file_uploads_and_deletes -v

make edit-video       # live end-to-end test for video editing (batch/parallel)
make chain-edit-video # sequential chain edit → single output
make chunk-edit-video # split-edit-stitch long video → single stitched output

make install-beat          # install librosa for beat-aligned splitting
make test-stitch [ARGS="…"] # offline split/stitch test, no API calls

make install-file-manager  # install FastAPI/uvicorn extras into .grok/
make file-manager          # start file manager UI at http://localhost:8000
```

Linting uses `ruff` (line-length 100, target Python 3.11):
```bash
uv run --python .grok/bin/python ruff check src/ tests/
uv run --python .grok/bin/python ruff format src/ tests/
```

## Architecture

`GrokGenerator` (`src/xai_imagine/generator.py`) is the sole public entry point. It owns the `xai_sdk.Client` lifecycle as an async context manager and delegates to three services:

- **`ImageService`** — image generation and editing via `client.image.sample_batch()`
- **`VideoService`** — video generation, image-to-video, and video editing via `client.video.generate()`
- **`BatchService`** — concurrency primitive; runs coroutines bounded by `settings.max_concurrent_requests` (default 5)

All SDK calls are synchronous (gRPC under the hood), so they are wrapped in `asyncio.to_thread()` throughout the services.

### Video size handling

The gRPC transport has a 4 MiB message cap. `VideoService` handles this transparently:

- **≤ 3 MiB** — file is base64-encoded and sent as a `data:video/mp4;base64,...` URI (`_inline_video_url`)
- **> 3 MiB** — file is uploaded via the xAI Files REST API (`POST https://api.x.ai/v1/files`) using `httpx`, the returned `file_id` is used to construct a URL, and the file is deleted in a `finally` block after the edit completes

`batch_edit_videos()` in `generator.py` follows the same pattern: upload once, fan out all prompts, delete once. `batch_generate_images()` fans out `generate_image()` calls across prompts using the same `BatchService`.

**`chain_edit_video(source, prompts)`** — applies prompts sequentially; each downloaded result feeds the next edit, producing a single final video.

**`chunk_edit_video(video_path, prompt)`** — splits long videos into `max_video_chunk_duration`-second chunks via `xai_imagine.video_utils.split_video()`, edits all chunks concurrently, then stitches them back with `xai_imagine.video_utils.stitch_videos()` (MoviePy). Returns a `GeneratedVideo` whose `local_path` points to the stitched file.

### Models

`xai_imagine.models` contains the Pydantic request/response types used throughout: `ImageGenerationRequest`, `ImageEditRequest`, `GeneratedImage`, `VideoGenerationRequest`, `GeneratedVideo`. These are the boundary between `GrokGenerator`'s public methods and the service layer.

### Config

`xai_imagine.config.settings` is a `pydantic-settings` singleton loaded from `.env`. `XAI_API_KEY` is the only required field. Optional overrides: `OUTPUT_DIR` (default `output/`), `DEFAULT_RESOLUTION` (default `"1k"`), `DEFAULT_ASPECT_RATIO` (default `"1:1"`), `MAX_CONCURRENT_REQUESTS` (default `5`), `MAX_VIDEO_CHUNK_DURATION` (default `8.0` seconds), `VIDEO_CROSSFADE_DURATION` (default `0.5`), `USE_ORIGINAL_AUDIO` (default `false`), `BEAT_ALIGNED_SPLIT` (default `false`), `KEEP_INTERMEDIATES` (default `false`).

### Output

All generated files are downloaded immediately after generation (temporary xAI URLs expire) and saved to `settings.output_dir` via `file_handler.save_output()`.
