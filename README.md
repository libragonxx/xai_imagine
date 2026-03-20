# grok

Async Python wrapper for the [xAI](https://x.ai) image and video generation API.

> **Unofficial community project.** Not affiliated with or endorsed by xAI.
> API calls consume credits — review [xAI pricing](https://x.ai/api) before running batch operations.

## Features

- **Image generation** — single prompt or concurrent multi-prompt batches
- **Image editing** — prompt-guided edits on existing images
- **Video generation** — text-to-video and image-to-video
- **Video editing** — edit via local `.mp4` or remote URL; concurrent multi-prompt batching
- **Long video support** — automatic split → parallel edit → crossfade stitch for videos exceeding the API's input limit
- **File manager UI** — local FastAPI + browser UI for browsing, uploading, and deleting files in your xAI Files store
- Semaphore-bounded concurrency with configurable limit
- Automatic output download to `output/` before temporary URLs expire

## Requirements

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- An [xAI API key](https://console.x.ai)

## Setup

```bash
git clone <repo>
cd grok

# Create venv and install
uv venv .grok
make install

# Configure
cp .env.example .env
# Edit .env and set XAI_API_KEY=your_key_here
```

## Configuration

All settings are read from `.env` (or environment variables):

| Variable | Default | Description |
|---|---|---|
| `XAI_API_KEY` | *(required)* | xAI API key |
| `OUTPUT_DIR` | `output` | Directory for saved files |
| `DEFAULT_MODEL_IMAGE` | `grok-imagine-image` | Image model |
| `DEFAULT_MODEL_VIDEO` | `grok-imagine-video` | Video model |
| `DEFAULT_MODEL_TEXT` | `grok-3` | Text model (used for prompt merging) |
| `DEFAULT_RESOLUTION` | `1k` | Video resolution |
| `DEFAULT_ASPECT_RATIO` | `1:1` | Video aspect ratio |
| `MAX_CONCURRENT_REQUESTS` | `5` | Semaphore limit for batch calls |
| `MAX_VIDEO_CHUNK_DURATION` | `8.0` | Max seconds per video chunk before splitting |
| `VIDEO_CROSSFADE_DURATION` | `0.5` | Crossfade overlap in seconds when stitching chunks |

## Usage

### Single image

```python
import asyncio
from grok import GrokGenerator

async def main():
    async with GrokGenerator() as g:
        images = await g.generate_image("A photorealistic sunset over the ocean", n=1)
    print(images[0].local_path)

asyncio.run(main())
```

### Batch images (concurrent, one prompt each)

```python
async with GrokGenerator() as g:
    results = await g.batch_generate_images(
        ["A forest at dawn", "A neon cityscape", "A desert storm"],
        n_per_prompt=1,
    )
```

### Edit an image

```python
from pathlib import Path

async with GrokGenerator() as g:
    images = await g.edit_image(
        prompt="Add a dramatic stormy sky",
        image_path=Path("output/image_0.png"),
    )
```

### Generate a video

```python
async with GrokGenerator() as g:
    video = await g.generate_video(
        prompt="A timelapse of blooming flowers",
        resolution="1k",
        aspect_ratio="16:9",
    )
print(video.local_path)
```

### Image to video

```python
async with GrokGenerator() as g:
    video = await g.image_to_video(
        prompt="The scene slowly comes to life",
        image_path=Path("output/image_0.png"),
    )
```

### Edit a video (concurrent, multiple prompts)

```python
SOURCE = "https://data.x.ai/docs/video-generation/portrait-wave.mp4"

async with GrokGenerator() as g:
    results = await g.batch_edit_videos(
        source=SOURCE,
        prompts=[
            "Give the woman a silver necklace",
            "Change the outfit color to red",
            "Give the woman a wide-brimmed black hat",
        ],
    )

for video in results:
    print(video.local_path)
```

To edit a local file instead:

```python
async with GrokGenerator() as g:
    video = await g.edit_video(
        prompt="Add cinematic color grading",
        video_path=Path("output/clip.mp4"),
    )
```

### Chain edits (multiple prompts merged into one pass)

```python
async with GrokGenerator() as g:
    video = await g.chain_edit_video(
        source=Path("output/clip.mp4"),
        prompts=["Add rain", "Make it cinematic", "Desaturate the background"],
    )
```

### Long video (auto-split, edit, stitch)

```python
async with GrokGenerator() as g:
    video = await g.chunk_edit_video(
        video_path=Path("output/long_clip.mp4"),
        prompt="Add dramatic lighting",
    )
```

## Make targets

```
make install              # install package + dev deps
make generate-image       # run scripts/generate_image.py
make edit-image           # run scripts/edit_image.py
make batch                # run n-variations batch
make concurrent           # run concurrent multi-prompt batch
make generate-video       # run scripts/generate_video.py
make image-to-video       # run scripts/image_to_video.py
make edit-video           # run concurrent video edit
make chain-edit-video     # sequential chain edit → single output
make install-file-manager # install FastAPI/uvicorn extras
make file-manager         # start file manager UI at http://localhost:8000
make test                 # run all unit tests (no API calls)
make test-cov             # run tests with coverage report
make clean                # remove output/, caches, build artifacts
```

## Architecture

```
src/grok/
├── config.py          # pydantic-settings, reads .env
├── file_handler.py    # base64, .mp4 enforcement, download, save
├── models.py          # Pydantic request/response models
├── video_utils.py     # split / inject-anchor / trim / stitch (MoviePy)
├── generator.py       # public facade — owns the SDK client lifecycle
└── services/
    ├── image.py       # generate + edit
    ├── video.py       # generate / edit / large-file upload via Files API
    └── batch.py       # semaphore-bounded asyncio.gather
```

`GrokGenerator` is the only public entry point. It manages the `xai_sdk.Client` lifetime as an async context manager and delegates to three services. Services never construct clients directly — they receive one via injection, which keeps unit testing straightforward.

The xAI SDK uses gRPC under the hood with a 4 MiB message cap. `VideoService` handles this transparently: small files are base64-inlined; larger files are uploaded via the xAI Files REST API, used, then deleted automatically.

## Known limitations

- **Crossfade alignment** — when stitching chunks that were edited with injected anchor frames, the crossfade window can drift slightly because the model may blend the anchor into the first few output frames. See the TODO in `video_utils.stitch_videos`.
- **No retry logic** — transient API errors propagate immediately; add retries at the call site if needed.
- All SDK calls are synchronous (gRPC), wrapped in `asyncio.to_thread()`.

## Testing

```bash
make test
```

Unit tests use `unittest.mock` — no real API calls are made.

## API limits

- Images: 1–10 per request (`n` parameter)
- Video upload: `.mp4` only, max ~50 MB; inputs longer than `MAX_VIDEO_CHUNK_DURATION` are split automatically
- Response URLs are temporary — files are downloaded immediately before returning

## License

MIT — see [LICENSE](LICENSE).
