# grok

Async Python wrapper for the [xAI](https://x.ai) image and video generation API.

> **Unofficial community project.** Not affiliated with or endorsed by xAI.
> API calls consume credits — review [xAI pricing](https://x.ai/api) before running batch operations.

## Features

- **Image generation** — single prompt or concurrent multi-prompt batches
- **Image editing** — prompt-guided edits on existing images
- **Video generation** — text-to-video and image-to-video
- **Video editing** — edit via local `.mp4` or remote URL; concurrent multi-prompt batching
- **Long video support** — automatic split → parallel edit → stitch for videos exceeding the API's input limit
  - Crossfade or hard-cut stitching with audio fade to prevent overlap distortion
  - Beat-aligned splitting: seams placed at audio transients for perceptually inaudible cuts
  - Original-audio mode: strips audio from chunks before upload (reduces payload size), remuxes original track post-stitch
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

For beat-aligned splitting (requires `librosa`):

```bash
make install-beat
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
| `USE_ORIGINAL_AUDIO` | `false` | Strip chunk audio before upload; remux original track post-stitch |
| `BEAT_ALIGNED_SPLIT` | `false` | Snap chunk boundaries to nearest audio onset |
| `KEEP_INTERMEDIATES` | `false` | Keep per-chunk edited files after stitching |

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

#### Beat-aligned splitting

Place chunk boundaries at audio transients so seams fall where the ear is already processing a sudden change, making cuts perceptually inaudible even without crossfade:

```python
async with GrokGenerator() as g:
    video = await g.chunk_edit_video(
        video_path=Path("output/long_clip.mp4"),
        prompt="Add dramatic lighting",
        beat_aligned=True,          # snap cuts to nearest onset
    )
```

Requires `librosa` (`make install-beat`). Enable globally with `BEAT_ALIGNED_SPLIT=true` in `.env`.

#### Original audio mode

Strip audio from chunks before API upload (reduces payload size), stitch with hard cuts, then remux the original audio track:

```python
async with GrokGenerator() as g:
    video = await g.chunk_edit_video(
        video_path=Path("output/long_clip.mp4"),
        prompt="Add dramatic lighting",
        use_original_audio=True,    # preserve original soundtrack
    )
```

This forces `crossfade=0.0` so the audio timeline stays intact. Enable globally with `USE_ORIGINAL_AUDIO=true` in `.env`.

Both options can be combined:

```python
video = await g.chunk_edit_video(
    video_path=...,
    prompt=...,
    use_original_audio=True,
    beat_aligned=True,
)
```

The same `use_original_audio` and `beat_aligned` parameters are available on `batch_edit_videos()`.

## Make targets

```
make install              # install package + dev deps
make install-beat         # install librosa for beat-aligned splitting
make install-file-manager # install FastAPI/uvicorn extras
make generate-image       # run scripts/generate_image.py
make edit-image           # run scripts/edit_image.py
make batch                # run n-variations batch
make concurrent           # run concurrent multi-prompt batch
make generate-video       # run scripts/generate_video.py
make image-to-video       # run scripts/image_to_video.py
make edit-video           # run concurrent video edit
make chain-edit-video     # sequential chain edit → single output
make chunk-edit-video     # split-edit-stitch long video → single stitched output
make file-manager         # start file manager UI at http://localhost:8000
make test                 # run all unit tests (no API calls)
make test-cov             # run tests with coverage report
make test-stitch [ARGS="…"] # offline split/stitch test — no API calls
make clean                # remove output/, caches, build artifacts
```

### Offline split/stitch testing

`make test-stitch` runs the full split → stitch pipeline against a local file without making any API calls. Useful for tuning chunk duration, crossfade, and beat-alignment settings.

```bash
# Default: naive split, no crossfade + crossfade variants
make test-stitch

# Custom source and chunk size
make test-stitch ARGS="input/my_clip.mp4 --chunk-duration 10"

# All variants: naive, beat-aligned, original-audio
make test-stitch ARGS="--beat --original-audio"

# Tune beat-alignment tolerance window
make test-stitch ARGS="--beat --tolerance 2.0"
```

Output files are written to `output/stitch_test_*.mp4`:

| File | Description |
|---|---|
| `stitch_test_naive_no_crossfade.mp4` | Hard cuts at exact boundaries |
| `stitch_test_naive_crossfade.mp4` | Crossfade at exact boundaries |
| `stitch_test_naive_original_audio.mp4` | Hard cuts + original audio remuxed (recommended) |
| `stitch_test_beat_no_crossfade.mp4` | Beat-aligned cuts, no crossfade |
| `stitch_test_beat_crossfade.mp4` | Beat-aligned cuts + crossfade |
| `stitch_test_beat_original_audio.mp4` | Beat-aligned cuts + original audio |

## Architecture

```
src/xai_imagine/
├── config.py          # pydantic-settings, reads .env
├── file_handler.py    # base64, .mp4 enforcement, download, save
├── models.py          # Pydantic request/response models
├── video_utils.py     # split / beat-aligned-split / inject-anchor / trim / mux / stitch (MoviePy + ffmpeg)
├── generator.py       # public facade — owns the SDK client lifecycle
└── services/
    ├── image.py       # generate + edit
    ├── video.py       # generate / edit / large-file upload via Files API
    └── batch.py       # semaphore-bounded asyncio.gather
```

`GrokGenerator` is the only public entry point. It manages the `xai_sdk.Client` lifetime as an async context manager and delegates to three services. Services never construct clients directly — they receive one via injection, which keeps unit testing straightforward.

The xAI SDK uses gRPC under the hood with a 4 MiB message cap. `VideoService` handles this transparently: small files are base64-inlined; larger files are uploaded via the xAI Files REST API, used, then deleted automatically.

## Known limitations

- **Crossfade alignment** — when stitching chunks edited with injected anchor frames, the crossfade window can drift slightly because the model may blend the anchor into the first few output frames. See the TODO in `video_utils.stitch_videos`. Use `use_original_audio=True` (hard cuts) to avoid this entirely.
- **No retry logic** — transient API errors propagate immediately; add retries at the call site if needed.
- All SDK calls are synchronous (gRPC), wrapped in `asyncio.to_thread()`.

## Testing

```bash
make test
```

Unit tests use `unittest.mock` — no real API calls are made.

```bash
# Offline pipeline test (no API calls, uses a local video file)
make test-stitch ARGS="input/my_clip.mp4"
```

## API limits

- Images: 1–10 per request (`n` parameter)
- Video upload: `.mp4` only, max ~50 MB; inputs longer than `MAX_VIDEO_CHUNK_DURATION` are split automatically
- Response URLs are temporary — files are downloaded immediately before returning

## License

MIT — see [LICENSE](LICENSE).
