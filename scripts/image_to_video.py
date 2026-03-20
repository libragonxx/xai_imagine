#!/usr/bin/env python3
"""Animate a static image into a short video clip."""

import asyncio
from pathlib import Path

from xai_imagine.generator import GrokGenerator

ROOT = Path(__file__).resolve().parent.parent
IMAGE_PATH = ROOT / "content/cute-cat-pic.jpg"
PROMPT = "The scene slowly comes to life with gentle movement"


async def main() -> None:
    if not IMAGE_PATH.exists():
        print(f"No image found at {IMAGE_PATH}. Run generate_image first.")
        return

    async with GrokGenerator() as g:
        video = await g.image_to_video(prompt=PROMPT, image_path=IMAGE_PATH)
    print(f"Video saved: {video.local_path}")


if __name__ == "__main__":
    asyncio.run(main())
