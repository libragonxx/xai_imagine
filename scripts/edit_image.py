#!/usr/bin/env python3
"""Edit an existing image with a text prompt."""

import asyncio
from pathlib import Path

from xai_imagine.generator import GrokGenerator

ROOT = Path(__file__).resolve().parent.parent
IMAGE_PATH = ROOT / "input/cute-cat-pic.jpg"
PROMPT = "Add a dramatic stormy sky to the background"


async def main() -> None:
    if not IMAGE_PATH.exists():
        print(f"No image found at {IMAGE_PATH}. Run generate_image first.")
        return

    async with GrokGenerator() as g:
        images = await g.edit_image(prompt=PROMPT, image_path=IMAGE_PATH)
    for img in images:
        print(f"Edited image saved: {img.local_path}")


if __name__ == "__main__":
    asyncio.run(main())
