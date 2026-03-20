#!/usr/bin/env python3
"""Generate a single image from a text prompt."""

import asyncio

from xai_imagine.generator import GrokGenerator


async def main() -> None:
    async with GrokGenerator() as g:
        images = await g.generate_image(
            prompt="A photorealistic sunset over a calm ocean, ultra-detailed",
            n=1,
        )
    for img in images:
        print(f"Saved: {img.local_path}")


if __name__ == "__main__":
    asyncio.run(main())
