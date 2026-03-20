#!/usr/bin/env python3
"""Generate a video from a text prompt."""

import asyncio

from xai_imagine.generator import GrokGenerator


async def main() -> None:
    async with GrokGenerator() as g:
        video = await g.generate_video(
            prompt="A timelapse of blooming flowers in a meadow",
            aspect_ratio="16:9",
        )
    print(f"Video saved: {video.local_path}")


if __name__ == "__main__":
    asyncio.run(main())
