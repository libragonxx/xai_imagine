#!/usr/bin/env python3
"""Video editing — batch (parallel N prompts) or chain (sequential prompts).

Long videos are automatically split into chunks, edited, and stitched — no
extra flags needed.
"""

import argparse
import asyncio
from pathlib import Path

from xai_imagine.generator import GrokGenerator

ROOT = Path(__file__).resolve().parent.parent

SOURCE = "input/cute-cat.mp4"

PROMPTS = [
    "Stylize this as anime",
    "Give it a darker vibe",
    "Add action effects and props that pop up with hand movements",
    "Ensure footwork and hand motions remain consistsent",
    "Stylized background remains consistent with the original"
]


async def run_batch(source: str | Path) -> None:
    async with GrokGenerator() as g:
        results = await g.batch_edit_videos(source, PROMPTS)
    for prompt, video in zip(PROMPTS, results):
        print(f"[{prompt!r}] -> {video.local_path}")


async def run_chain(source: str | Path) -> None:
    async with GrokGenerator() as g:
        result = await g.chain_edit_video(source, PROMPTS)
    print(f"chain result -> {result.local_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["batch", "chain"], default="chain")
    parser.add_argument("source", nargs="?", default=None)
    args = parser.parse_args()

    raw = args.source or SOURCE
    if not Path(raw).is_absolute() and not raw.startswith("http"):
        source: str | Path = ROOT / raw
    else:
        source = raw

    if args.mode == "chain":
        asyncio.run(run_chain(source))
    else:
        asyncio.run(run_batch(source))


if __name__ == "__main__":
    main()
