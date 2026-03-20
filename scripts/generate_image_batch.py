#!/usr/bin/env python3
"""Batch image generation: multi-prompt concurrent or n-variations."""

import argparse
import asyncio

import xai_sdk

from xai_imagine.config import settings
from xai_imagine.generator import GrokGenerator
from xai_imagine.models import ImageGenerationRequest
from xai_imagine.services.batch import BatchService
from xai_imagine.services.image import ImageService

PROMPTS = [
    "A futuristic cityscape at night with neon lights",
    "A serene Japanese zen garden in autumn",
    "An astronaut floating above Earth, cinematic lighting",
    "A medieval castle surrounded by fog",
]


async def run_concurrent(strategy: str) -> None:
    async with GrokGenerator() as g:
        if strategy == "concurrent":
            results = await g.batch_generate_images(PROMPTS, n_per_prompt=1)
            for i, images in enumerate(results):
                for img in images:
                    print(f"Prompt {i}: {img.local_path}")
        else:
            # n-variations: generate N images for a single prompt
            n = 4
            client = xai_sdk.Client(api_key=settings.xai_api_key)
            svc = ImageService(client)
            batch = BatchService()

            def factory(size: int):
                return svc.generate(
                    ImageGenerationRequest(
                        prompt=PROMPTS[0],
                        model=settings.default_model_image,
                        n=size,
                    )
                )

            images = await batch.run_with_n_variations(factory, n)
            for img in images:
                print(f"Variation: {img.local_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--strategy", choices=["concurrent", "variations"], default="variations"
    )
    args = parser.parse_args()
    asyncio.run(run_concurrent(args.strategy))
