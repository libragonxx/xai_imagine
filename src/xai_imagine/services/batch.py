import asyncio
import logging
import math
from collections.abc import Callable, Coroutine
from typing import Any, TypeVar

from xai_imagine.config import settings

_log = logging.getLogger(__name__)

T = TypeVar("T")


class BatchService:
    def __init__(self, max_concurrent: int | None = None) -> None:
        self._max_concurrent = max_concurrent or settings.max_concurrent_requests

    async def run_concurrent(self, coros: list[Coroutine[Any, Any, T]]) -> list[T]:
        """Run coroutines concurrently bounded by the semaphore limit.

        asyncio.gather preserves submission order, so callers may rely on
        results[i] corresponding to coros[i].
        """
        _log.debug("Running %d coroutines (max_concurrent=%d)", len(coros), self._max_concurrent)
        sem = asyncio.Semaphore(self._max_concurrent)

        async def _guarded(coro: Coroutine[Any, Any, T]) -> T:
            async with sem:
                return await coro

        return list(await asyncio.gather(*(_guarded(c) for c in coros)))

    async def run_with_n_variations(
        self,
        coro_factory: Callable[[int], Coroutine[Any, Any, list[T]]],
        n: int,
    ) -> list[T]:
        """Split *n* variations into batches of ≤10 (API limit) and gather them.

        *coro_factory* receives the batch size and returns a coroutine that
        produces that many results.
        """
        batch_size = 10
        num_batches = math.ceil(n / batch_size)
        sizes = []
        remaining = n
        for _ in range(num_batches):
            chunk = min(remaining, batch_size)
            sizes.append(chunk)
            remaining -= chunk

        _log.debug("Splitting %d variations into %d batch(es)", n, num_batches)
        coros = [coro_factory(size) for size in sizes]
        batched_results = await self.run_concurrent(coros)  # type: ignore[arg-type]
        # Flatten
        flat: list[T] = []
        for batch in batched_results:
            flat.extend(batch)
        return flat
