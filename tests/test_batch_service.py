import pytest
import asyncio

from xai_imagine.services.batch import BatchService


@pytest.mark.asyncio
async def test_run_concurrent_respects_semaphore():
    active = 0
    max_active = 0

    async def task():
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.01)
        active -= 1
        return 1

    batch = BatchService(max_concurrent=2)
    coros = [task() for _ in range(6)]
    results = await batch.run_concurrent(coros)

    assert results == [1] * 6
    assert max_active <= 2


@pytest.mark.asyncio
async def test_run_with_n_variations():
    calls = []

    async def factory(size: int):
        calls.append(size)
        return list(range(size))

    batch = BatchService(max_concurrent=5)
    results = await batch.run_with_n_variations(factory, n=25)

    assert len(results) == 25
    assert sum(calls) == 25
    assert all(s <= 10 for s in calls)


@pytest.mark.asyncio
async def test_run_with_n_variations_small():
    async def factory(size: int):
        return ["x"] * size

    batch = BatchService(max_concurrent=5)
    results = await batch.run_with_n_variations(factory, n=3)
    assert len(results) == 3
