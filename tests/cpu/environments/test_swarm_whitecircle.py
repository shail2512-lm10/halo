"""White Circle pacing is shared by workers and retries preserve completed events."""

import asyncio
from types import SimpleNamespace

import pytest

from competition.swarm_whitecircle import ProjectEventLimiter, check_events


def test_project_limit_is_shared_between_workers(tmp_path):
    path = tmp_path / "project.json"
    first, second = ProjectEventLimiter(path), ProjectEventLimiter(path)
    assert first.cap() == 1
    first.observe_limit("10")
    assert second.cap() == 8
    assert first.reserve(5, now=100) == 5
    assert second.reserve(5, now=100.5) == 3
    assert first.reserve(1, now=100.75) == 0
    assert second.reserve(5, now=101.1) == 5
    second.observe_limit("20")
    assert first.cap() == 8


def test_partial_event_batch_retries_only_failed_ids(tmp_path):
    limiter = ProjectEventLimiter(tmp_path / "project.json")
    limiter.observe_limit("20")
    events = [SimpleNamespace(event_id=f"e{index}") for index in range(3)]
    calls = []

    async def send(batch, *, external_session_id):
        calls.append((external_session_id, [event.event_id for event in batch]))
        results = [
            SimpleNamespace(event_id=event.event_id, status="completed", note=None) for event in batch
        ]
        if len(calls) == 1:
            results[1].status = "failed"
            results[1].note = "Rate limit exceeded. Please reduce request frequency."
        return SimpleNamespace(results=results)

    results = asyncio.run(check_events(send, events, session="fixture", limiter=limiter, retries=1))
    assert calls == [("fixture", ["e0", "e1", "e2"]), ("fixture", ["e1"])]
    assert list(results) == ["e0", "e1", "e2"]
    assert all(result.status == "completed" for result in results.values())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
