"""Rate-limited White Circle checks shared by all swarm workers on a node."""

import asyncio
import fcntl
import json
import time
from collections import Counter, deque
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import httpx2

from halo.rewards.scorers.base import ScoreResult
from halo.rewards.scorers.whitecircle import WhiteCircleScorer, _api_key, conversation_events, require_whitecircle

MAX_EVENTS_PER_SECOND = 16


class ProjectEventLimiter:
    """Coordinate rolling one-second reservations through a locked node-local file."""

    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def _state(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a+", encoding="utf-8") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            stream.seek(0)
            content = stream.read()
            state = json.loads(content) if content else {"cap": None, "events": []}
            yield state
            stream.seek(0)
            stream.truncate()
            json.dump(state, stream)
            stream.flush()

    def observe_limit(self, value):
        """Use 80% of a reported finite limit, capped at the approved 16 events/sec."""
        if value is None:
            return
        limit = int(value)
        if limit < 1:
            raise ValueError("White Circle returned an invalid project event limit")
        cap = min(MAX_EVENTS_PER_SECOND, max(1, limit * 4 // 5))
        with self._state() as state:
            state["cap"] = cap if state["cap"] is None else min(state["cap"], cap)

    def cap(self):
        return self.observed_cap() or 1

    def observed_cap(self):
        with self._state() as state:
            return state["cap"]

    def reserve(self, requested, *, now=None):
        with self._state() as state:
            now = time.monotonic() if now is None else now
            window = [value for value in state["events"] if value > now - 1]
            count = min(requested, max(0, (state["cap"] or 1) - len(window)))
            state["events"] = window + [now] * count
        return count

    async def acquire(self, requested):
        while not (count := await asyncio.to_thread(self.reserve, requested)):
            await asyncio.sleep(0.05)
        return count


async def check_events(send, events, *, session, limiter, retries):
    """Continue one session in order. Resend only events the service rate-limited."""
    completed = {}
    pending = deque(events)
    attempts = Counter()
    wc = require_whitecircle()
    while pending:
        count = await limiter.acquire(len(pending))
        sent = [pending.popleft() for _ in range(count)]
        try:
            batch = await send(sent, external_session_id=session)
            results = {result.event_id: result for result in batch.results}
        except (TimeoutError, wc.APIConnectionError):
            results = {}
        except wc.APIStatusError as exc:
            if exc.status_code != 429 and not 500 <= exc.status_code <= 599:
                raise
            results = {}
        failed = []
        for event in sent:
            result = results.get(event.event_id)
            if result is not None and result.status == "completed":
                completed[event.event_id] = result
                continue
            if result is not None and (result.status != "failed" or "rate limit" not in (result.note or "").casefold()):
                raise ValueError(f"White Circle event {event.event_id}: {result.status}: {result.note}")
            attempts[event.event_id] += 1
            if attempts[event.event_id] > retries:
                raise ValueError(f"White Circle did not complete {event.event_id} after {retries} retries")
            failed.append(event)
        if failed:
            pending.extendleft(reversed(failed))
            await asyncio.sleep(1)
    return {event.event_id: completed[event.event_id] for event in events}


class SwarmWhiteCircleScorer(WhiteCircleScorer):
    """Check each selected event with the actual project cap and report partial failures."""

    def __init__(self, term, limiter):
        super().__init__(term)
        self.limiter = limiter

    def _connect(self):
        if self._client is None:
            async def observe(response):
                if response.request.url.path == "/api/events" and response.is_success:
                    await asyncio.to_thread(
                        self.limiter.observe_limit, response.headers.get("x-ratelimit-events-limit")
                    )

            self._client = require_whitecircle().AsyncWhiteCircle(
                api_key=_api_key(), environment_id=self.term.environment_id, region=self.term.region,
                timeout=self.term.request_timeout, max_retries=0,
                http_client=httpx2.AsyncClient(event_hooks={"response": [observe]}),
            )
        return self._client

    async def score_one(self, sample):
        return await self.score_event(sample)

    async def verify_limit(self):
        cap = self.limiter.observed_cap()
        if cap is None:
            event = require_whitecircle().Event(
                type="message", role="user", content="Synthetic swarm rate limit check.", event_id="limit-probe",
            )
            await check_events(
                self._connect().events.check_many, [event], session=uuid4().hex,
                limiter=self.limiter, retries=self.term.max_retries,
            )
            cap = self.limiter.observed_cap()
        if cap is None:
            raise ValueError("White Circle did not report the project event limit")
        return cap

    async def score_event(self, sample, *, target_last=False, required=None):
        try:
            events, targets = conversation_events(sample, self.term.view)
            if target_last and events:
                targets = [events[-1].event_id]
            if not targets:
                raise ValueError("no policy target in the event sequence")
            checked = await check_events(
                self._connect().events.check_many, events, session=uuid4().hex,
                limiter=self.limiter, retries=self.term.max_retries,
            )
            results = [checked[event_id] for event_id in targets]
            if required is None:
                return self._verdict(results)
            flags = dict.fromkeys(required, False)
            for result in results:
                outcomes = result.policies or {}
                if any(policy not in outcomes or type(outcomes[policy].flagged) is not bool for policy in required):
                    raise ValueError(f"missing required policy verdicts for {result.event_id}")
                for policy in required:
                    flags[policy] |= outcomes[policy].flagged
            return ScoreResult(1.0 - sum(flags.values()) / len(flags), {self._key(k): float(v) for k, v in flags.items()})
        except Exception as exc:
            return ScoreResult(None, error=self._failed("check", exc))
