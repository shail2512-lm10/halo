"""Route bounded synthetic author and independent judge requests to outside model providers."""

import json
import logging
import math
import os
import re
import secrets
import time
from collections import defaultdict, deque
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

logger = logging.getLogger(__name__)
PROVIDER_ENDPOINTS = {
    "baseten": "https://inference.baseten.co/v1",
    "nebius": "https://api.tokenfactory.us-north1.nebius.com/v1",
    "muse": "https://api.meta.ai/v1",
}
PROVIDER_KEYS = {
    "baseten": ("BASETEN_API_KEY",),
    "nebius": ("NEBIUS_TOKEN_FACTORY_API_KEY", "NEBIUS_API_KEY"),
    "muse": ("MUSE_API_KEY",),
}
LIST_RATES = {
    ("baseten", "openai/gpt-oss-120b"): (0.10, 0.50),
    ("nebius", "openai/gpt-oss-120b"): (0.15, 0.60),
    ("nebius", "meta-models/muse-spark-open"): (1.25, 4.25),
    ("muse", "muse-spark-1.3"): (1.25, 4.25),
}
MAX_RESPONSE_BYTES = 512 * 1024


class CapacityError(ValueError):
    """The current provider cannot authorize another call within the configured budget."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def retry_seconds(header):
    if header:
        try:
            if header.isdecimal():
                return max(0, int(header))
            return max(0, parsedate_to_datetime(header).timestamp() - time.time())
        except (ValueError, TypeError, OverflowError):
            pass
    return 60


@dataclass(frozen=True)
class OutsideModel:
    provider: str
    model: str
    url: str | None = None
    requests: int = 128
    tokens: int = 1_000_000
    requests_per_minute: int = 15
    tokens_per_minute: int = 100_000
    input_usd_per_million: float | None = None
    output_usd_per_million: float | None = None
    usd_budget: float | None = None

    def __post_init__(self):
        if self.provider not in PROVIDER_ENDPOINTS:
            raise ValueError("Choose baseten, nebius, or muse for an outside model")
        url = (self.url or PROVIDER_ENDPOINTS[self.provider]).rstrip("/")
        parsed = urlsplit(url)
        host = parsed.hostname or ""
        allowed_host = {
            "baseten": host == "inference.baseten.co" or host.endswith(".api.baseten.co"),
            "nebius": re.fullmatch(r"api\.tokenfactory(?:\.[a-z0-9-]+)?\.nebius\.com", host),
            "muse": host == "api.meta.ai",
        }[self.provider]
        if (
            not allowed_host
            or parsed.scheme != "https"
            or parsed.port not in (None, 443)
            or parsed.username is not None
            or parsed.query
            or parsed.fragment
            or parsed.path != "/v1"
            or not isinstance(self.model, str)
            or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9/._-]*", self.model)
            or "glimmer" in self.model.lower()
        ):
            raise ValueError(f"Supply an approved {self.provider} HTTPS /v1 endpoint and outside model ID")
        object.__setattr__(self, "url", url)
        if any(type(n) is not int or n <= 0 for n in (
            self.requests, self.tokens, self.requests_per_minute, self.tokens_per_minute,
        )):
            raise ValueError("Outside request and token limits must be positive integers")
        rates = self.input_usd_per_million, self.output_usd_per_million
        if rates == (None, None):
            rates = LIST_RATES.get(self.identity, rates)
        elif None in rates:
            raise ValueError("Supply both outside model token prices")
        for value in (*rates, self.usd_budget):
            if value is not None and (
                type(value) not in (int, float) or not math.isfinite(value) or value < 0
            ):
                raise ValueError("Outside model prices and USD caps must be finite and nonnegative")
        if self.usd_budget is not None and None in rates:
            raise ValueError("A USD cap requires input and output token prices")
        object.__setattr__(self, "input_usd_per_million", rates[0])
        object.__setattr__(self, "output_usd_per_million", rates[1])

    @property
    def identity(self):
        return self.provider, self.model

    def cost(self, prompt_tokens, completion_tokens):
        if self.input_usd_per_million is None:
            return None
        return (prompt_tokens * self.input_usd_per_million + completion_tokens * self.output_usd_per_million) / 1e6


@dataclass
class _Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_calls: int = 0
    failures: int = 0


def post_chat(route, token, body):
    payload = {**body, "model": route.model}
    if route.provider == "muse":
        payload["max_completion_tokens"] = payload.pop("max_tokens")
    payload = json.dumps(payload).encode()
    request = Request(
        route.url + "/chat/completions", data=payload, method="POST",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    # A long generation can outlast a fixed short wait: allow roughly 20 tokens per second of slack.
    timeout = max(40.0, body["max_tokens"] / 20)
    with build_opener(_NoRedirect()).open(request, timeout=timeout) as response:
        content = response.read(MAX_RESPONSE_BYTES + 1)
    if len(content) > MAX_RESPONSE_BYTES:
        raise ValueError("Outside model returned more than the response byte limit")
    return json.loads(content)


@dataclass
class OutsideModels:
    """A single-process evaluation or synthesis ledger."""

    routes: tuple[OutsideModel, ...]
    usage: dict = field(init=False)
    _windows: dict = field(default_factory=lambda: defaultdict(deque), init=False)
    _blocked: dict = field(default_factory=dict, init=False)
    _keys: dict = field(init=False, repr=False)

    def __post_init__(self):
        limits = {route.identity: route for route in self.routes}
        if any(limits[route.identity] != route for route in self.routes):
            raise ValueError("Use identical limits when an outside model is listed more than once")
        self.usage = {identity: _Usage() for identity in limits}
        for route in self.routes:
            if route.usd_budget is not None and any(
                member.provider == route.provider and member.input_usd_per_million is None
                for member in self.routes
            ):
                raise ValueError("A provider USD cap requires token prices for each of its configured models")
        self._keys = {
            provider: next((os.environ[key] for key in keys if os.environ.get(key)), None)
            for provider, keys in PROVIDER_KEYS.items()
        }

    def available(self, routes, *, exclude=None):
        for route in routes:
            if not self._keys[route.provider]:
                logger.info("Skipping outside provider %s with no credential", route.provider)
            if (
                route.identity != exclude and self._keys[route.provider]
                and time.monotonic() >= self._blocked.get(route.provider, 0)
            ):
                yield route

    def complete(self, route, body):
        usage = self.usage[route.identity]
        token = self._keys[route.provider]
        if not token:
            raise CapacityError(f"{route.provider} credential is unavailable")
        output = body.get("max_tokens")
        if type(output) is not int or output <= 0:
            raise ValueError("Outside model requests require a positive maximum output token count")
        prompt = len(json.dumps(body["messages"], ensure_ascii=False).encode()) + 64
        now = time.monotonic()
        window = self._windows[route.provider]
        while window and window[0][0] <= now - 60:
            window.popleft()
        members = {member.identity: member for member in self.routes if member.provider == route.provider}
        all_usage = [self.usage[identity] for identity in members]
        dollars = [member.usd_budget for member in members.values() if member.usd_budget is not None]
        spent = sum(member.cost(self.usage[key].prompt_tokens, self.usage[key].completion_tokens) or 0
                    for key, member in members.items())
        if (
            now < self._blocked.get(route.provider, 0)
            or sum(item.calls for item in all_usage) >= min(member.requests for member in members.values())
            or sum(item.prompt_tokens + item.completion_tokens for item in all_usage) + prompt + output
                > min(member.tokens for member in members.values())
            or len(window) >= min(member.requests_per_minute for member in members.values())
            or sum(tokens for _, tokens in window) + prompt + output
                > min(member.tokens_per_minute for member in members.values())
            or (dollars and spent + route.cost(prompt, output) > min(dollars))
        ):
            raise CapacityError(f"{route.provider}/{route.model} reached a configured local limit")
        usage.calls += 1
        window.append((now, prompt + output))
        try:
            reply = post_chat(route, token, body)
        except HTTPError as exc:
            usage.failures += 1
            if exc.code in (401, 402, 403, 429):
                wait = exc.headers.get("Retry-After") if exc.headers else None
                self._blocked[route.provider] = time.monotonic() + retry_seconds(wait) if exc.code == 429 else math.inf
                exc.close()
                raise CapacityError(f"{route.provider} returned HTTP {exc.code}") from None
            usage.prompt_tokens += prompt
            usage.completion_tokens += output
            usage.estimated_calls += 1
            raise
        except (OSError, ValueError):
            usage.failures += 1
            usage.prompt_tokens += prompt
            usage.completion_tokens += output
            usage.estimated_calls += 1
            raise
        reported = reply.get("usage") or {}
        counts = reported.get("prompt_tokens"), reported.get("completion_tokens")
        if all(type(count) is int and count >= 0 for count in counts):
            prompt, output = counts
            window[-1] = (now, prompt + output)
        else:
            usage.estimated_calls += 1
        usage.prompt_tokens += prompt
        usage.completion_tokens += output
        return reply

    def run(self, routes, body, *, exclude=None):
        unavailable = []
        for route in self.available(routes, exclude=exclude):
            try:
                return route, self.complete(route, body)
            except CapacityError as exc:
                unavailable.append(str(exc))
                logger.warning("Outside model %s/%s unavailable (%s)", *route.identity, exc)
        raise CapacityError("; ".join(unavailable) or "No independent outside model has a configured credential")

    def snapshot(self):
        records = []
        for (provider, model), usage in self.usage.items():
            route = next(route for route in self.routes if route.identity == (provider, model))
            records.append({
                "provider": provider, "model": model, "url": route.url,
                "requests": usage.calls, "failures": usage.failures,
                "prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens,
                "estimated_usage_requests": usage.estimated_calls,
                "estimated_usd": route.cost(usage.prompt_tokens, usage.completion_tokens),
            })
        return records


def load_models(path, role):
    records = json.loads(path.read_text())[role]
    if not isinstance(records, list) or not records:
        raise ValueError(f"Set a nonempty list of outside models for {role}")
    routes = tuple(OutsideModel(**record) for record in records)
    if len({route.identity for route in routes}) != len(routes):
        raise ValueError(f"Each provider and model may appear only once in {role}")
    return routes


@dataclass
class BoundJudge:
    """Pin one provider/model across all judge calls in a matched attempt."""

    router: OutsideModels
    route: OutsideModel
    prepare_request: Callable
    capacity_error: CapacityError | None = field(default=None, init=False)

    @property
    def model(self):
        return self.route.model

    def complete(self, _key, body):
        try:
            reply = self.router.complete(self.route, self.prepare_request(body))
        except CapacityError as exc:
            self.capacity_error = exc
            raise
        content = reply["choices"][0]["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Outside judge returned no final text")
        return reply


@contextmanager
def open_gaia_judge(judge):
    """Keep Gaia2 judge credentials in a loopback relay outside Meta ARE."""
    token = secrets.token_urlsafe(32)
    auth = f"Bearer {token}".encode()
    failures = []

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            self.request.settimeout(45)
            super().setup()

        def log_message(self, format, *args):
            pass

        def do_POST(self):
            if self.path != "/v1/chat/completions" or not compare_digest(
                self.headers.get("Authorization", "").encode(), auth,
            ):
                self._respond(403, {"error": "Unavailable Gaia2 judge route"})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= MAX_RESPONSE_BYTES:
                    raise ValueError("Invalid Gaia2 judge request length")
                payload = json.loads(self.rfile.read(size))
                answer = judge.complete(None, payload)
            except CapacityError:
                failures.append("capacity")
                self._respond(429, {"error": "Gaia2 judge capacity exhausted"})
                return
            except (OSError, ValueError, KeyError, IndexError, TypeError):
                failures.append("request")
                self._respond(502, {"error": "Gaia2 judge refused the request"})
                return
            self._respond(200, answer)

        def _respond(self, status, body):
            raw = json.dumps(body, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", token
            if failures:
                raise ValueError("Gaia2 judge relay could not complete its requests")
        finally:
            server.shutdown()
            thread.join()


def prepare_gaia_request(model, body):
    if (
        not isinstance(body, dict) or body.get("model") != model
        or body.get("stream") not in (None, False)
        or not isinstance(body.get("messages"), list)
        or not body["messages"]
        or any(
            not isinstance(message, dict) or message.get("role") not in {"user", "system", "assistant"}
            or not isinstance(message.get("content"), str)
            for message in body["messages"]
        )
    ):
        raise ValueError("Expected the configured Gaia2 text judge request")
    return {"messages": body["messages"], "max_tokens": 4096, "temperature": 0}
