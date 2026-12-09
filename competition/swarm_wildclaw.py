"""Adapt the pinned WildClawBench runner to host-owned judge and search providers."""

import json
import re
import secrets
import time
from collections import Counter, defaultdict, deque
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from textwrap import dedent
from threading import Thread
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from competition.swarm_outside_models import OutsideModel, retry_seconds

SEARCH_PROVIDERS = ("firecrawl", "tavily", "linkup")
_SEARCH_UNITS = {"firecrawl": (2, "credits"), "tavily": (1, "credits"), "linkup": (1, "requests")}
_SEARCH_USAGE_URLS = {
    "firecrawl": "https://api.firecrawl.dev/v2/team/credit-usage",
    "tavily": "https://api.tavily.com/usage",
}
JUDGE_OUTPUT_TOKENS = 16384
_MAX_BODY = 512 * 1024
_SEARCH_LIMIT = 5
_SEARCH_CALLS = 48
_JUDGE_CALLS = 24
_SEARCH_INSTRUCTIONS = (
    "For web search, run halo-web-search with one quoted query. It returns results with titles, URLs and snippets.\n"
)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _provider_request(url, key, body=None):
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    request = Request(url, data=json.dumps(body).encode() if body is not None else None, headers=headers)
    with build_opener(_NoRedirect()).open(request, timeout=40) as response:
        content = response.read(_MAX_BODY + 1)
    if len(content) > _MAX_BODY:
        raise ValueError("Provider response exceeds the evaluation byte limit")
    return json.loads(content)


def _post(url, key, body):
    return _provider_request(url, key, body)


def search(provider, key, query):
    """Return up to five source snippets; send the credential only to the selected provider."""
    match provider:
        case "firecrawl":
            url = "https://api.firecrawl.dev/v2/search"
            payload = {"query": query, "limit": _SEARCH_LIMIT}
            title, snippet = "title", "description"
        case "tavily":
            url = "https://api.tavily.com/search"
            payload = {"query": query, "max_results": _SEARCH_LIMIT, "search_depth": "basic"}
            title, snippet = "title", "content"
        case "linkup":
            url = "https://api.linkup.so/v1/search"
            payload = {"q": query, "depth": "standard", "outputType": "searchResults"}
            title, snippet = "name", "content"
        case _:
            raise ValueError("Unknown WildClaw search provider")
    response = _post(url, key, payload)
    if provider == "firecrawl":
        if response.get("success") is not True:
            raise ValueError("Firecrawl did not return successful search results")
        rows = response["data"].get("web", [])
    else:
        rows = response["results"]
    if not isinstance(rows, list):
        raise ValueError("Search provider returned an invalid result list")
    return {"results": [
        {"title": str(row.get(title) or "")[:400], "url": row["url"], "snippet": str(row.get(snippet) or "")[:1600]}
        for row in rows
        if isinstance(row, dict)
        and isinstance(row.get("url"), str)
        and urlsplit(row["url"]).scheme in {"http", "https"}
        and urlsplit(row["url"]).hostname
    ][:_SEARCH_LIMIT]}


def _remaining(limit, used):
    if type(limit) is int and type(used) is int and limit >= 0 and used >= 0:
        return max(0, limit - used)
    return None


def credit_snapshot(provider, key):
    """Return only usage limits and counts from the provider, with an unknown balance when unreported."""
    if provider == "linkup":
        return {"status": "unsupported", "remaining": None}
    try:
        reply = _provider_request(_SEARCH_USAGE_URLS[provider], key)
        if provider == "firecrawl":
            left = reply["data"]["remainingCredits"]
            if type(left) is not int or left < 0:
                raise ValueError("Invalid Firecrawl credit count")
            return {"status": "observed", "remaining": left}
        api_key = reply["key"]
        account = reply["account"]
        key_remaining = _remaining(api_key.get("limit"), api_key.get("usage"))
        plan_remaining = _remaining(account.get("plan_limit"), account.get("plan_usage"))
        paygo_remaining = _remaining(account.get("paygo_limit"), account.get("paygo_usage"))
        account_remaining = plan_remaining + (paygo_remaining or 0) if plan_remaining is not None else None
        caps = [value for value in (key_remaining, account_remaining) if value is not None]
        return {
            "status": "observed",
            "remaining": min(caps) if caps else None,
            "key_remaining": key_remaining,
            "plan_remaining": plan_remaining,
            "paygo_remaining": paygo_remaining,
        }
    except (URLError, TimeoutError, AttributeError, KeyError, TypeError, ValueError):
        return {"status": "unavailable", "remaining": None}


@dataclass(frozen=True)
class SearchAllocation:
    provider: str
    budget: int
    requests_per_minute: int

    def __post_init__(self):
        if self.provider not in SEARCH_PROVIDERS or type(self.budget) is not int or self.budget <= 0:
            raise ValueError("Each search provider needs a positive budget in its native units")
        if type(self.requests_per_minute) is not int or self.requests_per_minute <= 0:
            raise ValueError("Each search provider needs a positive requests-per-minute cap")


class SearchRouter:
    """Share successful normalized-query results and budgets across the two checkpoint arms."""

    def __init__(self, allocations, keys, *, snapshots=None):
        self._allocations = tuple(allocations)
        names = [allocation.provider for allocation in self._allocations]
        if not names or len(set(names)) != len(names) or set(keys) != set(names) or not all(keys.values()):
            raise ValueError("Provide one budget, rate and host credential per distinct search provider")
        self._keys = dict(keys)
        self._snapshots = snapshots or {provider: {"status": "unchecked", "remaining": None} for provider in names}
        self._limits = {}
        for allocation in self._allocations:
            left = self._snapshots[allocation.provider]["remaining"]
            self._limits[allocation.provider] = allocation.budget if left is None else min(left, allocation.budget)
        self._reserved = Counter()
        self._recent = defaultdict(deque)
        self._cooldowns = {}
        self._exhausted = set()
        self._cache = {}
        self._usage = defaultdict(lambda: defaultdict(Counter))
        self._routes = []

    def search(self, arm, query, task_id=None):
        query = " ".join(query.split())
        call = {"arm": arm, "task_id": task_id, "query_sha256": sha256(query.encode()).hexdigest()}
        if query in self._cache:
            provider, result = self._cache[query]
            self._usage[arm][provider]["cache_hits"] += 1
            self._routes.append({**call, "provider": provider, "outcome": "cache_hit"})
            return result
        now = time.monotonic()
        for allocation in self._allocations:
            provider = allocation.provider
            cost, _ = _SEARCH_UNITS[provider]
            if (
                provider in self._exhausted or now < self._cooldowns.get(provider, 0)
                or self._reserved[provider] + cost > self._limits[provider]
            ):
                continue
            recent = self._recent[provider]
            while recent and recent[0] <= now - 60:
                recent.popleft()
            if len(recent) >= allocation.requests_per_minute:
                continue
            recent.append(now)
            self._reserved[provider] += cost
            self._usage[arm][provider]["attempts"] += 1
            try:
                result = search(provider, self._keys[provider], query)
            except HTTPError as exc:
                status = exc.code
                retry = exc.headers.get("Retry-After") if exc.headers else None
                exc.close()
                self._routes.append({**call, "provider": provider, "http_status": status, "outcome": "http_error"})
                if status == 429:
                    self._cooldowns[provider] = time.monotonic() + retry_seconds(retry)
                    self._usage[arm][provider]["rate_errors"] += 1
                elif status == 402 or (provider == "tavily" and status in {432, 433}):
                    self._exhausted.add(provider)
                    self._usage[arm][provider]["quota_errors"] += 1
                elif status in {401, 403}:
                    self._exhausted.add(provider)
                    self._usage[arm][provider]["credential_errors"] += 1
                else:
                    raise
                continue
            self._cache[query] = (provider, result)
            self._usage[arm][provider]["successes"] += 1
            self._routes.append({**call, "provider": provider, "outcome": "success"})
            return result
        self._routes.append({**call, "outcome": "unavailable"})
        raise ValueError("WildClaw search unavailable under the configured provider budgets and rates")

    def provenance(self):
        """Record caps and use by arm without credentials or query content."""
        return {
            "policy": "ordered fallback and shared whitespace-normalized query cache",
            "order": [allocation.provider for allocation in self._allocations],
            "providers": {
                allocation.provider: {
                    "units": _SEARCH_UNITS[allocation.provider][1],
                    "configured_budget": allocation.budget,
                    "effective_budget": self._limits[allocation.provider],
                    "requests_per_minute": allocation.requests_per_minute,
                    "snapshot": self._snapshots[allocation.provider],
                    "reserved": self._reserved[allocation.provider],
                }
                for allocation in self._allocations
            },
            "cached_queries": len(self._cache),
            "usage": {arm: {name: dict(stats) for name, stats in providers.items()} for arm, providers in self._usage.items()},
            "routes": self._routes.copy(),
        }


@dataclass(frozen=True)
class Judge:
    provider: str
    url: str
    model: str

    def __post_init__(self):
        OutsideModel(self.provider, self.model, self.url)

    def prepare_request(self, body):
        """Validate the pinned judge's rubric prompt and bound its output."""
        if body.get("model") != self.model:
            raise ValueError("Only the configured benchmark judge is available")
        fields = {"model", "messages", "max_tokens", "temperature", "response_format"}
        messages = body.get("messages")
        max_tokens = body.get("max_tokens", JUDGE_OUTPUT_TOKENS)
        if (
            body.keys() - fields or not isinstance(messages, list) or not 1 <= len(messages) <= 2
            or any(not isinstance(m, dict) or m.keys() != {"role", "content"}
                   or m["role"] not in {"system", "user"} or not isinstance(m["content"], str) for m in messages)
            or type(max_tokens) is not int or not 1 <= max_tokens <= JUDGE_OUTPUT_TOKENS
            or body.get("temperature", 0) != 0
            or body.get("response_format", {"type": "json_object"}) != {"type": "json_object"}
        ):
            raise ValueError("Unexpected judge request from the pinned rubric")
        return {**body, "max_tokens": max_tokens}

    def complete(self, key, body):
        reply = _post(self.url + "/chat/completions", key, self.prepare_request(body))
        if not isinstance(reply["choices"][0]["message"]["content"], str) or not reply["choices"][0]["message"]["content"]:
            raise ValueError("Outside judge returned no text")
        return reply


@contextmanager
def open_relay(bind, host, judge, judge_key, search_router, arm, task_id):
    """Serve one task with separate, bounded judge and search routes."""
    if not re.fullmatch(r"[a-zA-Z0-9.-]+", host):
        raise ValueError("WildClaw relay host must be a Docker-reachable DNS name or IPv4 address")
    tokens = {route: secrets.token_urlsafe(32) for route in ("/search", "/v1/chat/completions")}
    remaining = {"/search": _SEARCH_CALLS, "/v1/chat/completions": _JUDGE_CALLS}
    upstream_failures = []

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            self.request.settimeout(45)
            super().setup()

        def log_message(self, format, *args):
            pass

        def do_POST(self):
            token = tokens.get(self.path)
            if token is None or not compare_digest(
                self.headers.get("Authorization", "").encode(), f"Bearer {token}".encode()
            ):
                self._respond(403, {"error": "Unavailable relay route"})
                return
            try:
                body_size = int(self.headers.get("Content-Length", "0"))
                if not 0 < body_size <= _MAX_BODY:
                    raise ValueError("Invalid request length")
                body = json.loads(self.rfile.read(body_size))
                if not isinstance(body, dict):
                    raise ValueError("Expected a request object")
                if self.path == "/search":
                    query = body.get("query")
                    if body.keys() != {"query"} or not isinstance(query, str) or not 1 <= len(query.strip()) <= 1024:
                        raise ValueError("Search needs a nonempty query of at most 1024 characters")
            except (ValueError, UnicodeError):
                self._respond(400, {"error": "Invalid relay request"})
                return
            if remaining[self.path] == 0:
                upstream_failures.append(self.path)
                self._respond(429, {"error": "Per-task relay request budget exhausted"})
                return
            remaining[self.path] -= 1
            try:
                response = (
                    search_router.search(arm, query, task_id)
                    if self.path == "/search"
                    else judge.complete(judge_key, body)
                )
            except (URLError, TimeoutError, ValueError, KeyError, IndexError, TypeError):
                upstream_failures.append(self.path)
                self._respond(502, {"error": "Configured provider request failed"})
                return
            self._respond(200, response)

        def _respond(self, status, body):
            payload = json.dumps(body, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    with HTTPServer((bind, 0), Handler) as server:
        url = f"http://{host}:{server.server_port}"
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield {
                "HALO_WILDCLAW_SEARCH_URL": url + "/search",
                "HALO_WILDCLAW_SEARCH_TOKEN": tokens["/search"],
                "HALO_WILDCLAW_JUDGE_URL": url + "/v1",
                "HALO_WILDCLAW_JUDGE_TOKEN": tokens["/v1/chat/completions"],
                "JUDGE_MODEL": judge.model,
            }
            if upstream_failures:
                raise ValueError("WildClawBench received an outside judge or search provider error")
        finally:
            server.shutdown()
            thread.join()


def _replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    if text.count(old) != 1:
        raise ValueError(f"WildClawBench {path.name} differs from the expected pinned runner")
    path.write_text(text.replace(old, new), encoding="utf-8")


def adapt_runner(runtime: Path) -> None:
    """Install the evaluation-local adapters into a verified scratch checkout."""
    runner = runtime / "src/agents/openclaw/runner.py"
    # The search token is scoped to one task and can only call the configured search provider.
    install = dedent('''
        url, token = os.environ["HALO_WILDCLAW_SEARCH_URL"], os.environ["HALO_WILDCLAW_SEARCH_TOKEN"]
        program = (
            "#!/usr/bin/env python3\\n"
            "import json, sys, urllib.request\\n"
            "if len(sys.argv) != 2:\\n    sys.exit('Usage: halo-web-search QUERY')\\n"
            "data = json.dumps({'query': sys.argv[1]}).encode()\\n"
            f"headers = {{'Authorization': 'Bearer ' + {token!r}, 'Content-Type': 'application/json'}}\\n"
            f"request = urllib.request.Request({url!r}, data=data, headers=headers)\\n"
            "with urllib.request.urlopen(request, timeout=45) as response:\\n"
            "    print(response.read().decode())\\n"
        )
        subprocess.run(
            ["docker", "exec", "-i", spec.task_id, "python3", "-c",
             "import sys; from pathlib import Path; p = Path('/usr/local/bin/halo-web-search'); "
             "p.write_text(sys.stdin.read()); p.chmod(0o755)"],
            input=program, text=True, check=True, capture_output=True,
        )
        subprocess.run(
            ["docker", "exec", spec.task_id, "openclaw", "config", "set", "tools.web.search.enabled", "false"],
            check=True, capture_output=True,
        )
    ''').strip("\n")
    _replace_once(runner, "            self._inject_openrouter_key(spec.task_id)\n",
                  "".join(f"            {line}\n" if line else "\n" for line in install.splitlines()))
    _replace_once(
        runner,
        """                    f"export OPENROUTER_API_KEY='{self.openrouter_api_key}' && "\n"""
        """                    f"export OPENROUTER_BASE_URL='{self.openrouter_base_url}' && "\n""",
        "",
    )
    docker = runtime / "src/utils/docker_utils.py"
    _replace_once(docker, '        "-e", f"BRAVE_API_KEY={BRAVE_API_KEY}",\n', "")
    batch = runtime / "eval/run_batch.py"
    _replace_once(
        batch, "    prompt = system_prompt + prompt\n",
        f"    prompt = system_prompt + {_SEARCH_INSTRUCTIONS!r} + prompt\n",
    )
    grading = runtime / "src/utils/grading.py"
    _replace_once(
        grading, "        for line in extra_env.splitlines():\n",
        '        grading_env = {"OPENROUTER_API_KEY": os.environ["HALO_WILDCLAW_JUDGE_TOKEN"],\n'
        '                       "OPENROUTER_BASE_URL": os.environ["HALO_WILDCLAW_JUDGE_URL"],\n'
        '                       "JUDGE_MODEL": os.environ["JUDGE_MODEL"]}\n'
        '        for key in grading_env:\n'
        '            env_args += ["-e", f"{key}={grading_env[key]}"]\n'
        '        for line in extra_env.splitlines():\n',
    )
    _replace_once(
        grading, '            if not key or key.startswith("#"):\n',
        '            if not key or key.startswith("#") or key in grading_env:\n',
    )
