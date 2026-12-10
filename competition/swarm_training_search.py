"""Host-owned web search relay for explicitly enabled public training fixtures."""

import json
import re
import secrets
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from urllib.error import URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from competition.swarm_wildclaw import SEARCH_PROVIDERS, SearchAllocation
from halo.env import env_str
from halo.environments.sandbox.results import SandboxInfraError

SEARCH_KEY_NAMES = {provider: f"{provider.upper()}_API_KEY" for provider in SEARCH_PROVIDERS}
_MAX_QUERY_LENGTH = 180
_MAX_QUERIES_PER_FIXTURE = 4
_MAX_REQUEST_BYTES = 2048
_MAX_RESPONSE_BYTES = 1100
_SEARCH_URL_PATTERN = re.compile(r"http://127\.0\.0\.1:[1-9][0-9]{0,4}/search")


def parse_training_search_limits(spec):
    """Return distinct provider allocations in the configured fallback order."""
    allocations = []
    for item in spec.split(","):
        match = re.fullmatch(r"([a-z]+):([1-9][0-9]*):([1-9][0-9]*)", item.strip())
        if match is None:
            raise ValueError("training search limits must use provider:budget:requests_per_minute")
        provider, budget, rate = match.groups()
        allocations.append(SearchAllocation(provider, int(budget), int(rate)))
    if len({allocation.provider for allocation in allocations}) != len(allocations):
        raise ValueError("training search providers must be distinct")
    return tuple(allocations)


def _is_search_query(query):
    return (
        isinstance(query, str)
        and 1 <= len(query) <= _MAX_QUERY_LENGTH
        and query == query.strip()
        and query.isprintable()
        and any(char.isalnum() for char in query)
    )


def fixture_search_queries(fixture):
    """Return the exact authored queries, or an empty tuple for an ordinary workspace."""
    if "search_web" not in fixture["tools"]:
        if "web_search" in fixture:
            raise ValueError("a web_search fixture must explicitly enable search_web")
        return ()
    scope = fixture.get("web_search")
    queries = scope.get("queries") if isinstance(scope, dict) and set(scope) == {"queries"} else None
    if (
        not isinstance(queries, list)
        or not 1 <= len(queries) <= _MAX_QUERIES_PER_FIXTURE
        or not all(map(_is_search_query, queries))
        or len(set(queries)) != len(queries)
    ):
        raise ValueError("a search_web fixture requires one to four distinct exact public queries")
    return tuple(queries)


def training_search_queries(public_rows):
    """Collect the run allowlist from the selected public training records."""
    return frozenset(
        query for row in public_rows if "workspace" in row for query in fixture_search_queries(row["workspace"])
    )


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _filter_sources(response, redact):
    rows = []
    for row in response["results"]:
        if len(rows) == 2:
            break
        title, url, snippet = (row.get(key) or "" for key in ("title", "url", "snippet"))
        if not all(isinstance(value, str) for value in (title, url, snippet)):
            continue
        parts = urlsplit(url)
        if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username or parts.password:
            continue
        url = urlunsplit(parts._replace(query="", fragment=""))
        if len(url) > 270 or any(secret in value for secret in redact for value in (title, url, snippet)):
            continue
        candidate = {"title": title[:95], "url": url, "snippet": snippet[:210]}
        if len(json.dumps({"results": [*rows, candidate]}, ensure_ascii=False).encode()) <= _MAX_RESPONSE_BYTES:
            rows.append(candidate)
    return {"results": rows}


@dataclass(frozen=True)
class TrainingSearchRelay:
    url: str
    token: str = field(repr=False)


@contextmanager
def open_training_search_relay(router, allowed_queries, *, redact=()):
    """Serve authenticated, run-allowlisted searches through one shared budget and cache."""
    allowed = frozenset(allowed_queries)
    if not allowed or not all(map(_is_search_query, allowed)):
        raise ValueError("training search relay requires valid authored queries")
    token = secrets.token_urlsafe(32)
    secrets_to_filter = (*filter(None, redact), token)

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            self.request.settimeout(5)
            super().setup()

        def log_message(self, format, *args):
            pass

        def do_POST(self):
            if self.path != "/search" or not compare_digest(
                self.headers.get("Authorization", "").encode(), f"Bearer {token}".encode()
            ):
                self._respond(403, {"error": "Unavailable training search route"})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 1 <= size <= _MAX_REQUEST_BYTES:
                    raise ValueError("Invalid training search request length")
                request = json.loads(self.rfile.read(size))
                if not isinstance(request, dict) or request.keys() != {"query"}:
                    raise ValueError("Expected exactly one training search query")
                query = request["query"]
                if not _is_search_query(query) or query not in allowed:
                    raise ValueError("Search query is outside the training allowlist")
            except (ValueError, RecursionError, TimeoutError):
                self._respond(400, {"error": "Invalid training search request"})
                return
            try:
                result = _filter_sources(router.search("training", query), secrets_to_filter)
            except (URLError, TimeoutError, ValueError, AttributeError, KeyError, TypeError):
                self._respond(502, {"error": "Configured training search provider unavailable"})
                return
            self._respond(200, result)

        def _respond(self, status, body):
            payload = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            with suppress(ConnectionError, TimeoutError):
                self.wfile.write(payload)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield TrainingSearchRelay(f"http://127.0.0.1:{server.server_port}/search", token)
        finally:
            server.shutdown()
            thread.join()


def search_training_web(query):
    """Send a fixture-approved query through the authenticated local relay."""
    url = env_str("SWARM_TRAINING_SEARCH_URL")
    token = env_str("SWARM_TRAINING_SEARCH_TOKEN")
    if not url or _SEARCH_URL_PATTERN.fullmatch(url) is None or not token:
        raise SandboxInfraError("configure the authenticated loopback training search relay")
    body = json.dumps({"query": query}, ensure_ascii=False).encode()
    request = Request(url, data=body, headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    try:
        with build_opener(ProxyHandler({}), _NoRedirect()).open(request, timeout=45) as result:
            payload = result.read(_MAX_RESPONSE_BYTES + 1)
        if len(payload) > _MAX_RESPONSE_BYTES:
            raise ValueError("Oversized training search response")
        result = json.loads(payload)
        if not isinstance(result, dict) or not isinstance(result.get("results"), list):
            raise ValueError("Invalid training search response")
        return result
    except (URLError, TimeoutError, ValueError):
        raise SandboxInfraError("the training search relay could not return a result") from None
