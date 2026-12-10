"""The training relay shares one bounded router without exposing its credentials."""

from types import SimpleNamespace

import pytest

from competition.swarm_training_search import (
    open_training_search_relay,
    parse_training_search_limits,
    search_training_web,
    training_search_queries,
)
from halo.environments.sandbox.results import SandboxInfraError


def test_search_limits_and_run_scope():
    limits = parse_training_search_limits("tavily:3:7,linkup:5:6")
    assert [(row.provider, row.budget, row.requests_per_minute) for row in limits] == [
        ("tavily", 3, 7), ("linkup", 5, 6),
    ]
    for value in ("", "firecrawl:0:2", "invalid:3:5", "tavily:3:7,tavily:4:8"):
        with pytest.raises(ValueError):
            parse_training_search_limits(value)

    assert training_search_queries([
        {},
        {"workspace": {"tools": ["search_catalog"]}},
        {"workspace": {"tools": ["search_web"], "web_search": {"queries": ["Public archive"]}}},
    ]) == {"Public archive"}
    with pytest.raises(ValueError, match="explicitly enable"):
        training_search_queries([{"workspace": {"tools": [], "web_search": {"queries": ["Public archive"]}}}])


def test_loopback_relay_checks_token_and_allowlist_and_bounds_sources(monkeypatch):
    calls = []
    provider_secret = "sentinel-provider-credential"

    def search(arm, query):
        calls.append((arm, query))
        return {"results": [
            {"title": "redacted", "url": "https://example.com/", "snippet": provider_secret},
            {"title": "unsafe", "url": "file:///etc/example", "snippet": "Unavailable"},
            {"title": "official", "url": "https://example.com/archive?tracking=1#view", "snippet": "En" * 500},
            {"title": "alternate", "url": "https://example.org/archive", "snippet": "Two"},
            {"title": "omitted", "url": "https://example.net/archive", "snippet": "Three"},
        ]}

    router = SimpleNamespace(search=search)
    with open_training_search_relay(router, {"Public archive"}, redact=(provider_secret,)) as relay:
        assert relay.token not in repr(relay)
        monkeypatch.setenv("SWARM_TRAINING_SEARCH_URL", relay.url)
        monkeypatch.setenv("SWARM_TRAINING_SEARCH_TOKEN", "wrong-token")
        with pytest.raises(SandboxInfraError, match="relay could not return"):
            search_training_web("Public archive")
        monkeypatch.setenv("SWARM_TRAINING_SEARCH_TOKEN", relay.token)
        with pytest.raises(SandboxInfraError, match="relay could not return"):
            search_training_web("Unlisted query")
        assert not calls
        result = search_training_web("Public archive")
        assert calls == [("training", "Public archive")]
        assert result == {"results": [
            {"title": "official", "url": "https://example.com/archive", "snippet": "En" * 105},
            {"title": "alternate", "url": "https://example.org/archive", "snippet": "Two"},
        ]}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
