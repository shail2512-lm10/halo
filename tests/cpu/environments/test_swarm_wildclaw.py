"""Verify the host-only WildClawBench provider adapters."""

import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from competition import swarm_wildclaw as wildclaw


@pytest.mark.parametrize(
    ("provider", "payload", "response"),
    (
        ("firecrawl", {"query": "test", "limit": 5}, {"success": True, "data": {"web": [
            {"title": "test", "url": "https://example.org", "description": "source"},
        ]}}),
        ("tavily", {"query": "test", "max_results": 5, "search_depth": "basic"}, {"results": [
            {"title": "test", "url": "https://example.org", "content": "source"},
        ]}),
        ("linkup", {"q": "test", "depth": "standard", "outputType": "searchResults"}, {"results": [
            {"name": "test", "url": "https://example.org", "content": "source", "type": "text"},
        ]}),
    ),
)
def test_search_normalizes_provider_response(monkeypatch, provider, payload, response):
    def request(url, key, request_body):
        assert url.startswith("https://")
        assert key == "host-key"
        assert request_body == payload
        return response

    monkeypatch.setattr(wildclaw, "_post", request)
    assert wildclaw.search(provider, "host-key", "test") == {
        "results": [{"title": "test", "url": "https://example.org", "snippet": "source"}],
    }


def test_judge_only_accepts_pinned_model_and_bounds_output(monkeypatch):
    def request(url, key, request_body):
        assert url == "https://inference.baseten.co/v1/chat/completions"
        assert key == "outside-key"
        assert request_body["model"] == "openai/gpt-oss-120b"
        assert request_body["max_tokens"] == wildclaw.JUDGE_OUTPUT_TOKENS
        return {"choices": [{"message": {"content": "0.75"}}]}

    monkeypatch.setattr(wildclaw, "_post", request)
    judge = wildclaw.Judge("baseten", "https://inference.baseten.co/v1", "openai/gpt-oss-120b")
    assert judge.complete("outside-key", {
        "model": judge.model, "messages": [{"role": "user", "content": "Grade"}],
    })["choices"][0]["message"]["content"] == "0.75"
    with pytest.raises(ValueError, match="configured"):
        judge.complete("outside-key", {"model": "other", "messages": []})


def test_search_router_reuses_first_source_across_arms(monkeypatch):
    calls = []

    def provider_search(provider, key, query):
        calls.append((provider, query))
        if provider == "firecrawl":
            raise HTTPError("https://example.org", 429, "Rate limited", {"Retry-After": "60"}, None)
        return {"results": [{"title": query}]}

    monkeypatch.setattr(wildclaw, "search", provider_search)
    router = wildclaw.SearchRouter(
        [
            wildclaw.SearchAllocation("firecrawl", 10, 10),
            wildclaw.SearchAllocation("tavily", 2, 1),
            wildclaw.SearchAllocation("linkup", 1, 10),
        ],
        {"firecrawl": "FIRE", "tavily": "TAV", "linkup": "LINK"},
    )
    assert router.search("base", "  first   query ") == router.search("trained", "first query")
    assert router.search("trained", "Second") == {"results": [{"title": "Second"}]}
    with pytest.raises(ValueError, match="unavailable"):
        router.search("base", "Third")
    assert calls == [("firecrawl", "first query"), ("tavily", "first query"), ("linkup", "Second")]
    assert router.provenance()["providers"]["firecrawl"]["reserved"] == 2
    assert router.provenance()["usage"]["trained"]["tavily"]["cache_hits"] == 1


def test_credit_snapshot_bounds_tavily_without_recording_key_fields(monkeypatch):
    def request(url, key):
        assert url == "https://api.tavily.com/usage"
        assert key == "private"
        return {
            "key": {"limit": 75, "usage": 60, "secret_extra": "private"},
            "account": {"plan_limit": 100, "plan_usage": 90, "paygo_limit": 40, "paygo_usage": 10},
        }

    monkeypatch.setattr(wildclaw, "_provider_request", request)
    assert wildclaw.credit_snapshot("tavily", "private") == {
        "status": "observed", "remaining": 15, "key_remaining": 15, "plan_remaining": 10, "paygo_remaining": 30,
    }
    assert wildclaw.credit_snapshot("linkup", "private") == {"status": "unsupported", "remaining": None}


def test_exhausted_snapshot_and_plan_error_fall_back(monkeypatch):
    calls = []

    def provider_search(provider, key, query):
        calls.append(provider)
        if provider == "tavily":
            raise HTTPError("https://api.tavily.com/search", 432, "Plan limit", {}, None)
        return {"results": []}

    monkeypatch.setattr(wildclaw, "search", provider_search)
    router = wildclaw.SearchRouter(
        [wildclaw.SearchAllocation(name, 10, 2) for name in wildclaw.SEARCH_PROVIDERS],
        dict.fromkeys(wildclaw.SEARCH_PROVIDERS, "secret"),
        snapshots={
            "firecrawl": {"status": "observed", "remaining": 1},
            "tavily": {"status": "observed", "remaining": 5},
            "linkup": {"status": "unsupported", "remaining": None},
        },
    )
    assert router.search("base", "one") == {"results": []}
    assert router.search("trained", "two") == {"results": []}
    assert calls == ["tavily", "linkup", "linkup"]
    assert router.provenance()["providers"]["firecrawl"]["effective_budget"] == 1
    assert router.provenance()["usage"]["base"]["tavily"]["quota_errors"] == 1


def test_relay_separates_search_and_judge_credentials(monkeypatch):
    seen = []

    def request(url, key, body):
        seen.append((url, key))
        if url.endswith("/search"):
            return {"results": []}
        return {"choices": [{"message": {"content": "0.75"}}]}

    def post(url, token, body):
        request = Request(url, data=json.dumps(body).encode(), headers={"Authorization": f"Bearer {token}"})
        with urlopen(request, timeout=5) as reply:
            return json.load(reply)

    monkeypatch.setattr(wildclaw, "_post", request)
    judge = wildclaw.Judge("baseten", "https://inference.baseten.co/v1", "openai/gpt-oss-120b")
    router = wildclaw.SearchRouter([wildclaw.SearchAllocation("tavily", 2, 5)], {"tavily": "search-key"})
    with wildclaw.open_relay("127.0.0.1", "127.0.0.1", judge, "judge-key", router, "base", "task") as env:
        search_token = env["HALO_WILDCLAW_SEARCH_TOKEN"]
        judge_token = env["HALO_WILDCLAW_JUDGE_TOKEN"]
        assert search_token != judge_token
        assert "search-key" not in env.values() and "judge-key" not in env.values()
        judge_url = env["HALO_WILDCLAW_JUDGE_URL"] + "/chat/completions"
        judge_body = {"model": judge.model, "messages": [{"role": "user", "content": "Grade this"}]}
        with pytest.raises(HTTPError) as exc:
            post(judge_url, search_token, judge_body)
        assert exc.value.code == 403
        assert post(env["HALO_WILDCLAW_SEARCH_URL"], search_token, {"query": "site:example.org"}) == {"results": []}
        assert post(judge_url, judge_token, judge_body)["choices"][0]["message"]["content"] == "0.75"
    assert seen == [("https://api.tavily.com/search", "search-key"), (judge.url + "/chat/completions", "judge-key")]
    assert "site:example.org" not in json.dumps(router.provenance())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
