"""Verify the host-only WildClawBench provider adapters."""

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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
