"""Check outside model fallback and provider-wide budget accounting."""

from urllib.error import HTTPError

import pytest

from competition import swarm_outside_models as outside


def test_rate_limited_provider_falls_back_and_skips_its_cooldown(monkeypatch):
    monkeypatch.setenv("BASETEN_API_KEY", "primary")
    monkeypatch.setenv("NEBIUS_TOKEN_FACTORY_API_KEY", "backup")
    routes = (outside.OutsideModel("baseten", "model-a"), outside.OutsideModel("nebius", "model-b"))
    calls = []

    def post(route, secret, body):
        calls.append((route.provider, secret))
        if route == routes[0]:
            raise HTTPError(route.url, 429, "rate limit", {"Retry-After": "30"}, None)
        return {"usage": {"prompt_tokens": 20, "completion_tokens": 10}}

    monkeypatch.setattr(outside, "post_chat", post)
    router = outside.OutsideModels(routes)
    body = {"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 128}
    assert router.run(routes, body)[0] == routes[1]
    assert router.run(routes, body)[0] == routes[1]
    assert calls == [("baseten", "primary"), ("nebius", "backup"), ("nebius", "backup")]
    assert router.snapshot()[1]["completion_tokens"] == 20


def test_models_on_one_provider_share_the_same_request_cap(monkeypatch):
    monkeypatch.setenv("BASETEN_API_KEY", "fixture")
    routes = tuple(outside.OutsideModel("baseten", model, requests=1) for model in ("model-a", "model-b"))
    monkeypatch.setattr(
        outside, "post_chat", lambda *_: {"usage": {"prompt_tokens": 20, "completion_tokens": 10}},
    )
    router = outside.OutsideModels(routes)
    body = {"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 128}
    router.complete(routes[0], body)
    with pytest.raises(outside.CapacityError, match="configured local limit"):
        router.complete(routes[1], body)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
