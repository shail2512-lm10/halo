import json
from http.client import HTTPConnection
from threading import Thread
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest

from competition.swarm_eval_gateway import build_gateway


class _Engine:
    def __init__(self, revision="pinned-revision"):
        self.revision = SimpleNamespace(remote=lambda: revision)
        self.generate = SimpleNamespace(remote=self._generate)
        self.generate_stream = SimpleNamespace(remote_gen=self._stream)
        self.requests = []

    def _generate(self, payload):
        self.requests.append(payload)
        if payload["messages"][0]["content"] == "upstream failure":
            raise HTTPError("http://127.0.0.1:8000", 429, "credentials or details", {}, None)
        return {"model": payload["model"], "choices": []}

    def _stream(self, payload):
        self.requests.append(payload)
        yield {"model": payload["model"], "choices": [{"delta": {"content": "hello"}}]}
        yield "[DONE]"


@pytest.fixture
def gateway():
    engine = _Engine()
    with build_gateway(0, "checkpoint", "pinned-revision", engine) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield engine, server.server_port
        finally:
            server.shutdown()
            thread.join()


def _request(port, method, path, body=None, host=None):
    connection = HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        headers = {
            "Content-Type": "application/json",
            "Authorization": "Bearer not-logged",
        }
        if host is not None:
            headers["Host"] = host
        connection.request(method, path, json.dumps(body) if body is not None else None, headers)
        response = connection.getresponse()
        return response.status, json.loads(response.read())
    finally:
        connection.close()


def test_gateway_verifies_revision_and_forwards_to_pinned_checkpoint(gateway, capsys):
    engine, port = gateway
    assert _request(port, "GET", "/v1/models") == (
        200,
        {"object": "list", "data": [
            {"object": "model", "id": "checkpoint", "owned_by": "halo", "revision": "pinned-revision"},
        ]},
    )
    payload = {"model": "checkpoint", "messages": [{"role": "user", "content": "private prompt"}], "temperature": 0.4}
    assert _request(port, "POST", "/v1/chat/completions", payload) == (200, {"model": "checkpoint", "choices": []})
    assert engine.requests == [payload]
    captured = capsys.readouterr()
    assert "private prompt" not in captured.err
    assert "not-logged" not in captured.err


def test_gateway_rejects_other_models_and_nonchat_routes(gateway):
    engine, port = gateway
    payload = {"model": "checkpoint", "messages": [{"role": "user", "content": "hello"}]}
    assert _request(port, "GET", "/server_info")[0] == 404
    assert _request(port, "GET", "/v1/models", host="other.example")[0] == 403
    assert _request(port, "POST", "/v1/chat/completions", dict(payload, model="other"))[0] == 400
    assert _request(port, "POST", "/v1/chat/completions", dict(payload, stream=True))[0] == 400
    assert _request(port, "POST", "/v1/chat/completions", [payload])[0] == 400
    assert engine.requests == []


def test_gateway_verification_and_backend_errors(gateway):
    engine, port = gateway
    with pytest.raises(ValueError, match="revision"):
        build_gateway(0, "checkpoint", "expected", engine)
    payload = {"model": "checkpoint", "messages": [{"role": "user", "content": "upstream failure"}]}
    code, response = _request(port, "POST", "/v1/chat/completions", payload)
    assert code == 429
    assert "credentials or details" not in json.dumps(response)


def test_authenticated_gateway_streams_frames_and_rejects_missing_credentials():
    token = "a" * 40
    engine = _Engine()
    with build_gateway(0, "checkpoint", "pinned-revision", engine, token=token, allowed_host="docker.test") as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
        try:
            payload = {"model": "checkpoint", "messages": [], "stream": True}
            headers = {"Host": f"docker.test:{server.server_port}", "Content-Type": "application/json"}
            connection.request("POST", "/v1/chat/completions", json.dumps(payload), headers)
            response = connection.getresponse()
            assert response.status == 401
            response.read()
            assert not engine.requests
            headers["Authorization"] = f"Bearer {token}"
            connection.request("POST", "/v1/chat/completions", json.dumps(payload), headers)
            response = connection.getresponse()
            assert response.status == 200
            assert response.getheader("Content-Type") == "text/event-stream"
            parts = response.read().splitlines()
            assert json.loads(parts[0].removeprefix(b"data: "))["choices"][0]["delta"]["content"] == "hello"
            assert parts[-2:] == [b"data: [DONE]", b""]
        finally:
            connection.close()
            server.shutdown()
            thread.join()


def test_gateway_refuses_implicit_or_unprotected_network_binding():
    for address in ("0.0.0.0", "192.168.0.1", "8.8.8.8"):
        with pytest.raises(ValueError, match="private|authenticated"):
            build_gateway(0, "checkpoint", "pinned-revision", _Engine(), bind=address)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
