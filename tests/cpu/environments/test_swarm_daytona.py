"""Check the lifecycle and worker boundary of the Daytona grading adapter."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from competition import swarm_daytona
from halo.environments.sandbox.limits import ProgramLimits
from halo.environments.sandbox.results import SandboxInfraError


def _executor(sandbox):
    return SimpleNamespace(
        client=SimpleNamespace(create=Mock(return_value=sandbox)),
        params_type=lambda **params: params,
        limits=ProgramLimits(memory_limit_mb=1024, compile_timeout=10, compile_memory_limit_mb=1024),
    )


def test_daytona_rejects_an_unconfirmed_firewall_and_deletes_the_sandbox():
    sandbox = SimpleNamespace(network_block_all=False, refresh_data=Mock(), delete=Mock(), fs=Mock())
    session = swarm_daytona.DaytonaSession(_executor(sandbox))

    with pytest.raises(SandboxInfraError, match="outbound firewall"):
        session.write_file("input.txt", "example")

    assert session.executor.client.create.call_args.args[0]["network_block_all"] is True
    assert session.executor.client.create.call_args.args[0]["public"] is False
    sandbox.fs.upload_file.assert_not_called()
    sandbox.delete.assert_called_once()
    session.close()
    sandbox.delete.assert_called_once()


def test_daytona_rounds_the_sdk_timeout_and_uses_a_private_runner(monkeypatch):
    process = Mock(return_value=SimpleNamespace(exit_code=0, result="reply"))
    sandbox = SimpleNamespace(network_block_all=True, refresh_data=Mock(), delete=Mock(), fs=Mock(),
                              process=SimpleNamespace(exec=process))
    session = swarm_daytona.DaytonaSession(_executor(sandbox))
    monkeypatch.setattr(swarm_daytona, "encode", lambda _: "request")
    monkeypatch.setattr(swarm_daytona, "decode_reply", lambda reply: reply)

    with session:
        assert session.exchange(object(), deadline=2.25) == "reply"
        assert process.call_args.kwargs["timeout"] == 33
        assert "sudo -n install -m 600" in process.call_args.args[0]
    sandbox.delete.assert_called_once()


def test_daytona_retries_a_transient_cleanup_conflict(monkeypatch):
    conflict = RuntimeError("temporary conflict")
    conflict.status_code = 409
    sandbox = SimpleNamespace(delete=Mock(side_effect=[conflict, None]))
    session = swarm_daytona.DaytonaSession(_executor(sandbox))
    session.sandbox = sandbox
    monkeypatch.setattr(swarm_daytona.time, "sleep", Mock())

    session.close()

    assert sandbox.delete.call_count == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
