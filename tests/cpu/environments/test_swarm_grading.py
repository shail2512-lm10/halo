"""Public observations and private verdicts for a standard-I/O swarm problem."""

import pytest

from halo.environments.sandbox.base import SandboxExecutor
from halo.environments.sandbox.results import SandboxInfraError, SandboxResult
from halo.environments.tasks.coding import swarm_grading
from halo.environments.tasks.coding.grading import GradingSpec
from halo.environments.tasks.coding.swarm_grading import private_passed, public_feedback


class FixtureSandbox(SandboxExecutor):
    isolated = True

    def open_session(self):
        raise NotImplementedError

    def run(self, code, *, stdin, **kwargs):
        if code == "unavailable":
            return SandboxResult(error="worker lost")
        if code == "timeout":
            return SandboxResult(timed_out=True)
        if code == "malformed":
            return SandboxResult(returncode=1, stderr="SyntaxError")
        return SandboxResult(returncode=0, stdout=stdin if code == "echo" else "example")


PUBLIC = [{"input": "example", "output": "example"}]
PRIVATE = [{"input": "private", "output": "private"}]


@pytest.mark.parametrize(
    ("program", "expected"),
    [("echo", True), ("example only", False), ("malformed", False), ("timeout", False), ("", False)],
)
def test_private_grader_returns_only_binary_verdict(program, expected):
    spec = GradingSpec(sandbox=FixtureSandbox())
    assert "Passed 1/1" in public_feedback("example only", PUBLIC, spec)
    assert private_passed(program, PRIVATE, spec) is expected


@pytest.mark.parametrize("grade", [public_feedback, private_passed])
def test_backend_loss_is_retryable_and_unconfined_executor_is_refused(grade):
    sandbox = FixtureSandbox()
    spec = GradingSpec(sandbox=sandbox)
    with pytest.raises(SandboxInfraError):
        grade("unavailable", PRIVATE, spec)
    sandbox.isolated = False
    with pytest.raises(ValueError, match="isolat"):
        grade("echo", PRIVATE, spec)


def test_sandbox_builder_applies_memory_time_and_output_limits(monkeypatch):
    calls = []

    class ObservedSandbox(FixtureSandbox):
        def run(self, code, *, timeout, **kwargs):
            calls.append(timeout)
            return SandboxResult(stdout="x" * 100, returncode=0)

    def factory(backend, *, memory_limit_mb):
        assert (backend, memory_limit_mb) == ("bubblewrap", 256)
        return ObservedSandbox()

    monkeypatch.setattr(swarm_grading, "build_sandbox", factory)
    spec = swarm_grading.build_swarm_grading("bubblewrap", memory_limit_mb=256, timeout=1.25, max_output_size=8)
    assert "OUTPUT LIMIT EXCEEDED" in public_feedback("long output", PUBLIC, spec)
    assert calls == [1.25]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
