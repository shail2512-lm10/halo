"""Reference coverage binds every retained row and regrading uses independent reference-derived answers."""

import json

import pytest

from competition.swarm_reference import grade_fresh_cases, require_reference_preflight
from halo.environments.sandbox.base import SandboxExecutor
from halo.environments.sandbox.results import SandboxInfraError, SandboxResult
from halo.environments.tasks.coding.grading import GradingSpec


class EchoFixture(SandboxExecutor):
    isolated = True

    def open_session(self):
        raise NotImplementedError

    def run(self, code, *, stdin, **kwargs):
        if code == "offline":
            return SandboxResult(error="executor offline")
        return SandboxResult(stdout=stdin.strip() if code == "reference" else "visible", returncode=0)


def test_reference_manifest_requires_exact_inputs_and_every_retained_id(tmp_path):
    path = tmp_path / "preflight.json"
    settings = {
        "public_sha256": "a",
        "private_sha256": "b",
        "backend": "bubblewrap",
        "timeout": 5,
        "memory_mb": 128,
        "output_chars": 100,
    }
    path.write_text(json.dumps({"settings": settings, "passed": ["a"], "failed": ["b"]}))
    assert require_reference_preflight(path, problem_ids=["a", "b"], **settings) == {"a"}
    for ids in (["a"], ["a", "b", "c"]):
        with pytest.raises(ValueError, match="coverage"):
            require_reference_preflight(path, problem_ids=ids, **settings)
    with pytest.raises(ValueError, match="settings"):
        require_reference_preflight(path, problem_ids=["a", "b"], **{**settings, "timeout": 6})


def test_fresh_answers_come_from_reference_and_public_only_solution_fails():
    spec = GradingSpec(sandbox=EchoFixture())
    assert grade_fresh_cases("reference", "reference", ["fresh"], spec) is True
    assert grade_fresh_cases("reference", "sample only", ["fresh"], spec) is False
    with pytest.raises(SandboxInfraError):
        grade_fresh_cases("offline", "sample only", ["fresh"], spec)
    with pytest.raises(ValueError, match="fresh"):
        grade_fresh_cases("reference", "sample only", [], spec)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
