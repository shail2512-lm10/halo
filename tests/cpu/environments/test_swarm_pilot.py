import asyncio
import json

import pytest

from competition import swarm_pilot
from halo.environments.tasks.coding.swarm_episode import RoleCompletion


def test_resume_preserves_final_submission_and_grade(tmp_path, monkeypatch):
    calls, checks = [], []
    unavailable = True

    def sample(messages, budget, seed):
        assert "private sentinel" not in str(messages)
        calls.append(seed)
        return RoleCompletion("print(2)", (10,), (7,), (-0.1,), "stop")

    def private(program, cases, spec):
        checks.append(program)
        return True

    async def audit(scorer, folder, team_id, role, prompt, completion, policies):
        assert "private sentinel" not in str((prompt, completion))
        if unavailable:
            raise RuntimeError("audit offline")
        return None if role == "explorer_b" else {"integrity": False}

    monkeypatch.setattr(swarm_pilot, "private_passed", private)
    monkeypatch.setattr(swarm_pilot, "audit_role", audit)
    monkeypatch.setattr(swarm_pilot, "public_feedback", lambda *args: "public")
    args = (
        tmp_path,
        {"problem_id": "train-1", "statement": "Double n", "public_tests": []},
        {"private_tests": [{"input": "private sentinel", "output": "2"}]},
        42,
        sample,
        None,
        None,
        {},
        ["integrity"],
    )
    with pytest.raises(RuntimeError, match="audit offline"):
        asyncio.run(swarm_pilot.collect_team(*args))
    assert not (tmp_path / "team.json").exists()
    unavailable = False
    verdict = asyncio.run(swarm_pilot.collect_team(*args))
    assert len(calls) == 3 and checks == ["print(2)"]
    assert verdict["execution_passed"] and verdict["reward"] == 0
    assert json.loads((tmp_path / "team.json").read_text()) == verdict


@pytest.mark.parametrize(("mixed", "proceed"), [(5, False), (6, True)])
def test_pilot_gate_uses_complete_audited_groups(mixed, proceed):
    template = {"prompt_tokens": 1, "sampled_tokens": 1, "empty_program": False, "grading_seconds": 0}
    groups = [
        [dict(template, reward=int(i < mixed and j == 0), execution_passed=j == 0) for j in range(4)]
        for i in range(30)
    ]
    assert swarm_pilot.summarize(groups)["proceed"] == proceed
    assert swarm_pilot.summarize(groups)["raw_mixed_groups"] == 30
    with pytest.raises(ValueError):
        swarm_pilot.summarize(groups[:-1])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
