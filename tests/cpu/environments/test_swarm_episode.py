"""The swarm and solo workflows spend the same generation and execution budgets."""

import pytest

from halo.environments.tasks.coding.swarm_episode import RoleCompletion, run_episode


@pytest.mark.parametrize("workflow", ["solo", "swarm"])
def test_episode_preserves_role_context_and_commits_one_answer(workflow):
    calls = []
    executed = []
    drafts = ["```python\nprint(111)\n```", "```python\nprint(222)", "```python\nprint(333)\n```"]

    def generate(messages, max_tokens, seed):
        calls.append((messages, max_tokens, seed))
        return RoleCompletion(drafts[len(calls) - 1], (10,), (20,), (-0.5,), "stop")

    def run_public(program):
        executed.append(program)
        return f"public observation {len(executed)}"

    episode = run_episode("public problem", workflow, 42, generate, run_public)
    assert [limit for _, limit, _ in calls] == [2048, 2048, 4096]
    assert len({seed for _, _, seed in calls}) == 3
    assert executed == ["print(111)", ""]
    assert episode.final_program == "print(333)"
    assert episode.turns[-1].public_result is None
    assert [t.completion.text for t in episode.turns] == drafts
    assert ("public observation 1" in str(calls[1][0])) == (workflow == "solo")
    assert ("print(111)" in str(calls[1][0])) == (workflow == "solo")
    assert "public observation 1" in str(calls[2][0])
    assert "public observation 2" in str(calls[2][0])
    assert "print(222)" in str(calls[2][0])
    if workflow == "swarm":
        assert calls[0][0] == calls[1][0]


def test_rejects_misaligned_behavior_logprobs_before_feedback():
    def mismatched(*args):
        return RoleCompletion("pass", (11,), (20, 21), (-0.4,), "stop")

    with pytest.raises(ValueError, match="log probabilit"):
        run_episode("task", "swarm", 7, mismatched, lambda _: pytest.fail("unexpected execution"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
