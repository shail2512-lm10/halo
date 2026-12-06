import json
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from competition import swarm_training_modal
from competition.swarm_training_batch import TrainingRole, load_training_groups, role_policy_loss
from competition.swarm_training_rollout import _bounded_generate
from competition.swarm_training_step import _role_logprobs


def _record(root, index, reward, token_counts):
    folder = Path(root) / "problem" / f"team-{index}"
    folder.mkdir(parents=True)
    roles = ("explorer_a", "explorer_b", "reviewer")
    turns = [
        {
            "role": role,
            "completion": {
                "text": "answer",
                "prompt_token_ids": [7, 8],
                "sampled_token_ids": [9] * count,
                "logprobs": [-1.0] * count,
                "finish_reason": "stop",
            },
        }
        for role, count in zip(roles, token_counts, strict=True)
    ]
    (folder / "episode.json").write_text(json.dumps({"turns": turns}))
    team = {
        "problem_id": "problem",
        "seed": index,
        "reward": reward,
        "execution_passed": bool(reward),
        "flags": {role: {"a": False, "b": False} for role in roles},
        "sampled_tokens": sum(token_counts),
    }
    (folder / "team.json").write_text(json.dumps(team))
    return folder, team


def test_audited_teams_get_one_advantage_and_equal_total_weight(tmp_path):
    for index, reward in enumerate((0, 0, 1, 1)):
        _record(tmp_path, index, reward, (1, 2, 2 + index))
    teams = load_training_groups(tmp_path, ["problem"], policy_ids={"a", "b"}, veto_policies={"a", "b"})
    assert [team.token_count for team in teams] == [5, 6, 7, 8]
    assert teams[0].advantage < 0 < teams[-1].advantage
    for team in teams:
        deltas = []
        pieces = []
        for role in team.roles:
            current = torch.full((len(role.sampled_token_ids),), -1.0, requires_grad=True)
            deltas.append(current)
            pieces.append(role_policy_loss(
                current, torch.full_like(current, -1.0), advantage=team.advantage,
                team_tokens=team.token_count, epsilon=0.2,
            ))
        loss = sum(pieces)
        loss.backward()
        assert loss.item() == pytest.approx(-team.advantage)
        assert sum(delta.grad.sum().item() for delta in deltas) == pytest.approx(-team.advantage)


def test_uniform_groups_and_incomplete_audits(tmp_path):
    records = [_record(tmp_path, index, 0, (1, 1, 1)) for index in range(4)]
    teams = load_training_groups(tmp_path, ["problem"], policy_ids={"a", "b"}, veto_policies={"a"})
    assert all(team.advantage == 0 for team in teams)
    folder, first = records[0]
    first["flags"]["reviewer"].pop("b")
    (folder / "team.json").write_text(json.dumps(first))
    with pytest.raises(ValueError, match="audit"):
        load_training_groups(tmp_path, ["problem"], policy_ids={"a", "b"}, veto_policies={"a"})


def test_clip_obeys_advantage_sign():
    current = torch.tensor([-0.3, -1.7], requires_grad=True)
    behavior = torch.tensor([-1.0, -1.0])
    role_policy_loss(current, behavior, advantage=1, team_tokens=2, epsilon=0.2).backward()
    assert current.grad[0] == 0
    assert current.grad[1] < 0


def test_replay_scores_first_and_last_sample_without_scoring_the_prompt():
    class Model:
        def __call__(self, *, input_ids, logits_to_keep, use_cache):
            assert input_ids.tolist() == [[7, 8, 2]]
            assert logits_to_keep == 2
            assert use_cache is False
            return SimpleNamespace(logits=torch.tensor([[[0.0, 1.0, 2.0], [1.0, 2.0, 0.0]]]))

    role = TrainingRole((7, 8), (2, 1), (-1.0, -1.0))
    result = _role_logprobs(Model(), role, torch.device("cpu"))
    expected = torch.tensor([0.0, 1.0, 2.0]).log_softmax(dim=0)[2]
    torch.testing.assert_close(result, expected.expand(2))


def test_smoke_budget_limits_only_the_reviewer():
    budgets = []

    def generate(messages, max_tokens, seed):
        budgets.append(max_tokens)
        return TrainingRole((7, 8), (2,), (-1.0,))

    _bounded_generate(generate, 1500, [], 2048, 0)
    _bounded_generate(generate, 1500, [], 4096, 1)
    assert budgets == [2048, 1500]


def test_trainer_reports_worker_exit_code_and_releases_sandbox(tmp_path, monkeypatch):
    terminated = []
    process = SimpleNamespace(stdout=StringIO(""), wait=lambda: 137)
    sandbox = SimpleNamespace(
        exec=lambda *args, **kwargs: process,
        terminate=lambda *, wait: terminated.append(wait),
    )
    monkeypatch.setattr(swarm_training_modal.modal.Sandbox, "create", lambda *args, **kwargs: sandbox)

    with pytest.raises(RuntimeError, match="exit status 137"):
        swarm_training_modal._train(tmp_path, tmp_path, tmp_path, world_size=4)

    assert terminated == [True]


@pytest.mark.parametrize(("start_checkpoint", "rollout_gpu"), [("", ""), ("swarm-train-source-1", "H100")])
def test_tied_round_retries_the_same_checkpoint_with_an_unused_seed(tmp_path, monkeypatch, start_checkpoint, rollout_gpu):
    calibration = tmp_path / "frozen.json"
    calibration.write_text("{}")
    collected = []
    updates = []

    def collect(folder, data, preflight, frozen, checkpoint, revision, ids, seed, reviewer_tokens, rollout_gpu):
        name = Path(folder).name
        collected.append((name, checkpoint, seed, rollout_gpu))
        return {"mixed_groups": int(name != "round-1")}

    def train(source, folder, target, world_size):
        updates.append((source.name, folder.name, target.name))
        return {"status": "updated"}

    rollouts = SimpleNamespace(with_options=lambda **kwargs: SimpleNamespace(remote=collect))
    monkeypatch.setattr(swarm_training_modal, "rollouts", rollouts)
    monkeypatch.setattr(swarm_training_modal, "_train", train)
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "unused")

    swarm_training_modal.main(
        "test", "authored:test", str(calibration), mixed_reward_retries=1, start_checkpoint=start_checkpoint,
        rollout_gpu=rollout_gpu,
    )

    assert collected == [
        ("round-0", start_checkpoint or swarm_training_modal.BASE, 42, rollout_gpu),
        ("round-1", "swarm-train-test-1", 46, rollout_gpu),
        ("round-1-retry-1", "swarm-train-test-1", 58, rollout_gpu),
        ("round-2", "swarm-train-test-2", 50, rollout_gpu),
    ]
    assert updates == [
        (start_checkpoint or swarm_training_modal.REVISION, "round-0", "swarm-train-test-1"),
        ("swarm-train-test-1", "round-1-retry-1", "swarm-train-test-2"),
    ]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
