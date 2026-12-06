import hashlib
import json
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from competition import swarm_training_modal, swarm_training_step
from competition.swarm_training_batch import TrainingRole, load_training_groups, role_policy_loss
from competition.swarm_training_rollout import _bounded_generate
from competition.swarm_training_step import _role_logprobs, run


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
    def create(*args, image, gpu, **kwargs):
        assert gpu == "H200:4"
        assert image is swarm_training_modal.hopper_image
        return sandbox

    monkeypatch.setattr(swarm_training_modal.modal.Sandbox, "create", create)

    with pytest.raises(RuntimeError, match="exit status 137"):
        swarm_training_modal._train(tmp_path, tmp_path, tmp_path, world_size=4, trainer_gpu="H200")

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

    def train(source, folder, target, world_size, *, trainer_gpu, policy_lag):
        assert policy_lag == 0
        updates.append((source.name, folder.name, target.name))
        return {"status": "updated"}

    rollouts = SimpleNamespace(with_options=lambda **kwargs: SimpleNamespace(remote=collect))
    monkeypatch.setattr(swarm_training_modal, "rollouts", rollouts)
    monkeypatch.setattr(swarm_training_modal, "_train", train)
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "unused")

    swarm_training_modal.main(
        "test", "authored:test", str(calibration), mixed_reward_retries=1, start_checkpoint=start_checkpoint,
        rollout_gpu=rollout_gpu, prefetch_depth=0,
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


@pytest.mark.parametrize("outcome", ["mixed", "tied", "trainer error"])
def test_async_rollouts_overlap_the_optimizer_and_use_at_most_one_update_of_lag(tmp_path, monkeypatch, outcome):
    calibration = tmp_path / "frozen.json"
    calibration.write_text("{}")
    events = []

    def collect(folder, data, preflight, frozen, checkpoint, revision, ids, seed, reviewer_tokens, rollout_gpu):
        assert rollout_gpu == "H200"
        events.append(("collect", Path(folder).name, revision, seed))
        return {"mixed_groups": 1}

    def spawn(folder, data, preflight, frozen, checkpoint, revision, ids, seed, reviewer_tokens, rollout_gpu):
        assert rollout_gpu == "H200"
        events.append(("spawn", Path(folder).name, revision, seed))

        def get():
            events.append(("join",))
            return {"mixed_groups": int(outcome == "mixed")}

        return SimpleNamespace(get=get, cancel=lambda: events.append(("cancel",)))

    def train(source, folder, target, world_size, *, trainer_gpu, policy_lag):
        assert trainer_gpu == "B200"
        events.append(("train", source.name, folder.name, policy_lag))
        if outcome == "trainer error":
            raise RuntimeError("trainer failed")
        return {"status": "updated"}

    handle = SimpleNamespace(remote=collect, spawn=spawn)
    monkeypatch.setattr(swarm_training_modal, "rollouts", SimpleNamespace(with_options=lambda **kw: handle))
    monkeypatch.setattr(swarm_training_modal, "_train", train)
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "unused")

    if outcome == "trainer error":
        with pytest.raises(RuntimeError, match="trainer failed"):
            swarm_training_modal.main("test", "authored:test", str(calibration), steps=3)
    else:
        swarm_training_modal.main("test", "authored:test", str(calibration), steps=3)

    assert events[:3] == [
        ("collect", "round-0", swarm_training_modal.REVISION, 42),
        ("spawn", "round-1-prefetch", swarm_training_modal.REVISION, 94),
        ("train", swarm_training_modal.REVISION, "round-0", 0),
    ]
    if outcome == "trainer error":
        assert events[3:] == [("cancel",)]
        return
    assert events[3] == ("join",)
    if outcome == "mixed":
        assert events[4:-1] == [
            ("spawn", "round-2-prefetch", "swarm-train-test-1", 98),
            ("train", "swarm-train-test-1", "round-1-prefetch", 1),
            ("join",), ("train", "swarm-train-test-2", "round-2-prefetch", 1),
        ]
    else:
        assert events[4:-1] == [
            ("collect", "round-1", "swarm-train-test-1", 46), ("spawn", "round-2-prefetch", "swarm-train-test-1", 98),
            ("train", "swarm-train-test-1", "round-1", 0), ("join",),
            ("collect", "round-2", "swarm-train-test-2", 50), ("train", "swarm-train-test-2", "round-2", 0),
        ]
    assert events[-1] == ("collect", "round-3", "swarm-train-test-3", 54)


def test_checkpoint_cache_accepts_only_the_expected_behavior_policy(tmp_path, monkeypatch):
    batch = tmp_path / "batch"
    batch.mkdir()
    frozen = batch / "frozen.json"
    frozen.write_text("{}")
    manifest = {
        "checkpoint": "parent", "revision": "parent", "problem_ids": ["authored:test"],
        "frozen_sha256": hashlib.sha256(frozen.read_bytes()).hexdigest(),
    }
    (batch / "round.json").write_text(json.dumps(manifest))
    (batch / "rollouts.json").write_text(json.dumps({"checkpoint": "parent", "revision": "parent"}))
    parent, source, target = (tmp_path / name for name in ("parent", "current", "output"))
    source.mkdir()
    target.mkdir()
    (source / "swarm_update.json").write_text(json.dumps({"checkpoint": source.name, "identity": {"source": str(parent)}}))
    identity = {
        "source": str(source), "round_sha256": hashlib.sha256((batch / "round.json").read_bytes()).hexdigest(),
        "learning_rate": 1e-6, "epsilon": 0.2, "policy_lag": 1, "trainer_gpu": "H200",
    }
    (target / "swarm_update.json").write_text(json.dumps({"identity": identity}))
    monkeypatch.setattr(swarm_training_step, "require_frozen_calibration", lambda _: {"policies": [], "veto_policies": []})
    monkeypatch.setattr(swarm_training_step, "load_training_groups", lambda *args, **kwargs: [])
    monkeypatch.setenv("RANK", "1")

    run(source, batch, target, 1e-6, 0.2, policy_lag=1, trainer_gpu="H200")
    with pytest.raises(ValueError, match="different update"):
        run(source, batch, target, 1e-6, 0.2, policy_lag=1)
    with pytest.raises(ValueError, match="rollout revision"):
        run(source, batch, target, 1e-6, 0.2)
    (source / "swarm_update.json").write_text(json.dumps({"checkpoint": source.name, "identity": {"source": "/other"}}))
    with pytest.raises(ValueError, match="rollout revision"):
        run(source, batch, target, 1e-6, 0.2, policy_lag=1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
