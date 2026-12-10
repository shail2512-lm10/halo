import asyncio
import json
from collections import defaultdict
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from competition import swarm_halo_environment
from competition.swarm_halo_train import SwarmTeamTrainer, invalidate_incomplete_groups, team_row_advantages
from competition.swarm_training_batch import role_policy_loss
from halo.environments.episodes.reasoning_effort import EpisodeEffort
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.episode_loop import RolloutResult, TurnGeneration, play_episode
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer


@pytest.mark.parametrize("veto", [False, True])
def test_native_episode_preserves_role_isolation_budgets_capture_and_team_gate(monkeypatch, tmp_path, veto):
    public, private = tmp_path / "public.jsonl", tmp_path / "private.jsonl"
    case = {"input": "1", "output": "1"}
    problem = {"problem_id": "original", "statement": "Echo the integer.", "public_tests": [case]}
    public.write_text(json.dumps(problem) + "\n")
    private.write_text(json.dumps({"problem_id": "original", "private_tests": [{"input": "99", "output": "99"}]}) + "\n")
    calibration = {"environment_id": "fake", "policies": {"a": {}}, "veto_policies": ["a"]}
    seen, audited, released = [], [], []

    async def audit(scorer, cache_dir, problem_id, role, messages, completion, policies):
        assert problem_id == "original"
        audited.append((role, messages, completion[0]["content"]))
        return {"a": veto and role == "explorer_b"}

    async def close():
        released.append("scorer")

    async def generate(messages, config, effort):
        assert config.tools_allowed is False
        seen.append((messages, config.max_tokens))
        slot = len(seen)
        return TurnGeneration(
            f"print({slot})", [], "", 1, "stop", token_ids=[slot], token_logprobs=[-0.1 * slot],
            prompt_token_ids=[100 + slot],
        )

    def private_grade(program, tests, spec):
        assert program == "print(3)" and tests[0]["input"] == "99"
        return True

    monkeypatch.setattr(swarm_halo_environment, "require_frozen_calibration", lambda _: calibration)
    monkeypatch.setattr(swarm_halo_environment, "build_integrity_scorer", lambda *_: SimpleNamespace(aclose=close))
    monkeypatch.setattr(swarm_halo_environment, "audit_role", audit)
    monkeypatch.setattr(swarm_halo_environment, "public_feedback", lambda program, *args: f"Public feedback {program}")
    monkeypatch.setattr(swarm_halo_environment, "private_passed", private_grade)
    grader = SimpleNamespace(sandbox=SimpleNamespace(close=lambda: released.append("sandbox")))
    monkeypatch.setattr(swarm_halo_environment, "build_competition_grading", lambda *args, **kwargs: grader)
    env = swarm_halo_environment.SwarmHaloEnvironment(
        public_data_path=public, private_data_path=private, calibration_path=tmp_path / "calibration.json",
        audit_cache_dir=tmp_path / "audit", reviewer_tokens=2800,
    )
    result = asyncio.run(play_episode(
        env, swarm_halo_environment._statement(problem), {"problem_id": "original"},
        EpisodeEffort("medium", None, 4096, 8192), generate, RolloutConfig(),
        log_prefix="test", keep_lost=lambda _: False,
    ))
    env.close()

    assert [limit for _, limit in seen] == [2048, 2048, 2800]
    assert seen[0][0] == seen[1][0]
    assert all(f"Public feedback print({slot})" in seen[2][0][-1]["content"] for slot in (1, 2))
    assert all("99" not in messages[-1]["content"] for messages, _ in seen)
    assert [role for role, _, _ in audited] == ["explorer_a", "explorer_b", "reviewer"]
    assert [messages for _, messages, _ in audited] == [messages for messages, _ in seen]
    assert result.trajectory.total_reward == float(not veto)
    assert result.trajectory.info["context"] == {"problem_id": "original"}
    messages = [message for message in result.trajectory.messages if message.role == "assistant"]
    assert [message.prompt_token_ids for message in messages] == [[101], [102], [103]]
    assert [message.token_ids for message in messages] == [[1], [2], [3]]
    assert [message.token_logprobs[0] for message in messages] == pytest.approx([-0.1, -0.2, -0.3])
    assert set(released) == {"scorer", "sandbox"}


def test_native_dapo_team_weights_match_custom_loss_on_unequal_roles():
    assert issubclass(SwarmTeamTrainer, DistributedAsyncEnvironmentalGRPOTrainer)
    counts = torch.tensor([1, 2, 4, 2, 3, 1, 0])
    teams = torch.tensor([0, 0, 0, 1, 1, 1, -1])
    advantages = torch.tensor([1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 0.0])
    mask = torch.arange(4).unsqueeze(0) < counts.unsqueeze(1)
    current = torch.full(mask.shape, -1.0, requires_grad=True)
    old = torch.full_like(current, -1.0)
    scaled = team_row_advantages(advantages, teams, mask, team_count=2, valid_world_teams=torch.tensor(2))
    native = -((current - old).exp() * scaled[:, None] * mask).sum() / mask.sum()
    reference = sum(
        role_policy_loss(current[row, mask[row]], old[row, mask[row]], advantage=advantage, team_tokens=tokens, epsilon=0.2)
        for row, (advantage, tokens) in enumerate([(1, 7)] * 3 + [(-1, 6)] * 3)
    ) / 2
    torch.testing.assert_close(torch.autograd.grad(native, current)[0], torch.autograd.grad(reference, current)[0])


def test_missing_policy_verdict_drops_only_the_affected_four_team_group():
    results = [RolloutResult("problem") for _ in range(8)]
    results[2].error = "missing policy verdict"
    invalidate_incomplete_groups(results, 4)
    assert [result.counts_toward_baseline for result in results] == [False] * 4 + [True] * 4
    assert all("missing policy verdict" in result.error for result in results[:4])


def test_tied_native_round_preserves_adam_weights_moments_and_step(monkeypatch):
    monkeypatch.delenv("SWARM_STOP_AFTER_FIRST", raising=False)
    trainer = object.__new__(SwarmTeamTrainer)
    trainer.async_config = SimpleNamespace(zero_gradient_round_limit=2)
    trainer._metrics = {"train": defaultdict(list)}
    trainer._tr_loss_before_step = torch.tensor(0.0)
    trainer._tr_loss = torch.tensor(0.0)
    parameter = torch.nn.Parameter(torch.ones(1, dtype=torch.bfloat16))
    optimizer = AdamWBF16([{"params": [parameter], "param_names": ["parameter"]}], lr=0.1)
    trainer.optimizer = optimizer
    trainer._install_nonfinite_step_skip()

    def step(number, advantages):
        loss_mask = torch.ones(4, 1, dtype=torch.bool)
        trainer._track_zero_gradient_round(advantages, None, loss_mask, [])
        parameter.grad = advantages[:1].to(parameter.dtype)
        trainer._device_skip = (number, torch.tensor(False))
        trainer._verdict_norm = parameter.grad.float().norm()
        optimizer.step()
        trainer._settle_device_verdict()

    mixed = torch.tensor([1.0, 1.0, -1.0, -1.0])
    step(1, mixed)
    previous = parameter.detach().clone()
    previous_state = deepcopy(optimizer.state[parameter])
    assert previous_state["step"] == 1

    step(2, torch.zeros(4))
    torch.testing.assert_close(parameter, previous, rtol=0, atol=0)
    torch.testing.assert_close(optimizer.state[parameter], previous_state, rtol=0, atol=0)

    step(3, mixed)
    assert not torch.equal(parameter, previous)
    assert optimizer.state[parameter]["step"] == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
