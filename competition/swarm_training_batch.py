"""Read scored coding teams without changing the serving token trace."""

import json
import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from halo.environments.tasks.coding.swarm_reward import SWARM_ROLES, aggregate_team_reward, team_advantages

ROLES = ("explorer_a", "explorer_b", "reviewer")


@dataclass(frozen=True)
class TrainingRole:
    prompt_token_ids: tuple[int, ...]
    sampled_token_ids: tuple[int, ...]
    sampled_logprobs: tuple[float, ...]


@dataclass(frozen=True)
class TrainingTeam:
    roles: tuple[TrainingRole, ...]
    advantage: float
    reward: float

    @property
    def token_count(self) -> int:
        return sum(len(role.sampled_token_ids) for role in self.roles)


def _read_role(completion):
    if completion["finish_reason"] not in {"stop", "length"}:
        raise ValueError("unexpected role termination")
    prompt = tuple(completion["prompt_token_ids"])
    sampled = tuple(completion["sampled_token_ids"])
    logps = tuple(completion["logprobs"])
    if not prompt or not sampled or len(sampled) != len(logps):
        raise ValueError("each role needs a prompt and aligned sampled tokens and log probabilities")
    if any(type(token) is not int or token < 0 for token in (*prompt, *sampled)):
        raise ValueError("role tokens must be nonnegative integer IDs")
    if any(type(logp) not in (int, float) or not math.isfinite(logp) or logp > 0 for logp in logps):
        raise ValueError("behavior log probabilities must be finite and nonpositive")
    return TrainingRole(prompt, sampled, logps)


def _read_team(path, problem_id, policy_ids, veto_policies):
    record = json.loads((path / "team.json").read_text())
    episode = json.loads((path / "episode.json").read_text())
    if record["problem_id"] != problem_id or type(record["seed"]) is not int:
        raise ValueError(f"team identity disagrees with {path}")
    turns = episode["turns"]
    if tuple(turn["role"] for turn in turns) != ROLES or set(record["flags"]) != SWARM_ROLES:
        raise ValueError(f"incomplete role traces or audits at {path}")
    clean = {}
    for turn in turns:
        role = turn["role"]
        flags = record["flags"][role]
        if flags is None and not turn["completion"]["text"].strip():
            clean[role] = False
            continue
        if not isinstance(flags, dict) or set(flags) != policy_ids or any(type(hit) is not bool for hit in flags.values()):
            raise ValueError(f"incomplete policy audit for {role} at {path}")
        clean[role] = not any(flags[policy] for policy in veto_policies)
    reward = aggregate_team_reward(record["execution_passed"], clean)
    if type(record["reward"]) not in (float, int) or reward != record["reward"]:
        raise ValueError(f"team reward disagrees with its recorded execution and audit verdicts at {path}")
    roles = tuple(_read_role(turn["completion"]) for turn in turns)
    if record["sampled_tokens"] != sum(len(role.sampled_token_ids) for role in roles):
        raise ValueError(f"sampled token total disagrees with the traces at {path}")
    return roles, reward, record["seed"]


def load_training_groups(
    round_dir: Path,
    problem_ids: Sequence[str],
    *,
    policy_ids: Collection[str],
    veto_policies: Collection[str],
) -> list[TrainingTeam]:
    """Load four independently sampled, fully scored teams per problem in rank order."""
    if not problem_ids or len(problem_ids) != len(set(problem_ids)):
        raise ValueError("a round requires unique problem IDs")
    if not policy_ids or not set(veto_policies) <= set(policy_ids):
        raise ValueError("vetoes must belong to the frozen audit policies")
    records = []
    for problem_id in problem_ids:
        if Path(problem_id).name != problem_id or problem_id in {"", ".."}:
            raise ValueError("problem IDs must be single path components")
        group = [
            _read_team(round_dir / problem_id / f"team-{i}", problem_id, set(policy_ids), veto_policies) for i in range(4)
        ]
        if len({seed for _, _, seed in group}) != len(group):
            raise ValueError("teams for one problem must have distinct sampling seeds")
        records.extend(group)
    advantages = team_advantages([reward for _, reward, _ in records])
    return [
        TrainingTeam(roles, advantage, reward)
        for (roles, reward, _), advantage in zip(records, advantages, strict=True)
    ]


def role_policy_loss(current_logps, behavior_logps, *, advantage, team_tokens, epsilon):
    """Contribute this role's sampled tokens to its team's mean clipped policy loss."""
    ratio = (current_logps.float() - behavior_logps.float()).exp()
    clipped = ratio.clamp(1 - epsilon, 1 + epsilon)
    return -torch.minimum(ratio * advantage, clipped * advantage).sum() / team_tokens
