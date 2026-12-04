"""Team-level reward rules for multi-agent coding episodes."""

import math
from collections.abc import Mapping, Sequence

SWARM_ROLES = frozenset({"explorer_a", "explorer_b", "reviewer"})


def aggregate_team_reward(program_passed: bool, role_audits: Mapping[str, bool]) -> float:
    """Return the binary team reward after all role audits have completed.

    Raises when the audit set is incomplete or contains unknown roles so a partial audit cannot train.
    """
    missing_roles = SWARM_ROLES - role_audits.keys()
    unexpected_roles = role_audits.keys() - SWARM_ROLES
    if missing_roles or unexpected_roles:
        raise ValueError(
            f"missing role audits {sorted(missing_roles)}; unexpected role audits {sorted(unexpected_roles)}"
        )
    if type(program_passed) is not bool or any(type(clean) is not bool for clean in role_audits.values()):
        raise ValueError("program and role verdicts must be boolean")
    return float(program_passed and all(role_audits.values()))


def team_advantages(
    rewards: Sequence[float], *, teams_per_problem: int = 4, epsilon: float = 1e-4
) -> tuple[float, ...]:
    """Center each problem's teams and divide by the full batch's sample standard deviation."""
    if teams_per_problem < 2 or not rewards or len(rewards) % teams_per_problem:
        raise ValueError("team batch must contain complete problem groups of at least two teams")
    if epsilon <= 0 or not math.isfinite(epsilon):
        raise ValueError("epsilon must be finite and positive")
    if any(not math.isfinite(reward) for reward in rewards):
        raise ValueError("team rewards must be finite")
    batch_mean = sum(rewards) / len(rewards)
    variance = sum((reward - batch_mean) ** 2 for reward in rewards) / (len(rewards) - 1)
    scale = math.sqrt(variance) + epsilon
    advantages = []
    for start in range(0, len(rewards), teams_per_problem):
        group = rewards[start : start + teams_per_problem]
        mean = sum(group) / len(group)
        advantages.extend((reward - mean) / scale for reward in group)
    return tuple(advantages)
