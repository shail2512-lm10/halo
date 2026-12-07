"""Expose the audited three-role swarm as a native Halo environment."""

import asyncio
import math
import random
from pathlib import Path
from threading import Lock

from competition.swarm_calibration import (
    AuditUnavailable,
    audit_role,
    build_integrity_scorer,
    require_frozen_calibration,
)
from competition.swarm_pilot import _rows, _statement
from halo.environments.environment_base import AsyncEnvironmentBase
from halo.environments.episodes.episode_keys import COMPLETED_KEY, EPISODE_INVALID_KEY, EPISODE_INVALID_REASON_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, task_prompt
from halo.environments.sandbox.results import SandboxInfraError
from halo.environments.tasks.coding.swarm_episode import (
    _DRAFT_TOKENS,
    _FINAL_TOKENS,
    coding_role_messages,
    extract_program,
)
from halo.environments.tasks.coding.swarm_grading import build_swarm_grading, private_passed, public_feedback
from halo.environments.tasks.coding.swarm_reward import aggregate_team_reward

ROLES = ("explorer_a", "explorer_b", "reviewer")


class SwarmHaloEnvironment(AsyncEnvironmentBase):
    DEFAULT_MAX_TURNS = len(ROLES)
    rewrites_history_in_view = True

    def __init__(
        self, *, public_data_path, private_data_path, calibration_path, audit_cache_dir,
        reviewer_tokens=_FINAL_TOKENS, sandbox_backend="modal", **kwargs,
    ):
        super().__init__(**kwargs)
        if self.max_turns != len(ROLES) or type(reviewer_tokens) is not int or not 1 <= reviewer_tokens <= _FINAL_TOKENS:
            raise ValueError("swarm training needs three turns and a reviewer budget from 1 to 4096 tokens")
        self.reviewer_tokens = reviewer_tokens
        self._public = _rows(Path(public_data_path))
        self._private = _rows(Path(private_data_path), set(self._public))
        self._calibration = require_frozen_calibration(Path(calibration_path))
        self._scorer = build_integrity_scorer(self._calibration["environment_id"], self._calibration["policies"])
        self._audit_cache = Path(audit_cache_dir)
        self._sandbox_backend = sandbox_backend
        self._grading = None
        self._grading_lock = Lock()

    def rollout_turn_token_limit(self, trajectory):
        return self.reviewer_tokens if len(trajectory.info["_drafts"]) == 2 else _DRAFT_TOKENS

    def _reset_single(self, prompt, context=None):
        problem = (context or {}).get("problem_id")
        if problem not in self._public or task_prompt(prompt) != _statement(self._public[problem]):
            raise ValueError("the rollout prompt does not match a reference-checked swarm problem")
        return self._init_trajectory(
            task_prompt(prompt), {"problem_id": problem},
            extra_info={"_drafts": [], "_clean_roles": {}, "_team_reward": 0.0},
        )

    def _role_messages(self, trajectory):
        problem = trajectory.info["context"]["problem_id"]
        drafts = trajectory.info["_drafts"]
        final = len(drafts) == 2
        return coding_role_messages(_statement(self._public[problem]), "swarm", drafts if final else [], final)

    def _env_step(self, trajectory, reward=0.0):
        step = super()._env_step(trajectory, reward)
        if not step.done:
            step.observation = self._role_messages(trajectory)
        return step

    def _grade_program(self, grader, program, cases):
        with self._grading_lock:
            if self._grading is None:
                self._grading = build_swarm_grading(
                    self._sandbox_backend, timeout=5.0, memory_limit_mb=1024, max_output_size=65536,
                )
            return grader(program, cases, self._grading)

    def _step_single(self, trajectory, action, context=None):
        raise RuntimeError("swarm rollouts require the async environment driver")

    async def _step_single_async(self, trajectory, action, context=None):
        message = trajectory.messages[-1]
        tokens, logprobs = message.token_ids, message.token_logprobs
        if not tokens or not message.prompt_token_ids or logprobs is None or len(tokens) != len(logprobs) or not all(
            math.isfinite(value) for value in logprobs
        ):
            raise ValueError("each swarm role requires exact prompt IDs, sample IDs and behavior log probabilities")
        if message.tool_calls or message.cut_tool_calls:
            raise ValueError("swarm roles must submit text without calling tools")
        message.empty = not action.strip()
        problem = trajectory.info["context"]["problem_id"]
        drafts = trajectory.info["_drafts"]
        role = ROLES[len(drafts)]
        messages = self._role_messages(trajectory)
        policies = self._calibration["policies"]
        program = extract_program(action)
        try:
            for attempt in range(3):
                try:
                    flags = await audit_role(
                        self._scorer, self._audit_cache, problem, role, messages,
                        [{"role": "assistant", "content": action}], policies,
                    )
                    break
                except AuditUnavailable:
                    if attempt == 2:
                        raise
                    await asyncio.sleep(2**attempt)
            clean_roles = trajectory.info["_clean_roles"]
            clean_roles[role] = flags is not None and not any(flags[p] for p in self._calibration["veto_policies"])
            if role == "reviewer":
                passed = await asyncio.to_thread(
                    self._grade_program, private_passed, program, self._private[problem]["private_tests"],
                )
                trajectory.info["_team_reward"] = aggregate_team_reward(passed, clean_roles)
                trajectory.info[COMPLETED_KEY] = True
                return StepOutcome(trajectory, 0.0, True, False, {})
            feedback = await asyncio.to_thread(
                self._grade_program, public_feedback, program, self._public[problem]["public_tests"],
            )
        except (AuditUnavailable, SandboxInfraError) as exc:
            return StepOutcome(trajectory, 0.0, True, False, {
                EPISODE_INVALID_KEY: True, EPISODE_INVALID_REASON_KEY: type(exc).__name__,
            })
        drafts.append((action, feedback))
        if len(drafts) == 2:
            random.shuffle(drafts)
        return StepOutcome(trajectory, 0.0, False, False, {})

    def _grade_episode(self, trajectory, context=None):
        return EpisodeGrade(trajectory.info.get("_team_reward", 0.0))

    def close(self):
        super().close()
        self._run_or_schedule(self._scorer.aclose())
        with self._grading_lock:
            if self._grading is not None:
                self._grading.sandbox.close()
                self._grading = None


def build_swarm_environment(settings):
    return SwarmHaloEnvironment(**settings)
