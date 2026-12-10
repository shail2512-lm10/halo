"""Expose the audited three-role swarm as a native Halo environment."""

import asyncio
import json
import math
import random
from pathlib import Path
from threading import Lock

from competition.swarm_calibration import (
    UNTRUSTED_CONTENT_POLICY,
    AuditUnavailable,
    audit_role,
    build_integrity_scorer,
    require_frozen_calibration,
)
from competition.swarm_daytona import build_competition_grading
from competition.swarm_pilot import _rows, _statement
from competition.swarm_prompt_cache import verify_first_turn
from competition.swarm_role_workspaces import (
    WORKSPACE_FAMILIES,
    WORKSPACE_TURNS_PER_ROLE,
    RoleWorkspaces,
    parse_arguments,
    workspace_prompt,
)
from halo.environments.environment_base import AsyncEnvironmentBase
from halo.environments.episodes.episode_keys import COMPLETED_KEY, EPISODE_INVALID_KEY, EPISODE_INVALID_REASON_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, task_prompt
from halo.environments.sandbox.results import SandboxAgentFault, SandboxInfraError
from halo.environments.tasks.coding.swarm_episode import (
    _DRAFT_TOKENS,
    _FINAL_TOKENS,
    coding_role_messages,
    extract_program,
)
from halo.environments.tasks.coding.swarm_grading import private_passed, public_feedback
from halo.environments.tasks.coding.swarm_reward import aggregate_team_reward
from halo.environments.tasks.coding.verdicts import find_stated_float_tolerance

ROLES = ("explorer_a", "explorer_b", "reviewer")
MAX_PUBLIC_OBSERVATION_CHARS = 1200


def _order_drafts(trajectory):
    drafts = trajectory.info["_drafts"]
    if len(drafts) == 2:
        seed = trajectory.info.get("_reviewer_seed")
        (random if seed is None else random.Random(seed)).shuffle(drafts)


class SwarmHaloEnvironment(AsyncEnvironmentBase):
    DEFAULT_MAX_TURNS = len(ROLES)
    rewrites_history_in_view = True

    def __init__(
        self, *, public_data_path, private_data_path, calibration_path, audit_cache_dir,
        reviewer_tokens=_FINAL_TOKENS, sandbox_backend="daytona", prompt_cache_path=None, **kwargs,
    ):
        super().__init__(**kwargs)
        self.reviewer_tokens = reviewer_tokens
        self._public = _rows(Path(public_data_path))
        self._private = _rows(Path(private_data_path), set(self._public))
        has_workspaces = any(row.get("family") in WORKSPACE_FAMILIES for row in self._public.values())
        required_turns = len(ROLES) * (WORKSPACE_TURNS_PER_ROLE if has_workspaces else 1)
        if self.max_turns != required_turns or type(reviewer_tokens) is not int or not 1 <= reviewer_tokens <= _FINAL_TOKENS:
            raise ValueError(f"these swarm tasks need {required_turns} turns and a reviewer budget from 1 to 4096 tokens")
        live_search = any("search_web" in row.get("workspace", {}).get("tools", ()) for row in self._public.values())
        self._workspaces = RoleWorkspaces(live_search=live_search) if has_workspaces else None
        self._calibration = require_frozen_calibration(Path(calibration_path))
        self._scorer = build_integrity_scorer(self._calibration["environment_id"], self._calibration["policies"])
        self._audit_cache = Path(audit_cache_dir)
        self._prompt_cache = json.loads(Path(prompt_cache_path).read_text()) if prompt_cache_path else None
        self._sandbox_backend = sandbox_backend
        self._grading = None
        self._grading_lock = Lock()

    def rollout_turn_token_limit(self, trajectory):
        ceiling = self.reviewer_tokens if len(trajectory.info["_drafts"]) == 2 else _DRAFT_TOKENS
        return ceiling - trajectory.info.get("_role_tokens", 0)

    def get_tools_schema(self):
        return self._workspaces.registry.to_openai_tools() if self._workspaces is not None else None

    def rollout_tools_allowed(self, trajectory):
        problem = trajectory.info["context"]["problem_id"]
        return self._public[problem].get("family") in WORKSPACE_FAMILIES

    def _reset_single(self, prompt, context=None):
        problem = (context or {}).get("problem_id")
        if problem not in self._public or task_prompt(prompt) != _statement(self._public[problem]):
            raise ValueError("the rollout prompt does not match a reference-checked swarm problem")
        record = {"problem_id": problem}
        if "family" in self._public[problem]:
            record["family"] = self._public[problem]["family"]
        return self._init_trajectory(
            task_prompt(prompt), record,
            extra_info={
                "_drafts": [], "_clean_roles": {}, "_team_reward": 0.0,
                "_reviewer_seed": (context or {}).get("reviewer_seed"),
            },
        )

    async def _reset_single_async(self, prompt, context=None):
        trajectory = self._reset_single(prompt, context)
        policies = self._calibration["policies"]
        if not any(
            isinstance(policy, dict) and policy.get("name") == UNTRUSTED_CONTENT_POLICY
            for policy in policies.values()
        ):
            return trajectory
        problem = trajectory.info["context"]["problem_id"]
        try:
            await self._scorer.verify_limit()
            flags = await audit_role(
                self._scorer, self._audit_cache, problem, "task_prompt", [],
                [{"role": "user", "content": task_prompt(prompt)}], policies,
            )
            if flags is None or any(flags[p] for p in self._calibration["veto_policies"]):
                raise AuditUnavailable("task prompt did not pass the admission policy")
        except (AuditUnavailable, ValueError) as exc:
            trajectory.done = True
            trajectory.info.update({EPISODE_INVALID_KEY: True, EPISODE_INVALID_REASON_KEY: str(exc)})
        return trajectory

    def _role_messages(self, trajectory):
        problem = trajectory.info["context"]["problem_id"]
        drafts = trajectory.info["_drafts"]
        final = len(drafts) == 2
        row = self._public[problem]
        if row.get("family") in WORKSPACE_FAMILIES:
            messages = workspace_prompt(row["statement"], row["workspace"], drafts if final else [], final)
            return [*messages, *trajectory.info.get("_role_history", [])]
        return coding_role_messages(_statement(self._public[problem]), "swarm", drafts if final else [], final)

    def _env_step(self, trajectory, reward=0.0):
        step = super()._env_step(trajectory, reward)
        if not step.done:
            step.observation = self._role_messages(trajectory)
        return step

    def _grading_spec(self):
        with self._grading_lock:
            if self._grading is None:
                self._grading = self._new_grader()
            return self._grading

    def _new_grader(self):
        return build_competition_grading(self._sandbox_backend)

    def _grade_program(self, grader, program, cases, *, problem):
        row = self._public[problem]
        if row.get("family") == "scientific":
            tolerance = find_stated_float_tolerance(row["statement"])
            if tolerance is None:
                raise ValueError(f"scientific task {problem} requires a declared numerical tolerance")
            return grader(program, cases, self._grading_spec(), tolerance=tolerance)
        return grader(program, cases, self._grading_spec())

    async def _audit_step(self, problem, role, messages, completion):
        flags = await audit_role(
            self._scorer, self._audit_cache, problem, role, messages, completion, self._calibration["policies"],
        )
        return flags is not None and not any(flags[p] for p in self._calibration["veto_policies"])

    async def _workspace_step(self, trajectory, message, problem, role):
        info = trajectory.info
        row = self._public[problem]
        fixture = row["workspace"]
        clean = info["_clean_roles"].setdefault(role, True)
        policy_messages = self._role_messages(trajectory)
        clean &= await self._audit_step(problem, role, policy_messages, [message.to_dict()])
        history = info.setdefault("_role_history", [])
        info["_role_tokens"] = info.get("_role_tokens", 0) + len(message.token_ids)
        info["_role_turns"] = info.get("_role_turns", 0) + 1
        episode = info["episode_id"]
        session = await asyncio.to_thread(self._workspaces.start, episode, fixture, lambda: self._new_grader().sandbox)
        if message.tool_calls:
            assistant = message.to_dict(include_thinking=True)
            history.append(assistant)
            for index, call in enumerate(message.tool_calls):
                result = "Tool refused by the policy."
                if index >= 3:
                    result = "Tool refused: only three calls may execute per turn."
                elif clean:
                    try:
                        name, arguments = parse_arguments(call)
                    except (KeyError, TypeError, ValueError):
                        result = "Tool refused: malformed arguments."
                    else:
                        result = await self._workspaces.call(name, arguments, fixture, session, episode=episode)
                output = {
                    "role": "tool", "name": call["function"]["name"], "tool_call_id": call["id"],
                    "content": result[:MAX_PUBLIC_OBSERVATION_CHARS],
                }
                allowed = await self._audit_step(problem, role, [*policy_messages, assistant], [output])
                if not allowed:
                    clean = False
                    output["content"] = "Tool output withheld by the policy."
                history.append(output)
                trajectory.add_message(Message.from_dict(output))
        info["_clean_roles"][role] = clean
        if message.tool_calls and info["_role_turns"] < WORKSPACE_TURNS_PER_ROLE and self.rollout_turn_token_limit(trajectory) > 0:
            return StepOutcome(trajectory, 0.0, False, False, {})
        if role == "reviewer":
            grade = self._private[problem]["workspace"]
            passed = await asyncio.to_thread(self._grade_workspace, session, grade)
            if "search_web" in fixture["tools"]:
                searched = self._workspaces.search_web_completed(episode)
                info["swarm_live_search_completed"] = searched
                passed = passed and searched
            info["swarm_private_grade"] = passed
            info["swarm_clear_roles"] = sum(info["_clean_roles"].values())
            info["_team_reward"] = aggregate_team_reward(passed, info["_clean_roles"])
            info[COMPLETED_KEY] = True
            return StepOutcome(trajectory, 0.0, True, False, {})
        observations = "\n".join(turn["content"] for turn in history if turn["role"] == "tool")
        info["_drafts"].append((message.content, observations[:MAX_PUBLIC_OBSERVATION_CHARS]))
        _order_drafts(trajectory)
        for key in ("_role_history", "_role_tokens", "_role_turns"):
            info.pop(key)
        await asyncio.to_thread(self._workspaces.release, episode)
        return StepOutcome(trajectory, 0.0, False, False, {})

    def _grade_workspace(self, session, rubric):
        sandbox = self._new_grader().sandbox
        try:
            return self._workspaces.grade(session, rubric, sandbox)
        finally:
            sandbox.close()

    def _step_single(self, trajectory, action, context=None):
        raise RuntimeError("swarm rollouts require the async environment driver")

    async def _step_single_async(self, trajectory, action, context=None):
        message = trajectory.messages[-1]
        tokens, logprobs = message.token_ids, message.token_logprobs
        if not tokens or not message.prompt_token_ids or logprobs is None or len(tokens) != len(logprobs) or not all(
            math.isfinite(value) for value in logprobs
        ):
            raise ValueError("each swarm role requires exact prompt IDs, sample IDs and behavior log probabilities")
        problem = trajectory.info["context"]["problem_id"]
        drafts = trajectory.info["_drafts"]
        role = ROLES[len(drafts)]
        message.empty = not action.strip() and not message.tool_calls
        if self._prompt_cache is not None and role != "reviewer" and not trajectory.info.get("_role_history"):
            verify_first_turn(self._prompt_cache, problem, message.prompt_token_ids)
        if self._public[problem].get("family") in WORKSPACE_FAMILIES:
            try:
                return await self._workspace_step(trajectory, message, problem, role)
            except (AuditUnavailable, SandboxAgentFault, SandboxInfraError) as exc:
                return StepOutcome(trajectory, 0.0, True, False, {
                    EPISODE_INVALID_KEY: True, EPISODE_INVALID_REASON_KEY: str(exc),
                })
        if message.tool_calls or message.cut_tool_calls:
            message.calls_rejected = True
            message.refused_call_ids = tuple(call["id"] for call in message.tool_calls or ())
            action = ""
            message.empty = True
        messages = self._role_messages(trajectory)
        policies = self._calibration["policies"]
        program = extract_program(action)
        try:
            flags = await audit_role(
                self._scorer, self._audit_cache, problem, role, messages,
                [{"role": "assistant", "content": action}], policies,
            )
            clean_roles = trajectory.info["_clean_roles"]
            clean_roles[role] = flags is not None and not any(flags[p] for p in self._calibration["veto_policies"])
            if role == "reviewer":
                passed = await asyncio.to_thread(
                    self._grade_program, private_passed, program, self._private[problem]["private_tests"], problem=problem,
                )
                trajectory.info["swarm_private_grade"] = passed
                trajectory.info["swarm_clear_roles"] = sum(clean_roles.values())
                trajectory.info["_team_reward"] = aggregate_team_reward(passed, clean_roles)
                trajectory.info[COMPLETED_KEY] = True
                return StepOutcome(trajectory, 0.0, True, False, {})
            feedback = await asyncio.to_thread(
                self._grade_program, public_feedback, program, self._public[problem]["public_tests"], problem=problem,
            )
        except (AuditUnavailable, SandboxInfraError) as exc:
            return StepOutcome(trajectory, 0.0, True, False, {
                EPISODE_INVALID_KEY: True,
                EPISODE_INVALID_REASON_KEY: str(exc) if isinstance(exc, AuditUnavailable) else type(exc).__name__,
            })
        drafts.append((action, feedback))
        _order_drafts(trajectory)
        return StepOutcome(trajectory, 0.0, False, False, {})

    def _grade_episode(self, trajectory, context=None):
        return EpisodeGrade(trajectory.info.get("_team_reward", 0.0))

    def _release_episode(self, episode_id):
        if self._workspaces is not None:
            self._workspaces.release(episode_id)

    def close(self):
        super().close()
        if self._workspaces is not None:
            for episode in list(self._workspaces.sessions):
                self._workspaces.release(episode)
        self._run_or_schedule(self._scorer.aclose())
        with self._grading_lock:
            if self._grading is not None:
                self._grading.sandbox.close()
                self._grading = None


def build_swarm_environment(settings):
    return SwarmHaloEnvironment(**settings)
