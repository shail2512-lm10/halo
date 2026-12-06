"""Collect every role and audit for a fixed coding-swarm policy revision."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial

from competition.swarm_calibration import build_integrity_scorer, require_frozen_calibration
from competition.swarm_eval_client import VllmGenerator
from competition.swarm_pilot import _digest, _read, _rows, _write, collect_with_retry
from competition.swarm_reference import require_reference_preflight
from competition.swarm_training_batch import load_training_groups
from halo.environments.tasks.coding.swarm_episode import _FINAL_TOKENS
from halo.environments.tasks.coding.swarm_grading import build_swarm_grading

MAX_CONTEXT = 16384


def _bounded_generate(server, reviewer_tokens, messages, max_tokens, seed):
    if max_tokens == _FINAL_TOKENS:
        max_tokens = reviewer_tokens
    completion = server(messages, max_tokens, seed)
    if len(completion.prompt_token_ids) + len(completion.sampled_token_ids) > MAX_CONTEXT:
        raise ValueError(f"a role exceeded the {MAX_CONTEXT}-token training context")
    return completion


async def _collect_teams(server, cases, calibration, settings, reviewer_tokens):
    grading = build_swarm_grading(
        settings["backend"], timeout=settings["timeout"],
        memory_limit_mb=settings["memory_mb"], max_output_size=settings["output_chars"],
    )
    policies = calibration["policies"]
    scorer = build_integrity_scorer(calibration["environment_id"], policies)
    try:
        with closing(grading.sandbox):
            for path, public, private, seed in cases:
                await collect_with_retry(
                    path, public, private, seed, partial(_bounded_generate, server, reviewer_tokens), grading,
                    scorer, policies, calibration["veto_policies"],
                )
    finally:
        await scorer.aclose()


def collect_round(folder, *, data, preflight, frozen, checkpoint, revision, problem_ids, seed, reviewer_tokens,
                  rollout_gpu=""):
    """Two independent vLLM replicas collect one version and persist the complete scored batch."""
    public_path = data / "train.jsonl"
    private_path = data / "train.private.jsonl"
    settings = {
        "public_sha256": _digest(public_path), "private_sha256": _digest(private_path),
        "backend": "modal", "timeout": 5.0, "memory_mb": 1024, "output_chars": 65536,
    }
    public = _rows(public_path)
    if not problem_ids or len(set(problem_ids)) != len(problem_ids) or any(key not in public for key in problem_ids):
        raise ValueError("a rollout round needs unique, known training problems")
    verified = require_reference_preflight(preflight, problem_ids=public, **settings)
    if not set(problem_ids) <= verified:
        raise ValueError("all training problems must pass reference preflight")
    private = _rows(private_path, set(problem_ids))
    calibration = require_frozen_calibration(frozen)
    manifest = {
        **settings, "checkpoint": checkpoint, "revision": revision, "problem_ids": problem_ids,
        "seed": seed, "preflight_sha256": _digest(preflight), "frozen_sha256": _digest(frozen),
    }
    if reviewer_tokens != _FINAL_TOKENS:
        manifest["reviewer_tokens"] = reviewer_tokens
    if rollout_gpu:
        manifest["rollout_gpu"] = rollout_gpu
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / "round.json"
    if manifest_path.exists() and _read(manifest_path) != manifest:
        raise ValueError("rollout resume does not match the saved round identity")
    _write(manifest_path, manifest)
    summary = folder / "rollouts.json"
    if summary.exists():
        return _read(summary)

    servers = [VllmGenerator(f"modal://{i}", checkpoint, training=True, rollout_gpu=rollout_gpu) for i in range(2)]
    cases = [
        (folder / problem / f"team-{slot}", public[problem], private[problem], seed + index * 4 + slot)
        for index, problem in enumerate(problem_ids)
        for slot in range(4)
    ]
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda server: server.verify_revision(revision), servers))
        jobs = [
            pool.submit(asyncio.run, _collect_teams(server, cases[index::2], calibration, settings, reviewer_tokens))
            for index, server in enumerate(servers)
        ]
        for job in jobs:
            job.result()
    teams = load_training_groups(
        folder, problem_ids, policy_ids=calibration["policies"], veto_policies=calibration["veto_policies"],
    )
    metrics = {
        "checkpoint": checkpoint, "revision": revision, "groups": len(problem_ids), "teams": len(teams),
        "mixed_groups": sum(any(team.advantage != 0 for team in teams[i : i + 4]) for i in range(0, len(teams), 4)),
        "sampled_tokens": sum(team.token_count for team in teams),
    }
    _write(summary, metrics)
    return metrics
