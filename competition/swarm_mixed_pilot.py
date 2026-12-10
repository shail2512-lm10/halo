"""Measure six four-team groups per family against the pinned Glimmer base."""

import argparse
import asyncio
import hashlib
import logging
import time
from pathlib import Path

import aiohttp

from competition.swarm_eval_client import VllmGenerator
from competition.swarm_halo_environment import WORKSPACE_TURNS_PER_ROLE, SwarmHaloEnvironment
from competition.swarm_mixture import FAMILIES, PILOT_TASKS, PREFLIGHT_SECONDS, TEAMS_PER_GROUP, mixed_group
from competition.swarm_modal import BASE, REVISION
from competition.swarm_pilot import _digest, _read, _rows, _statement, _write
from competition.swarm_reference import require_reference_preflight
from competition.swarm_role_workspaces import WORKSPACE_FAMILIES
from halo.environments.episodes.episode_keys import EPISODE_INVALID_REASON_KEY
from halo.environments.episodes.reasoning_effort import bind_episode_effort
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.engine_wire import build_payload, turn_from_chat_completion
from halo.environments.rollouts.episode_loop import play_episode

logger = logging.getLogger(__name__)


def _seed(problem, team, turn):
    return int.from_bytes(hashlib.sha256(f"{problem}:{team}:{turn}".encode()).digest()[:4]) % 2**31


async def _play(env, session, server, row, team):
    problem = row["problem_id"]
    context = {"problem_id": problem}
    if server.checkpoint != BASE:
        context["reviewer_seed"] = _seed(problem, team, "reviewer")
    config = RolloutConfig(
        model_name=server.checkpoint, capture_token_ids=True, temperature=1.0, top_p=1.0, max_tokens=4096,
        max_episode_tokens=8192, request_timeout=240,
    )
    effort = bind_episode_effort(
        context, env, max_tokens=config.max_tokens, max_episode_tokens=config.max_episode_tokens,
        max_thinking_tokens=None, max_answer_tokens=None,
    )
    turn = 0

    async def request(messages, rollout, episode_effort):
        nonlocal turn
        payload = build_payload(messages, rollout, tools=env.get_tools_schema(), reasoning_effort=episode_effort.level)
        payload["seed"] = _seed(problem, team, turn)
        turn += 1
        if server.modal_engine is not None:
            data = await server.modal_engine.generate.remote.aio(payload)
        else:
            async with session.post(server.endpoint, json=payload, timeout=aiohttp.ClientTimeout(total=240)) as response:
                response.raise_for_status()
                data = await response.json()
        if data.get("model") != server.checkpoint:
            raise ValueError("the engine did not return the pinned checkpoint")
        return turn_from_chat_completion(data, rollout)

    try:
        async with asyncio.timeout(config.episode_timeout):
            played = await play_episode(
                env, _statement(row), context, effort, request, config, log_prefix=f"pilot {problem}",
                keep_lost=lambda _: False,
            )
        trajectory = played.trajectory
        diagnostics = {
            "private_grade": trajectory.info.get("swarm_private_grade"),
            "clear_roles": trajectory.info.get("swarm_clear_roles"),
            "truncated_turns": sum(message.truncated for message in trajectory.messages if message.role == "assistant"),
            "tool_calls": sum(len(message.tool_calls or ()) for message in trajectory.messages if message.role == "assistant"),
            "sampled_tokens": played.generated,
        }
        if trajectory.episode_invalid:
            return None, trajectory.info.get(EPISODE_INVALID_REASON_KEY, "invalid episode"), diagnostics
        if trajectory.truncated:
            return None, "truncated", diagnostics
        return trajectory.total_reward, None, diagnostics
    except Exception as exc:
        logger.exception("Pilot team %s/%s failed", problem, team)
        return None, type(exc).__name__, None


async def _collect_groups(
    env, session, servers, public, selected, out, manifest, minimum=None, parallel=1, max_new=None,
    retry_incomplete=False,
):
    out.mkdir(parents=True, exist_ok=True)
    settings, results_path = out / "run.json", out / "groups.json"
    manifest = {**manifest, "selection": selected}
    if settings.exists() and _read(settings) != manifest:
        raise ValueError("pilot inputs changed; choose a fresh output directory")
    _write(settings, manifest)
    results = _read(results_path) if results_path.exists() else []
    indexed = {row["problem_id"]: row for row in results}
    order = {key: index for index, key in enumerate(selected)}
    if len(indexed) != len(results) or not indexed.keys() <= order.keys():
        raise ValueError("recorded pilot groups do not match the frozen selection")

    async def play_group(key):
        started = time.monotonic()
        row = public[key]
        previous = indexed.get(key)
        outcomes = list(zip(previous["teams"], previous["causes"], previous["diagnostics"], strict=True)) if previous else [
            (None, None, None) for _ in range(TEAMS_PER_GROUP)
        ]
        missing = [team for team, (score, _, _) in enumerate(outcomes) if score is None]
        retried = await asyncio.gather(*[
            _play(env, session, servers[team % len(servers)], row, team) for team in missing
        ])
        for team, outcome in zip(missing, retried, strict=True):
            outcomes[team] = outcome
        reward = [score for score, _, _ in outcomes]
        return {
            "problem_id": key, "family": row["family"], "teams": reward,
            "causes": [cause for _, cause, _ in outcomes],
            "rollout_seconds": (previous["rollout_seconds"] if previous else 0) + time.monotonic() - started,
            "diagnostics": [details for _, _, details in outcomes], "parallel_group_limit": parallel,
        }

    mixed = sum(mixed_group(group["teams"]) for group in results)
    pending = [
        key for key in selected if key not in indexed or (retry_incomplete and None in indexed[key]["teams"])
    ][:max_new]
    for start in range(0, len(pending), parallel):
        if minimum is not None and mixed >= minimum:
            break
        groups = [asyncio.create_task(play_group(key)) for key in pending[start : start + parallel]]
        try:
            for finished in asyncio.as_completed(groups):
                group = await finished
                mixed += mixed_group(group["teams"])
                indexed[group["problem_id"]] = group
                results = sorted(indexed.values(), key=lambda row: order[row["problem_id"]])
                _write(results_path, results)
                logger.info("Pilot %d/%d %s %s: %s", len(results), len(selected), group["family"], group["problem_id"],
                            group["teams"])
        finally:
            for group in groups:
                group.cancel()
            await asyncio.gather(*groups, return_exceptions=True)
    return results


async def _retest_deficits(env, session, servers, public, unused, output, manifest, results):
    attempts = []
    for family in FAMILIES:
        prior = sum(mixed_group(row["teams"]) for row in results if row["family"] == family)
        if prior < 2:
            choices = sorted(key for key in unused if public[key]["family"] == family)[:PILOT_TASKS]
            attempts.append((prior, family, choices))
    attempts.sort(key=lambda attempt: attempt[0])
    while attempts:
        remaining = []
        for prior, family, choices in attempts:
            retest = await _collect_groups(
                env, session, servers, public, choices, output / "retests" / f"{family}-1",
                {**manifest, "prior_mixed": prior}, 2 - prior, max_new=1,
            )
            if len(retest) < len(choices) and prior + sum(mixed_group(row["teams"]) for row in retest) < 2:
                remaining.append((prior, family, choices))
        attempts = remaining


async def collect(args):
    split = "valid" if args.checkpoint != BASE else "train"
    paths = args.data / f"{split}.jsonl", args.data / f"{split}.private.jsonl"
    public = _rows(paths[0])
    checked = require_reference_preflight(
        args.preflight, problem_ids=public, public_sha256=_digest(paths[0]), private_sha256=_digest(paths[1]),
        backend="daytona", timeout=5.0, memory_mb=1024, output_chars=65536,
    )
    selected = []
    families = (args.retest_family,) if args.retest_family else FAMILIES
    offset = PILOT_TASKS * args.retest_index
    for family in families:
        available = sorted(key for key in checked if public[key]["family"] == family)
        if len(available) < offset + PILOT_TASKS:
            raise ValueError(f"need six reference-verified pilot tasks for {family}")
        selected.extend(available[offset : offset + PILOT_TASKS])
    revision = REVISION if args.checkpoint == BASE else args.checkpoint
    servers = [VllmGenerator(endpoint, args.checkpoint, training=True) for endpoint in args.endpoint]
    for server in servers:
        await asyncio.to_thread(server.verify_revision, revision)
    env = SwarmHaloEnvironment(
        public_data_path=paths[0], private_data_path=paths[1], calibration_path=args.calibration,
        audit_cache_dir=args.out / "audits", prompt_cache_path=args.prompt_cache,
        max_turns=3 * (WORKSPACE_TURNS_PER_ROLE if WORKSPACE_FAMILIES & {r["family"] for r in public.values()} else 1),
    )
    manifest = {
        "selection": selected, "checkpoint": args.checkpoint, "revision": revision, "data_sha256": list(map(_digest, paths)),
        "calibration_sha256": _digest(args.calibration), "prompt_cache_sha256": _digest(args.prompt_cache),
        "preflight_sha256": _digest(args.preflight), "endpoints": args.endpoint,
    }
    if split == "valid":
        manifest["rollout_seed_protocol"] = "problem-team-turn-and-reviewer-v1"
        manifest["parallel_groups"] = args.parallel_groups
    if args.retest_family:
        manifest["prior_mixed"] = args.prior_mixed
    try:
        async with aiohttp.ClientSession() as session:
            minimum = 2 - args.prior_mixed if args.retest_family else None
            results = await _collect_groups(
                env, session, servers, public, selected, args.out, manifest, minimum, parallel=args.parallel_groups,
                retry_incomplete=split == "valid",
            )
            if args.retest_deficits:
                await _retest_deficits(env, session, servers, public, checked - set(selected), args.out, manifest, results)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "preflight", "calibration", "prompt-cache", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--endpoint", action="append", required=True)
    parser.add_argument("--checkpoint", default=BASE, help="Use a native serving alias to score the development split")
    parser.add_argument("--retest-family", choices=FAMILIES)
    parser.add_argument("--retest-index", type=int, choices=range(4), default=0)
    parser.add_argument("--prior-mixed", type=int, choices=(0, 1), default=0)
    parser.add_argument("--retest-deficits", action="store_true", help="Retest underperforming families on the same node")
    parser.add_argument("--parallel-groups", type=int, choices=(1, 2), default=1)
    parser.add_argument("--seconds", type=int, default=PREFLIGHT_SECONDS)
    args = parser.parse_args()
    if args.seconds < 1 or (args.checkpoint == BASE and args.seconds > PREFLIGHT_SECONDS):
        parser.error("the base pilot needs a positive budget within 90 minutes")
    if bool(args.retest_family) != bool(args.retest_index) or (args.retest_family and args.checkpoint != BASE):
        parser.error("base pilot retests need both the family and a retest index from 1 to 3")
    if args.retest_family and args.parallel_groups != 1:
        parser.error("family retests complete one group at a time")
    if args.retest_deficits and (args.retest_family or args.checkpoint != BASE):
        parser.error("automatic retesting is available only after the initial base pilot")

    async def run():
        async with asyncio.timeout(args.seconds):
            await collect(args)

    logging.basicConfig(level=logging.INFO)
    asyncio.run(run())


if __name__ == "__main__":
    main()
