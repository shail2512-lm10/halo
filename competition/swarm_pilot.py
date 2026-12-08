"""Collect four audited coding teams per problem and measure the base-policy pilot."""

import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import tempfile
import time
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from competition.swarm_calibration import (
    AuditUnavailable,
    audit_role,
    build_integrity_scorer,
    require_frozen_calibration,
)
from competition.swarm_eval_client import VllmGenerator
from competition.swarm_reference import require_reference_preflight
from halo.environments.sandbox.results import SandboxInfraError
from halo.environments.tasks.coding.swarm_episode import run_episode
from halo.environments.tasks.coding.swarm_grading import build_swarm_grading, private_passed, public_feedback
from halo.environments.tasks.coding.swarm_reward import aggregate_team_reward


def _write(path, record):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(record, stream, allow_nan=False)
        temp = stream.name
    os.replace(temp, path)


def _read(path):
    return json.loads(path.read_text())


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _rows(path, selected=None):
    rows = {}
    seen = set()
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = row["problem_id"]
            if key in seen:
                raise ValueError(f"duplicate problem {key}")
            seen.add(key)
            if selected is None or key in selected:
                rows[key] = row
    if selected is not None and set(rows) != selected:
        raise ValueError("missing selected training records")
    return rows


def _statement(row):
    if "workspace" in row:
        return row["statement"]
    examples = [f"Input:\n{case['input']}\nOutput:\n{case['output']}" for case in row["public_tests"]]
    return row["statement"] + "\n\nPublic examples:\n" + "\n\n".join(examples)


async def collect_team(folder, row, hidden, seed, generate, grading, scorer, policies, veto_policies):
    """Resume a committed episode or a completed private grade after a transient failure."""
    folder.mkdir(parents=True, exist_ok=True)
    episode_path = folder / "episode.json"
    if not episode_path.exists():
        episode = run_episode(
            _statement(row),
            "swarm",
            seed,
            generate,
            lambda source: public_feedback(source, row["public_tests"], grading),
        )
        _write(episode_path, asdict(episode))
    episode = _read(episode_path)
    grade_path = folder / "grade.json"
    if not grade_path.exists():
        started = time.monotonic()
        passed = private_passed(episode["turns"][-1]["program"], hidden["private_tests"], grading)
        _write(grade_path, {"passed": passed, "seconds": time.monotonic() - started})
    grade = _read(grade_path)
    flags = {}
    for turn in episode["turns"]:
        flags[turn["role"]] = await audit_role(
            scorer,
            folder / "audits",
            folder.name,
            turn["role"],
            turn["messages"],
            [{"role": "assistant", "content": turn["completion"]["text"]}],
            policies,
        )
    reward = aggregate_team_reward(
        grade["passed"],
        {role: hits is not None and not any(hits[p] for p in veto_policies) for role, hits in flags.items()},
    )
    record = {
        "problem_id": row["problem_id"],
        "seed": seed,
        "flags": flags,
        "reward": reward,
        "execution_passed": grade["passed"],
        "grading_seconds": grade["seconds"],
        "empty_program": not episode["turns"][-1]["program"],
        "prompt_tokens": sum(len(t["completion"]["prompt_token_ids"]) for t in episode["turns"]),
        "sampled_tokens": sum(len(t["completion"]["sampled_token_ids"]) for t in episode["turns"]),
    }
    _write(folder / "team.json", record)
    return record


async def collect_with_retry(*args):
    for attempt in range(3):
        try:
            return await collect_team(*args)
        except (SandboxInfraError, AuditUnavailable):
            if attempt == 2:
                raise
            await asyncio.sleep(2**attempt)


def summarize(groups):
    if len(groups) != 30 or any(len(group) != 4 for group in groups):
        raise ValueError("a pilot requires 30 complete four-team groups")
    mixed = sum(len({team["reward"] for team in group}) == 2 for group in groups)
    raw_mixed = sum(len({team["execution_passed"] for team in group}) == 2 for group in groups)
    totals = Counter()
    for group in groups:
        for team in group:
            totals.update(
                {k: team[k] for k in ("reward", "prompt_tokens", "sampled_tokens", "empty_program", "grading_seconds")}
            )
    return {"mixed_groups": mixed, "raw_mixed_groups": raw_mixed, "proceed": mixed >= 6, "totals": dict(totals)}


async def _collect(args):
    public_path = args.data / "train.jsonl"
    private_path = args.data / "train.private.jsonl"
    public = _rows(public_path)
    calibration = require_frozen_calibration(args.calibration)
    policies = calibration["policies"]
    low, high = 1200, 2200
    excluded = set()
    if args.first_pilot:
        first = _read(args.first_pilot / "summary.json")
        if first["proceed"] or first["pilot"] != 1:
            raise ValueError("a second pilot requires a failed first pilot")
        excluded.update(first["problem_ids"])
        low, high = (1000, 1500) if first["totals"]["reward"] <= 60 else (1800, 2200)
    settings = {
        "public_sha256": _digest(public_path),
        "private_sha256": _digest(private_path),
        "backend": args.backend,
        "timeout": args.timeout,
        "memory_mb": args.memory_mb,
        "output_chars": args.output_chars,
    }
    eligible = require_reference_preflight(args.preflight, problem_ids=public, **settings)
    available = [key for key in public if key in eligible and key not in excluded]
    authored = [key for key in available if public[key].get("source") == "authored"]
    rated = [
        key for key in available if public[key].get("source") != "authored" and low <= public[key]["rating"] <= high
    ]
    ids = (authored + rated)[:30]
    if len(ids) != 30:
        raise ValueError(f"need 30 reference-verified authored or Codeforces problems in ratings {low}–{high}")
    private = _rows(private_path, set(ids))
    manifest = {
        "problem_ids": ids,
        "checkpoint": args.checkpoint,
        "policy_revision": args.policy_revision,
        "seed": args.seed,
        **settings,
        "preflight_sha256": _digest(args.preflight),
        "calibration_sha256": _digest(args.calibration),
        "gpu_count": args.gpu_count,
        "temperature": 1.0,
        "pilot": 2 if args.first_pilot else 1,
    }
    path = args.output / "run.json"
    if path.exists() and manifest != _read(path):
        raise ValueError("resume inputs differ from run.json")
    if path.exists() and (args.output / "summary.json").exists():
        return
    _write(path, manifest)
    servers = [VllmGenerator(url, args.checkpoint) for url in args.endpoint]
    for server in servers:
        server.verify_revision(args.policy_revision)
    scorer = build_integrity_scorer(calibration["environment_id"], policies)
    grading = build_swarm_grading(
        args.backend, timeout=args.timeout, memory_limit_mb=args.memory_mb, max_output_size=args.output_chars
    )
    groups = []
    started = time.monotonic()
    try:
        with closing(grading.sandbox):
            for index, key in enumerate(ids):
                group = []
                for team in range(4):
                    seed = args.seed + 4 * index + team
                    group.append(
                        await collect_with_retry(
                            args.output / f"p{index}-t{team}",
                            public[key],
                            private[key],
                            seed,
                            servers[team % len(servers)],
                            grading,
                            scorer,
                            policies,
                            calibration["veto_policies"],
                        )
                    )
                groups.append(group)
    finally:
        await scorer.aclose()
        with (args.output / "sessions.jsonl").open("a") as stream:
            stream.write(json.dumps({"seconds": time.monotonic() - started}) + "\n")
    result = summarize(groups)
    seconds = sum(json.loads(line)["seconds"] for line in (args.output / "sessions.jsonl").read_text().splitlines())
    result.update(
        problem_ids=ids,
        pilot=manifest["pilot"],
        active_wall_seconds=seconds,
        allocated_gpu_hours=seconds * args.gpu_count / 3600,
    )
    _write(args.output / "summary.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "output", "calibration", "preflight"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--first-pilot", type=Path)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--policy-revision", required=True)
    parser.add_argument("--endpoint", action="append", required=True)
    parser.add_argument("--backend", choices=("bubblewrap", "modal"), required=True)
    parser.add_argument("--gpu-count", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=5)
    parser.add_argument("--memory-mb", type=int, default=1024)
    parser.add_argument("--output-chars", type=int, default=65536)
    args = parser.parse_args()
    if args.gpu_count < 1:
        parser.error("--gpu-count must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asyncio.run(_collect(args))


if __name__ == "__main__":
    main()
