"""Freeze a six-family mixture from the base pilot and rank development checkpoints."""

import argparse
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

FAMILIES = ("repository", "terminal", "scientific", "contest", "service", "artifact")
PILOT_TASKS = 6
DEVELOPMENT_TASKS = 6
TRAINING_TASKS = 24
TEAMS_PER_GROUP = 4
GROUPS_PER_STEP = 4
TOTAL_SECONDS = 12 * 60 * 60
PREFLIGHT_SECONDS = 90 * 60
EXPORT_SECONDS = 30 * 60


def _binary_score(value):
    return type(value) in (int, float) and value in (0, 1)


def mixed_group(teams):
    return len(teams) == TEAMS_PER_GROUP and all(map(_binary_score, teams)) and set(teams) == {0, 1}


def verify_training_exposure(dataset, checkpoint_dir, completed_steps):
    """Compare the latest recorded groups for each saved update with its frozen schedule."""
    with dataset.open() as stream:
        scheduled = [json.loads(line)["problem_id"] for line in stream]
    by_rank = []
    for rank in range(GROUPS_PER_STEP):
        path = checkpoint_dir / f"swarm-exposure-rank-{rank}.jsonl"
        with path.open() as stream:
            rows = map(json.loads, stream)
            by_rank.append({row["step"]: row["problem_id"] for row in rows})
    for step in range(1, completed_steps + 1):
        start = (step - 1) * GROUPS_PER_STEP
        expected = Counter(scheduled[start:start + GROUPS_PER_STEP])
        observed = Counter(rank.get(step) for rank in by_rank)
        if observed != expected:
            raise ValueError(f"Training exposure diverged from the frozen schedule at step {step}: "
                             f"expected {dict(expected)}, observed {dict(observed)}")


def freeze_mixture(pilot, *, preflight_seconds, optimizer_seconds_per_step=0):
    """Return the same block and budget for every ordering of the same pilot measurements."""
    if not math.isfinite(preflight_seconds) or not 0 <= preflight_seconds <= PREFLIGHT_SECONDS:
        raise ValueError("GPU preflight must fit within 90 minutes")
    if not math.isfinite(optimizer_seconds_per_step) or optimizer_seconds_per_step < 0:
        raise ValueError("optimizer and sync time must be a finite nonnegative duration")
    by_family = defaultdict(dict)
    seen = set()
    for row in pilot:
        family, problem, teams, seconds = (row[key] for key in ("family", "problem_id", "teams", "rollout_seconds"))
        if family not in FAMILIES or not isinstance(problem, str) or not problem or problem in seen:
            raise ValueError(f"unknown family or duplicate or empty pilot task: {family}/{problem}")
        if len(teams) != TEAMS_PER_GROUP or any(score is not None and not _binary_score(score) for score in teams):
            raise ValueError(f"expected four team verdicts for {problem}")
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"expected positive elapsed rollout seconds for {problem}")
        seen.add(problem)
        by_family[family][problem] = (teams, seconds)

    rates, mean_seconds, summaries = {}, {}, {}
    for family in FAMILIES:
        groups = by_family[family]
        if not PILOT_TASKS <= len(groups) <= TRAINING_TASKS:
            raise ValueError(f"{family} requires six initial groups and at most 24 distinct pilot groups")
        mixed = sum(mixed_group(teams) for teams, _ in groups.values())
        if mixed < 2:
            raise ValueError(f"{family} requires two valid mixed-reward groups; measured {mixed}")
        elapsed = sum(Fraction(str(seconds)) for _, seconds in groups.values())
        rates[family] = 60 * mixed / elapsed
        mean_seconds[family] = elapsed / len(groups)
        summaries[family] = {
            "mixed_groups": mixed,
            "rollout_seconds": float(elapsed),
            "mixed_groups_per_minute": float(rates[family]),
            "problem_ids": sorted(groups),
        }

    # Python's stable sort preserves the approved family order when two rates are equal.
    extra = sorted(FAMILIES, key=rates.__getitem__, reverse=True)[:2]
    block = list(FAMILIES) * 3 + extra
    block_seconds = sum(mean_seconds[family] for family in block)
    block_seconds += Fraction(str(optimizer_seconds_per_step)) * (len(block) // GROUPS_PER_STEP)
    available = TOTAL_SECONDS - EXPORT_SECONDS - Fraction(str(preflight_seconds))
    blocks = available // block_seconds
    if not blocks:
        raise ValueError("pilot timing leaves insufficient time for one complete training block")
    return {
        "pilot": summaries,
        "extra_families": extra,
        "block": block,
        "blocks": blocks,
        "estimated_block_seconds": float(block_seconds),
        "optimizer_steps": blocks * len(block) // GROUPS_PER_STEP,
        "optimizer_seconds_per_step": optimizer_seconds_per_step,
        "preflight_seconds": preflight_seconds,
    }


def initial_training_mixture(extra_families, priority_problems, *, run_seconds):
    """Prepare one training block when a separate pilot is unavailable."""
    if type(run_seconds) is not int or not EXPORT_SECONDS < run_seconds <= TOTAL_SECONDS:
        raise ValueError("set a run budget above the export reserve and within the 12-hour limit")
    extra = list(extra_families)
    if len(extra) != 2 or len(set(extra)) != 2 or not set(extra) <= set(FAMILIES):
        raise ValueError("the first block requires two distinct additional families")
    block = list(FAMILIES) * 3 + extra
    return {
        "extra_families": extra, "block": block, "blocks": 1, "optimizer_steps": len(block) // GROUPS_PER_STEP,
        "priority_problems": list(priority_problems), "run_seconds": run_seconds,
    }


def training_seconds(mixture):
    if "run_seconds" in mixture:
        expected = initial_training_mixture(
            mixture["extra_families"], mixture["priority_problems"], run_seconds=mixture["run_seconds"],
        )
        if mixture != expected:
            raise ValueError("the initial training mixture must contain exactly one block")
        return mixture["run_seconds"] - EXPORT_SECONDS
    return TOTAL_SECONDS - EXPORT_SECONDS - mixture["preflight_seconds"]


def schedule_problems(mixture, task_families):
    """Map the frozen family block to verified task IDs in deterministic rotation."""
    extra, block, blocks = (mixture[key] for key in ("extra_families", "block", "blocks"))
    if (
        len(extra) != 2
        or len(set(extra)) != 2
        or not set(extra) <= set(FAMILIES)
        or block != list(FAMILIES) * 3 + extra
        or type(blocks) is not int
        or blocks < 1
        or mixture["optimizer_steps"] * GROUPS_PER_STEP != len(block) * blocks
    ):
        raise ValueError("the frozen mixture must contain complete 20-group blocks")
    pools = defaultdict(list)
    for problem, family in sorted(task_families.items()):
        pools[family].append(problem)
    if set(pools) != set(FAMILIES) or any(len(pool) != TRAINING_TASKS for pool in pools.values()):
        raise ValueError("the mixture requires exactly 24 reference-verified training tasks per family")
    priority = mixture.get("priority_problems", [])
    if len(set(priority)) != len(priority) or not set(priority) <= task_families.keys():
        raise ValueError("priority problems must be distinct members of the verified training set")
    priority_by_family = defaultdict(list)
    for problem in priority:
        priority_by_family[task_families[problem]].append(problem)
    priority_set = set(priority)
    for family, problems in priority_by_family.items():
        pools[family] = problems + [problem for problem in pools[family] if problem not in priority_set]
    authored = [problem for problem in pools["contest"] if problem.startswith("authored:")]
    codeforces = [problem for problem in pools["contest"] if problem.startswith("codeforces:")]
    if len(authored) == len(codeforces) == TRAINING_TASKS // 2:
        pools["contest"] = [problem for pair in zip(authored, codeforces, strict=True) for problem in pair]
    exposure = Counter()
    schedule = []
    for family in block * blocks:
        schedule.append(pools[family][exposure[family] % TRAINING_TASKS])
        exposure[family] += 1
    return schedule


def select_checkpoint(checkpoints):
    """Select by macro-average over all six families, with ties going to the earlier step."""
    if not checkpoints:
        raise ValueError("checkpoint selection requires at least one completed update")
    ranked = []
    for step, scores in checkpoints.items():
        if type(step) is not int or step < 1 or scores.keys() != set(FAMILIES):
            raise ValueError("each completed update must have scores for all six families")
        for values in scores.values():
            if len(values) != DEVELOPMENT_TASKS or not all(
                type(value) in (int, float) and 0 <= value <= 1 for value in values
            ):
                raise ValueError("each family requires six complete development scores")
        ranked.append((step, sum(map(sum, scores.values())) / (len(FAMILIES) * DEVELOPMENT_TASKS)))
    return max(ranked, key=lambda result: (result[1], -result[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", type=Path, help="JSON array of measured pilot groups")
    mode.add_argument("--development", type=Path, action="append", help="One development groups.json per candidate")
    parser.add_argument("--preflight-seconds", type=float)
    parser.add_argument("--optimizer-seconds-per-step", type=float)
    parser.add_argument("--retest", type=Path, action="append", default=[], help="A completed family retest groups.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.pilot is not None:
        if args.preflight_seconds is None or not args.optimizer_seconds_per_step:
            parser.error("provide measured preflight time and positive optimizer, sync, and checkpoint time")
        active = json.loads(args.pilot.read_text())
        if Counter(row["family"] for row in active) != dict.fromkeys(FAMILIES, PILOT_TASKS):
            parser.error("the initial report must contain six groups per family")
        for path in args.retest:
            rows = json.loads(path.read_text())
            families = {row["family"] for row in rows}
            if len(families) != 1 or not 1 <= len(rows) <= PILOT_TASKS:
                parser.error(f"{path} must contain one to six completed retest groups from one family")
            active.extend(rows)
        result = freeze_mixture(
            active, preflight_seconds=args.preflight_seconds,
            optimizer_seconds_per_step=args.optimizer_seconds_per_step,
        )
    else:
        checkpoints = {}
        frozen = None
        for path in args.development:
            metadata = json.loads(path.with_name("run.json").read_text())
            step = int(metadata["checkpoint"].rsplit("-step-", 1)[-1])
            if step in checkpoints:
                parser.error(f"duplicate development checkpoint step {step}")
            if metadata.get("rollout_seed_protocol") != "problem-team-turn-and-reviewer-v1":
                parser.error(f"{path} lacks the pinned development rollout seed protocol")
            inputs = {
                key: metadata[key]
                for key in ("selection", "data_sha256", "calibration_sha256", "preflight_sha256", "prompt_cache_sha256",
                            "rollout_seed_protocol", "parallel_groups")
            }
            if frozen is None:
                frozen = inputs
            elif inputs != frozen:
                parser.error(f"{path} used different frozen development inputs")
            rows = json.loads(path.read_text())
            if [row["problem_id"] for row in rows] != inputs["selection"] or len(set(inputs["selection"])) != len(rows):
                parser.error(f"{path} does not cover each frozen development task exactly once")
            by_family = defaultdict(list)
            for row in rows:
                scores = row["teams"]
                if len(scores) != TEAMS_PER_GROUP or not all(map(_binary_score, scores)):
                    parser.error(f"{path} has an incomplete development group for {row['problem_id']}")
                by_family[row["family"]].append(sum(scores) / TEAMS_PER_GROUP)
            checkpoints[step] = by_family
        selected, score = select_checkpoint(checkpoints)
        result = {"step": selected, "macro_average": score, "development_scores": checkpoints}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
