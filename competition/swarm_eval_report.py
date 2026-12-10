"""Paired LiveCodeBench pass@1 and bootstrap intervals across problems, workflows and seeds."""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

from competition.swarm_data_selection import evaluation_key

SEEDS = (42, 43, 44)
WORKFLOWS = ("solo", "swarm")
GRADING_PROTOCOL = "lcb-pinned-stream-v1"


def frozen_problems(manifest):
    if manifest != json.loads(Path(__file__).with_name("swarm_data_evaluation.json").read_text()):
        raise ValueError("manifest differs from the frozen release slice")
    problems = {evaluation_key(row): row["difficulty"] for row in manifest["problems"]}
    if not problems or len(problems) != len(manifest["problems"]):
        raise ValueError("empty or duplicate frozen problems")
    if Counter(problems.values()) != manifest["counts"]:
        raise ValueError("frozen problem counts differ from their difficulty metadata")
    return problems


def _mean_interval(replicates, observations):
    # Percentile bootstrap; the draws index whole problems with replacement.
    values = sorted(replicates)
    last = len(values) - 1
    return {"mean": mean(observations), "interval_95": [values[round(last * 0.025)], values[round(last * 0.975)]]}


def paired_report(rows, problems, base, trained, *, resamples=2000):
    if base == trained or resamples < 1:
        raise ValueError("two distinct checkpoints and at least one resample are required")
    scores = {}
    conditions = [(checkpoint, flow) for checkpoint in (base, trained) for flow in WORKFLOWS]
    for row in rows:
        key = evaluation_key(row)
        condition = row["checkpoint"], row["workflow"]
        if (
            key not in problems
            or problems[key] != row["difficulty"]
            or condition not in conditions
            or row["seed"] not in SEEDS
            or type(row["passed"]) is not bool
        ):
            raise ValueError("verdict outside frozen experiment")
        cell = key, row["seed"], condition
        if cell in scores:
            raise ValueError(f"duplicate verdict for {cell}")
        scores[cell] = int(row["passed"])
    if not problems or len(scores) != len(problems) * len(SEEDS) * len(conditions):
        raise ValueError("incomplete condition, seed or problem coverage")
    labels = ("base_solo", "base_swarm", "trained_solo", "trained_swarm")
    report = {}
    for difficulty in ["overall", *sorted(set(problems.values()))]:
        keys = sorted(key for key, level in problems.items() if difficulty == "overall" or difficulty == level)
        rates = [[mean(scores[key, seed, c] for seed in SEEDS) for c in conditions] for key in keys]
        gains = [d - b for a, b, c, d in rates]
        changes = [(d - c) - (b - a) for a, b, c, d in rates]
        rng = random.Random(42)
        gain_draws, change_draws = [], []
        for _ in range(resamples):
            sample = rng.choices(range(len(keys)), k=len(keys))
            gain_draws.append(sum(gains[i] for i in sample) / len(keys))
            change_draws.append(sum(changes[i] for i in sample) / len(keys))
        per_seed = {}
        for seed in SEEDS:
            deltas = [scores[k, seed, (trained, "swarm")] - scores[k, seed, (base, "swarm")] for k in keys]
            per_seed[str(seed)] = {
                "wins": deltas.count(1),
                "losses": deltas.count(-1),
                "ties": deltas.count(0),
                "pass_at_1": dict(
                    zip(labels, (mean(scores[k, seed, c] for k in keys) for c in conditions), strict=True)
                ),
            }
        report[difficulty] = {
            "problems": len(keys),
            "pass_at_1": dict(zip(labels, map(mean, zip(*rates, strict=True)), strict=True)),
            "per_seed": per_seed,
            "training_gain": _mean_interval(gain_draws, gains),
            "collaboration_change": _mean_interval(change_draws, changes),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--base", required=True)
    parser.add_argument("--trained", required=True)
    parser.add_argument("runs", nargs="+", type=Path, help="One completed run directory per condition and seed")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    problems = frozen_problems(manifest)
    rows = []
    limits = None
    revisions = {}
    for run in args.runs:
        result = json.loads((run / "results.json").read_text())
        if result["manifest"] != manifest:
            raise ValueError(f"{run} used a different frozen problem manifest")
        config = result["config"]
        if config.get("grading_protocol") != GRADING_PROTOCOL:
            raise ValueError(f"{run} lacks isolated-grader provenance")
        run_limits = {k: config[k] for k in ("backend", "timeout", "public_timeout", "public_output_chars", "memory_mb", "gpu_count")}
        run_limits["rollout_gpu"] = config.get("rollout_gpu")
        run_limits["workers"] = config.get("workers", 1)
        if limits is not None and run_limits != limits:
            raise ValueError(f"{run} used different scoring limits")
        limits = run_limits
        checkpoint, revision = config["checkpoint"], config.get("revision")
        if not revision:
            raise ValueError(f"{run} lacks a checkpoint revision")
        if revisions.setdefault(checkpoint, revision) != revision:
            raise ValueError(f"{run} used a different revision of {checkpoint}")
        rows.extend(result["verdicts"])
    output = paired_report(rows, problems, args.base, args.trained)
    json.dump(output, sys.stdout, indent=2, allow_nan=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
