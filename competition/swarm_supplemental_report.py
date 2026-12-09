"""Report matched scores, coverage, latency, and costs for the supplemental benchmark subsets."""

import argparse
import json
import math
import random
from pathlib import Path
from statistics import mean

from competition.swarm_eval_report import _mean_interval

ARMS = ("base", "trained")


def _totals(records, field):
    observed = [record[field] for record in records if record.get(field) is not None]
    return {"observations": len(observed), "total": sum(observed) if observed else None}


def supplemental_report(manifest, rows, *, resamples=2000):
    if type(resamples) is not int or resamples < 1:
        raise ValueError("resamples must be a positive integer")
    suites = manifest["suites"]
    measured = {}
    for row in rows:
        suite, task, arm = (row[key] for key in ("suite", "task_id", "arm"))
        key = suite, task, arm
        if suite not in suites or task not in suites[suite]["task_ids"] or arm not in ARMS or key in measured:
            raise ValueError(f"duplicate or unfrozen result for {key}")
        if row["harness_revision"] != suites[suite]["harness_revision"]:
            raise ValueError(f"{suite} used a different harness than the frozen revision")
        score = row.get("score")
        if score is not None and (type(score) not in (int, float) or not 0 <= score <= 1):
            raise ValueError(f"invalid normalized score for {key}")
        for field in ("latency_seconds", "cost_usd"):
            value = row.get(field)
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
                raise ValueError(f"invalid {field} for {key}")
        measured[key] = row

    result = {}
    for suite, spec in suites.items():
        tasks = spec["task_ids"]
        by_arm = {
            arm: {task: measured.get((suite, task, arm), {}) for task in tasks}
            for arm in ARMS
        }
        missing = {arm: [task for task in tasks if by_arm[arm][task].get("score") is None] for arm in ARMS}
        paired = [task for task in tasks if all(task not in missing[arm] for arm in ARMS)]
        for task in paired:
            base, trained = (by_arm[arm][task] for arm in ARMS)
            for field in ("judge", "search_policy"):
                if base.get(field) != trained.get(field):
                    raise ValueError(f"{suite}/{task} arms used different {field}")
        scores = {arm: [by_arm[arm][task]["score"] for task in paired] for arm in ARMS}
        deltas = [after - before for before, after in zip(scores["base"], scores["trained"], strict=True)]
        rng = random.Random(42)
        gain = None
        if paired:
            draws = [mean(rng.choices(deltas, k=len(deltas))) for _ in range(resamples)]
            gain = _mean_interval(draws, deltas)
        result[suite] = {
            "frozen_tasks": len(tasks), "paired_tasks": len(paired), "missing": missing,
            "paired_means": {arm: mean(values) if values else None for arm, values in scores.items()},
            "paired_gain": gain,
            "regressions": [task for task, delta in zip(paired, deltas, strict=True) if delta < 0],
            "latency_seconds": {arm: _totals(by_arm[arm].values(), "latency_seconds") for arm in ARMS},
            "cost_usd": {arm: _totals(by_arm[arm].values(), "cost_usd") for arm in ARMS},
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("results", type=Path, nargs="*", help="Official harness result rows normalized as JSONL")
    args = parser.parse_args()
    rows = (json.loads(line) for path in args.results for line in path.read_text().splitlines() if line.strip())
    result = supplemental_report(json.loads(args.manifest.read_text()), rows)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
