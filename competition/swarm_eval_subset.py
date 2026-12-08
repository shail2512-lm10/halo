"""Freeze matched 12-task subsets from reviewed eligibility lists for the seven additional suites."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict, deque
from pathlib import Path

from competition.swarm_data_selection import BENCHMARK_CATALOGS, load_benchmark_catalogs

SUBSET_SIZE = 12


def _draw_key(seed, suite, value):
    return hashlib.sha256(json.dumps([seed, suite, value]).encode()).digest()


def freeze_subsets(rows, provenance, eligibility, *, seed):
    """Sample evenly across the supplied categories, pinning catalog and harness identity."""
    suites = set(BENCHMARK_CATALOGS)
    if eligibility.keys() != suites or provenance.keys() != suites:
        raise ValueError("provide reviewed eligibility and catalog provenance for all seven suites")
    catalog_ids = defaultdict(set)
    for suite, row in rows:
        catalog_ids[suite].add(row["id"])

    frozen = {}
    for suite in BENCHMARK_CATALOGS:
        record = eligibility[suite]
        revision, tasks = record["harness_revision"], record["tasks"]
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError(f"{suite} requires the full Git revision of its official harness")
        unknown = tasks.keys() - catalog_ids[suite]
        if unknown:
            raise ValueError(f"{suite} eligibility contains unknown IDs: {sorted(unknown)}")
        if len(tasks) < SUBSET_SIZE or not all(isinstance(category, str) and category.strip() for category in tasks.values()):
            raise ValueError(f"{suite} requires at least 12 reviewed task IDs with category or difficulty labels")
        by_category = defaultdict(list)
        for task in sorted(tasks, key=lambda value: _draw_key(seed, suite, value)):
            by_category[tasks[task]].append(task)
        buckets = deque(
            iter(by_category[category])
            for category in sorted(by_category, key=lambda value: _draw_key(seed, suite, value))
        )
        selected = []
        while len(selected) < SUBSET_SIZE:
            bucket = buckets.popleft()
            if (task := next(bucket, None)) is not None:
                selected.append(task)
                buckets.append(bucket)
        frozen[suite] = {
            "catalog": provenance[suite],
            "harness_revision": revision,
            "task_ids": selected,
            "eligible_tasks": len(tasks),
            "counts": dict(sorted(Counter(tasks[task] for task in selected).items())),
        }
    return {"seed": seed, "suites": frozen}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogs", type=Path, required=True)
    parser.add_argument("--eligibility", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows, provenance = load_benchmark_catalogs(args.catalogs)
    manifest = freeze_subsets(rows, provenance, json.loads(args.eligibility.read_text()), seed=args.seed)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
