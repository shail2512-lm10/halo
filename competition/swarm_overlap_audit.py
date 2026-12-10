"""Check an existing swarm dataset against its pinned evaluation catalogs."""

import argparse
import json
from collections import Counter
from pathlib import Path

from competition.swarm_data_selection import (
    LCB_RELEASE_SHA256,
    NEAR_THRESHOLD,
    StatementIndex,
    _words,
    load_benchmark_catalogs,
)
from competition.swarm_mixed_data import _primary_catalog
from competition.swarm_reference import _digest


def find_overlap(rows, benchmarks):
    index = StatementIndex()
    codeforces = {}
    for suite, item in benchmarks:
        key = f"{suite}:{item['id']}"
        if item.get("codeforces_id"):
            codeforces.setdefault(item["codeforces_id"].upper(), []).append(key)
        index.add(key, _words(item["statement"]), compare_near=True)
    overlaps = []
    for split, row in rows:
        task = row["problem_id"]
        words = _words(row["statement"])
        if not words:
            raise ValueError(f"{split}/{task} has an empty statement")
        source = task.removeprefix("codeforces:").upper() if task.startswith("codeforces:") else None
        match = {"reason": "source_id", "matches": codeforces[source]} if source in codeforces else index.match(words)
        if match:
            overlaps.append({"split": split, "problem_id": task, **match})
        index.add(f"{split}:{task}", words, compare_near=True)
    return overlaps


def audit(data, catalogs, primary_release=None):
    provenance = json.loads((data / "provenance.json").read_text())
    for name in ("train.jsonl", "train.private.jsonl", "valid.jsonl", "valid.private.jsonl"):
        if _digest(data / name) != provenance["files"][name]:
            raise ValueError(f"{name} differs from the dataset provenance")
    supplemental, supplemental_provenance = load_benchmark_catalogs(catalogs)
    primary, primary_provenance = _primary_catalog(primary_release)
    recorded_primary = provenance["primary_catalog"]
    if (
        supplemental_provenance != provenance["catalogs"]
        or any(primary_provenance[key] != recorded_primary[key] for key in ("revision", "problems"))
        or primary_provenance["sha256"] not in (recorded_primary["sha256"], LCB_RELEASE_SHA256)
    ):
        raise ValueError("The benchmark catalogs differ from the pinned dataset provenance")
    rows = []
    for split in ("train", "valid"):
        with (data / f"{split}.jsonl").open() as stream:
            rows.extend((split, json.loads(line)) for line in stream)
    if len({row["problem_id"] for _, row in rows}) != len(rows):
        raise ValueError("Training and development task IDs repeat")
    benchmarks = [*primary, *supplemental]
    return {
        "tasks": dict(Counter(split for split, _ in rows)),
        "catalog_tasks": dict(Counter(suite for suite, _ in benchmarks)),
        "primary_release_checksums": primary_provenance["sha256"],
        "primary_matches_original_file_checksums": primary_provenance["sha256"] == recorded_primary["sha256"],
        "near_statement_threshold": NEAR_THRESHOLD,
        "overlaps": find_overlap(rows, benchmarks),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "catalogs", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--primary-release", type=Path)
    args = parser.parse_args()
    result = audit(args.data, args.catalogs, args.primary_release)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, sort_keys=True, indent=2)
        stream.write("\n")
    if result["overlaps"]:
        parser.exit(1, f"Found {len(result['overlaps'])} overlapping tasks. See {args.out}.\n")


if __name__ == "__main__":
    main()
