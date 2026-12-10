"""Build disjoint mixed-task splits from authored records and a verified Codeforces pool."""

import argparse
import hashlib
import json
import re
from collections import Counter
from itertools import chain
from pathlib import Path

from competition.swarm_data_selection import (
    LCB_DATASET,
    LCB_REVISION,
    StatementIndex,
    _words,
    freeze_evaluation,
    load_benchmark_catalogs,
)
from competition.swarm_mixture import DEVELOPMENT_TASKS, FAMILIES, TRAINING_TASKS
from competition.swarm_reference import _digest, _pairs, require_reference_preflight
from competition.swarm_role_workspaces import WORKSPACE_FAMILIES

CONTEST_SOURCE_TASKS = 12


def _primary_catalog(directory):
    names = ["test.jsonl", *(f"test{part}.jsonl" for part in range(2, 7))]
    if directory is None:
        from huggingface_hub import hf_hub_download  # noqa: PLC0415 - only needed without the pinned local release.

        paths = [Path(hf_hub_download(LCB_DATASET, name, repo_type="dataset", revision=LCB_REVISION)) for name in names]
    else:
        paths = [directory / name for name in names]
    fields = ("platform", "question_id", "difficulty", "question_content")
    files = []
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            files.append([{key: row[key] for key in fields} for row in map(json.loads, stream)])
    previous = list(chain.from_iterable(files[:-1]))
    expected = json.loads(Path(__file__).with_name("swarm_data_evaluation.json").read_text())
    if freeze_evaluation(previous, files[-1]) != expected:
        raise ValueError("primary LiveCodeBench source differs from the frozen evaluation manifest")
    rows = []
    for row in chain(previous, files[-1]):
        platform, identifier = row["platform"], row["question_id"]
        problem = {"id": f"{platform}:{identifier}", "statement": row["question_content"]}
        if platform == "codeforces":
            problem["codeforces_id"] = re.sub(r"[^a-zA-Z0-9]", "", identifier).upper()
        rows.append(("livecodebench", problem))
    return rows, {
        "revision": LCB_REVISION, "problems": len(rows),
        "sha256": {path.name: _digest(path) for path in paths},
    }


def build_splits(authored, contests, benchmarks):
    index = StatementIndex()
    excluded_codeforces = set()
    for suite, row in benchmarks:
        index.add(f"{suite}:{row['id']}", _words(row["statement"]), compare_near=True)
        if row.get("codeforces_id"):
            excluded_codeforces.add(row["codeforces_id"].upper())

    splits = {"train": [], "valid": []}
    counts = Counter()
    used = set()
    for record in authored:
        split, public, private = (record[key] for key in ("split", "public", "private"))
        task_id, family = public["problem_id"], public["family"]
        if split not in splits or family not in FAMILIES or not re.fullmatch(r"authored:[a-z0-9][a-z0-9-]*", task_id):
            raise ValueError(f"unrecognized authored task {task_id}/{family}/{split}")
        if task_id in used or private["problem_id"] != task_id:
            raise ValueError(f"duplicate or unaligned task {task_id}")
        words = _words(public["statement"])
        if not words or index.match(words):
            raise ValueError(f"empty or overlapping authored statement for {task_id}")
        if family in WORKSPACE_FAMILIES:
            if "repo" in public or "repo" in private:
                raise ValueError(f"workspace {task_id} must use an original fixture with no external repository")
            fixture, rubric = public["workspace"], private["workspace"]
            if not fixture["files"] or not fixture["tools"] or not private["reference_files"]:
                raise ValueError(f"incomplete workspace fixture and reference for {task_id}")
            if not (rubric.get("files") or rubric.get("stdin_tests")):
                raise ValueError(f"workspace {task_id} requires a private rubric")
        elif not public["public_tests"] or not private["private_tests"] or not private["reference"]:
            raise ValueError(f"standard-I/O task {task_id} requires public tests, private tests, and a reference")
        used.add(task_id)
        index.add(task_id, words, compare_near=True)
        counts[split, family] += 1
        splits[split].append((public, private))

    for family in FAMILIES:
        required_train = TRAINING_TASKS - (CONTEST_SOURCE_TASKS if family == "contest" else 0)
        for split, expected in (("train", required_train), ("valid", DEVELOPMENT_TASKS)):
            if counts[split, family] != expected:
                raise ValueError(f"{family}/{split} requires {expected} independently authored tasks")
    selected = []
    for public, private in sorted(contests, key=lambda pair: pair[0]["problem_id"]):
        task_id = public["problem_id"]
        if not re.fullmatch(r"codeforces:[1-9]\d*[A-Za-z]\d*", task_id):
            continue
        words = _words(public["statement"])
        if task_id.split(":", 1)[1].upper() in excluded_codeforces or index.match(words):
            continue
        selected.append(({**public, "family": "contest"}, private))
        index.add(task_id, words, compare_near=True)
        if len(selected) == CONTEST_SOURCE_TASKS:
            break
    if len(selected) != CONTEST_SOURCE_TASKS:
        raise ValueError("need twelve disjoint reference-verified Codeforces tasks")
    splits["train"].extend(selected)
    return splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authored", type=Path, help="Optional override with split, public, and private fields in JSONL")
    parser.add_argument("--live-training-search", action="store_true", help="Use two original live-search training tasks")
    parser.add_argument("--contest-data", type=Path, required=True)
    parser.add_argument("--contest-preflight", type=Path, required=True)
    parser.add_argument("--contest-backend", choices=("daytona", "modal"), default="modal")
    parser.add_argument("--catalogs", type=Path, required=True)
    parser.add_argument("--primary-release", type=Path, help="Local copy of the pinned LiveCodeBench v6 release shards")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.authored is not None and args.live_training_search:
        parser.error("--live-training-search selects tasks from the built-in authored corpus")
    candidates = list(_pairs(args.contest_data))
    verified = require_reference_preflight(
        args.contest_preflight, problem_ids=[row["problem_id"] for row, _ in candidates],
        public_sha256=_digest(args.contest_data / "train.jsonl"),
        private_sha256=_digest(args.contest_data / "train.private.jsonl"),
        backend=args.contest_backend, timeout=5.0, memory_mb=1024, output_chars=65536,
    )
    benchmarks, provenance = load_benchmark_catalogs(args.catalogs)
    primary, primary_provenance = _primary_catalog(args.primary_release)
    if args.authored is None:
        from competition.swarm_mixed_programming import authored_programming  # noqa: PLC0415 - default corpus only.
        from competition.swarm_mixed_workspace_tasks import authored_workspaces  # noqa: PLC0415 - default corpus only.

        authored_text = "\n".join(
            json.dumps(task, allow_nan=False, sort_keys=True)
            for task in chain(authored_programming(), authored_workspaces(live_search=args.live_training_search))
        )
    else:
        authored_text = args.authored.read_text()
    splits = build_splits(
        map(json.loads, authored_text.splitlines()),
        (pair for pair in candidates if pair[0]["problem_id"] in verified), chain(primary, benchmarks),
    )
    args.output.mkdir(parents=True, exist_ok=False)
    for split, pairs in splits.items():
        for suffix, records in zip(("", ".private"), zip(*pairs, strict=True), strict=True):
            path = args.output / f"{split}{suffix}.jsonl"
            with path.open("x", encoding="utf-8") as stream:
                for record in records:
                    stream.write(json.dumps(record, allow_nan=False, sort_keys=True) + "\n")
    with (args.output / "provenance.json").open("x", encoding="utf-8") as stream:
        json.dump(
            {
                "authored_sha256": hashlib.sha256(authored_text.encode()).hexdigest(),
                "contest_preflight_sha256": _digest(args.contest_preflight),
                "catalogs": provenance,
                "primary_catalog": primary_provenance,
                "files": {path.name: _digest(path) for path in sorted(args.output.glob("*.jsonl"))},
            }, stream, indent=2, sort_keys=True,
        )
        stream.write("\n")


if __name__ == "__main__":
    main()
