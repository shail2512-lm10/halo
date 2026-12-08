"""Build the pinned swarm datasets in a new scratch directory, publishing them only after both splits finish."""

import argparse
import gzip
import hashlib
import json
import tempfile
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download
from swarm_authored_tasks import authored_pairs
from swarm_data_selection import (
    LCB_DATASET,
    LCB_REVISION,
    TRAIN_DATASET,
    TRAIN_REVISION,
    evaluation_key,
    freeze_evaluation,
    load_benchmark_catalogs,
    prepare_splits,
)

FROZEN_EVALUATION = Path(__file__).with_name("swarm_data_evaluation.json")
COLUMNS = [
    "cf_contest_id",
    "cf_index",
    "cf_rating",
    "description",
    "source",
    "input_file",
    "output_file",
    "solutions",
    "public_tests",
    "private_tests",
    "generated_tests",
]


def release_rows(part):
    name = "test.jsonl" if part == 1 else f"test{part}.jsonl"
    path = hf_hub_download(LCB_DATASET, name, revision=LCB_REVISION, repo_type="dataset")
    with open(path) as stream:
        for line in stream:
            row = json.loads(line)
            yield {key: row[key] for key in ("question_id", "platform", "difficulty", "question_content")}


def contest_rows(split):
    return load_dataset(TRAIN_DATASET, revision=TRAIN_REVISION, split=split, streaming=True, columns=COLUMNS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--min-rating", type=int, default=1200)
    parser.add_argument("--max-rating", type=int, default=2200)
    parser.add_argument("--benchmark-catalog-dir", type=Path, help="Check all seven additional benchmark catalogs.")
    parser.add_argument("--include-authored-tasks", action="store_true", help="Add original standard-I/O tasks.")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("--output-dir must be a new directory")
    if args.include_authored_tasks and args.benchmark_catalog_dir is None:
        parser.error("--include-authored-tasks requires --benchmark-catalog-dir")
    benchmark_rows, benchmark_provenance = (
        load_benchmark_catalogs(args.benchmark_catalog_dir) if args.benchmark_catalog_dir else ([], {})
    )
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    previous = [row for part in range(1, 6) for row in release_rows(part)]
    additions = list(release_rows(6))
    # Release v6 contains v5 plus test6.jsonl. Only the added file can contribute an unseen ID.
    frozen = freeze_evaluation(previous, additions)
    if frozen != json.loads(FROZEN_EVALUATION.read_text()):
        raise ValueError("the downloaded LiveCodeBench release differs from the frozen evaluation IDs")
    reserved = {evaluation_key(row) for row in frozen["problems"]}
    evaluation_rows = (
        previous + additions if benchmark_provenance else [row for row in additions if evaluation_key(row) in reserved]
    )
    with tempfile.TemporaryDirectory(dir=args.output_dir.parent) as tmp:
        staging = Path(tmp) / "dataset"
        staging.mkdir()
        audit = prepare_splits(
            staging,
            evaluation_rows,
            contest_rows("valid"),
            contest_rows("train"),
            args.min_rating,
            args.max_rating,
            benchmark_rows=benchmark_rows,
            authored=authored_pairs() if args.include_authored_tasks else None,
        )
        if benchmark_provenance:
            audit["benchmark_catalogs"] = benchmark_provenance
        (staging / "evaluation.json").write_bytes(FROZEN_EVALUATION.read_bytes())
        audit["sha256"] = {}
        for path in sorted(staging.iterdir()):
            with path.open("rb") as stream:
                audit["sha256"][path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
        if not benchmark_provenance and (args.min_rating, args.max_rating) == (1200, 2200):
            frozen_path = Path(__file__).with_name("swarm_data_provenance.json.gz")
            with gzip.open(frozen_path, "rt") as stream:
                if audit != json.load(stream):
                    raise ValueError("rebuilt default splits differ from the frozen selection or file hashes")
        (staging / "provenance.json").write_text(json.dumps(audit, indent=2) + "\n")
        staging.rename(args.output_dir)


if __name__ == "__main__":
    main()
