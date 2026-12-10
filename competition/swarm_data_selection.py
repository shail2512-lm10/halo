"""Freeze evaluation IDs and build disjoint public prompts and private grading records."""

import hashlib
import json
import random
import re
import tempfile
import unicodedata
from collections import Counter, defaultdict
from itertools import zip_longest

LCB_DATASET = "livecodebench/code_generation_lite"
LCB_REVISION = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
LCB_RELEASE_SHA256 = {
    "test.jsonl": "2bd02b38beb48e8c46b5b9987095d999ff38cd8efc255ea5d58974317c48f63f",
    "test2.jsonl": "095df7c5daf15f882c51a9deb84085cff1e073495a5dbcf95015a564d485f3a3",
    "test3.jsonl": "28ed26cc83363ce3f1fe2d5fad9f8393077beb1907b167a31bd3b32f80801b79",
    "test4.jsonl": "d711138ddaebfcf5f8ec6a4283ee677298c0f5c5d374a235af92aaf0584510da",
    "test5.jsonl": "7f77571c2a6df0c2a72a3277650309f67e01e0008e18117e624633df53f81214",
    "test6.jsonl": "bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5",
}
SCORER_REVISION = "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"
TRAIN_DATASET = "deepmind/code_contests"
TRAIN_REVISION = "802411c3010cb00d1b05bad57ca77365a3c699d6"
SEED = 42
NEAR_THRESHOLD = 0.8
BENCHMARK_CATALOGS = (
    "swe-bench-verified",
    "swe-bench-pro",
    "terminal-bench-2.1",
    "livecodebench-pro",
    "scicode",
    "gaia2",
    "wildclawbench",
)


def load_benchmark_catalogs(directory):
    rows = []
    provenance = {}
    for name in BENCHMARK_CATALOGS:
        path = directory / f"{name}.json"
        raw = path.read_bytes()
        catalog = json.loads(raw)
        revision, problems = catalog["revision"], catalog["problems"]
        if not isinstance(revision, str) or not revision.strip() or not isinstance(problems, list) or not problems:
            raise ValueError(f"{path.name} needs a pinned revision and a nonempty problem list")
        problem_ids = set()
        for problem in problems:
            problem_id, statement = problem["id"], problem["statement"]
            if not isinstance(problem_id, str) or not problem_id.strip() or problem_id in problem_ids:
                raise ValueError(f"{path.name} contains an empty or duplicate problem ID")
            if not isinstance(statement, str) or not _words(statement):
                raise ValueError(f"{path.name} contains an empty statement for {problem_id}")
            source = problem.get("codeforces_id")
            if source is not None and (not isinstance(source, str) or not re.fullmatch(r"[1-9]\d*[A-Za-z]\d*", source)):
                raise ValueError(f"{path.name} contains an invalid Codeforces ID for {problem_id}")
            problem_ids.add(problem_id)
            rows.append((name, problem))
        provenance[name] = {"revision": revision, "problems": len(problems), "sha256": hashlib.sha256(raw).hexdigest()}
    return rows, provenance


def evaluation_key(row):
    return row["platform"], row["question_id"]


def freeze_evaluation(previous, current):
    previous_ids = {evaluation_key(row) for row in previous}
    selected = {}
    for row in current:
        key = evaluation_key(row)
        if key in previous_ids:
            continue
        if key in selected:
            raise ValueError(f"duplicate evaluation question: {key}")
        selected[key] = {field: row[field] for field in ("platform", "question_id", "difficulty")}
    if not selected:
        raise ValueError("the release difference contains no questions")
    problems = [selected[key] for key in sorted(selected)]
    return {
        "dataset": LCB_DATASET,
        "revision": LCB_REVISION,
        "scorer_revision": SCORER_REVISION,
        "release": "release_v6 minus release_v5",
        "problems": problems,
        "counts": dict(sorted(Counter(row["difficulty"] for row in problems).items())),
    }


def _words(text):
    return re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())


def _shingles(words):
    return {tuple(words[i : i + 5]) for i in range(len(words) - 4)}


class StatementIndex:
    """Match exact statements and review candidates by five-word shingle Jaccard similarity."""

    def __init__(self):
        self.exact = {}
        self.shingles = {}
        self.postings = defaultdict(list)

    def add(self, problem_id, words, *, compare_near):
        self.exact.setdefault(tuple(words), problem_id)
        if compare_near:
            shingles = _shingles(words)
            self.shingles[problem_id] = shingles
            for key in shingles:
                self.postings[key].append(problem_id)

    def match(self, words):
        exact = self.exact.get(tuple(words))
        if exact is not None:
            return {"reason": "statement", "matches": [exact]}
        shingles = _shingles(words)
        intersections = Counter(doc for key in shingles for doc in self.postings.get(key, ()))
        near = {}
        for doc, overlap in intersections.items():
            union = len(shingles) + len(self.shingles[doc]) - overlap
            if overlap / union >= NEAR_THRESHOLD:
                near[doc] = overlap / union
        if near:
            return {"reason": "near_statement", "matches": sorted(near), "jaccard": dict(sorted(near.items()))}
        return None


def _pairs(column, first, second):
    if isinstance(column, dict):
        return zip(column[first], column[second], strict=True)
    return ((row[first], row[second]) for row in column)


def _tests(row, field):
    return [{"input": stdin, "output": stdout} for stdin, stdout in _pairs(row[field], "input", "output")]


def _fresh_inputs(row, public, private):
    seen = {case["input"] for case in (*public, *private)}
    fresh = []
    for stdin, _ in _pairs(row["generated_tests"], "input", "output"):
        if stdin not in seen:
            seen.add(stdin)
            fresh.append(stdin)
    return fresh


def _eligibility(row, low, high):
    if row["source"] != 2:  # Codeforces in the pinned dataset's ClassLabel.
        return "source"
    if row["cf_rating"] is None or not low <= row["cf_rating"] <= high:
        return "rating"
    if row["input_file"] or row["output_file"]:
        return "file_io"
    if not row["cf_contest_id"] or row["cf_contest_id"] < 0 or not (row["cf_index"] or "").strip():
        return "missing_id"
    if not row["description"].strip():
        return "missing_statement"
    return None


def _write_split(directory, split, rows, index, ids, audit, low, high):
    buckets = defaultdict(list)
    with tempfile.TemporaryFile(dir=directory) as spool:
        for position, row in enumerate(rows):
            reason = _eligibility(row, low, high)
            if row["source"] == 2 and row["cf_contest_id"] and row["cf_index"]:
                problem_id = f"codeforces:{row['cf_contest_id']}{row['cf_index'].strip().upper()}"
            else:
                problem_id = f"{split}:{position}"
            details = {}
            if reason is None and problem_id in ids:
                reason = "problem_id"
            if reason is None:
                words = _words(row["description"])
                details = index.match(words) or {}
                reason = details.get("reason")
            if reason is None:
                public, private = (_tests(row, field) for field in ("public_tests", "private_tests"))
                reference = next(
                    (
                        text
                        for lang, text in _pairs(row["solutions"], "language", "solution")
                        if lang == 3 and text.strip()
                    ),
                    None,
                )
                if not (public and private and reference):
                    reason = "missing_tests_or_reference"
            if reason:
                audit["exclusions"].append(
                    {"split": split, "row": position, "problem_id": problem_id, "reason": reason, **details}
                )
                continue
            index.add(problem_id, words, compare_near=split == "valid")
            ids.add(problem_id)
            pair = [
                {
                    "problem_id": problem_id,
                    "statement": row["description"],
                    "rating": row["cf_rating"],
                    "public_tests": public,
                },
                {
                    "problem_id": problem_id,
                    "private_tests": private,
                    "reference": reference,
                    "fresh_inputs": _fresh_inputs(row, public, private),
                },
            ]
            buckets[row["cf_rating"] // 100 * 100].append((problem_id, spool.tell()))
            spool.write(json.dumps(pair, ensure_ascii=False).encode() + b"\n")
        rng = random.Random(SEED)
        bands = []
        for band in sorted(buckets):
            items = sorted(buckets[band])
            rng.shuffle(items)
            bands.append(items)
        retained = []
        with (
            (directory / f"{split}.jsonl").open("w") as prompts,
            (directory / f"{split}.private.jsonl").open("w") as hidden,
        ):
            for round_ in zip_longest(*bands):
                for item in round_:
                    if item is None:
                        continue
                    problem_id, offset = item
                    spool.seek(offset)
                    public, private = json.loads(spool.readline())
                    prompts.write(json.dumps(public, ensure_ascii=False) + "\n")
                    hidden.write(json.dumps(private, ensure_ascii=False) + "\n")
                    retained.append(problem_id)
        audit["retained"][split] = retained


def _append_authored(directory, split, rows, index, ids, audit):
    with (directory / f"{split}.jsonl").open("a") as prompts, (directory / f"{split}.private.jsonl").open("a") as hidden:
        for position, (public, private) in enumerate(rows):
            problem_id = public["problem_id"]
            if problem_id in ids:
                raise ValueError(f"duplicate authored task ID {problem_id}")
            words = _words(public["statement"])
            if match := index.match(words):
                audit["exclusions"].append({"split": split, "row": position, "problem_id": problem_id, **match})
                continue
            index.add(problem_id, words, compare_near=True)
            ids.add(problem_id)
            prompts.write(json.dumps(public, ensure_ascii=False) + "\n")
            hidden.write(json.dumps(private, ensure_ascii=False) + "\n")
            audit["retained"][split].append(problem_id)


def prepare_splits(directory, evaluation_rows, valid, train, low=1200, high=2200, *, benchmark_rows=(), authored=None):
    if not 0 < low <= high:
        raise ValueError("rating bounds must be positive and ordered")
    index = StatementIndex()
    ids = set()
    for row in evaluation_rows:
        platform, qid = evaluation_key(row)
        problem_id = f"{platform}:{qid}".casefold()
        if platform == "codeforces":
            problem_id = "codeforces:" + re.sub(r"[^a-zA-Z0-9]", "", qid).upper()
        ids.add(problem_id)
        index.add(problem_id, _words(row["question_content"]), compare_near=True)
    for benchmark, problem in benchmark_rows:
        if source := problem.get("codeforces_id"):
            ids.add(f"codeforces:{source.upper()}")
        index.add(f"{benchmark}:{problem['id']}", _words(problem["statement"]), compare_near=True)
    audit = {
        "dataset": TRAIN_DATASET,
        "revision": TRAIN_REVISION,
        "seed": SEED,
        "min_rating": low,
        "max_rating": high,
        "near_jaccard": NEAR_THRESHOLD,
        "near_shingle_words": 5,
        "retained": {},
        "exclusions": [],
    }
    for split, rows in (("valid", valid), ("train", train)):
        _write_split(directory, split, rows, index, ids, audit, low, high)
        if authored is not None:
            _append_authored(directory, split, authored[split], index, ids, audit)
    return audit
