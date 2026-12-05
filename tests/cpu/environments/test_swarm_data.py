import json

import pytest

from competition.swarm_data_selection import (
    BENCHMARK_CATALOGS,
    freeze_evaluation,
    load_benchmark_catalogs,
    prepare_splits,
)


def contest(contest_id, text, rating=1500):
    return {
        "source": 2,
        "cf_rating": rating,
        "cf_contest_id": contest_id,
        "cf_index": "A",
        "input_file": "",
        "output_file": "",
        "description": text,
        "public_tests": {"input": ["1"], "output": ["2"]},
        "private_tests": {"input": ["secret"], "output": ["answer"]},
        "generated_tests": {"input": ["secret", "1", "fresh", "fresh"], "output": ["answer", "2", "x", "x"]},
        "solutions": {"language": [1, 3], "solution": ["python2", "reference"]},
    }


def lcb(qid, text, platform="atcoder"):
    return {"platform": platform, "question_id": qid, "question_content": text, "difficulty": "hard"}


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_frozen_difference_includes_functional_and_namespaces_ids():
    frozen = freeze_evaluation([lcb("123", "old")], [lcb("123", "new", "leetcode"), lcb("123", "old")])
    assert frozen["problems"] == [{"platform": "leetcode", "question_id": "123", "difficulty": "hard"}]
    assert frozen["counts"] == {"hard": 1}


def test_exclusions_and_private_records(tmp_path):
    statement = " ".join(f"item{i}" for i in range(50))
    valid = [contest(7, "unique dev statement")]
    train = [
        contest(8, statement + " again"),
        contest(9, "Unique  dev STATEMENT!!"),
        contest(7, "same contest and index"),
        contest(10, "calculate an integral", 1700),
        contest(11, "compute a sum", 1200),
        {**contest(12, "file task"), "output_file": "output.txt"},
    ]
    audit = prepare_splits(tmp_path, [lcb("held", statement)], valid, train)
    public = read_rows(tmp_path / "train.jsonl")
    private = read_rows(tmp_path / "train.private.jsonl")
    assert len(public) == len(private) == 2
    assert [r["problem_id"] for r in public] == [r["problem_id"] for r in private]
    assert {r["rating"] for r in public} == {1200, 1700}
    assert "secret" not in json.dumps(public) and "reference" not in json.dumps(public)
    assert private[0]["reference"] == "reference"
    assert private[0]["fresh_inputs"] == ["fresh"]
    assert {r["reason"] for r in audit["exclusions"]} == {"near_statement", "statement", "problem_id", "file_io"}


def test_benchmark_catalog_excludes_source_ids_and_near_statements(tmp_path):
    statement = " ".join(f"term{i}" for i in range(50))
    benchmark_rows = [
        ("livecodebench-pro", {"id": "held-one", "statement": "different statement", "codeforces_id": "15a"}),
        ("terminal-bench-2.1", {"id": "held-two", "statement": statement}),
    ]
    audit = prepare_splits(
        tmp_path,
        [],
        [contest(15, "same source with rewritten wording")],
        [contest(16, statement + " again"), contest(17, "independent prompt")],
        benchmark_rows=benchmark_rows,
    )
    assert audit["retained"] == {"valid": [], "train": ["codeforces:17A"]}
    assert [row["reason"] for row in audit["exclusions"]] == ["problem_id", "near_statement"]
    assert audit["exclusions"][1]["matches"] == ["terminal-bench-2.1:held-two"]


def test_benchmark_catalogs_require_every_suite_and_record_source_revision(tmp_path):
    catalog = {"revision": "v1.0", "problems": [{"id": "task", "statement": "Independent test prompt"}]}
    for name in BENCHMARK_CATALOGS[:-1]:
        (tmp_path / f"{name}.json").write_text(json.dumps(catalog))
    with pytest.raises(FileNotFoundError, match="wildclawbench.json"):
        load_benchmark_catalogs(tmp_path)
    (tmp_path / "wildclawbench.json").write_text(json.dumps(catalog))
    rows, provenance = load_benchmark_catalogs(tmp_path)
    assert len(rows) == 7
    assert list(provenance) == list(BENCHMARK_CATALOGS)
    assert provenance["wildclawbench"]["revision"] == "v1.0"
    assert len(provenance["wildclawbench"]["sha256"]) == 64


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
