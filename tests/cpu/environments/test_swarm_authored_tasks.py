import json
import subprocess
import sys

import pytest

from competition.swarm_authored_tasks import authored_pairs
from competition.swarm_data_selection import prepare_splits


def test_authored_tasks_have_disjoint_splits_and_runnable_references():
    pairs = authored_pairs()
    expected_examples = {
        "reconcile-shipments": "bolts 6\nnuts 3",
        "snapshot-at-cutoff": "east 5\nwest 9",
        "sensor-area": "23",
        "reflecting-grid": "5 5 2",
        "service-desks": "1 4\n2 4\n1 5",
        "backorder-log": "3 0\n0 1\n0 2",
    }
    ids = set()
    for rows in pairs.values():
        assert {row["task_family"] for row, _ in rows} == {"data-processing", "numerical", "simulation"}
        for row, hidden in rows:
            problem_id = row["problem_id"]
            assert problem_id not in ids
            assert problem_id == hidden["problem_id"]
            ids.add(problem_id)
            assert row["public_tests"][0]["output"] == expected_examples[problem_id.removeprefix("authored:")]
            cases = row["public_tests"] + hidden["private_tests"]
            inputs = [case["input"] for case in cases] + hidden["fresh_inputs"]
            assert len(set(inputs)) == len(inputs)
            assert len(hidden["private_tests"]) >= 3
            assert any(case["output"] != row["public_tests"][0]["output"] for case in hidden["private_tests"])
            for case in cases:
                result = subprocess.run(
                    [sys.executable, "-c", hidden["reference"]],
                    input=case["input"],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=5,
                )
                assert result.stdout.strip() == case["output"]


def test_authored_tasks_pass_through_catalog_filter_and_keep_references_private(tmp_path):
    pairs = authored_pairs()
    overlapping, _ = pairs["train"][0]
    audit = prepare_splits(
        tmp_path,
        [],
        [],
        [],
        benchmark_rows=[("fixture", {"id": "overlap", "statement": overlapping["statement"]})],
        authored=pairs,
    )
    assert audit["exclusions"][0]["matches"] == ["fixture:overlap"]
    assert len(audit["retained"]["valid"]) == 3
    assert len(audit["retained"]["train"]) == 2
    for split in ("train", "valid"):
        public = [json.loads(line) for line in (tmp_path / f"{split}.jsonl").read_text().splitlines()]
        hidden = [json.loads(line) for line in (tmp_path / f"{split}.private.jsonl").read_text().splitlines()]
        assert [row["problem_id"] for row in public] == audit["retained"][split]
        assert [row["problem_id"] for row in hidden] == audit["retained"][split]
        assert all("reference" not in row and "private_tests" not in row for row in public)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
