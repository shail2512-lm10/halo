"""Check that missing infrastructure grades survive official artifact import."""

import json

import pytest

from competition.swarm_supplemental_import import import_results


def test_verified_keeps_empty_patches_and_does_not_score_infrastructure_failures(tmp_path):
    report = tmp_path / "results.json"
    report.write_text(json.dumps({
        "resolved_ids": ["a"], "unresolved_ids": ["b"], "empty_patch_ids": ["c"], "error_ids": [],
        "infra_failure_ids": ["b"], "ambiguous_failure_ids": [],
    }))
    spec = {"task_ids": ["a", "b", "c", "d"], "harness_revision": "pin"}
    records = import_results("swe-bench-verified", spec, "base", report)
    assert [record["score"] for record in records] == [1, None, 0, None]
    with pytest.raises(ValueError, match="unfrozen"):
        import_results("swe-bench-verified", {**spec, "task_ids": ["b", "c", "d"]}, "trained", report)


def test_harbor_import_preserves_score_latency_and_cost(tmp_path):
    trial = tmp_path / "trial"
    trial.mkdir()
    (trial / "result.json").write_text(json.dumps({
        "task_name": "a", "verifier_result": {"rewards": {"reward": 0.8}}, "agent_result": {"cost_usd": 0.25},
        "started_at": "2026-12-08T01:02:15+00:00", "finished_at": "2026-12-08T01:02:18+00:00",
    }))
    records = import_results("swe-bench-pro", {"task_ids": ["a"], "harness_revision": "pin"}, "trained", tmp_path)
    assert records == [{
        "suite": "swe-bench-pro", "task_id": "a", "arm": "trained", "harness_revision": "pin",
        "score": 0.8, "latency_seconds": 3, "cost_usd": 0.25, "error": None,
    }]


def test_livecodebench_pro_import_distinguishes_a_missing_program_from_a_judge_failure(tmp_path):
    report = tmp_path / "benchmark_result.json"
    report.write_text(json.dumps([
        {"problem_id": key, "platform": "codeforces", "judge_result": "Judge Failed", "text_response": "response", "code": code}
        for key, code in (("a", None), ("b", "solution"))
    ]))
    spec = {"task_ids": ["codeforces:a", "codeforces:b"], "harness_revision": "pin"}
    records = import_results("livecodebench-pro", spec, "base", report)
    assert [record["score"] for record in records] == [0, None]


def test_scicode_import_combines_validation_and_test_logs_for_the_same_arm(tmp_path):
    paths = [tmp_path / "validation.json", tmp_path / "test.json"]
    for result, path in enumerate(paths):
        path.write_text(json.dumps({"samples": [
            {"id": result + 1, "scores": {"scicode_scorer": {"value": {"Problem Correctness": result}}}},
        ]}))
    spec = {"task_ids": ["1", "2"], "harness_revision": "pin"}
    records = import_results("scicode", spec, "base", *paths)
    assert [record["score"] for record in records] == [0, 1]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
