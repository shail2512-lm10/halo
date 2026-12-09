"""Supplemental paired statistics preserve incomplete benchmark coverage."""

import pytest

from competition.swarm_supplemental_report import supplemental_report


def test_missing_results_are_not_counted_as_regressions_or_cost():
    revision = "a" * 40
    manifest = {"suites": {"fixture": {"task_ids": ["x", "y", "z"], "harness_revision": revision}}}
    rows = [
        {"suite": "fixture", "task_id": task, "arm": arm, "score": score, "harness_revision": revision}
        for task, arm, score in [("x", "base", 1), ("x", "trained", 0), ("y", "base", 1)]
    ]
    rows[0]["cost_usd"] = 0.05
    report = supplemental_report(manifest, rows, resamples=10)["fixture"]
    assert report["paired_tasks"] == 1
    assert report["missing"] == {"base": ["z"], "trained": ["y", "z"]}
    assert report["regressions"] == ["x"]
    assert report["paired_gain"] == {"mean": -1, "interval_95": [-1, -1]}
    assert report["cost_usd"] == {"base": {"observations": 1, "total": 0.05}, "trained": {"observations": 0, "total": None}}
    with pytest.raises(ValueError, match="duplicate"):
        supplemental_report(manifest, [*rows, rows[0]])


def test_paired_scores_require_matching_provider_configuration():
    manifest = {"suites": {"fixture": {"task_ids": ["x"], "harness_revision": "fixed"}}}
    row = {
        "suite": "fixture", "task_id": "x", "score": 1, "harness_revision": "fixed",
        "judge": {"provider": "baseten", "model": "judge"},
        "search_policy": {"providers": ["tavily", "firecrawl"]},
    }
    base, trained = ({**row, "arm": arm} for arm in ("base", "trained"))
    assert supplemental_report(manifest, [base, trained], resamples=10)["fixture"]["paired_tasks"] == 1
    with pytest.raises(ValueError, match="different judge"):
        supplemental_report(manifest, [base, {**trained, "judge": {"provider": "nebius", "model": "judge"}}])
    with pytest.raises(ValueError, match="different search_policy"):
        supplemental_report(manifest, [base, {**trained, "search_policy": {"providers": ["firecrawl"]}}])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
