"""Companion benchmarks are frozen before either checkpoint is scored."""

import pytest

from competition.swarm_data_selection import BENCHMARK_CATALOGS
from competition.swarm_eval_subset import freeze_subsets


def _inputs():
    rows = [
        (suite, {"id": f"{suite}-{index}"})
        for suite in BENCHMARK_CATALOGS
        for index in range(15)
    ]
    provenance = {suite: {"revision": "1" * 40, "sha256": "2" * 64, "problems": 15} for suite in BENCHMARK_CATALOGS}
    eligibility = {
        suite: {
            "harness_revision": "3" * 40,
            "tasks": {f"{suite}-{index}": str(index % 3) for index in range(14)},
        }
        for suite in BENCHMARK_CATALOGS
    }
    return rows, provenance, eligibility


def test_frozen_subset_is_balanced_and_excludes_tasks_without_eligibility():
    rows, provenance, eligibility = _inputs()
    frozen = freeze_subsets(rows, provenance, eligibility, seed=42)
    assert frozen == freeze_subsets(reversed(rows), provenance, eligibility, seed=42)
    assert set(frozen["suites"]) == set(BENCHMARK_CATALOGS)
    for suite, data in frozen["suites"].items():
        assert data["counts"] == {"0": 4, "1": 4, "2": 4}
        assert len(data["task_ids"]) == 12
        assert f"{suite}-14" not in data["task_ids"]
        assert data["catalog"]["sha256"] == "2" * 64
        assert data["harness_revision"] == "3" * 40


def test_mismatched_catalog_cannot_freeze():
    rows, provenance, eligibility = _inputs()
    suite = BENCHMARK_CATALOGS[0]
    del eligibility[suite]["tasks"][f"{suite}-13"]
    eligibility[suite]["tasks"]["different-snapshot"] = "1"
    with pytest.raises(ValueError, match="different-snapshot"):
        freeze_subsets(rows, provenance, eligibility, seed=42)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
