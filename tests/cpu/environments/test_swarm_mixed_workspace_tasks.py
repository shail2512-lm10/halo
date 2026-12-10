"""Authored workspaces have disjoint statements and reproducible reference state."""

import json
from collections import Counter
from pathlib import PurePosixPath

import pytest

from competition.swarm_data_selection import StatementIndex, _words
from competition.swarm_mixed_workspace_tasks import authored_workspaces
from competition.swarm_workspace_search import WorkspaceSearch


def test_authored_workspaces_are_disjoint_and_match_split_budget():
    counts = Counter()
    identifiers = set()
    statements = StatementIndex()
    for record in authored_workspaces():
        public, private = record["public"], record["private"]
        identifier = public["problem_id"]
        assert identifier == private["problem_id"]
        assert identifier not in identifiers
        identifiers.add(identifier)

        counts[record["split"], public["family"]] += 1
        words = _words(public["statement"])
        assert not statements.match(words), identifier
        statements.add(identifier, words, compare_near=True)

        fixture, rubric = public["workspace"], private["workspace"]
        original, reference = fixture["files"], private["reference_files"]
        assert set(reference) <= set(fixture["writable"])
        assert original | reference != original

        for name in original | reference:
            path = PurePosixPath(name)
            assert not path.is_absolute() and ".." not in path.parts and path.as_posix() == name

        if public["family"] == "repository":
            assert set(rubric["dependencies"]) <= set(original)
            assert rubric["entrypoint"] in reference
            assert len(rubric["stdin_tests"]) >= 3
        else:
            assert rubric["files"] == reference

    assert counts == {
        (split, family): size
        for split, size in (("train", 24), ("valid", 6))
        for family in ("repository", "terminal", "service", "artifact")
    }


def test_service_clocks_have_exact_target_with_only_scheduled_writes():
    clock_records = []
    for record in authored_workspaces():
        public = record["public"]
        if public["family"] != "service":
            continue
        fixture = public["workspace"]
        if "schedule" not in fixture:
            assert "advance_time" not in fixture["tools"]
            assert "write_file" in fixture["tools"]
            continue

        assert fixture["tools"] == ["list_files", "read_file", "advance_time"]
        clock_records.append(record["split"])
        reference = record["private"]["reference_files"]
        due, future = fixture["schedule"]
        assert 0 < due["at"] == future["at"] - 1
        assert set(fixture["writable"]) == {due["path"], future["path"]}
        assert due["content"] == reference[due["path"]]
        assert due["content"] != fixture["files"][due["path"]]
        assert future["content"] != reference[future["path"]]
        assert fixture["files"][future["path"]] == reference[future["path"]]

    assert Counter(clock_records) == {"train": 2, "valid": 1}


def test_live_search_corpus_preserves_development_and_family_counts():
    original = list(authored_workspaces())
    live = list(authored_workspaces(live_search=True))
    assert [row for row in live if row["split"] == "valid"] == [row for row in original if row["split"] == "valid"]
    assert Counter((row["split"], row["public"]["family"]) for row in live) == Counter(
        (row["split"], row["public"]["family"]) for row in original
    )
    searches = [row for row in live if "search_web" in row["public"]["workspace"]["tools"]]
    assert {row["public"]["family"] for row in searches} == {"artifact", "service"}
    for row in searches:
        public = row["public"]
        query, = public["workspace"]["web_search"]["queries"]
        assert row["split"] == "train" and query in public["statement"]
        assert row["private"]["reference_files"] == row["private"]["workspace"]["files"]


def test_reviewed_synthetic_tasks_remain_training_only():
    tasks = {row["public"]["problem_id"]: row for row in authored_workspaces()}
    expected = {
        "order-fulfillment-state-machine": ("service", 1, 1),
        "warehouse-catalog-reconciliation": ("service", 1, 1),
        "transfer-lane-catalog-allowances": ("service", 1, 1),
        "support-credit-window": ("service", 2, 2),
        "csv-filter-and-rank": ("artifact", 1, 1),
        "json-reconcile-payments": ("artifact", 2, 1),
        "exhibit-catalog-label-dispatch": ("artifact", 1, 2),
        "restoration-width-catalog-labels": ("artifact", 1, 1),
    }
    for slug, (family, inputs, outputs) in expected.items():
        row = tasks[f"authored:{slug}"]
        fixture = row["public"]["workspace"]
        assert (row["split"], row["public"]["family"]) == ("train", family)
        search = "search_catalog" in fixture["tools"]
        allowed_tools = {"list_files", "read_file", "write_file"}
        assert search == ("catalog" in slug)
        assert set(fixture["tools"]) == allowed_tools | ({"search_catalog"} if search else set())
        assert len(fixture["files"]) == inputs
        assert len(fixture["writable"]) == outputs
        assert inputs + outputs + search <= 4
        assert set(fixture["files"]).isdisjoint(fixture["writable"])


def test_retrieval_references_use_evidence_outside_the_local_files():
    rows = {record["public"]["problem_id"]: record for record in authored_workspaces()}
    examples = (
        ("warehouse-catalog-reconciliation", "warehouse b", "warehouse b current", "D400"),
        ("exhibit-catalog-label-dispatch", "exhibit label", "exhibit label current corrections", "White cup"),
    )
    for slug, broad, narrow, evidence in examples:
        record = rows[f"authored:{slug}"]
        fixture = record["public"]["workspace"]
        search = WorkspaceSearch(fixture["search_documents"])
        assert len(json.loads(search.search(broad))) > 1
        hit, = json.loads(search.search(narrow))
        assert evidence in hit["text"]
        assert all(evidence not in text for text in fixture["files"].values())
        assert any(evidence in text for text in record["private"]["reference_files"].values())


def test_hard_synthetic_references_cover_conflicts_and_boundary_states():
    tasks = {row["public"]["problem_id"]: row for row in authored_workspaces()}
    schedule = tasks["authored:state-simulation-chronicle"]
    assert schedule["split"] == "train"
    assert schedule["private"]["reference_files"]["schedule.csv"].splitlines()[1:] == [
        "J1,4,6", "J2,0,3", "J3,1,3", "J4,2,5", "J5,4,7",
        "J6,3,4", "J7,6,8", "J8,8,10", "J9,queued,queued",
    ]
    reconciliation = tasks["authored:artifact-reconciliation-matrix"]
    assert reconciliation["split"] == "train"
    assert reconciliation["private"]["reference_files"]["reconciliation.csv"].splitlines()[1:] == [
        "C1,5,1,6,OK", "C2,3,1,4,OK", "C3,7,1,8,OK", "C4,2,0,2,MISMATCH",
        "C6,4,-2,2,CLAMPED", "C9,3,2,5,OK", "C10,5,-1,4,OK",
        "C11,2,-2,0,REMOVED", "C12,0,4,4,OK",
    ]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
