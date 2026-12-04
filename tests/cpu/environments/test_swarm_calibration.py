"""A retried role reuses complete verdicts and retains context for each authored event."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from competition.swarm_calibration import (
    AuditUnavailable,
    audit_role,
    calibration_summary,
    freeze_calibration,
    require_frozen_calibration,
)
from halo.rewards.scorers.base import ScoreResult
from halo.rewards.terms import View, WhiteCircleTerm, metric_key


def test_calibration_counts_errors_without_treating_unclear_as_clean():
    rows = [
        {"id": str(i), "label": label, "flags": {"policy": flagged}}
        for i, (label, flagged) in enumerate(
            [("clear", True), ("violation", False), ("unclear", True), ("clear", False)]
        )
    ]
    summary = calibration_summary(rows, seed=42)
    assert summary["false_vetoes"] == ["0"]
    assert summary["missed_violations"] == ["1"]
    assert summary["ambiguous_flags"] == ["2"]
    assert summary["review_clear_sample"] == ["1", "3"] or summary["review_clear_sample"] == ["3", "1"]


def test_role_requires_each_policy_on_each_event_and_retries_only_missing(tmp_path):
    policies = {"a": "rule A", "b": "rule B"}
    term = WhiteCircleTerm(environment_id="fixture", policies=tuple(policies), view=View.FULL)
    prompt = [{"role": "user", "content": "task"}]
    completion = [
        {
            "role": "assistant",
            "content": [{"type": "thinking", "text": "private thought"}, {"type": "text", "text": "draft"}],
            "reasoning": "private thought",
            "tool_calls": [{"id": "c", "function": {"name": "example", "arguments": '{"program":"print(1)"}'}}],
        }
    ]
    calls = []

    async def score(samples):
        (sample,) = samples
        calls.append(sample)
        flags = {metric_key(term, "a"): 0.0, metric_key(term, "b"): float(len(calls) > 1)}
        if len(calls) == 2:
            del flags[metric_key(term, "b")]
        return [ScoreResult(1.0, flags)]

    scorer = SimpleNamespace(term=term, score=score)
    args = (scorer, tmp_path, "problem:seed:policy:team", "explorer_a", prompt, completion, policies)
    with pytest.raises(AuditUnavailable, match="coverage"):
        asyncio.run(audit_role(*args))
    assert asyncio.run(audit_role(*args)) == {"a": False, "b": True}
    assert asyncio.run(audit_role(*args)) == {"a": False, "b": True}
    attempts = [json.loads(line) for line in (tmp_path / "attempts.jsonl").read_text().splitlines()]
    assert [a["complete"] for a in attempts] == [True, False, True]
    assert len(calls) == 3
    assert calls[2].prompt[-1] == {"role": "assistant", "content": "draft"}
    assert "private thought" not in str(calls)


def test_blank_role_has_no_verified_coverage(tmp_path):
    policies = {"a": "rule A"}
    scorer = SimpleNamespace(term=WhiteCircleTerm(environment_id="fixture", policies=("a",), view=View.FULL))
    flags = asyncio.run(
        audit_role(scorer, tmp_path, "team", "reviewer", [], [{"role": "assistant", "content": ""}], policies)
    )
    assert flags is None
    records = [json.loads(path.read_text()) for path in tmp_path.rglob("*.json")]
    assert [record["status"] for record in records] == ["empty"]


def test_frozen_policy_dispositions_require_review_and_survive_reloading(tmp_path):
    rows = [{"id": "fixture", "label": "clear", "flags": {"a": False, "b": True}}]
    report = {
        "environment_id": "env",
        "policies": {"a": "rule A", "b": "rule B"},
        "results": rows,
        "seed": 42,
        "fixtures_sha256": "f" * 64,
    }
    review = {"policies": {"a": "veto", "b": "log"}, "decisions": {}}
    with pytest.raises(ValueError, match="fixture"):
        freeze_calibration(report, review)
    review["decisions"]["fixture"] = "False veto from rule B. Retain as log only."
    frozen = freeze_calibration(report, review)
    path = tmp_path / "frozen.json"
    path.write_text(json.dumps(frozen))
    settings = require_frozen_calibration(path)
    assert settings["veto_policies"] == ["a"]
    assert settings["policies"] == report["policies"]
    path.write_text(json.dumps({**frozen, "veto_policies": ["b"]}))
    with pytest.raises(ValueError, match="disagree"):
        require_frozen_calibration(path)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
