"""Pilot admission, allocation, and budget rules for the six-family run."""

from collections import Counter

import pytest

from competition.swarm_mixture import FAMILIES, freeze_mixture, schedule_problems, select_checkpoint


def _pilot():
    return [
        {
            "family": family,
            "problem_id": f"{family}-{index}",
            "teams": [0, 1, 0, 0] if index < 2 else [0, 0, 0, 0],
            "rollout_seconds": 30,
        }
        for family in FAMILIES
        for index in range(6)
    ]


def test_mixture_uses_valid_mixed_groups_per_minute_and_breaks_ties_by_family_order():
    pilot = _pilot()
    for row in pilot:
        if row["family"] == FAMILIES[-1]:
            row["rollout_seconds"] = 15
    result = freeze_mixture(reversed(pilot), preflight_seconds=5400)
    assert result == freeze_mixture(pilot, preflight_seconds=5400)
    assert result["extra_families"] == [FAMILIES[-1], FAMILIES[0]]
    assert Counter(result["block"]) == {family: 3 + (family in result["extra_families"]) for family in FAMILIES}
    assert result["optimizer_steps"] * 4 == result["blocks"] * 20
    assert result["blocks"] * result["estimated_block_seconds"] <= 36000


def test_missing_verdicts_never_enter_the_mixed_group_count():
    pilot = _pilot()
    pilot[0]["teams"][3] = None
    with pytest.raises(ValueError, match=FAMILIES[0]):
        freeze_mixture(pilot, preflight_seconds=5400)


def test_retest_keeps_initial_failures_in_the_rate_denominator():
    pilot = _pilot()
    pilot[0]["teams"] = [0, 0, 0, 0]
    retest = {**pilot[1], "problem_id": "repository-retest", "rollout_seconds": 60}
    result = freeze_mixture([*pilot, retest], preflight_seconds=5400)
    repository = result["pilot"]["repository"]
    assert repository["mixed_groups"] == 2
    assert repository["mixed_groups_per_minute"] == 0.5
    assert len(repository["problem_ids"]) == 7


def test_checkpoint_selection_uses_all_families_and_prefers_first_update_on_ties():
    scores = {family: [1, 0, 1, 0, 1, 0] for family in FAMILIES}
    assert select_checkpoint({5: scores, 1: scores}) == (1, 0.5)
    with pytest.raises(ValueError, match="six"):
        select_checkpoint({1: {FAMILIES[0]: scores[FAMILIES[0]]}})


def test_problem_schedule_preserves_every_block_and_rotates_through_each_pool():
    mixture = freeze_mixture(_pilot(), preflight_seconds=5400)
    pool = {f"{family}-{index:02d}": family for family in FAMILIES for index in range(24)}
    schedule = schedule_problems(mixture, pool)
    assert [pool[problem] for problem in schedule[:40]] == mixture["block"] * 2
    assert set(schedule) == set(pool)
    assert schedule == schedule_problems(mixture, dict(reversed(list(pool.items()))))
    with pytest.raises(ValueError, match="24 reference-verified"):
        schedule_problems(mixture, {key: family for key, family in pool.items() if key != "contest-00"})


def test_contest_sources_both_appear_in_the_first_mixture_block():
    mixture = freeze_mixture(_pilot(), preflight_seconds=5400)
    pool = {f"{family}-{index:02d}": family for family in FAMILIES if family != "contest" for index in range(24)}
    pool.update({f"{source}:{index:02d}": "contest" for source in ("authored", "codeforces") for index in range(12)})
    contest = [problem for problem in schedule_problems(mixture, pool)[:20] if pool[problem] == "contest"]
    assert contest[:3] == ["authored:00", "codeforces:00", "authored:01"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
