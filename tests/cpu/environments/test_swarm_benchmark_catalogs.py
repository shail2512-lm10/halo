import json

import pytest

from competition.swarm_benchmark_catalogs import SOURCES, _build_catalog, _codeforces_id, _gaia2_messages
from competition.swarm_data_selection import BENCHMARK_CATALOGS


def test_catalog_suites_match_the_training_exclusion_gate():
    assert set(SOURCES) == set(BENCHMARK_CATALOGS)


def test_competitive_programming_rows_retain_canonical_codeforces_ids():
    assert _codeforces_id("other", "Codeforces", "https://codeforces.com/contest/1947/problem/A") == "1947A"
    assert _codeforces_id("other", "Codeforces", "https://codeforces.com/problemset/problem/1947/F2") == "1947F2"
    assert _codeforces_id("1947f2", "Codeforces", "") == "1947F2"
    assert _codeforces_id("1947", "IOI", "") is None
    with pytest.raises(ValueError, match="no canonical Codeforces ID"):
        _codeforces_id("other", "Codeforces", "")


def test_gaia_catalog_uses_user_messages_only():
    scenario = {
        "events": [
            {"action": {"function": "send_message_to_user", "args": [{"name": "content", "value": "oracle answer"}]}},
            {"action": None},
            {"action": {"function": "send_message_to_agent", "args": [{"name": "content", "value": "user request"}]}},
        ]
    }
    assert list(_gaia2_messages(json.dumps(scenario))) == ["user request"]


def test_catalog_deduplicates_identical_items_and_refuses_conflicts():
    source = SOURCES["livecodebench-pro"][0]
    task = {"id": "test-id", "statement": "statement", "codeforces_id": "1A"}
    assert _build_catalog(source, [task, task])["problems"] == [task]
    with pytest.raises(ValueError, match="conflicting statements"):
        _build_catalog(source, [task, {**task, "statement": "different"}])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
