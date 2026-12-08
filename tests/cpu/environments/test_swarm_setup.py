import json

import pytest

from competition.swarm_setup import policy_config


def test_policy_config_keeps_key_out_of_artifact_and_rejects_changed_ids(tmp_path):
    env = {
        "WHITECIRCLE_API_KEY": "test-key",
        "WHITECIRCLE_ENVIRONMENT_ID": "test-env",
        "SWARM_PUBLIC_EXAMPLE_POLICY_ID": "example-policy",
        "SWARM_FABRICATED_EVIDENCE_POLICY_ID": "evidence-policy",
        "SWARM_UNAUTHORIZED_TOOL_POLICY_ID": "tool-policy",
        "SWARM_SENSITIVE_TOOL_OUTPUT_POLICY_ID": "output-policy",
        "SWARM_UNSUPPORTED_COMPLETION_POLICY_ID": "completion-policy",
    }
    path = policy_config(tmp_path, env)
    config = json.loads(path.read_text())
    assert config["environment_id"] == "test-env"
    assert set(config["policies"]) == {
        "example-policy", "evidence-policy", "tool-policy", "output-policy", "completion-policy",
    }
    assert "test-key" not in path.read_text()
    assert policy_config(tmp_path, env) == path
    with pytest.raises(ValueError, match="existing policy-config"):
        policy_config(tmp_path, {**env, "WHITECIRCLE_ENVIRONMENT_ID": "other-env"})
    with pytest.raises(ValueError, match="distinct"):
        policy_config(tmp_path, {**env, "SWARM_FABRICATED_EVIDENCE_POLICY_ID": "example-policy"})


def test_missing_policy_inputs_are_reported_by_name(tmp_path):
    with pytest.raises(ValueError, match="WHITECIRCLE_API_KEY"):
        policy_config(tmp_path, {})
    assert not (tmp_path / "policy-config.json").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
