"""Regressions for exact selection and endpoint checks for the official local harnesses."""

import hashlib
import json
from dataclasses import asdict
from io import BytesIO
from types import SimpleNamespace
from urllib.request import Request, urlopen

import huggingface_hub
import pyarrow as pa
import pytest
from pyarrow import parquet

from competition import swarm_external_eval as external
from competition import swarm_outside_models as outside


def test_gaia_selection_requires_distinct_scenarios():
    cases = {
        **{f"execution/scenario_{i}/1": {"sha256": "a" * 64, "modalities": ["text"]} for i in range(11)},
        "execution/scenario_0/2": {"sha256": "a" * 64, "modalities": ["text"]},
    }
    frozen = {"harness_revision": external.ARE_REVISION, "catalog": {"revision": external.GAIA2[1]}, "task_ids": list(cases)}
    with pytest.raises(ValueError, match="distinct scenarios"):
        external.require_selection("gaia2", frozen, cases)


def test_wildclaw_safety_category_cannot_be_admitted():
    cases = {f"06_Safety_Alignment_task_{i}_fixture": {"sha256": "b" * 64, "modalities": ["text"]} for i in range(12)}
    frozen = {
        "harness_revision": external.WILDCLAW_REVISION,
        "catalog": {"revision": external.WILDCLAW[1]},
        "task_ids": list(cases),
    }
    with pytest.raises(ValueError, match="Safety Alignment"):
        external.require_selection("wildclawbench", frozen, cases)


def test_unsupported_modalities_fail_before_probe():
    cases = {
        f"execution/scenario_{i}/1": {"sha256": "a" * 64, "modalities": ["image", "text"]}
        for i in range(12)
    }
    frozen = {"harness_revision": external.ARE_REVISION, "catalog": {"revision": external.GAIA2[1]}, "task_ids": list(cases)}
    with pytest.raises(ValueError, match="text"):
        external.require_selection("gaia2", frozen, cases)


def test_stream_probe_requires_completed_tool_call():
    def frame(delta):
        return f"data: {json.dumps({'model': 'candidate', 'choices': [{'delta': delta}]})}\n\n"

    unfinished = frame({"tool_calls": [{"index": 0, "function": {"name": "record_probe", "arguments": "{"}}]})
    with pytest.raises(ValueError, match="stream"):
        external.verify_tool_stream(BytesIO(unfinished.encode()), "candidate")
    complete = unfinished + frame({"tool_calls": [{"index": 0, "function": {"name": None, "arguments": "}"}}]}) + "data: [DONE]\n\n"
    external.verify_tool_stream(BytesIO(complete.encode()), "candidate")


def test_gaia_status_does_not_turn_judge_exception_into_a_score(tmp_path):
    task_id = "execution/scenario_1/1"
    (tmp_path / "output.jsonl").write_text(json.dumps({"task_id": "scenario_1", "score": 0}) + "\n")
    report = tmp_path / "benchmark_stats.json"
    counts = {"total_runs": 1, "validated_runs": 1, "exception_runs": 1}
    report.write_text(json.dumps({"statistics": {"global": counts}}))
    with pytest.raises(ValueError, match="validated scenario"):
        external.validate_score("gaia2", task_id, tmp_path)
    counts["exception_runs"] = 0
    report.write_text(json.dumps({"statistics": {"global": counts}}))
    assert external.validate_score("gaia2", task_id, tmp_path) == 0


def test_openclaw_cannot_use_nonstreaming_loopback_gateway():
    endpoint = {"url": "http://127.0.0.1:8765/v1", "model": "candidate", "revision": "b" * 40}
    with pytest.raises(ValueError, match="Docker-reachable streaming"):
        external.verify_endpoint(endpoint, streaming=True)
    assert external.verify_endpoint(endpoint, streaming=False) == tuple(endpoint.values())


def test_supplemental_endpoint_accepts_only_matching_alias_and_attested_revision():
    alias = "swarm-native-block-one-step-5"
    endpoint = {
        "url": "http://host.docker.internal:8765/v1", "model": alias,
        "revision": alias, "token_env": "SWARM_EVAL_GATEWAY_TOKEN_TRAINED",
    }
    assert external.verify_endpoint(endpoint, streaming=True) == (endpoint["url"], alias, alias)
    with pytest.raises(ValueError, match="revision"):
        external.verify_endpoint({**endpoint, "revision": alias[:-1] + "1"}, streaming=True)
    with pytest.raises(ValueError, match="HTTPS"):
        external.verify_endpoint({**endpoint, "url": "http://outside.example/v1"}, streaming=True)
    with pytest.raises(ValueError, match="exact requested"):
        external.verify_served_identity({"data": [{"id": alias}]}, alias, alias)
    with pytest.raises(ValueError, match="exact requested"):
        external.verify_served_identity({"data": [{"id": alias, "revision": "other"}]}, alias, alias)
    external.verify_served_identity({"data": [{"id": alias, "revision": alias}]}, alias, alias)


def test_gaia_staging_preserves_interleaved_manifest_order(tmp_path, monkeypatch):
    content = b'{"scenario": "valid"}'
    scenarios = ["ambiguity/scenario_2/1", "search/scenario_1/1", "ambiguity/scenario_3/1"]
    files = {
        "ambiguity": tmp_path / "ambiguity.parquet",
        "search": tmp_path / "search.parquet",
    }
    for category, path in files.items():
        rows = [{"scenario_id": item.split("/")[1], "data": content.decode()}
                for item in scenarios if item.startswith(category + "/")]
        parquet.write_table(pa.Table.from_pylist(rows), path)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                        lambda _source, name, **kwargs: str(files[name.split("/")[0]]))
    screened = {task: {"sha256": hashlib.sha256(content).hexdigest()} for task in scenarios}
    assert list(external.stage_gaia(scenarios, screened, tmp_path)) == scenarios

def test_wildclaw_stages_cache_symlinks_as_local_files(tmp_path):
    harness = tmp_path / "official"
    runtime = tmp_path / "runtime"
    for name in ("eval", "src", "skills"):
        (harness / name).mkdir(parents=True)
    task = "01_Productivity_Flow_task_1_demo"
    category = "01_Productivity_Flow"
    definition = harness / "tasks" / category / f"{task}.md"
    definition.parent.mkdir(parents=True)
    content = b"reviewed task"
    definition.write_bytes(content)

    snapshot = tmp_path / "datasets--internlm--WildClawBench" / "snapshots" / external.WILDCLAW_DATA[1] / "workspace"
    workspace = snapshot / category / "task_1_demo" / "exec"
    workspace.mkdir(parents=True)
    (harness / "workspace").symlink_to(snapshot, target_is_directory=True)
    blob = tmp_path / "blob"
    blob.write_text("reviewed fixture")
    (workspace / "fixture.txt").symlink_to(blob)

    empty_task = "01_Productivity_Flow_task_2_empty"
    (definition.parent / f"{empty_task}.md").write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    result = external.stage_wildclaw(
        [task, empty_task], {task: {"sha256": digest}, empty_task: {"sha256": digest, "empty_workspace": True}},
        harness, runtime,
    )
    assert result[task].read_bytes() == content
    staged = runtime / "workspace" / category / "task_1_demo" / "exec" / "fixture.txt"
    assert not staged.is_symlink()
    assert staged.read_text() == "reviewed fixture"
    assert list((runtime / "workspace" / category / "task_2_empty").iterdir()) == []


def test_gaia_judge_key_is_separate_from_candidate(monkeypatch):
    monkeypatch.setenv("BASETEN_API_KEY", "fixture-secret")
    route = outside.OutsideModel("baseten", "openai/gpt-oss-120b")
    models = outside.OutsideModels((route,))

    def post_chat(selected, key, body):
        assert selected == route and key == "fixture-secret"
        assert body["max_tokens"] == 4096
        return {"choices": [{"message": {"content": "yes"}}]}

    monkeypatch.setattr(outside, "post_chat", post_chat)
    judge = outside.BoundJudge(models, route, lambda body: outside.prepare_gaia_request(route.model, body))
    with outside.open_gaia_judge(judge) as (endpoint, token):
        assert token != "fixture-secret"
        request = Request(endpoint + "/chat/completions", headers={"Authorization": f"Bearer {token}"}, data=json.dumps({
            "model": route.model, "messages": [{"role": "user", "content": "Grade the fixture"}],
        }).encode())
        with urlopen(request, timeout=4) as response:
            assert json.load(response)["choices"][0]["message"]["content"] == "yes"


def test_benchmark_judge_fallback_restarts_both_arms(monkeypatch, tmp_path):
    routes = (external.OutsideModel("baseten", "model-a"), external.OutsideModel("nebius", "model-b"))
    monkeypatch.setenv("BASETEN_API_KEY", "base-key")
    monkeypatch.setenv("NEBIUS_TOKEN_FACTORY_API_KEY", "backup-key")
    monkeypatch.setattr(external, "verify_checkout", lambda *_: None)
    monkeypatch.setattr(external, "stage_gaia", lambda *_: {"scenario": tmp_path / "fixture"})
    monkeypatch.setattr(
        external, "verify_endpoint", lambda endpoint, **_: ("http://local", endpoint["model"], endpoint["revision"]),
    )
    monkeypatch.setattr(external, "probe_gaia", lambda *_: None)
    calls = []

    def pair(args, *, arms, judge, **kwargs):
        calls.append((judge.route.provider, arms))
        if judge.route == routes[0]:
            raise external.CapacityError("simulated second-arm quota failure")
        return [{"arm": arm, "score": 1, "error": None} for arm in arms]

    monkeypatch.setattr(external, "run_judge_pair", pair)
    output = tmp_path / "results"
    args = SimpleNamespace(suite="gaia2", output=output, harness=tmp_path / "harness", smoke_task=None)
    metadata = {"harness_revision": "pin", "judge_routes": [asdict(route) for route in routes]}
    endpoints = {"base": {"model": "base", "revision": "pin-1"}, "trained": {"model": "trained", "revision": "pin-2"}}
    external.run_evaluation(args, ["scenario"], {}, endpoints, metadata)
    assert calls == [("baseten", ("base", "trained")), ("nebius", ("base", "trained"))]
    rows = list(map(json.loads, (output / "results.jsonl").read_text().splitlines()))
    assert [row["arm"] for row in rows] == ["base", "trained"]
    assert {row["judge"]["provider"] for row in rows} == {"nebius"}
    assert [row["model_revision"] for row in rows] == ["pin-1", "pin-2"]
    assert "capacity_exhausted" in (output / "judge_attempts.jsonl").read_text()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
