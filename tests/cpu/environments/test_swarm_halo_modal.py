import asyncio
import json
import subprocess
import time
from types import SimpleNamespace

import pytest
import yaml

from competition import swarm_halo_config, swarm_mixed_pilot, swarm_modal
from competition import swarm_halo_modal as launcher
from halo.configs.parser import HaloArgumentParser
from scripts.training.grpo import environmental


def test_native_training_uses_two_disjoint_replicas_and_releases_them_on_failure(monkeypatch, tmp_path):
    model = tmp_path / "model"
    config = tmp_path / "train.yaml"
    started = []
    stopped = []
    probes = []

    def popen(args, **kwargs):
        process = object()
        started.append((args, kwargs, process))
        return process

    def wait_for_training(trainer, servers, *, deadline):
        assert trainer is started[2][2]
        assert servers == [item[2] for item in started[:2]]
        assert deadline is None
        raise subprocess.CalledProcessError(1, started[2][0])

    monkeypatch.setenv("WHITECIRCLE_API_KEY", "local-test")
    monkeypatch.setenv("DAYTONA_API_KEY", "local-daytona-test")
    monkeypatch.setattr(launcher.subprocess, "Popen", popen)
    monkeypatch.setattr(launcher, "_stop_process", stopped.append)
    monkeypatch.setattr(launcher, "_wait_for_rollout_servers", lambda servers, *, deadline: probes.extend(servers))
    monkeypatch.setattr(launcher, "_wait_for_training", wait_for_training)
    monkeypatch.setattr(launcher, "_prepare_server_python", lambda: None)

    with pytest.raises(subprocess.CalledProcessError):
        launcher._run_native_processes(model, config)

    for index, (args, kwargs, process) in enumerate(started[:2]):
        assert args[args.index("--served-model-name") + 1] == str(model)
        assert args[args.index("--port") + 1] == str(8000 + index)
        assert args[args.index("--weight-transfer-config") + 1] == '{"backend":"nccl"}'
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == str(4 + index)
        assert "WHITECIRCLE_API_KEY" not in kwargs["env"]
        assert "DAYTONA_API_KEY" not in kwargs["env"]
        assert probes[index][1] is process

    train_args, train_kwargs, _ = started[2]
    assert train_args[-2:] == ["competition.swarm_halo_train", str(config)]
    assert train_kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "0,1,2,3"
    assert train_kwargs["env"]["WHITECIRCLE_API_KEY"] == "local-test"
    assert train_kwargs["env"]["DAYTONA_API_KEY"] == "local-daytona-test"
    assert stopped == [item[2] for item in reversed(started)]


def test_native_config_loads_through_halo_and_keeps_private_tests_out_of_the_dataset(monkeypatch, tmp_path):
    data = tmp_path / "data"
    model = tmp_path / "model"
    data.mkdir()
    model.mkdir()
    (model / "config.json").write_text("{}")
    ids = [f"original-{index}" for index in range(4)]
    public, private = data / "train.jsonl", data / "train.private.jsonl"
    public.write_text("".join(json.dumps({
        "problem_id": problem, "statement": "Echo the integer.", "public_tests": [{"input": "1", "output": "1"}],
    }) + "\n" for problem in ids))
    private.write_text("".join(json.dumps({
        "problem_id": problem, "private_tests": [{"input": "99", "output": "99"}],
    }) + "\n" for problem in ids))
    frozen = tmp_path / "calibration.json"
    frozen.write_text("{}")
    preflight = tmp_path / "preflight.json"
    preflight.write_text(json.dumps({"passed": ids, "failed": [], "settings": {
        "backend": "daytona", "timeout": 5.0, "memory_mb": 1024, "output_chars": 65536,
        "public_sha256": swarm_halo_config._digest(public), "private_sha256": swarm_halo_config._digest(private),
    }}))
    monkeypatch.setattr(swarm_halo_config, "require_frozen_calibration", lambda _: {})
    config = tmp_path / "run" / "native.yaml"
    options = {
        "data": data, "preflight": preflight, "calibration": frozen, "output": config.parent, "model": model, "problems": ids,
        "reviewer_tokens": 2800,
    }
    assert swarm_halo_config.prepare_native_config(config, **options) == config
    settings = yaml.safe_load(config.read_text())
    assert all("99" not in row for row in (config.parent / "inputs/train.jsonl").read_text().splitlines())
    assert settings["num_generations"] == 4
    assert settings["enable_prefetch"] is True
    assert settings["train_on_sampled_tokens"] is True
    assert settings["rollout_max_episode_tokens"] == 8192
    assert settings["environment_kwargs"]["reviewer_tokens"] == 2800
    assert settings["environment_kwargs"]["sandbox_backend"] == "daytona"
    assert settings["save_total_limit"] is None
    parser = HaloArgumentParser((
        environmental.EnvironmentalGRPOScriptArguments, environmental.EnvironmentConfig, environmental.AsyncRolloutConfig,
        environmental.GRPOConfig, environmental.ModelArguments, environmental.ParallelismArguments,
    ))
    cpu_config = tmp_path / "cpu.yaml"
    cpu_config.write_text(yaml.safe_dump({**settings, "bf16": False, "use_cpu": True}))
    _, _, rollout, grpo, _, _ = parser.parse_yaml_file(str(cpu_config))
    assert rollout.prefetch_depth == 1 and grpo.loss_type == "dapo"
    recovery = swarm_halo_config.prepare_activation_offload_config(cpu_config)
    recovery_settings = yaml.safe_load(recovery.read_text())
    checkpointing = recovery_settings.pop("gradient_checkpointing_kwargs")
    assert checkpointing == {"offload": True, "use_reentrant": False}
    original_settings = yaml.safe_load(cpu_config.read_text())
    assert original_settings.pop("gradient_checkpointing_kwargs") == {"use_reentrant": False}
    assert recovery_settings == original_settings
    _, _, _, recovered_grpo, _, _ = parser.parse_yaml_file(str(recovery))
    assert recovered_grpo.activation_checkpointing_kwargs == checkpointing
    with pytest.raises(ValueError, match="matching reference preflight"):
        swarm_halo_config.prepare_native_config(config, **{**options, "problems": [*ids[:3], "heldout"]})
    with pytest.raises(ValueError, match="reviewer budget"):
        swarm_halo_config.prepare_native_config(config, **{**options, "reviewer_tokens": 4097})


def test_only_complete_native_checkpoints_can_be_served_or_warm_started(monkeypatch, tmp_path):
    monkeypatch.setattr(swarm_modal, "NATIVE_RUNS", tmp_path)
    model = tmp_path / "native-run" / "checkpoints" / "checkpoint-2"
    model.mkdir(parents=True)
    (model / "config.json").write_text("{}")
    alias = "swarm-native-native-run-step-2"
    with pytest.raises(ValueError, match="checkpoint is incomplete"):
        swarm_modal.resolve_swarm_checkpoint(alias)
    (model / "trainer_state.json").write_text("{}")
    assert swarm_modal.resolve_swarm_checkpoint(alias) == model


def test_native_smoke_requires_a_nonzero_gradient_at_the_checked_step(tmp_path):
    state = tmp_path / "trainer_state.json"
    state.write_text(json.dumps({"global_step": 2, "log_history": [{"step": 1, "grad_norm": 0.4}]}))
    with pytest.raises(RuntimeError, match="no recorded nonzero"):
        launcher._require_smoke_update(tmp_path)
    state.write_text(json.dumps({"global_step": 2, "log_history": [{"step": 2, "grad_norm": 0.25}]}))
    launcher._require_smoke_update(tmp_path)


def test_tool_scope_recovery_archives_text_groups_and_keeps_workspace_groups(tmp_path):
    groups = [{"family": "repository"}, {"family": "scientific"}, {"family": "contest"}, {"family": "service"}]
    (tmp_path / "groups.json").write_text(json.dumps(groups))
    for name in ("run.json", "prompt-cache.json"):
        (tmp_path / name).write_text("{}")
    launcher._separate_global_tool_groups(tmp_path)
    launcher._separate_global_tool_groups(tmp_path)
    assert json.loads((tmp_path / "groups.json").read_text()) == [groups[0], groups[3]]
    assert json.loads((tmp_path / "with-global-tools/groups.json").read_text()) == groups


def test_native_smoke_restores_on_the_same_deadline(monkeypatch, tmp_path):
    pilot = tmp_path / "pilot-run" / "pilot"
    pilot.mkdir(parents=True)
    (pilot / "started_at").write_text(str(time.time() - 4500))
    invocations, checked = [], []
    monkeypatch.setattr(launcher, "volume", SimpleNamespace(reload=lambda: None, commit=lambda: None))
    monkeypatch.setattr(launcher, "NATIVE_RUNS", tmp_path)
    monkeypatch.setattr(launcher, "resolve_swarm_checkpoint", lambda alias: alias)
    monkeypatch.setattr(launcher, "_require_smoke_update", checked.append)
    monkeypatch.setattr(launcher, "_run_native_processes", lambda *args, **kwargs: invocations.append(kwargs))
    monkeypatch.setattr(swarm_halo_config, "prepare_native_config", lambda path, **kwargs: path)

    launcher.train.local(
        "smoke", [], "frozen", "data", "preflight", 2, "", 4096,
        smoke_seconds=5400, verify_resume=True, preflight_run_id="pilot-run",
    )

    first, restored = invocations
    assert first["stop_after_first"] and not first["resume"] and restored["resume"]
    assert first["deadline"] == restored["deadline"]
    assert 0 < first["deadline"] - time.monotonic() <= 900
    assert checked == ["swarm-native-smoke-step-1", "swarm-native-smoke-step-2"]


def test_recovered_pilot_charges_prior_time_to_both_deadlines(monkeypatch, tmp_path):
    (tmp_path / "started_at").write_text("100")
    (tmp_path / "recovery.json").write_text(json.dumps({"started_at": 20000, "charged_seconds": 3240}))
    monkeypatch.setattr(launcher.time, "time", lambda: 20100)
    assert launcher._preflight_remaining(tmp_path, 4500) == 1160
    assert launcher._preflight_remaining(tmp_path, 5400) == 2060


async def test_recovered_pilot_resumes_two_groups_without_replaying_completed_tasks(monkeypatch, tmp_path):
    problems = ["a", "b", "c"]
    manifest = {"selection": problems}
    saved = {"problem_id": "b", "teams": [1, 1, 1, 1]}
    (tmp_path / "run.json").write_text(json.dumps(manifest))
    (tmp_path / "groups.json").write_text(json.dumps([saved]))
    concurrent = asyncio.Barrier(8)

    async def play(_, session, server, row, team):
        assert row["problem_id"] != "b"
        await asyncio.wait_for(concurrent.wait(), timeout=1)
        return team % 2, None, None

    monkeypatch.setattr(swarm_mixed_pilot, "_play", play)
    rows = {problem: {"problem_id": problem, "family": "repository"} for problem in problems}
    results = await swarm_mixed_pilot._collect_groups(None, None, (0, 1), rows, problems, tmp_path, manifest, parallel=2)
    assert [group["problem_id"] for group in results] == problems
    assert results[1] == saved
    assert results[0]["parallel_group_limit"] == results[2]["parallel_group_limit"] == 2


async def test_development_resume_retries_only_missing_team_grades(monkeypatch, tmp_path):
    problems = ["incomplete", "complete"]
    public = {problem: {"problem_id": problem, "family": "repository"} for problem in problems}
    manifest = {"selection": problems}
    (tmp_path / "run.json").write_text(json.dumps(manifest))
    (tmp_path / "groups.json").write_text(json.dumps([
        {**public["incomplete"], "teams": [1, None, 0, 1], "causes": [None, "timeout", None, None],
         "diagnostics": [{}, None, {}, {}], "rollout_seconds": 12},
        {**public["complete"], "teams": [1, 1, 1, 1], "causes": [None] * 4,
         "diagnostics": [{}] * 4, "rollout_seconds": 16},
    ]))
    calls = []

    async def play(_, session, server, row, team):
        calls.append((row["problem_id"], team, server))
        return 0, None, {"retry": True}

    monkeypatch.setattr(swarm_mixed_pilot, "_play", play)
    results = await swarm_mixed_pilot._collect_groups(
        None, None, (0, 1), public, problems, tmp_path, manifest, retry_incomplete=True,
    )
    assert calls == [("incomplete", 1, 1)]
    assert [row["teams"] for row in results] == [[1, 0, 0, 1], [1, 1, 1, 1]]
    assert results[0]["diagnostics"][1] == {"retry": True}
    assert results[0]["rollout_seconds"] >= 12


async def test_automatic_retests_give_each_deficient_family_a_turn(monkeypatch, tmp_path):
    deficits = {"repository": 1, "contest": 1, "service": 0}
    initial = [
        {"family": family, "teams": [0, 1, 0, 1]}
        for family in swarm_mixed_pilot.FAMILIES for _ in range(deficits.get(family, 2))
    ]
    tasks = {
        f"{family}-{index}": {"problem_id": f"{family}-{index}", "family": family}
        for family in deficits for index in range(3)
    }
    observed = []

    async def play(_, session, server, row, team):
        if team == 0:
            observed.append(row["problem_id"])
        return (0 if row["family"] == "repository" else team % 2), None, None

    monkeypatch.setattr(swarm_mixed_pilot, "_play", play)
    await swarm_mixed_pilot._retest_deficits(None, None, (0, 1), tasks, tasks.keys(), tmp_path, {}, initial)
    assert observed == ["service-0", "repository-0", "contest-0", "service-1", "repository-1", "repository-2"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
