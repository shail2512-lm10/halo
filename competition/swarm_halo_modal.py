"""Launch Halo's native coding-swarm trainer and two vLLM replicas on one Modal node."""

import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from contextlib import nullcontext, suppress
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen
from uuid import uuid4

import modal

from competition.swarm_mixture import (
    FAMILIES,
    PREFLIGHT_SECONDS,
    TOTAL_SECONDS,
    mixed_group,
    training_seconds,
    verify_training_exposure,
)
from competition.swarm_modal import BASE, NATIVE_RUNS, REVISION, TEMPLATE, resolve_swarm_checkpoint

app = modal.App("halo-native-swarm", include_source=False)
volume = modal.Volume.from_name("halo-runs", version=2)
checkout = Path(__file__).resolve().parents[1]
workspace = Path("/workspace")
scratch = Path("/mnt/halo/swarm")
base_model = Path("/mnt/halo/hf/hub") / ("models--" + BASE.replace("/", "--")) / "snapshots" / REVISION
image = modal.Image.from_dockerfile(
    checkout / "competition/swarm_halo.Dockerfile", context_dir=checkout / "competition",
).env({"PYTHONPATH": str(workspace)})
for folder in ("halo", "competition", "scripts"):
    image = image.add_local_dir(checkout / folder, str(workspace / folder), ignore=["**/__pycache__/**", "**/*.pyc"])
image = image.add_local_file(checkout / TEMPLATE, str(workspace / TEMPLATE))

SERVE_PYTHON = "/tmp/swarm-native-vllm/bin/python"
SERVE_PYTHONPATH = "/opt/vllm_patches:/opt/nccl_compat:/opt/swarm-vllm/site"
GPU_REQUEST = "H200:6"


def _prepare_server_python():
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(Path(SERVE_PYTHON).parents[1])], check=True)


def _stop_process(process):
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def _wait_for_rollout_servers(servers, deadline=None):
    remaining = dict(servers)
    startup_deadline = time.monotonic() + 900
    deadline = startup_deadline if deadline is None else min(startup_deadline, deadline)
    while remaining and time.monotonic() < deadline:
        for port, server in list(remaining.items()):
            if server.poll() is not None:
                raise RuntimeError(f"vLLM on port {port} exited with status {server.returncode}")
            try:
                with urlopen(f"http://127.0.0.1:{port}/health", timeout=4):
                    del remaining[port]
            except (URLError, TimeoutError):
                pass
        if remaining:
            time.sleep(2)
    if remaining:
        raise RuntimeError(f"vLLM did not become healthy on ports {sorted(remaining)}")


def _wait_for_training(trainer, servers, deadline=None):
    while trainer.poll() is None:
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("the native swarm exhausted its training time before the export window")
        if any(server.poll() is not None for server in servers):
            raise RuntimeError("a rollout server exited while Halo was training")
        time.sleep(2)
    if trainer.returncode:
        raise subprocess.CalledProcessError(trainer.returncode, trainer.args)


def _run_native_processes(
    model, config, *, resume=False, restart=False, deadline=None, pilot_args=None, stop_after_first=False, search=None,
):
    _prepare_server_python()
    env = {
        **{key: value for key, value in os.environ.items()
           if key not in {"FIRECRAWL_API_KEY", "TAVILY_API_KEY", "LINKUP_API_KEY"}},
        "HF_HOME": "/mnt/halo/hf", "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
        "NCCL_NET": "Socket", "NCCL_IB_DISABLE": "1", "NCCL_SOCKET_IFNAME": "lo",
        "HALO_NCCL_SYNC_TIMEOUT_SECONDS": "300",
    }
    vllm_env = {key: value for key, value in env.items() if key not in {"WHITECIRCLE_API_KEY", "DAYTONA_API_KEY"}}
    vllm_env.update(
        PYTHONPATH=SERVE_PYTHONPATH,
        VLLM_NCCL_SO_PATH="/opt/swarm-vllm/site/nvidia/nccl/lib/libnccl.so.2",
        VLLM_USE_V2_MODEL_RUNNER="1", VLLM_SERVER_DEV_MODE="1", VLLM_ENFORCE_STRICT_TOOL_CALLING="0",
    )
    servers = []
    trainer = None
    model_id = BASE if pilot_args is not None else str(model)
    try:
        for index in range(2):
            port = 8000 + index
            server = subprocess.Popen(
                [
                    SERVE_PYTHON, "-c", "from vllm.entrypoints.cli.main import main; main()", "serve", str(model),
                    "--served-model-name", model_id, "--host", "127.0.0.1", "--port", str(port),
                    "--weight-transfer-config", '{"backend":"nccl"}', "--tensor-parallel-size", "1",
                    "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs",
                    "--generation-config", "vllm", "--moe-backend", "triton", "--enable-auto-tool-choice",
                    "--tool-call-parser", "muse_glimmer", "--reasoning-parser", "muse_glimmer",
                    "--chat-template", str(workspace / TEMPLATE), "--max-model-len", "16384",
                    "--max-num-seqs", "4", "--max-num-batched-tokens", "4096",
                    "--limit-mm-per-prompt", '{"image":0,"video":0}', "--gpu-memory-utilization", "0.85",
                ],
                env={**vllm_env, "CUDA_VISIBLE_DEVICES": str(4 + index)}, cwd="/tmp", start_new_session=True,
            )
            servers.append((port, server))
        _wait_for_rollout_servers(servers, deadline=deadline)
        if pilot_args is None:
            command = [
                sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=4",
                "--module", "competition.swarm_halo_train", str(config),
                *(["--resume_from_checkpoint=true"] if resume else []),
                *(["--overwrite_output_dir=true"] if restart else []),
            ]
        else:
            command = [sys.executable, "-m", "competition.swarm_mixed_pilot", *pilot_args]
        trainer = subprocess.Popen(
            command,
            cwd=workspace, start_new_session=True,
            env={
                **env, "CUDA_VISIBLE_DEVICES": "0,1,2,3", "PYTHONPATH": str(workspace),
                "TRITON_CACHE_DIR": "/tmp/halo-triton", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "SWARM_STOP_AFTER_FIRST": "1" if stop_after_first else "0",
                **({"SWARM_TRAINING_SEARCH_URL": search.url, "SWARM_TRAINING_SEARCH_TOKEN": search.token}
                   if search is not None else {}),
            },
        )
        _wait_for_training(trainer, [server for _, server in servers], deadline=deadline)
    finally:
        if trainer is not None:
            _stop_process(trainer)
        for _, server in reversed(servers):
            _stop_process(server)


def _launch_deadline(output, seconds):
    """Persist the start time so interrupted allocations keep the same deadline."""
    recorded = output / "started_at"
    try:
        with recorded.open("x", encoding="utf-8") as stream:
            stream.write(str(time.time()))
    except FileExistsError:
        pass
    remaining = float(recorded.read_text()) + seconds - time.time()
    if remaining <= 0:
        raise TimeoutError("the mixed swarm run has exhausted its training budget")
    return time.monotonic() + remaining


def _complete_steps(directory):
    steps = []
    for path in directory.glob("checkpoint-*"):
        match = re.fullmatch(r"checkpoint-([1-9][0-9]*)", path.name)
        if match and (path / "trainer_state.json").is_file() and (path / "config.json").is_file():
            steps.append(int(match[1]))
    return sorted(steps)


def _preflight_remaining(pilot, budget):
    recovery = pilot / "recovery.json"
    if recovery.exists():
        state = json.loads(recovery.read_text())
        return state["started_at"] + budget - state["charged_seconds"] - time.time()
    return float((pilot / "started_at").read_text()) + budget - time.time()


def _separate_global_tool_groups(output):
    """Archive the global tool run and retain the workspace groups from its identical prompts."""
    archive = output / "with-global-tools"
    archive.mkdir(exist_ok=True)
    for name in ("groups.json", "run.json", "prompt-cache.json"):
        if not (archive / name).exists():
            (output / name).rename(archive / name)
    if not (output / "groups.json").exists():
        results = json.loads((archive / "groups.json").read_text())
        retained = [row for row in results if row["family"] not in {"scientific", "contest"}]
        (output / "groups.json").write_text(json.dumps(retained, sort_keys=True) + "\n")


def _require_smoke_update(checkpoint):
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    step = state["global_step"]
    for record in reversed(state["log_history"]):
        norm = record.get("grad_norm")
        if record.get("step") == step and type(norm) in (int, float) and math.isfinite(norm) and norm > 0:
            return
    raise RuntimeError(f"native smoke checkpoint {step} has no recorded nonzero optimizer gradient")


@app.function(
    image=image, gpu=GPU_REQUEST, cpu=16, memory=192 * 1024, timeout=TOTAL_SECONDS, max_containers=1,
    volumes={"/mnt/halo": volume},
)
def train(
    run_id, problems, calibration, data, preflight, steps, start_checkpoint, reviewer_tokens, mixture=None, resume=False,
    stop_after_first=False, smoke_seconds=0, verify_resume=False, preflight_run_id="", offload_checkpoint_activations=False,
    training_search_limits="",
):
    import yaml  # noqa: PLC0415 - native Halo image.

    from competition.swarm_halo_config import (  # noqa: PLC0415 - native Halo image.
        _record_input,
        prepare_activation_offload_config,
        prepare_native_config,
    )
    from competition.swarm_pilot import _rows, _write  # noqa: PLC0415 - native Halo image.
    from competition.swarm_training_search import (  # noqa: PLC0415 - trainer-side search only.
        SEARCH_KEY_NAMES,
        open_training_search_relay,
        parse_training_search_limits,
        training_search_queries,
    )
    from competition.swarm_wildclaw import SearchAllocation, SearchRouter, credit_snapshot  # noqa: PLC0415

    volume.reload()
    output = NATIVE_RUNS / run_id
    output.mkdir(parents=True, exist_ok=True)
    deadline = _launch_deadline(output, training_seconds(mixture)) if mixture is not None else None
    frozen = output / "calibration.json"
    if frozen.exists() and frozen.read_text() != calibration:
        raise ValueError("the frozen calibration changed for this native swarm run")
    checkpoint_dir = output / "checkpoints"
    has_steps = any(checkpoint_dir.glob("checkpoint-*"))
    if has_steps and not resume:
        raise ValueError("this run has saved updates; pass --resume to restore the original run")
    frozen.write_text(calibration)
    model = resolve_swarm_checkpoint(start_checkpoint) if start_checkpoint else base_model
    config = prepare_native_config(
        output / "native.yaml", data=data, preflight=preflight, calibration=frozen, output=output,
        model=model, problems=problems, steps=steps, reviewer_tokens=reviewer_tokens, mixture=mixture,
    )
    if mixture is not None:
        steps = mixture["optimizer_steps"]
    complete = _complete_steps(checkpoint_dir)
    if offload_checkpoint_activations:
        if not (mixture is not None and resume and complete):
            raise ValueError("activation-offload recovery requires a complete checkpoint from the original mixed run")
        config = prepare_activation_offload_config(config)
    restart = resume and checkpoint_dir.exists() and not complete
    if restart:
        interrupted = output / "interrupted" / uuid4().hex
        interrupted.parent.mkdir(exist_ok=True)
        checkpoint_dir.rename(interrupted)
    if smoke_seconds:
        _record_input(output / "smoke-budget-seconds", str(smoke_seconds))
        deadline = _launch_deadline(output, smoke_seconds)
        _record_input(output / "preflight-run-id", preflight_run_id)
        if preflight_run_id:
            pilot_path = NATIVE_RUNS / preflight_run_id / "pilot"
            remaining = _preflight_remaining(pilot_path, PREFLIGHT_SECONDS)
            if remaining <= 0:
                raise TimeoutError("the six-family GPU preflight has exhausted its 90 minutes")
            deadline = min(deadline, time.monotonic() + remaining)
    elif (output / "smoke-budget-seconds").exists():
        raise ValueError("resume the native smoke with its original --smoke-seconds budget")
    queries = ()
    if mixture is not None:
        with (output / "inputs/train.jsonl").open() as stream:
            selected = {json.loads(line)["problem_id"] for line in stream}
        queries = training_search_queries(_rows(output / "inputs/public.jsonl", selected).values())
    if bool(queries) != bool(training_search_limits):
        raise ValueError("Supply training search limits exactly when the scheduled tasks use live web search")
    search_relay = nullcontext()
    router = None
    if queries:
        _record_input(output / "inputs/training-search-limits", training_search_limits)
        usage_path = output / "training-search-usage.json"
        history = json.loads(usage_path.read_text()) if usage_path.exists() else {}
        prior = history.get("reserved", {})
        limits = parse_training_search_limits(training_search_limits)
        available = [
            SearchAllocation(item.provider, item.budget - prior.get(item.provider, 0), item.requests_per_minute)
            for item in limits if item.budget > prior.get(item.provider, 0)
        ]
        if not available:
            raise ValueError("The original training search budget is exhausted")
        keys = {item.provider: os.environ[SEARCH_KEY_NAMES[item.provider]] for item in available}
        snapshots = {name: credit_snapshot(name, key) for name, key in keys.items()}
        router = SearchRouter(available, keys, snapshots=snapshots)
        search_relay = open_training_search_relay(router, queries, redact=keys.values())
        # Commit a worst-case charge first. A killed allocation cannot reset the original provider caps on resume.
        _write(usage_path, {
            "reserved": {item.provider: item.budget for item in limits}, "attempts": history.get("attempts", []),
        })
    volume.commit()
    try:
        try:
            with search_relay as search:
                _run_native_processes(
                    model, config, resume=resume and bool(complete), restart=restart, deadline=deadline,
                    stop_after_first=stop_after_first or verify_resume, search=search,
                )
            if verify_resume:
                first = resolve_swarm_checkpoint(f"swarm-native-{run_id}-step-1")
                _require_smoke_update(first)
                volume.commit()
                _run_native_processes(model, config, resume=True, deadline=deadline)
        except TimeoutError:
            complete = _complete_steps(checkpoint_dir)
            if mixture is None or not complete:
                raise
            outcome = {"status": "deadline", "planned_steps": steps, "saved_steps": complete}
        else:
            checkpoint = resolve_swarm_checkpoint(f"swarm-native-{run_id}-step-{1 if stop_after_first else steps}")
            if smoke_seconds:
                _require_smoke_update(checkpoint)
            outcome = {"status": "finished", "planned_steps": steps, "saved_steps": _complete_steps(checkpoint_dir)}
        if mixture is not None and not yaml.safe_load(config.read_text())["enable_prefetch"]:
            verify_training_exposure(output / "inputs/train.jsonl", checkpoint_dir, max(outcome["saved_steps"]))
        (output / "outcome.json").write_text(json.dumps(outcome, sort_keys=True) + "\n")
    finally:
        if router is not None:
            summary = router.provenance()
            _write(usage_path, {
                "reserved": {item.provider: prior.get(item.provider, 0)
                             + summary["providers"].get(item.provider, {}).get("reserved", 0) for item in limits},
                "attempts": [*history.get("attempts", []), summary],
            })
        volume.commit()


@app.local_entrypoint()
def main(
    run_id: str, problems: str, calibration_file: str, steps: int = 2, start_checkpoint: str = "", reviewer_tokens: int = 4096,
    data: str = str(scratch / "data-pilot-screen"), preflight: str = str(scratch / "reference-pilot-screen/preflight.json"),
    mixture_file: str = "", resume: bool = False,
    stop_after_first: bool = False, smoke_seconds: int = 0, verify_resume: bool = False, preflight_run_id: str = "",
    offload_checkpoint_activations: bool = False,
    training_search_limits: str = "",
):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,50}", run_id) or steps < 1:
        raise ValueError("use a simple private run ID and a positive number of updates")
    if start_checkpoint and not re.fullmatch(r"swarm-[A-Za-z0-9_-]+", start_checkpoint):
        raise ValueError("provide the directory name of a published Glimmer checkpoint")
    if not 1 <= reviewer_tokens <= 4096:
        raise ValueError("the reviewer budget must be from 1 to 4096 tokens")
    if (stop_after_first or verify_resume) and (steps != 2 or resume or mixture_file):
        raise ValueError("stop after the first step only for a fresh two-update smoke run")
    if stop_after_first and verify_resume:
        raise ValueError("choose to stop after step one or verify resume in the same allocation")
    if offload_checkpoint_activations and not (resume and mixture_file):
        raise ValueError("activation-offload recovery requires --resume and the original mixture")
    if preflight_run_id and (not smoke_seconds or not re.fullmatch(r"[A-Za-z0-9_-]{1,50}", preflight_run_id)):
        raise ValueError("provide the pilot run ID only for its linked smoke allocation")
    if (
        not 0 <= smoke_seconds <= PREFLIGHT_SECONDS
        or ((stop_after_first or verify_resume) and not smoke_seconds)
        or (mixture_file and smoke_seconds)
    ):
        raise ValueError("set the native smoke budget within the time left after the pilot")
    ids = [problem.strip() for problem in problems.split(",")]
    if len(ids) < 4 or not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("provide four or more distinct reference-checked training problems")
    keys = {name: os.environ.get(name) for name in ("WHITECIRCLE_API_KEY", "DAYTONA_API_KEY")}
    if training_search_limits:
        from competition.swarm_training_search import (  # noqa: PLC0415 - optional search credentials.
            SEARCH_KEY_NAMES,
            parse_training_search_limits,
        )

        if not mixture_file:
            raise ValueError("Live search requires a frozen training mixture")
        for limit in parse_training_search_limits(training_search_limits):
            name = SEARCH_KEY_NAMES[limit.provider]
            keys[name] = os.environ.get(name)
    if not all(keys.values()):
        raise ValueError("load the required grading and configured search credentials from the ignored .env")
    trainer = train.with_options(secrets=[modal.Secret.from_dict(keys)])
    mixture = json.loads(Path(mixture_file).read_text()) if mixture_file else None
    if mixture is not None:
        training_seconds(mixture)
    trainer.remote(
        run_id, ids, Path(calibration_file).read_text(), data, preflight, steps, start_checkpoint, reviewer_tokens,
        mixture, resume, stop_after_first, smoke_seconds, verify_resume, preflight_run_id, offload_checkpoint_activations,
        training_search_limits,
    )


@app.function(
    image=image, gpu=GPU_REQUEST, cpu=16, memory=32 * 1024, timeout=PREFLIGHT_SECONDS,
    max_containers=1, volumes={"/mnt/halo": volume},
)
def pilot(
    run_id, calibration, data, preflight, seconds, retest_family="", retest_index=0, repair_tool_scope=False,
    charged_seconds=0,
):
    from competition.swarm_halo_config import _record_input  # noqa: PLC0415 - native Halo image dependency.
    from competition.swarm_pilot import _rows  # noqa: PLC0415 - native Halo image dependency.
    from competition.swarm_prompt_cache import prepare_prompt_cache  # noqa: PLC0415 - native Halo image dependency.

    volume.reload()
    output = NATIVE_RUNS / run_id / "pilot"
    output.mkdir(parents=True, exist_ok=True)
    _record_input(output / "budget-seconds", str(seconds))
    if charged_seconds:
        recovery = output / "recovery.json"
        if not (output / "groups.json").is_file() or not (output / "started_at").is_file():
            raise ValueError("recovery requires the completed groups and clock of an interrupted pilot")
        if not recovery.exists():
            _record_input(recovery, json.dumps({"charged_seconds": charged_seconds, "started_at": time.time()}) + "\n")
        elif json.loads(recovery.read_text())["charged_seconds"] != charged_seconds:
            raise ValueError("keep the original recovery charge")
    if (output / "recovery.json").exists():
        remaining = _preflight_remaining(output, seconds)
        if remaining <= 0:
            raise TimeoutError("the recovered pilot has exhausted its original GPU budget")
        deadline = time.monotonic() + remaining
    else:
        deadline = _launch_deadline(output, seconds)
    volume.commit()
    frozen = output / "calibration.json"
    cache_file = output / "prompt-cache.json"
    _record_input(frozen, calibration)
    if repair_tool_scope:
        _separate_global_tool_groups(output)
    rows = _rows(Path(data) / "train.jsonl")
    cache = prepare_prompt_cache(base_model, rows, reviewer_tokens=4096)
    _record_input(cache_file, json.dumps(cache, sort_keys=True) + "\n")
    pilot_args = [
        "--data", data, "--preflight", preflight, "--seconds", str(seconds),
        "--calibration", str(frozen), "--prompt-cache", str(cache_file),
        "--endpoint", "http://127.0.0.1:8000", "--endpoint", "http://127.0.0.1:8001",
    ]
    if retest_family:
        attempt = output / "retests" / f"{retest_family}-{retest_index}"
        previous = [output / "groups.json"] + [
            output / "retests" / f"{retest_family}-{index}" / "groups.json" for index in range(1, retest_index)
        ]
        prior = sum(
            mixed_group(group["teams"])
            for path in previous if path.exists()
            for group in json.loads(path.read_text()) if group["family"] == retest_family
        )
        if prior >= 2:
            raise ValueError(f"{retest_family} already has two valid mixed groups")
        pilot_args.extend([
            "--out", str(attempt), "--retest-family", retest_family, "--retest-index", str(retest_index),
            "--prior-mixed", str(prior),
        ])
    else:
        pilot_args.extend(["--out", str(output), "--retest-deficits"])
        if charged_seconds:
            pilot_args.extend(["--parallel-groups", "2"])
    try:
        _run_native_processes(base_model, config=None, deadline=deadline, pilot_args=pilot_args)
    finally:
        volume.commit()


@app.local_entrypoint()
def run_pilot(
    run_id: str, calibration_file: str, seconds: int = 5400, data: str = str(scratch / "data-mixed"),
    preflight: str = str(scratch / "reference-mixed/preflight.json"),
    retest_family: str = "", retest_index: int = 0,
    repair_tool_scope: bool = False, charged_seconds: int = 0,
):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,50}", run_id) or not 1 <= seconds <= PREFLIGHT_SECONDS:
        raise ValueError("provide a private run ID and a GPU preflight budget up to 90 minutes")
    if (retest_family, retest_index) != ("", 0) and (retest_family not in FAMILIES or retest_index not in (1, 2, 3)):
        raise ValueError("a base pilot retest needs one family and a retest index from 1 to 3")
    if repair_tool_scope and retest_family:
        raise ValueError("repair the base pilot tool scope before retesting a family")
    if not 0 <= charged_seconds < seconds or (charged_seconds and (repair_tool_scope or retest_family)):
        raise ValueError("recovery needs the prior GPU seconds charged against the original pilot budget")
    key = os.environ.get("WHITECIRCLE_API_KEY")
    if not key:
        raise ValueError("load WHITECIRCLE_API_KEY from the ignored .env into the caller")
    runner = pilot.with_options(secrets=[modal.Secret.from_dict({"WHITECIRCLE_API_KEY": key})])
    runner.remote(
        run_id, Path(calibration_file).read_text(), data, preflight, seconds, retest_family, retest_index, repair_tool_scope,
        charged_seconds,
    )
