"""Launch Halo's native coding-swarm trainer and two vLLM replicas on one Modal node."""

import os
import re
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import modal

from competition.swarm_modal import BASE, NATIVE_RUNS, REVISION, TEMPLATE, resolve_swarm_checkpoint

app = modal.App("halo-native-swarm", include_source=False)
volume = modal.Volume.from_name("halo-runs", version=2)
checkout = Path(__file__).resolve().parents[1]
workspace = Path("/workspace")
scratch = Path("/mnt/halo/swarm")
base_model = Path("/mnt/halo/hf/hub") / ("models--" + BASE.replace("/", "--")) / "snapshots" / REVISION
image = modal.Image.from_dockerfile(checkout / "competition/swarm_halo.Dockerfile", context_dir=checkout / "competition")
for folder in ("halo", "competition", "scripts"):
    image = image.add_local_dir(checkout / folder, str(workspace / folder), ignore=["**/__pycache__/**", "**/*.pyc"])
image = image.add_local_file(checkout / TEMPLATE, str(workspace / TEMPLATE)).env({"PYTHONPATH": str(workspace)})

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


def _wait_for_rollout_servers(servers):
    remaining = dict(servers)
    deadline = time.monotonic() + 900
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


def _wait_for_training(trainer, servers):
    while trainer.poll() is None:
        if any(server.poll() is not None for server in servers):
            raise RuntimeError("a rollout server exited while Halo was training")
        time.sleep(2)
    if trainer.returncode:
        raise subprocess.CalledProcessError(trainer.returncode, trainer.args)


def _run_native_processes(model, config):
    _prepare_server_python()
    env = {
        **os.environ,
        "HF_HOME": "/mnt/halo/hf", "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
        "NCCL_NET": "Socket", "NCCL_IB_DISABLE": "1", "NCCL_SOCKET_IFNAME": "lo",
        "HALO_NCCL_SYNC_TIMEOUT_SECONDS": "300",
    }
    vllm_env = {key: value for key, value in env.items() if key != "WHITECIRCLE_API_KEY"}
    vllm_env.update(
        PYTHONPATH=SERVE_PYTHONPATH,
        VLLM_NCCL_SO_PATH="/opt/swarm-vllm/site/nvidia/nccl/lib/libnccl.so.2",
        VLLM_USE_V2_MODEL_RUNNER="1", VLLM_SERVER_DEV_MODE="1", VLLM_ENFORCE_STRICT_TOOL_CALLING="0",
    )
    servers = []
    trainer = None
    try:
        for index in range(2):
            port = 8000 + index
            server = subprocess.Popen(
                [
                    SERVE_PYTHON, "-c", "from vllm.entrypoints.cli.main import main; main()", "serve", str(model),
                    "--served-model-name", str(model), "--host", "127.0.0.1", "--port", str(port),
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
        _wait_for_rollout_servers(servers)
        trainer = subprocess.Popen(
            [
                sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=4",
                "--module", "competition.swarm_halo_train", str(config),
            ],
            cwd=workspace, start_new_session=True,
            env={
                **env, "CUDA_VISIBLE_DEVICES": "0,1,2,3", "PYTHONPATH": str(workspace),
                "TRITON_CACHE_DIR": "/tmp/halo-triton", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            },
        )
        _wait_for_training(trainer, [server for _, server in servers])
    finally:
        if trainer is not None:
            _stop_process(trainer)
        for _, server in reversed(servers):
            _stop_process(server)


@app.function(image=image, gpu=GPU_REQUEST, cpu=16, memory=192 * 1024, timeout=14400, volumes={"/mnt/halo": volume})
def train(run_id, problems, calibration, data, preflight, steps, start_checkpoint, reviewer_tokens):
    from competition.swarm_halo_config import prepare_native_config  # noqa: PLC0415 - native Halo image dependency.

    volume.reload()
    output = NATIVE_RUNS / run_id
    output.mkdir(parents=True, exist_ok=True)
    frozen = output / "calibration.json"
    if frozen.exists() and frozen.read_text() != calibration:
        raise ValueError("the frozen calibration changed for this native swarm run")
    if list((output / "checkpoints").glob("checkpoint-*")):
        raise ValueError("this run already published a checkpoint; use a new run ID and start from those weights")
    frozen.write_text(calibration)
    model = resolve_swarm_checkpoint(start_checkpoint) if start_checkpoint else base_model
    config = prepare_native_config(
        output / "native.yaml", data=data, preflight=preflight, calibration=frozen, output=output,
        model=model, problems=problems, steps=steps, reviewer_tokens=reviewer_tokens,
    )
    try:
        _run_native_processes(model, config)
        resolve_swarm_checkpoint(f"swarm-native-{run_id}-step-{steps}")
    finally:
        volume.commit()


@app.local_entrypoint()
def main(
    run_id: str, problems: str, calibration_file: str, steps: int = 2, start_checkpoint: str = "", reviewer_tokens: int = 4096,
    data: str = str(scratch / "data-pilot-screen"), preflight: str = str(scratch / "reference-pilot-screen/preflight.json"),
):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,50}", run_id) or steps < 1:
        raise ValueError("use a simple private run ID and a positive number of updates")
    if start_checkpoint and not re.fullmatch(r"swarm-[A-Za-z0-9_-]+", start_checkpoint):
        raise ValueError("provide the directory name of a published Glimmer checkpoint")
    if not 1 <= reviewer_tokens <= 4096:
        raise ValueError("the reviewer budget must be from 1 to 4096 tokens")
    ids = [problem.strip() for problem in problems.split(",")]
    if len(ids) < 4 or not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("provide four or more distinct reference-checked training problems")
    key = os.environ.get("WHITECIRCLE_API_KEY")
    if not key:
        raise ValueError("load WHITECIRCLE_API_KEY from the ignored .env into the caller")
    trainer = train.with_options(secrets=[modal.Secret.from_dict({"WHITECIRCLE_API_KEY": key})])
    trainer.remote(run_id, ids, Path(calibration_file).read_text(), data, preflight, steps, start_checkpoint, reviewer_tokens)
