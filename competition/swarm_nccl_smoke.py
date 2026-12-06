"""Run Halo's Glimmer optimizer and live vLLM weight-transfer test in Modal."""

import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import modal
from modal.stream_type import StreamType

from competition.swarm_modal import BASE, REVISION, TEMPLATE

logger = logging.getLogger(__name__)
app = modal.App("halo-swarm-nccl-smoke", include_source=False)
checkout = Path(__file__).resolve().parents[1]
volume = modal.Volume.from_name("halo-runs", version=2)

image = (
    modal.Image.from_dockerfile(checkout / "competition/swarm_nccl.Dockerfile", context_dir=checkout / "competition")
    .add_local_dir(checkout / "halo", "/workspace/halo", ignore=["**/__pycache__/**", "**/*.pyc"])
    .add_local_dir(checkout / "tests", "/workspace/tests", ignore=["**/__pycache__/**", "**/*.pyc"])
    .add_local_file(checkout / "competition/swarm_nccl_smoke.py", "/workspace/competition/swarm_nccl_smoke.py")
    .add_local_file(checkout / "competition/swarm_modal.py", "/workspace/competition/swarm_modal.py")
    .add_local_file(checkout / "competition/swarm_nccl.Dockerfile", "/workspace/competition/swarm_nccl.Dockerfile")
    .add_local_file(checkout / TEMPLATE, "/workspace/" + TEMPLATE)
)
URL = "http://127.0.0.1:8000"
SERVE_PYTHONPATH = "/opt/vllm_patches:/opt/nccl_compat:/opt/swarm-vllm/site"
SERVE_PYTHON = "/tmp/swarm-vllm/bin/python"


def run_weight_test():
    checkpoint = f"/mnt/halo/hf/hub/models--{BASE.replace('/', '--')}/snapshots/{REVISION}"
    if not Path(checkpoint, "config.json").is_file():
        raise ValueError(f"Missing Glimmer checkpoint in the Modal Volume at {checkpoint}")
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=True)
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", "/tmp/swarm-vllm"], check=True)
    env = {
        **os.environ,
        "HF_HOME": "/mnt/halo/hf",
        "HF_HUB_OFFLINE": "1",
        "NCCL_NET": "Socket",
        "NCCL_IB_DISABLE": "1",
        "NCCL_SOCKET_IFNAME": "lo",
        "HALO_NCCL_SYNC_TIMEOUT_SECONDS": "180",
    }
    serve_env = {
        **env,
        "CUDA_VISIBLE_DEVICES": "2",
        "PYTHONPATH": SERVE_PYTHONPATH,
        "VLLM_NCCL_SO_PATH": "/opt/swarm-vllm/site/nvidia/nccl/lib/libnccl.so.2",
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_SERVER_DEV_MODE": "1",
        "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
    }
    train_env = {
        **env,
        "CUDA_VISIBLE_DEVICES": "0,1",
        "FLASH_ATTENTION_CUTE_DSL_CACHE_DIR": "/tmp/halo-fa4",
        "TRITON_CACHE_DIR": "/tmp/halo-triton",
        "PYTHONPATH": "/workspace",
        "VLLM_SERVER_URL": URL,
        "VLLM_GROUP_HOST": "127.0.0.1",
        # Modal's ephemeral port range starts below the test harness's automatic port pool.
        "HALO_TEST_VLLM_GROUP_PORT": "8743",
        "HALO_TEST_PUSH_EXACT_FRESH": "1",
        "HALO_TEST_PUSH_EXACT_MODEL": checkpoint,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    serve = [
        SERVE_PYTHON, "-c", "from vllm.entrypoints.cli.main import main; main()", "serve", checkpoint,
        "--host", "127.0.0.1", "--port", "8000", "--weight-transfer-config", '{"backend":"nccl"}',
        "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs",
        "--enable-auto-tool-choice", "--tool-call-parser", "muse_glimmer", "--reasoning-parser", "muse_glimmer",
        "--chat-template", "/workspace/" + TEMPLATE, "--max-model-len", "2048", "--enable-prefix-caching",
        "--limit-mm-per-prompt", '{"image":0,"video":0}', "--enforce-eager", "--gpu-memory-utilization", "0.7",
    ]
    # Keep the checkout's Halo package off the server's import path so it uses the NCCL wire shim.
    with subprocess.Popen(serve, env=serve_env, cwd="/tmp") as server:
        try:
            deadline = time.monotonic() + 360
            while server.poll() is None and time.monotonic() < deadline:
                try:
                    with urlopen(URL + "/health", timeout=4):
                        break
                except URLError:
                    time.sleep(2)
            else:
                raise RuntimeError(f"vLLM did not become healthy. Exit status {server.returncode}")
            subprocess.run(
                [
                    sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
                    "tests/gpu/trainers/grpo/test_weight_push_exact.py", "--family", "muse_glimmer", "--backend", "vllm",
                ],
                cwd="/workspace", env=train_env, check=True, timeout=1020,
            )
        finally:
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


@app.local_entrypoint()
def main(probe_image: bool = False):
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sandbox = modal.Sandbox.create(
        "sleep", "infinity", app=app, image=image, gpu=None if probe_image else "B200:3",
        cpu=2 if probe_image else 8, memory=4096 if probe_image else 65536, timeout=1500,
        volumes={"/mnt/halo": volume.with_mount_options(read_only=True)},
    )
    try:
        if probe_image:
            setup = sandbox.exec(
                "python", "-m", "venv", "--without-pip", "/tmp/swarm-vllm", stderr=StreamType.STDOUT
            )
            if setup.wait():
                raise RuntimeError("Could not create the isolated vLLM Python environment")
            for python, pythonpath, command in (
                ("python", "/workspace", "import torch, transformers, halo; print(torch.__version__, transformers.__version__)"),
                (
                    SERVE_PYTHON, SERVE_PYTHONPATH,
                    "import sys, torch, transformers, vllm; "
                    "from halo.weight_sync.transport.nccl_library import ncclUniqueId; "
                    "from vllm.distributed.device_communicators import pynccl_wrapper; "
                    "assert '/usr/local/lib/python3.12/dist-packages' not in sys.path; "
                    "assert ncclUniqueId is pynccl_wrapper.ncclUniqueId; "
                    "print(torch.__version__, transformers.__version__, vllm.__version__)",
                ),
            ):
                probe = sandbox.exec(
                    python, "-c", command, workdir="/tmp", env={"PYTHONPATH": pythonpath}, stderr=StreamType.STDOUT
                )
                sys.stdout.write(probe.stdout.read())
                if probe.wait():
                    raise RuntimeError(f"Import check failed with PYTHONPATH={pythonpath}")
            return
        logger.info("Running the 30B weight-sync test on two trainer GPUs and one vLLM GPU.")
        process = sandbox.exec(
            "python", "-m", "competition.swarm_nccl_smoke", workdir="/workspace", timeout=1450,
            stderr=StreamType.STDOUT,
        )
        result = {}
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            _, sentinel, payload = line.partition("__HALO_TEST_RESULT__")
            if sentinel:
                result = json.loads(payload)
        status = process.wait()
        if (
            status
            or result.get("status") != "pass"
            or not result.get("checks", {}).get("a_push_after_a_real_step_serves_the_trainer")
        ):
            raise RuntimeError(f"Native Halo weight-sync test did not report success. Exit status {status}")
    finally:
        sandbox.terminate(wait=True)


if __name__ == "__main__":
    run_weight_test()
