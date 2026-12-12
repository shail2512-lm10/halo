"""Score the frozen six-family development split against a native checkpoint on one Modal node."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import modal

from competition.swarm_halo_modal import (
    SERVE_PYTHON,
    SERVE_PYTHONPATH,
    TEMPLATE,
    _prepare_server_python,
    _stop_process,
    _wait_for_rollout_servers,
    image,
    volume,
    workspace,
)
from competition.swarm_modal import BASE, REVISION, resolve_swarm_checkpoint

app = modal.App("swarm-dev-run")

DEV_CACHE = Path("/mnt/halo/swarm/development/prompt-cache.json")


@app.function(image=image, cpu=8, memory=32 * 1024, timeout=3600, volumes={"/mnt/halo": volume})
def build_prompt_cache(out: str):
    """Prepare the frozen development prompt cache from the pinned tokenizer once."""
    from competition.swarm_pilot import _rows
    from competition.swarm_prompt_cache import prepare_prompt_cache

    volume.reload()
    base = Path("/mnt/halo/hf/hub") / ("models--" + BASE.replace("/", "--")) / "snapshots" / REVISION
    rows = _rows(Path("/mnt/halo/swarm/data-synthetic-search-v3/valid.jsonl"))
    cache = prepare_prompt_cache(base, rows, reviewer_tokens=4096)
    target = Path(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(cache, allow_nan=False, sort_keys=True) + "\n")
    volume.commit()
    print("development prompt cache written to", target)


@app.function(
    image=image, gpu="H200:2", cpu=16, memory=64 * 1024, timeout=4 * 3600, volumes={"/mnt/halo": volume},
)
def development(checkpoint, data, preflight, calibration, prompt_cache, seconds, out):
    """Serve one native checkpoint twice and run the pinned development pilot against it."""
    volume.reload()
    model = resolve_swarm_checkpoint(checkpoint)
    output = Path(out)
    output.mkdir(parents=True, exist_ok=True)
    _prepare_server_python()
    env = {
        **{key: value for key, value in os.environ.items()
           if key not in {"FIRECRAWL_API_KEY", "TAVILY_API_KEY", "LINKUP_API_KEY"}},
        "HF_HOME": "/mnt/halo/hf", "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
    }
    vllm_env = {key: value for key, value in env.items() if key not in {"WHITECIRCLE_API_KEY", "DAYTONA_API_KEY"}}
    vllm_env.update(
        PYTHONPATH=SERVE_PYTHONPATH,
        VLLM_NCCL_SO_PATH="/opt/swarm-vllm/site/nvidia/nccl/lib/libnccl.so.2",
        VLLM_USE_V2_MODEL_RUNNER="1", VLLM_SERVER_DEV_MODE="1", VLLM_ENFORCE_STRICT_TOOL_CALLING="0",
    )
    servers = []
    pilot = None
    try:
        # The pinned revision check reads the served path as snapshots/<name>: expose the checkpoint that way.
        snap_root = Path("/tmp/snapshots")
        snap_root.mkdir(exist_ok=True)
        served_path = snap_root / checkpoint
        if served_path.exists():
            served_path.unlink()
        served_path.symlink_to(model, target_is_directory=True)
        for index in range(2):
            port = 8000 + index
            servers.append(subprocess.Popen(
                [
                    SERVE_PYTHON, "-c", "from vllm.entrypoints.cli.main import main; main()", "serve", str(served_path),
                    "--served-model-name", checkpoint, "--host", "127.0.0.1", "--port", str(port),
                    "--tensor-parallel-size", "1", "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs",
                    "--generation-config", "vllm", "--moe-backend", "triton", "--enable-auto-tool-choice",
                    "--tool-call-parser", "muse_glimmer", "--reasoning-parser", "muse_glimmer",
                    "--chat-template", str(workspace / TEMPLATE), "--max-model-len", "16384",
                    "--max-num-seqs", "4", "--max-num-batched-tokens", "4096",
                    "--limit-mm-per-prompt", '{"image":0,"video":0}', "--gpu-memory-utilization", "0.85",
                ],
                env={**vllm_env, "CUDA_VISIBLE_DEVICES": str(index)}, cwd="/tmp", start_new_session=True,
            ))
        _wait_for_rollout_servers([(8000 + index, server) for index, server in enumerate(servers)])
        pilot = subprocess.run(
            [
                sys.executable, "-m", "competition.swarm_mixed_pilot",
                "--data", data, "--preflight", preflight, "--calibration", calibration,
                "--prompt-cache", prompt_cache, "--endpoint", "http://127.0.0.1:8000",
                "--endpoint", "http://127.0.0.1:8001", "--checkpoint", checkpoint,
                "--seconds", str(seconds), "--parallel-groups", "2", "--out", str(output),
            ],
            cwd=workspace, env={**env, "PYTHONPATH": str(workspace)},
        )
    finally:
        for server in reversed(servers):
            _stop_process(server)
        volume.commit()
    if pilot is None or pilot.returncode:
        raise RuntimeError(f"the development pilot failed with status {None if pilot is None else pilot.returncode}")


@app.local_entrypoint()
def main(
    checkpoint: str, seconds: int = 5400,
    data: str = "/mnt/halo/swarm/data-synthetic-search-v3",
    preflight: str = "/mnt/halo/swarm/reference-synthetic-search-v1-dev/preflight.json",
    calibration: str = "/mnt/halo/swarm/training-native/swarm-block4-20261212-012528/calibration.json",
    prompt_cache: str = str(DEV_CACHE),
    out: str = "",
    build_cache: bool = False,
):
    if not re.fullmatch(r"swarm-[A-Za-z0-9_-]+", checkpoint):
        raise ValueError("provide the directory name of a published Glimmer checkpoint")
    if seconds < 1:
        raise ValueError("set a positive development budget")
    keys = {name: os.environ.get(name) for name in ("WHITECIRCLE_API_KEY", "DAYTONA_API_KEY")}
    if not all(keys.values()):
        raise ValueError("load the White Circle and Daytona keys from the ignored .env")
    runner = development.with_options(secrets=[modal.Secret.from_dict(keys)])
    if build_cache:
        build_prompt_cache.remote(str(DEV_CACHE))
    output = out or f"/mnt/halo/swarm/development/{checkpoint}"
    runner.remote(checkpoint, data, preflight, calibration, prompt_cache, seconds, output)
