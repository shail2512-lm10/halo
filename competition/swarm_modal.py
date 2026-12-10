"""Private Modal vLLM replicas for the coding swarm. Deploy from the checkout root."""

import json
import os
import re
import subprocess
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import modal

BASE = "meta-models/Muse-Glimmer-30B"
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
TEMPLATE = "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
ROOT = Path("/mnt/halo/swarm/checkpoints")
NATIVE_RUNS = ROOT.parent / "training-native"
VLLM_PYTHONPATH = "/opt/vllm_patches:/opt/nccl_compat"
MODAL_SDK_PATH = "/opt/swarm-modal-sdk"
app = modal.App("halo-swarm-vllm")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0")
    .entrypoint([])
    # Install a complete SDK for Modal's worker without replacing the vLLM image's dependencies.
    .run_commands(
        "command -v python || ln -s /usr/bin/python3 /usr/local/bin/python",
        f"python -m pip install --no-cache-dir --target {MODAL_SDK_PATH} 'modal==1.6.3'",
        f"PYTHONPATH={MODAL_SDK_PATH} python -c 'import grpclib, modal'",
    )
    .env({
        "HF_HOME": "/mnt/halo/hf",
        "PYTHONPATH": f"{MODAL_SDK_PATH}:{VLLM_PYTHONPATH}",
        "VLLM_USE_V2_MODEL_RUNNER": "1",
    })
    .add_local_file(Path(__file__).resolve().parents[1] / TEMPLATE, "/" + TEMPLATE)
)


def resolve_swarm_checkpoint(name):
    """Resolve a published native checkpoint alias or an immutable swarm export."""
    if match := re.fullmatch(r"swarm-native-([A-Za-z0-9_-]{1,50})-step-([1-9][0-9]*)", name):
        run_id, step = match.groups()
        model = NATIVE_RUNS / run_id / "checkpoints" / f"checkpoint-{step}"
        if not (model / "trainer_state.json").is_file():
            raise ValueError(f"Native checkpoint is incomplete at {model}")
    elif re.fullmatch(r"swarm-[A-Za-z0-9_-]+", name):
        model = ROOT / name
    else:
        raise ValueError(f"Unknown swarm checkpoint {name!r}")
    if not (model / "config.json").is_file():
        raise ValueError(f"Missing exported model at {model}")
    return model


@app.cls(
    image=image,
    gpu="B200:2",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    max_containers=1,
    scaledown_window=120,
    startup_timeout=1800,
    timeout=900,
)
@modal.concurrent(max_inputs=4)
class SwarmEngine:
    checkpoint: str = modal.parameter()
    replica: int = modal.parameter()
    compact: bool = modal.parameter(default=False)

    @modal.enter()
    def start(self):
        if self.replica not in (0, 1):
            raise ValueError("Expected replica 0 or 1")
        model = self.checkpoint
        revision_args = []
        if model == BASE:
            revision_args = ["--revision", REVISION]
        else:
            model = str(resolve_swarm_checkpoint(model))
        serving_args = ["--tensor-parallel-size", "2"]
        if self.compact:
            serving_args = [
                "--tensor-parallel-size", "1", "--language-model-only", "--max-model-len", "16384",
                "--max-num-seqs", "4", "--max-num-batched-tokens", "4096", "--gpu-memory-utilization", "0.92",
            ]
        self.process = subprocess.Popen(
            [
                "vllm", "serve", model, *revision_args, "--served-model-name", self.checkpoint,
                "--host", "127.0.0.1", "--port", "8000", *serving_args,
                "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs",
                "--moe-backend", "triton", "--enable-auto-tool-choice", "--tool-call-parser", "muse_glimmer",
                "--reasoning-parser", "muse_glimmer", "--chat-template", "/" + TEMPLATE,
            ],
            env={**os.environ, "PYTHONPATH": VLLM_PYTHONPATH},
        )
        while self.process.poll() is None:
            try:
                with urlopen("http://127.0.0.1:8000/health", timeout=5):
                    return
            except (URLError, TimeoutError):
                time.sleep(2)
        raise RuntimeError(f"vLLM exited during startup with status {self.process.returncode}")

    @modal.method()
    def revision(self):
        with urlopen("http://127.0.0.1:8000/server_info?config_format=json", timeout=15) as response:
            config = json.load(response)["vllm_config"]["model_config"]
        if self.checkpoint == BASE and config["model"] == BASE:
            return config["revision"]
        if self.checkpoint != BASE and config["model"] == str(resolve_swarm_checkpoint(self.checkpoint)):
            return self.checkpoint
        raise RuntimeError(f"Replica loaded an unexpected model: {config['model']}")

    @modal.method()
    def generate(self, payload: dict):
        if payload["model"] != self.checkpoint:
            raise ValueError("Request names a different checkpoint than this replica")
        request = Request(
            "http://127.0.0.1:8000/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=850) as response:
            return json.load(response)

    @modal.method(is_generator=True)
    def generate_stream(self, payload: dict):
        if payload.get("model") != self.checkpoint or payload.get("stream") is not True:
            raise ValueError("A stream must name this replica's checkpoint and set stream=true")
        request = Request(
            "http://127.0.0.1:8000/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        with urlopen(request, timeout=850) as response:
            if response.headers.get_content_type() != "text/event-stream":
                raise ValueError("vLLM did not return a completion stream")
            for line in response:
                if line.startswith(b"data:"):
                    frame = line[5:].strip()
                    if frame == b"[DONE]":
                        yield "[DONE]"
                        return
                    yield json.loads(frame)

    @modal.exit()
    def stop(self):
        self.process.terminate()
