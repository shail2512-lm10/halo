"""Run audited on-policy coding-swarm rounds on Modal."""

import json
import logging
import os
import re
import sys
from pathlib import Path

import modal
from modal.stream_type import StreamType

from competition.swarm_modal import BASE, REVISION, ROOT

logger = logging.getLogger(__name__)
app = modal.App("halo-swarm-training", include_source=False)
checkout = Path(__file__).resolve().parents[1]
volume = modal.Volume.from_name("halo-runs", version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace", "HF_HOME": "/mnt/halo/hf"})
    .add_local_dir(checkout / "halo", "/workspace/halo", ignore=["**/__pycache__/**", "**/*.pyc"])
    .add_local_dir(checkout / "competition", "/workspace/competition", ignore=["**/__pycache__/**", "**/*.pyc"])
)
SWARM = Path("/mnt/halo/swarm")
BASE_PATH = Path("/mnt/halo/hf/hub") / ("models--" + BASE.replace("/", "--")) / "snapshots" / REVISION


@app.function(image=image, volumes={"/mnt/halo": volume}, timeout=3000, max_containers=1)
def rollouts(folder, data, preflight, calibration, checkpoint, revision, problem_ids, seed, reviewer_tokens,
             rollout_gpu):
    from competition.swarm_training_rollout import collect_round  # noqa: PLC0415 - remote-only Halo dependency.

    volume.reload()
    if checkpoint != BASE and not (ROOT / checkpoint / "swarm_update.json").is_file():
        raise ValueError("start from a checkpoint published by the team trainer")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    frozen = folder / "frozen.json"
    if frozen.exists() and frozen.read_text() != calibration:
        raise ValueError("the frozen calibration changed on resume")
    frozen.write_text(calibration)
    try:
        return collect_round(
            folder, data=Path(data), preflight=Path(preflight), frozen=frozen,
            checkpoint=checkpoint, revision=revision, problem_ids=problem_ids, seed=seed,
            reviewer_tokens=reviewer_tokens, rollout_gpu=rollout_gpu,
        )
    finally:
        volume.commit()


def _train(source, folder, target, world_size):
    sandbox = modal.Sandbox.create(
        # Four optimizer shards occupy about 104 GiB on the host before Halo applies the state.
        "sleep", "infinity", app=app, image=image, gpu=f"B200:{world_size}", cpu=8, memory=192 * 1024,
        timeout=2400, volumes={"/mnt/halo": volume},
    )
    try:
        process = sandbox.exec(
            "python", "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={world_size}",
            "--module", "competition.swarm_training_step",
            "--source", str(source), "--batch", str(folder), "--output", str(target),
            stderr=StreamType.STDOUT, timeout=2250, workdir="/workspace",
            env={
                "HF_HUB_OFFLINE": "1", "FLASH_ATTENTION_CUTE_DSL_CACHE_DIR": "/tmp/halo-fa4",
                "TRITON_CACHE_DIR": "/tmp/halo-triton", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            },
        )
        result = None
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            _, sentinel, payload = line.partition("SWARM_TRAIN_RESULT ")
            if sentinel:
                result = json.loads(payload)
        status = process.wait()
        if status:
            raise RuntimeError(f"the trainer stopped with exit status {status}")
        if result is None:
            raise RuntimeError("the trainer did not report its update result")
        return result
    finally:
        sandbox.terminate(wait=True)


@app.local_entrypoint()
def main(
    run_id: str,
    problems: str,
    calibration_file: str,
    steps: int = 2,
    seed: int = 42,
    reviewer_tokens: int = 4096,
    rollouts_only: bool = False,
    data: str = str(SWARM / "data-pilot-screen"),
    preflight: str = str(SWARM / "reference-pilot-screen/preflight.json"),
    mixed_reward_retries: int = 0,
    start_checkpoint: str = "",
    rollout_gpu: str = "",
):
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,50}", run_id) or not 1 <= steps <= 2:
        raise ValueError("use a simple private run ID and one or two smoke updates")
    problem_ids = [key.strip() for key in problems.split(",")]
    if not 1 <= len(problem_ids) <= 4 or not 1 <= reviewer_tokens <= 4096:
        raise ValueError("provide one to four training problems and a reviewer cap up to 4096 tokens")
    if not 0 <= mixed_reward_retries <= 2:
        raise ValueError("allow at most two extra rollout attempts per tied training round")
    if start_checkpoint and not re.fullmatch(r"swarm-train-[A-Za-z0-9_-]{1,50}-[12]", start_checkpoint):
        raise ValueError("provide the directory name of a published team checkpoint")
    if rollout_gpu not in {"", "H100", "H100!", "H200"}:
        raise ValueError("pick H100, H100! or H200 for one Hopper GPU per rollout replica")
    key = os.environ.get("WHITECIRCLE_API_KEY")
    if not key:
        raise ValueError("load WHITECIRCLE_API_KEY from your ignored .env into the calling environment")
    collect = rollouts.with_options(secrets=[modal.Secret.from_dict({"WHITECIRCLE_API_KEY": key})])
    frozen = Path(calibration_file).read_text()
    root = SWARM / "training" / run_id
    checkpoint, revision, source = BASE, REVISION, BASE_PATH
    if start_checkpoint:
        checkpoint = revision = start_checkpoint
        source = ROOT / checkpoint
    teams_per_round = len(problem_ids) * 4
    for step in range(steps + 1):
        ids = problem_ids if step < steps else problem_ids[:1]
        for attempt in range(mixed_reward_retries + 1):
            round_name = f"round-{step}" if attempt == 0 else f"round-{step}-retry-{attempt}"
            folder = root / round_name
            round_seed = seed + (step + attempt * (steps + 1)) * teams_per_round
            metrics = collect.remote(
                str(folder), data, preflight, frozen, checkpoint, revision, ids, round_seed, reviewer_tokens,
                rollout_gpu,
            )
            logger.info("Rollout %s completed. %s", round_name, json.dumps(metrics))
            if rollouts_only or step == steps:
                return
            if metrics["mixed_groups"]:
                break
        else:
            raise RuntimeError("all four-team groups tied. The current policy has no relative training signal.")
        target = ROOT / f"swarm-train-{run_id}-{step + 1}"
        result = _train(source, folder, target, world_size=4)
        logger.info("Policy update %s completed. %s", step + 1, json.dumps(result))
        if result["status"] != "updated":
            raise RuntimeError("no new policy was published")
        checkpoint, revision, source = target.name, target.name, target
