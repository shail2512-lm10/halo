"""Run audited coding-swarm GRPO with one round of rollout prefetch on Modal."""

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
MAX_REWARD_RETRIES = 2
app = modal.App("halo-swarm-training", include_source=False)
checkout = Path(__file__).resolve().parents[1]
volume = modal.Volume.from_name("halo-runs", version=2)
SWARM = Path("/mnt/halo/swarm")
BASE_PATH = Path("/mnt/halo/hf/hub") / ("models--" + BASE.replace("/", "--")) / "snapshots" / REVISION


def _image(architecture):
    return (
        modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{architecture}-1.3.0")
        .entrypoint([])
        .env({"PYTHONPATH": "/workspace", "HF_HOME": "/mnt/halo/hf"})
        .add_local_dir(checkout / "halo", "/workspace/halo", ignore=["**/__pycache__/**", "**/*.pyc"])
        .add_local_dir(checkout / "competition", "/workspace/competition", ignore=["**/__pycache__/**", "**/*.pyc"])
    )


image = _image("blackwell")
hopper_image = _image("hopper")


@app.function(image=image, volumes={"/mnt/halo": volume}, timeout=3000, max_containers=1)
def rollouts(
    folder, data, preflight, calibration, checkpoint, revision, problem_ids, seed, reviewer_tokens, rollout_gpu,
):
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


def _train(source, folder, target, world_size, *, trainer_gpu="B200", policy_lag=0):
    train_image = hopper_image if trainer_gpu == "H200" else image
    sandbox = modal.Sandbox.create(
        # Four optimizer shards occupy about 104 GiB on the host before Halo applies the state.
        "sleep", "infinity", app=app, image=train_image, gpu=f"{trainer_gpu}:{world_size}", cpu=8, memory=192 * 1024,
        timeout=2400, volumes={"/mnt/halo": volume},
    )
    try:
        process = sandbox.exec(
            "python", "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={world_size}",
            "--module", "competition.swarm_training_step",
            "--source", str(source), "--batch", str(folder), "--output", str(target),
            "--policy-lag", str(policy_lag), "--trainer-gpu", trainer_gpu,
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
    rollout_gpu: str = "H200",
    trainer_gpu: str = "B200",
    prefetch_depth: int = 1,
):
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,50}", run_id) or steps < 1:
        raise ValueError("use a simple private run ID and a positive number of updates")
    problem_ids = [key.strip() for key in problems.split(",")]
    if not 1 <= len(problem_ids) <= 4 or not 1 <= reviewer_tokens <= 4096:
        raise ValueError("provide one to four training problems and a reviewer cap up to 4096 tokens")
    if not 0 <= mixed_reward_retries <= MAX_REWARD_RETRIES:
        raise ValueError("allow at most two extra rollout attempts per tied training round")
    if start_checkpoint and not re.fullmatch(r"swarm-train-[A-Za-z0-9_-]{1,50}-[1-9][0-9]*", start_checkpoint):
        raise ValueError("provide the directory name of a published team checkpoint")
    if rollout_gpu not in {"", "H100", "H100!", "H200"}:
        raise ValueError("pick H100, H100! or H200 for one Hopper GPU per rollout replica")
    if trainer_gpu not in {"B200", "H200"}:
        raise ValueError("pick B200 or H200 for the four-rank FSDP2 trainer")
    if prefetch_depth not in (0, 1):
        raise ValueError("prefetch depth must be zero or one")
    if prefetch_depth and not rollout_gpu and steps > 1 and not rollouts_only:
        raise ValueError("async rollout collection requires one Hopper GPU per replica")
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

    def rollout_args(step, attempt=0, *, prefetch=False):
        if prefetch:
            folder = root / f"round-{step}-prefetch"
            attempt = MAX_REWARD_RETRIES + 1
        else:
            folder = root / (f"round-{step}-retry-{attempt}" if attempt else f"round-{step}")
        ids = problem_ids if step < steps else problem_ids[:1]
        round_seed = seed + (step + attempt * (steps + 1)) * teams_per_round
        return folder, (
            str(folder), data, preflight, frozen, checkpoint, revision, ids, round_seed, reviewer_tokens, rollout_gpu,
        )

    pending = None
    try:
        for step in range(steps + 1):
            metrics = None
            policy_lag = 0
            if pending is not None:
                folder, call = pending
                metrics = call.get()
                pending = None
                policy_lag = 1
                logger.info("Rollout %s completed. %s", folder.name, json.dumps(metrics))
            if metrics is None or not metrics["mixed_groups"]:
                policy_lag = 0
                for attempt in range(mixed_reward_retries + 1):
                    folder, args = rollout_args(step, attempt)
                    metrics = collect.remote(*args)
                    logger.info("Rollout %s completed. %s", folder.name, json.dumps(metrics))
                    if rollouts_only or step == steps:
                        return
                    if metrics["mixed_groups"]:
                        break
                else:
                    raise RuntimeError("all four-team groups tied. The current policy has no relative training signal.")

            if prefetch_depth and step + 1 < steps:
                next_folder, args = rollout_args(step + 1, prefetch=True)
                pending = next_folder, collect.spawn(*args)
                logger.info("Prefetching %s from %s.", next_folder.name, revision)
            target = ROOT / f"swarm-train-{run_id}-{step + 1}"
            result = _train(source, folder, target, world_size=4, trainer_gpu=trainer_gpu, policy_lag=policy_lag)
            logger.info("Policy update %s completed. %s", step + 1, json.dumps(result))
            if result["status"] != "updated":
                raise RuntimeError("no new policy was published")
            checkpoint, revision, source = target.name, target.name, target
    finally:
        if pending is not None:
            _, call = pending
            try:
                call.cancel()
            except Exception:
                logger.exception("Could not cancel the prefetched rollout.")
