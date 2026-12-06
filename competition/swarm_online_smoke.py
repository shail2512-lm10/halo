"""Run two online updates and vLLM checkpoint handoffs on Modal."""

import json
import logging
import math
import shutil
from pathlib import Path
from uuid import uuid4

import modal

logger = logging.getLogger(__name__)
app = modal.App("halo-swarm-online-smoke")
checkout = Path(__file__).resolve().parents[1]
volume = modal.Volume.from_name("halo-runs", version=2)
train_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": "/mnt/halo/hf", "PYTHONPATH": "/workspace"})
    .add_local_dir(checkout / "halo", "/workspace/halo", ignore=["**/__pycache__/**", "**/*.pyc"])
    .add_local_file(checkout / "competition/swarm_online_update.py", "/workspace/competition/swarm_online_update.py")
)


@app.function(
    image=train_image, volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")], timeout=600,
)
def prepare(checkpoint: str, base: str, revision: str):
    from competition.swarm_online_update import initialize  # noqa: PLC0415 - only the trainer image has PyTorch.

    target = Path(checkpoint)
    if shutil.disk_usage(target.parent.parent).free < 4 * 1024**3:
        raise RuntimeError("need 4 GiB on the checkpoint volume for the smoke")
    return initialize(target, base, revision, volume)


def _verify_replicas(logps):
    if len(logps) != 2 or not all(map(math.isfinite, logps)):
        raise ValueError("need a finite log probability from both replicas")
    if abs(logps[0] - logps[1]) > 0.015:
        raise ValueError("the rollout replicas disagree about the checkpoint distribution")


def verify_handoff(before, after):
    """Require both replicas to agree and increase the rewarded action probability."""
    _verify_replicas(before)
    _verify_replicas(after)
    if any(new - old < 0.005 for old, new in zip(before, after, strict=True)):
        raise ValueError("the served rewarded action log probability did not increase")


def _run_gpu(image, worker, *args, env=None, read_only=True):
    mount = volume.with_mount_options(read_only=read_only)
    sandbox = modal.Sandbox.create(
        "sleep", "infinity", app=app, image=image, gpu="B200", timeout=540, volumes={"/mnt/halo": mount},
    )
    try:
        process = sandbox.exec("python", f"/workspace/competition/{worker}.py", *args, timeout=420, env=env)
        output = process.stdout.read()
        status = process.wait()
        if status:
            raise RuntimeError(f"{worker} exited with status {status}\n{process.stderr.read()[-12000:]}")
        return json.loads(output)
    finally:
        sandbox.terminate(wait=True)


def _rollout(checkpoint, choices, step):
    from competition import swarm_modal  # noqa: PLC0415 - only the CLI loads the rollout config.

    rollout_image = swarm_modal.image.add_local_file(
        checkout / "competition/swarm_online_rollout.py", "/workspace/competition/swarm_online_rollout.py"
    )
    logger.info("Loading %s in sequential vLLM replicas.", checkpoint.name)
    result = _run_gpu(
        rollout_image, "swarm_online_rollout", str(checkpoint), json.dumps(choices), str(step),
        "/" + swarm_modal.TEMPLATE, env={"PYTHONPATH": swarm_modal.VLLM_PYTHONPATH},
    )
    _verify_replicas(result["probes"])
    return result


@app.local_entrypoint()
def main():
    from competition.swarm_modal import BASE, REVISION, ROOT  # noqa: PLC0415 - only the CLI loads the rollout config.

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    prefix = "swarm-handoff-" + uuid4().hex[:10]
    current = f"{prefix}-0"
    choices = prepare.remote(str(ROOT / current), BASE, REVISION)
    rollout = _rollout(ROOT / current, choices, step=1)
    results = []
    for step in (1, 2):
        target = f"{prefix}-{step}"
        batch = {key: rollout[key] for key in ("prompt", "actions", "behavior_logps")}
        logger.info("Training on samples from %s.", current)
        metrics = _run_gpu(
            train_image, "swarm_online_update", str(ROOT / current), str(ROOT / target),
            json.dumps({"choices": choices, **batch}), read_only=False,
        )
        updated = _rollout(ROOT / target, choices, step=2 if step == 1 else 0)
        if updated["prompt"] != rollout["prompt"]:
            raise ValueError("checkpoint export changed the prompt token IDs")
        verify_handoff(rollout["probes"], updated["probes"])
        result = {
            **metrics, "from": current, "to": target, "rewarded_samples": batch["actions"].count(0),
            "before_logp": rollout["probes"], "after_logp": updated["probes"],
        }
        results.append(result)
        logger.info("Step %s verified on both replicas. %s", step, json.dumps(result))
        current, rollout = target, updated
    logger.info("%s", json.dumps(results, indent=2))
