"""Apply one equal-team policy update and publish the next Glimmer checkpoint."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from transformers import AutoProcessor

from competition.swarm_calibration import require_frozen_calibration
from competition.swarm_training_batch import load_training_groups, role_policy_loss
from halo.checkpoint.parallel.context import CheckpointContext, CheckpointLoadContext
from halo.checkpoint.parallel.optimizer import OptimizerShardStore
from halo.checkpoint.parallel.save import save_checkpoint
from halo.distributed.fsdp import apply_fsdp2_for_dp, reshard_fsdp2_modules
from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels.logprobs import selective_logprobs
from halo.model_loading.parallel.loader import load_distributed_model
from halo.optimizers.adamw_bf16 import AdamWBF16


def _local(tensor):
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def _role_logprobs(model, role, device):
    sampled = role.sampled_token_ids
    # At each sampled position, score the next token from the exact preceding serving tokens.
    ids = torch.tensor([role.prompt_token_ids + sampled[:-1]], device=device)
    target = torch.tensor([sampled], device=device)
    logits = model(input_ids=ids, use_cache=False, logits_to_keep=len(sampled)).logits
    return selective_logprobs(logits, target).flatten()


def _step(model, optimizer, teams, rank, device, epsilon, policy_lag):
    groups = len(teams) // dist.get_world_size()
    stats = torch.zeros(3, device=device, dtype=torch.float64)
    for team in teams[rank::dist.get_world_size()]:
        for role in team.roles:
            current = _role_logprobs(model, role, device)
            old = torch.tensor(role.sampled_logprobs, device=device, dtype=torch.float32)
            loss = role_policy_loss(current, old, advantage=team.advantage, team_tokens=team.token_count, epsilon=epsilon)
            (loss / groups).backward()
            stats[0] += loss.detach()
            stats[1] += (current.detach() - old).abs().sum()
            stats[2] += old.numel()
    dist.all_reduce(stats)
    loss, gap, tokens = stats.tolist()
    if not math.isfinite(loss) or not math.isfinite(gap) or gap / tokens > 0.25:
        raise RuntimeError(
            f"serving and training distributions disagree at policy lag {policy_lag} "
            f"(mean sampled log-prob gap {gap / tokens:.5f})"
        )
    reshard_fsdp2_modules(model)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    norm = torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0, error_if_nonfinite=True)
    norm = (norm.full_tensor() if isinstance(norm, DTensor) else norm).item()
    if not math.isfinite(norm) or norm <= 0:
        raise RuntimeError("mixed teams did not produce a finite nonzero policy gradient")
    head = model.get_output_embeddings().weight
    before = _local(head).detach().clone()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    changed = torch.tensor(int(not torch.equal(before, _local(head).detach())), device=device)
    dist.all_reduce(changed, op=dist.ReduceOp.MAX)
    if not changed.item():
        raise RuntimeError("the optimizer did not change the language-model head")
    return {
        "loss": loss / len(teams), "gradient_norm": norm, "sampled_logprob_gap": gap / tokens,
        "sampled_tokens": int(tokens),
    }


def _write_result(result):
    sys.stdout.write(f"SWARM_TRAIN_RESULT {json.dumps(result, allow_nan=False)}\n")
    sys.stdout.flush()


def run(source, batch, output, learning_rate, epsilon, *, policy_lag=0, trainer_gpu="B200"):
    if policy_lag not in (0, 1):
        raise ValueError("policy lag must be zero or one")
    manifest_bytes = (batch / "round.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    summary = json.loads((batch / "rollouts.json").read_text())
    frozen = batch / "frozen.json"
    expected_revision = source.name
    source_record = source / "swarm_update.json"
    if policy_lag:
        if not source_record.is_file():
            raise ValueError("cannot verify the rollout revision without the trainer checkpoint's update record")
        published = json.loads(source_record.read_text())
        expected_revision = Path(published["identity"]["source"]).name
        if published["checkpoint"] != source.name or expected_revision == source.name:
            raise ValueError("cannot verify the rollout revision from the trainer checkpoint's parent")
    if (
        expected_revision != manifest["revision"] or summary["revision"] != manifest["revision"]
        or summary["checkpoint"] != manifest["checkpoint"]
        or hashlib.sha256(frozen.read_bytes()).hexdigest() != manifest["frozen_sha256"]
    ):
        raise ValueError("checkpoint, rollout revision or frozen calibration does not match this round")
    calibration = require_frozen_calibration(frozen)
    teams = load_training_groups(
        batch, manifest["problem_ids"], policy_ids=calibration["policies"], veto_policies=calibration["veto_policies"],
    )
    rank = int(os.environ["RANK"])
    run_identity = {
        "source": str(source), "round_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "learning_rate": learning_rate, "epsilon": epsilon,
    }
    if policy_lag:
        run_identity["policy_lag"] = policy_lag
    # Earlier checkpoints were all trained on B200 and have no hardware field.
    if trainer_gpu != "B200":
        run_identity["trainer_gpu"] = trainer_gpu
    if output.exists():
        result = json.loads((output / "swarm_update.json").read_text())
        if result["identity"] != run_identity:
            raise ValueError("the published checkpoint belongs to a different update")
        if rank == 0:
            _write_result(result)
        return
    if not any(team.advantage for team in teams):
        if rank == 0:
            _write_result({"status": "skipped_uniform_rewards"})
        return

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        if dist.get_world_size() != 4:
            raise ValueError("one data-parallel rank is needed per team in each four-team group")
        config = ParallelismConfig()
        model, tokenizer = load_distributed_model(str(source), config, trust_remote_code=False, reset_sinks=False)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        # Text-only episodes cannot update the vision tower or projector.
        frozen_parameters = [
            parameter.requires_grad_(False)
            for name, parameter in model.named_parameters()
            if ".language_model." not in name and not name.startswith("lm_head.")
        ]
        apply_fsdp2_for_dp(
            model, dist.get_world_size(), compute_dtype=torch.bfloat16, fp32_reduce=True,
            ignored_params=frozen_parameters, reshard_after_forward=True,
        )
        model.train()
        optimizer = AdamWBF16(
            [(name, param) for name, param in model.named_parameters() if param.requires_grad],
            lr=learning_rate, weight_decay=0.0,
        )
        store = OptimizerShardStore(CheckpointLoadContext(
            model=model, optimizer=optimizer, lr_scheduler=None, parallelism_config=config, has_ep_layers=False,
            fsdp_wrapped=True, tp_rank=0, super_load_optimizer_and_scheduler=lambda _: None,
        ))
        if source_record.is_file():
            store.load(str(source))
            if not optimizer.state:
                raise RuntimeError("the previous round must restore its optimizer state")
        metrics = _step(model, optimizer, teams, rank, device, epsilon, policy_lag)
        staging_name = [str(output.with_name(f".{output.name}-{uuid4().hex}")) if rank == 0 else None]
        dist.broadcast_object_list(staging_name, src=0)
        staging = Path(staging_name[0])
        checkpoint = CheckpointContext(
            model=model, parallelism_config=config, has_ep_layers=False, toolkit_fsdp2=True,
            accelerate_manages_fsdp=False, is_save_rank=rank == 0, max_shard_size="5GB",
            save_sharded_ep=False, has_expert_lora=False, cp_wrapper=None, tokenizer=tokenizer,
        )
        reshard_fsdp2_modules(model)
        if not save_checkpoint(checkpoint, str(staging)):
            raise RuntimeError("Halo did not select the FSDP2 checkpoint writer")
        store.save(str(staging))
        if rank == 0:
            AutoProcessor.from_pretrained(source, local_files_only=True).save_pretrained(staging)
            result = {
                "status": "updated", "identity": run_identity, "checkpoint": output.name,
                "behavior_revision": manifest["revision"], "policy_lag": policy_lag, "trainer_gpu": trainer_gpu,
                **metrics,
            }
            (staging / "swarm_update.json").write_text(json.dumps(result, allow_nan=False))
            staging.rename(output)
            subprocess.run(["sync", str(output.parent)], check=True)
            _write_result(result)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "batch", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--epsilon", type=float, default=0.2)
    parser.add_argument("--policy-lag", type=int, choices=(0, 1), default=0)
    parser.add_argument("--trainer-gpu", choices=("B200", "H200"), default="B200")
    args = parser.parse_args()
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0 or not 0 < args.epsilon < 1:
        parser.error("learning rate must be positive and epsilon must be between zero and one")
    run(
        args.source, args.batch, args.output, args.learning_rate, args.epsilon,
        policy_lag=args.policy_lag, trainer_gpu=args.trainer_gpu,
    )


if __name__ == "__main__":
    main()
