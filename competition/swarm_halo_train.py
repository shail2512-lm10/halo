"""Register the swarm and run Halo's environmental GRPO entry point."""

import json
import math
import os
from pathlib import Path
from weakref import ref

from transformers import TrainerCallback

from competition.swarm_halo_environment import build_swarm_environment
from competition.swarm_mixture import mixed_group
from halo.entrypoints.script import with_distributed_teardown
from halo.environments.episodes.episode_keys import EPISODE_INVALID_REASON_KEY
from halo.environments.registry import register_environment
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from halo.trainers.metrics.world_metrics import world_sums
from scripts.training.grpo.environmental import main as train_environmental


def team_row_advantages(advantages, team_ids, loss_mask, *, team_count, valid_world_teams):
    """Scale DAPO's native token mean to a mean over teams' eligible token means."""
    tokens = loss_mask.sum(dim=1)
    # Reserve index 0 for padding rows, whose native ID is -1.
    team_index = team_ids + 1
    team_tokens = tokens.new_zeros(team_count + 1).scatter_add_(0, team_index, tokens)
    (world_tokens,) = world_sums((tokens.sum(),))
    weight = world_tokens / (valid_world_teams.clamp_min(1) * team_tokens[team_index].clamp_min(1))
    return advantages * weight.masked_fill((team_index == 0) | (tokens == 0), 0)


def invalidate_incomplete_groups(results, group_size):
    """Keep a rollout failure out of the baseline and the loss for all of its teammates."""
    if len(results) % group_size:
        raise ValueError("swarm training batches must contain whole four-team groups on each trainer rank")
    for start in range(0, len(results), group_size):
        group = results[start : start + group_size]
        missing = next((result for result in group if not result.counts_toward_baseline), None)
        if missing is not None:
            reason = missing.error or missing.trajectory.info.get(EPISODE_INVALID_REASON_KEY, "missing verdict")
            for result in group:
                if result.counts_toward_baseline:
                    result.error = f"Swarm group excluded: {reason}"


class SaveFirstUpdate(TrainerCallback):
    """Save a recovery point after the first optimizer step."""

    def __init__(self, trainer):
        self.trainer = ref(trainer)

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == 1:
            control.should_save = True
            if os.environ.get("SWARM_STOP_AFTER_FIRST") == "1":
                self.trainer()._sync_weights_to_engine_fenced(force=True)
                control.should_training_stop = True
        return control


class SwarmTeamTrainer(DistributedAsyncEnvironmentalGRPOTrainer):
    """Native rollout, optimizer, loss and NCCL sync with equal team weighting."""

    def __init__(self, *, model, args, async_config, **kwargs):
        if args.loss_type != "dapo" or not async_config.train_on_sampled_tokens or async_config.packed_microbatch_tokens:
            raise ValueError("swarm weighting requires DAPO on unpacked sampled-token rows")
        if model.config.model_type != "muse_glimmer":
            raise ValueError("the swarm trainer uses the Muse Glimmer composite checkpoint")
        for name, parameter in model.named_parameters():
            if ".language_model." not in name and not name.startswith("lm_head."):
                parameter.requires_grad_(False)
        super().__init__(model=model, args=args, async_config=async_config, **kwargs)
        self.add_callback(SaveFirstUpdate(self))

    def _record_exposure(self, rollout_results):
        rows = []
        for start in range(0, len(rollout_results), self.num_generations):
            group = rollout_results[start : start + self.num_generations]
            contexts = [r.trajectory.info.get("context", {}) for r in group if r.trajectory is not None]
            context = next((value for value in contexts if "problem_id" in value), {})
            rewards = [result.total_reward if result.counts_toward_baseline else None for result in group]
            rows.append({
                "step": self.state.global_step + 1,
                "problem_id": context.get("problem_id"), "family": context.get("family"),
                "generated_teams": len(group), "eligible_teams": sum(r.counts_toward_baseline for r in group),
                "teams": rewards, "mixed_reward": mixed_group(rewards),
            })
        path = Path(self.args.output_dir) / f"swarm-exposure-rank-{self.accelerator.process_index}.jsonl"
        with path.open("a", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True) + "\n")

    def _build_training_tensors(self, rollout_results, device, mode, num_padding, reasoning_tokens):
        if mode == "train":
            invalidate_incomplete_groups(rollout_results, self.num_generations)
            try:
                self._record_exposure(rollout_results)
            except OSError as exc:
                self._batch_errors.record(f"Could not record mixed-swarm exposure: {exc}")
        return super()._build_training_tensors(rollout_results, device, mode, num_padding, reasoning_tokens)

    def _track_zero_gradient_round(self, advantages, ratio, loss_mask, rollout_results):
        super()._track_zero_gradient_round(advantages, ratio, loss_mask, rollout_results)
        if os.environ.get("SWARM_STOP_AFTER_FIRST") == "1" and not self._policy_gradient_seen:
            raise RuntimeError("the native smoke cannot save before a nonzero policy-gradient round")

    def _hand_over_verdict(self, optimizer):
        """Let tied rounds advance the data cursor while leaving the optimizer untouched."""
        if self._zero_gradient_rounds and not getattr(self, "_materializing_optimizer_state", False):
            if self._device_skip is not None:
                step, _ = self._device_skip
                if self._verdict_copied is not None:
                    self._verdict_copied.synchronize()
                norm = float(self._verdict_norm)
                if not math.isfinite(norm):
                    return super()._hand_over_verdict(optimizer)
                self._device_skip = None
                self._record_verdict(step, norm)
            self._skip_next_optimizer_step = True
        return super()._hand_over_verdict(optimizer)

    def _apply_breaker_and_record_metrics(
        self, rewards, gathered_rewards, gathered_state, rows, scores, loss_mask,
        local_advantages, traj_advantages, num_generations, mode,
    ):
        advantages = super()._apply_breaker_and_record_metrics(
            rewards, gathered_rewards, gathered_state, rows, scores, loss_mask,
            local_advantages, traj_advantages, num_generations, mode,
        )
        return team_row_advantages(
            advantages, rows.traj_row_ids(loss_mask.device), loss_mask,
            team_count=len(rows.rollout_results), valid_world_teams=(gathered_state == 1).sum(),
        )


def main():
    register_environment("audited_coding_swarm", build_swarm_environment)
    with_distributed_teardown(train_environmental)(trainer_cls=SwarmTeamTrainer)


if __name__ == "__main__":
    main()
