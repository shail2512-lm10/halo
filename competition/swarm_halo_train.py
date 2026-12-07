"""Register the swarm and run Halo's environmental GRPO entry point."""

from competition.swarm_halo_environment import build_swarm_environment
from halo.entrypoints.script import with_distributed_teardown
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
