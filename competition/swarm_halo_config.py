"""Prepare the private native swarm dataset and pinned trainer configuration."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml

from competition.swarm_calibration import require_frozen_calibration
from competition.swarm_mixture import GROUPS_PER_STEP, schedule_problems
from competition.swarm_pilot import _digest, _rows, _statement
from competition.swarm_prompt_cache import TEMPLATE, prepare_prompt_cache
from competition.swarm_reference import require_reference_preflight
from competition.swarm_role_workspaces import WORKSPACE_FAMILIES, WORKSPACE_TURNS_PER_ROLE, RoleWorkspaces

ROLLOUT_PORTS = (8000, 8001)
NCCL_PORTS = (8743, 8744)
TRAINER_RANKS = 4
TEAMS_PER_PROBLEM = 4


def _record_input(path, contents):
    if path.exists():
        if path.read_text() != contents:
            raise ValueError(f"native swarm inputs changed at {path}; choose a new run ID")
        return
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        stream.write(contents)
        temporary = stream.name
    os.replace(temporary, path)


def _json_lines(rows):
    return "".join(json.dumps(row, allow_nan=False, sort_keys=True) + "\n" for row in rows)


def prepare_activation_offload_config(config):
    """Keep the original run config and record a separate memory-only resume config."""
    settings = yaml.safe_load(config.read_text())
    settings["gradient_checkpointing_kwargs"]["offload"] = True
    recovery_config = config.with_name("native-activation-offload.yaml")
    _record_input(recovery_config, yaml.safe_dump(settings, sort_keys=True))
    return recovery_config


def prepare_native_config(
    config, *, data, preflight, calibration, output, model, problems, steps=2, reviewer_tokens=4096, mixture=None,
    sandbox_backend="daytona",
):
    """Pin checked training inputs and write a native config for four FSDP2 ranks."""
    config, data, preflight, calibration, output, model = map(Path, (config, data, preflight, calibration, output, model))
    problems = tuple(problems)
    if steps < 1 or len(problems) < TRAINER_RANKS or len(set(problems)) != len(problems):
        raise ValueError("provide at least four distinct training problems and a positive step count")
    if type(reviewer_tokens) is not int or not 1 <= reviewer_tokens <= 4096:
        raise ValueError("the reviewer budget must be from 1 to 4096 tokens")
    if not (model / "config.json").is_file():
        raise ValueError("native swarm training requires a cached Glimmer checkpoint directory")
    require_frozen_calibration(calibration)
    public_path, private_path = data / "train.jsonl", data / "train.private.jsonl"
    public = _rows(public_path)
    verified = require_reference_preflight(
        preflight, problem_ids=public, public_sha256=_digest(public_path), private_sha256=_digest(private_path),
        backend=sandbox_backend, timeout=5.0, memory_mb=1024, output_chars=65536,
    )
    if not set(problems) <= verified:
        raise ValueError("all native swarm training problems must pass the matching reference preflight")
    private = _rows(private_path, set(problems))
    tools = None
    if any(public[problem].get("family") in WORKSPACE_FAMILIES for problem in problems):
        tools = RoleWorkspaces().registry.to_openai_tools()
    order = problems
    if mixture is not None:
        order = schedule_problems(mixture, {problem: public[problem]["family"] for problem in problems})
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    dataset, selected_public, selected_private = (inputs / name for name in ("train.jsonl", "public.jsonl", "private.jsonl"))
    _record_input(dataset, _json_lines({"problem_id": problem, "prompt": _statement(public[problem])} for problem in order))
    _record_input(selected_public, _json_lines(public[problem] for problem in problems))
    _record_input(selected_private, _json_lines(private[problem] for problem in problems))
    _record_input(inputs / "frozen.json", calibration.read_text())

    settings = {
        "model_name_or_path": str(model), "model_name": str(model), "chat_template": TEMPLATE,
        "force_chat_template": True, "use_liger_kernel": False, "bf16": True,
        "environment_type": "audited_coding_swarm", "max_turns": 3 * (WORKSPACE_TURNS_PER_ROLE if tools else 1),
        "environment_kwargs": {
            "public_data_path": str(selected_public), "private_data_path": str(selected_private),
            "calibration_path": str(inputs / "frozen.json"), "audit_cache_dir": str(output / "audits"),
            "reviewer_tokens": reviewer_tokens, "sandbox_backend": sandbox_backend,
        },
        "dataset": [str(dataset)], "prompt_field": "prompt", "context_fields": ["problem_id"],
        "eval_strategy": "no", "report_to": "none", "log_completions": False,
        "rollout_backend": "vllm", "rollout_sync_topology": "per_server",
        "rollout_server_configs": [
            {"url": f"http://127.0.0.1:{port}", "group_port": group, "group_host": "127.0.0.1"}
            for port, group in zip(ROLLOUT_PORTS, NCCL_PORTS, strict=True)
        ],
        "enable_prefetch": True, "prefetch_depth": 1, "sync_weights_every_n_steps": 1,
        "rollout_actor_budget": TRAINER_RANKS, "max_concurrent_rollouts": 2,
        "request_timeout": 240,
        "rollout_temperature": 1.0, "rollout_top_p": 1.0,
        "rollout_max_tokens": 4096, "rollout_max_episode_tokens": 8192,
        "rollout_reasoning_end_token": "<|eom|>", "train_on_sampled_tokens": True,
        "vllm_importance_sampling_correction": True, "use_chunked_grpo_logprobs": True,
        "num_generations": TEAMS_PER_PROBLEM, "num_iterations": 1, "per_device_train_batch_size": 1,
        "steps_per_generation": TEAMS_PER_PROBLEM, "gradient_accumulation_steps": TEAMS_PER_PROBLEM,
        "loss_type": "dapo", "scale_rewards": "batch", "beta": 0.0, "epsilon": 0.2,
        "gradient_checkpointing": True, "gradient_checkpointing_kwargs": {"use_reentrant": False},
        # Half of the original 1e-6: block three's later updates degraded the tool-call emission
        # format (long failed episodes concentrate negative advantage on the shared call scaffolding),
        # so later blocks take gentler steps and keep every step-1 checkpoint as a fallback.
        "fsdp_reshard_after_forward": True, "learning_rate": 5e-7, "lr_scheduler_type": "constant",
        "max_steps": steps, "zero_gradient_round_limit": 2, "logging_steps": 1,
        "output_dir": str(output / "checkpoints"), "save_strategy": "steps", "save_steps": steps,
        "save_total_limit": None if steps <= 2 else 2,
    }
    if mixture is not None:
        steps = mixture["optimizer_steps"]
        # A cold prefetched step trains its own group and enqueues it again. The last scheduled group
        # then stays pending at shutdown. Finite mixtures train the current batch synchronously.
        prefetch = yaml.safe_load(config.read_text())["enable_prefetch"] if config.exists() else False
        settings.update(
            shuffle_dataset=False, enable_prefetch=prefetch, max_steps=steps,
            save_steps=len(mixture["block"]) // GROUPS_PER_STEP,
            save_total_limit=None,
        )
        _record_input(inputs / "mixture.json", json.dumps(mixture, allow_nan=False, sort_keys=True) + "\n")
        cache = prepare_prompt_cache(model, {problem: public[problem] for problem in problems}, reviewer_tokens=reviewer_tokens)
        cache_path = inputs / "prompt-cache.json"
        _record_input(cache_path, json.dumps(cache, allow_nan=False, sort_keys=True) + "\n")
        settings["environment_kwargs"]["prompt_cache_path"] = str(cache_path)
    config.parent.mkdir(parents=True, exist_ok=True)
    _record_input(config, yaml.safe_dump(settings, sort_keys=True))
    return config
