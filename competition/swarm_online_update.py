"""Sampled-token updates and checkpoint publication for the two-round Modal smoke."""

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor
from transformers import logging as transformers_logging

from halo.kernels.logprobs import selective_logprobs
from halo.trainers.grpo.objective.advantages import group_relative_advantages

BEHAVIOR_TOLERANCE = 0.15


def action_loss(logits, actions, behavior_logps):
    """Clipped group-relative loss over one sampled token per completion."""
    if set(actions) != {0, 1}:
        raise ValueError("the smoke update requires mixed rewards")
    if len(behavior_logps) != len(actions) or not all(map(math.isfinite, behavior_logps)):
        raise ValueError("the smoke update requires one finite behavior log probability per action")
    indices = torch.tensor(actions, device=logits.device)
    rewards = (indices == 0).float()
    advantages = group_relative_advantages(rewards, len(actions), "group")
    old = torch.tensor(behavior_logps, device=logits.device)
    current = selective_logprobs(logits.expand(len(actions), -1, -1), indices[:, None])[:, 0]
    delta = current - old
    if not torch.isfinite(delta).all() or delta.detach().abs().max().item() > BEHAVIOR_TOLERANCE:
        raise ValueError("trainer behavior log probabilities disagree with the serving checkpoint")
    ratio = delta.exp()
    return -torch.minimum(ratio * advantages, ratio.clamp(0.8, 1.2) * advantages).mean()


def _publish(model, processor, target: Path):
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
        staging = Path(temporary)
        model.save_pretrained(staging)
        processor.save_pretrained(staging)
        staging.rename(target)


def _head_digest(head):
    return hashlib.sha256(head.weight.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()


def initialize(target: Path, base: str, revision: str, volume):
    transformers_logging.set_verbosity_warning()
    processor = AutoProcessor.from_pretrained(base, revision=revision)
    tokenizer = processor.tokenizer
    encoded = [tokenizer.encode(choice, add_special_tokens=False) for choice in ("A", "B")]
    if any(len(choice) != 1 for choice in encoded) or encoded[0] == encoded[1]:
        raise ValueError("the smoke needs two distinct single-token answers")
    config = AutoConfig.from_pretrained(base, revision=revision)
    text = config.text_config
    text.hidden_size, text.intermediate_size = 256, 512
    text.num_hidden_layers, text.num_attention_heads = 4, 4
    text.max_position_embeddings, text.sliding_window = 512, 128
    text.layer_types = text.layer_types[:text.num_hidden_layers]
    text.layer_rope_theta = text.layer_rope_theta[:text.num_hidden_layers]
    # Keep the release's pixel-shuffle and adapter widths required by the serving loader.
    config.vision_config.num_hidden_layers = 1
    config.vision_config.layer_types = ["full_attention"]
    torch.manual_seed(42)
    model = AutoModelForImageTextToText.from_config(config).to(torch.bfloat16)
    _publish(model, processor, target)
    volume.commit()
    return [row[0] for row in encoded]


def update(source: Path, target: Path, choices, prompt, actions, behavior_logps):
    transformers_logging.set_verbosity_warning()
    if torch.cuda.mem_get_info()[0] < 4 * 1024**3:
        raise RuntimeError("need at least 4 GiB of free GPU memory for the smoke")
    processor = AutoProcessor.from_pretrained(source, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(source, dtype=torch.bfloat16, local_files_only=True)
    model.to("cuda").eval().requires_grad_(False)
    head = model.get_output_embeddings().requires_grad_(True)
    before = _head_digest(head)
    input_ids = torch.tensor([prompt], device="cuda")
    logits = model(input_ids=input_ids, use_cache=False, logits_to_keep=1).logits[..., choices]
    loss = action_loss(logits, actions, behavior_logps)
    loss.backward()
    norm = head.weight.grad.float().norm().item()
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("the smoke requires a finite nonzero optimizer gradient")
    torch.optim.SGD(head.parameters(), lr=0.01).step()
    after = _head_digest(head)
    if before == after:
        raise ValueError("optimizer did not change the checkpoint")
    _publish(model, processor, target)
    subprocess.run(["sync", str(target.parent)], check=True)
    return {"gradient_norm": norm, "before_sha256": before, "after_sha256": after}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("rollout", type=json.loads)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(update(args.source, args.target, **args.rollout)) + "\n")
