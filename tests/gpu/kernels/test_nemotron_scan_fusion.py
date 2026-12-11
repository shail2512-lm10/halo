#!/usr/bin/env python
"""Nemotron-H's fused chunk-scan regions, verifying that
- the fused path's output and every input's gradient equal the eager path's at the release's
  widths, at a length that divides the chunk and one that pads, a single document and packed rows,
  fp32 throughout and bf16 activations with fp32 parameters (the eager path runs the dt chain in the
  activation's dtype, the kernel in float32, so bf16's agreement is to its own rounding),
- a scan returning final states, which the fused state recurrence produces, still matches, and the
  recurrence's own unit check covers the gradient an initial state takes, which the scan's
  default-None initial states never exercise,
- the warm-up compiles every binary, its odd warm-up length covering the pad path.

Run: torchrun --nproc_per_node=1 tests/gpu/kernels/test_nemotron_scan_fusion.py
"""

import functools
import os

import torch

from halo.kernels import nemotron_chunk_scan as fused_scan
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.families import nemotron_h
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

# The release's own widths, pinned verbatim as the scan bench pins them.
HEADS, HEAD_DIM, STATE, GROUPS, CHUNK = 64, 64, 128, 8, 128
_FP32_TOLERANCE, _BF16_TOLERANCE = 1e-4, 5e-2


def _scan_inputs(length: int, packed: bool, activations: torch.dtype) -> dict:
    generator = torch.Generator().manual_seed(1234 + length)
    inputs = {
        "hidden_states": torch.randn(1, length, HEADS, HEAD_DIM, generator=generator).to(activations),
        "dt": (torch.randn(1, length, HEADS, generator=generator) - 3.0).to(activations),
        "B": torch.randn(1, length, GROUPS, STATE, generator=generator).to(activations),
        "C": torch.randn(1, length, GROUPS, STATE, generator=generator).to(activations),
    }
    if packed:
        per_document = length // 4
        inputs["seq_idx"] = (
            torch.cat([torch.full((per_document,), index) for index in range(4)]).int().unsqueeze(0)
        )
    return {key: value.cuda() for key, value in inputs.items()}


def _scan_arguments() -> dict:
    return {
        "A": -0.1 * torch.arange(1, HEADS + 1, dtype=torch.float32).cuda(),
        "chunk_size": CHUNK,
        "D": torch.linspace(0.5, 1.5, HEADS).cuda(),
        "dt_bias": torch.linspace(-1.0, 1.0, HEADS).cuda(),
        "initial_states": None,
        "dt_softplus": True,
        "dt_limit": (0.0, float("inf")),
    }


def _run_scan(inputs: dict, arguments: dict, return_final_states: bool):
    for value in inputs.values():
        if value.is_floating_point():
            value.requires_grad_(True)
    outputs = nemotron_h._document_chunk_scan(
        **inputs, **arguments, return_final_states=return_final_states
    )
    output = outputs[0] if return_final_states else outputs
    tensors = [value for value in inputs.values() if value.requires_grad]
    grads = torch.autograd.grad(output.float().pow(2).sum(), tensors)
    final_state = outputs[1].detach().clone() if return_final_states else None
    return output.detach().clone(), [grad.detach().clone() for grad in grads], final_state


def _relative_diff(fused: torch.Tensor, eager: torch.Tensor) -> float:
    scale = max(eager.abs().max().item(), 1.0)
    return (fused - eager).abs().max().item() / scale


def test_fused_equals_eager(length: int, packed: bool, activations: torch.dtype, tolerance: float) -> None:
    inputs = _scan_inputs(length, packed, activations)
    arguments = _scan_arguments()
    results = {}
    for flag in ("1", "0"):
        os.environ["HALO_FUSED_SCAN"] = flag
        results[flag] = _run_scan(inputs, arguments, return_final_states=False)
    os.environ.pop("HALO_FUSED_SCAN", None)
    fused, eager = results["1"], results["0"]
    output_diff = _relative_diff(fused[0], eager[0])
    grad_diffs = [_relative_diff(a, b) for a, b in zip(fused[1], eager[1], strict=True)]
    if max([output_diff, *grad_diffs]) > tolerance:
        raise AssertionError(
            f"fused differs from eager at {length} (packed={packed}): output {output_diff:.2e}, "
            f"grads {[f'{diff:.2e}' for diff in grad_diffs]}, tolerance {tolerance:.0e}"
        )
    log(f"output {output_diff:.2e}, grads max {max(grad_diffs):.2e} at length {length}")


def test_final_states_match(activations: torch.dtype, tolerance: float) -> None:
    inputs = _scan_inputs(2 * CHUNK, False, activations)
    arguments = _scan_arguments()
    results = {}
    for flag in ("1", "0"):
        os.environ["HALO_FUSED_SCAN"] = flag
        results[flag] = _run_scan(inputs, arguments, return_final_states=True)
    os.environ.pop("HALO_FUSED_SCAN", None)
    fused, eager = results["1"], results["0"]
    if _relative_diff(fused[0], eager[0]) > tolerance or _relative_diff(fused[2], eager[2]) > tolerance:
        raise AssertionError("a scan returning final states differs from the eager path")


def test_state_recurrence_unit(chunks: int, head_dim: int, state_size: int, tolerance: float) -> None:
    """The state recurrence alone, against the eager segment-sum block it replaces, with an initial
    state that takes a gradient: the default-None scan never exercises the previous state's path."""
    from torch.nn.functional import pad

    batch, heads, chunk = 2, 4, 16
    generator = torch.Generator().manual_seed(5678)
    a_cumsum = torch.randn(batch, heads, chunks, chunk, generator=generator).cuda()
    # The cumsum's last column as a strided view, the shape the scan passes the kernel, made a leaf
    # so the check can ask for its gradient directly. One set of inputs for both sides: autograd.grad
    # returns gradients without accumulating them, so the same leaves serve the fused and eager runs.
    a_last = a_cumsum[:, :, :, -1].detach().requires_grad_(True)
    previous = torch.randn(batch, 1, heads, head_dim, state_size, generator=generator).cuda().requires_grad_(True)
    states = torch.randn(batch, chunks, heads, head_dim, state_size, generator=generator).cuda().requires_grad_(True)

    def eager(a_last, previous, states):
        decay = torch.exp(nemotron_h.nemotron_modeling.segment_sum(pad(a_last, (1, 0)))).transpose(1, 3)
        joined = torch.cat([previous, states], dim=1)
        new_states = torch.einsum("bzch,bzhpn->bchpn", decay, joined)
        return new_states[:, :-1], new_states[:, -1]

    results = {}
    for flag in ("1", "0"):
        os.environ["HALO_FUSED_SCAN"] = flag
        if flag == "1":
            outputs = fused_scan.state_recurrence(a_last, previous, states)
        else:
            outputs = eager(a_last, previous, states)
        grads = torch.autograd.grad(
            [output.float().pow(2).sum() for output in outputs], [previous, states, a_last], allow_unused=True
        )
        results[flag] = (
            [output.detach().clone() for output in outputs],
            [grad.detach().clone() if grad is not None else None for grad in grads],
        )
    os.environ.pop("HALO_FUSED_SCAN", None)
    fused, eager_result = results["1"], results["0"]
    output_diffs = [_relative_diff(a, b) for a, b in zip(fused[0], eager_result[0], strict=True)]
    grad_diffs = [
        _relative_diff(a, b)
        for a, b in zip(fused[1], eager_result[1], strict=True)
        if a is not None and b is not None
    ]
    if max([*output_diffs, *grad_diffs]) > tolerance:
        raise AssertionError(
            f"the state recurrence differs from eager at {chunks} chunks: outputs {[f'{d:.2e}' for d in output_diffs]}, "
            f"grads {[f'{d:.2e}' for d in grad_diffs]}, tolerance {tolerance:.0e}"
        )
    log(f"state recurrence unit at {chunks} chunks: outputs {max(output_diffs):.2e}, grads max {max(grad_diffs):.2e}")


@gpu_test_main(exact_world_size=1)
def run(ctx) -> dict:
    device = torch.device("cuda")
    checks = {}
    apply_nemotron_h_patches()
    record_check(checks, "the_warm_up_compiles_every_binary", lambda: fused_scan.warm_nemotron_scan_kernels(device))
    for length, packed in ((8192, False), (4160, False), (8192, True)):
        record_check(
            checks,
            f"fused_equals_eager[{length}{',packed' if packed else ''}]",
            functools.partial(test_fused_equals_eager, length, packed, torch.float32, _FP32_TOLERANCE),
        )
    record_check(
        checks,
        "fused_equals_eager[bf16]",
        functools.partial(test_fused_equals_eager, 8192, False, torch.bfloat16, _BF16_TOLERANCE),
    )
    record_check(
        checks,
        "final_states_match",
        functools.partial(test_final_states_match, torch.float32, _FP32_TOLERANCE),
    )
    for chunks, head_dim, state_size in ((1, 8, 16), (3, 8, 16), (2, 32, 64)):
        record_check(
            checks,
            f"state_recurrence_unit[{chunks}c]",
            functools.partial(test_state_recurrence_unit, chunks, head_dim, state_size, _FP32_TOLERANCE),
        )
    return {"checks": checks}


if __name__ == "__main__":
    run()
