"""Times Halo's Mamba-2 chunk scan at the Nemotron 3.5 Lightning release's widths: base against head.

An engineering gauge, not a judged number: the reference row times the whole training step, this times
``_document_chunk_scan`` alone, where the scan changes live. The scan is rank-local compute, so one GPU
represents it. The widths are the release's own config.json, pinned verbatim in
tests/common/nemotron_h_lightning_config.json: 64 heads x 64 head dim, state 128, 8 groups, chunk 128.

One line per shape, median seconds over the timed runs after the warm-up, with the peak memory the scan
allocated:

    [scan-bench] single 8192: median 0.812 s/run, peak 5.2 GiB
    [scan-bench] packed 8192: median 0.834 s/run, peak 5.4 GiB

`python scan_bench.py compiled` runs the same shapes under torch.compile, which fuses the elementwise
chains the plain path runs one kernel at a time: the ceiling a hand-written kernel could reach.
"""

import os
import statistics
import sys
import time

import torch
from torch.nn.functional import pad

from halo.models.families import nemotron_h

try:
    # The base tree Halo runs against has no fused module; the bench still times it, eagerly.
    from halo.kernels import nemotron_chunk_scan as fused_scan
except ImportError:
    fused_scan = None

HEADS, HEAD_DIM, STATE, GROUPS, CHUNK = 64, 64, 128, 8, 128
LENGTHS = (1024, 2048, 4096, 8192, 16384, 32768)
DOCUMENTS_PER_ROW = 8  # packed rows: equal documents, so every shape divides cleanly
WARMUP, TIMED = 3, 10
SEED = 1234


def _inputs(length: int, packed: bool) -> dict:
    generator = torch.Generator().manual_seed(SEED + length)
    inputs = {
        "hidden_states": torch.randn(1, length, HEADS, HEAD_DIM, generator=generator),
        "dt": torch.randn(1, length, HEADS, generator=generator) - 3.0,
        "B": torch.randn(1, length, GROUPS, STATE, generator=generator),
        "C": torch.randn(1, length, GROUPS, STATE, generator=generator),
    }
    if packed:
        per_document = length // DOCUMENTS_PER_ROW
        inputs["seq_idx"] = (
            torch.cat([torch.full((per_document,), index) for index in range(DOCUMENTS_PER_ROW)])
            .int()
            .unsqueeze(0)
        )
    return {key: value.cuda() for key, value in inputs.items()}


def _grad_tensors(inputs: dict) -> list[torch.Tensor]:
    """Only the float inputs take gradients; seq_idx is indices."""
    for value in inputs.values():
        if value.is_floating_point():
            value.requires_grad_(True)
    return [value for value in inputs.values() if value.requires_grad]


def _arguments() -> dict:
    return {
        "A": -0.1 * torch.arange(1, HEADS + 1, dtype=torch.float32).cuda(),
        "chunk_size": CHUNK,
        "D": torch.linspace(0.5, 1.5, HEADS).cuda(),
        "dt_bias": torch.linspace(-1.0, 1.0, HEADS).cuda(),
        "initial_states": None,
        "dt_softplus": True,
        "dt_limit": (0.0, float("inf")),
        "return_final_states": False,
    }


def _time_shape(length: int, packed: bool) -> tuple[float, float]:
    """Median seconds per forward+backward, and the scan's peak allocated memory."""
    arguments = _arguments()
    inputs = _inputs(length, packed)
    tensors = _grad_tensors(inputs)
    for _ in range(WARMUP):
        output = nemotron_h._document_chunk_scan(**inputs, **arguments)
        torch.autograd.grad(output.float().pow(2).sum(), tensors)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    runs = []
    for _ in range(TIMED):
        torch.cuda.synchronize()
        start = time.perf_counter()
        output = nemotron_h._document_chunk_scan(**inputs, **arguments)
        torch.autograd.grad(output.float().pow(2).sum(), tensors)
        torch.cuda.synchronize()
        runs.append(time.perf_counter() - start)
    return statistics.median(runs), torch.cuda.max_memory_allocated() / 2**30


def _check_shape(length: int, packed: bool) -> None:
    """The fused regions against the eager reference on the same tree: output and input grads. On the
    base tree the flag selects nothing, so the two runs agree bit for bit; a diff there means noise."""
    arguments = _arguments()
    inputs = _inputs(length, packed)
    tensors = _grad_tensors(inputs)
    outputs, all_grads = [], []
    for flag in ("1", "0"):
        os.environ["HALO_FUSED_SCAN"] = flag
        output = nemotron_h._document_chunk_scan(**inputs, **arguments)
        all_grads.append(torch.autograd.grad(output.float().pow(2).sum(), tensors))
        outputs.append(output.detach().clone())
    os.environ.pop("HALO_FUSED_SCAN", None)
    fused, eager = outputs
    output_scale = max(eager.abs().max().item(), 1.0)
    grad_diffs = [
        (a - b).abs().max().item() / max(b.abs().max().item(), 1.0)
        for a, b in zip(all_grads[0], all_grads[1], strict=True)
    ]
    grad_names = [name for name, value in inputs.items() if value.requires_grad]
    per_input = ", ".join(f"{name} {diff:.2e}" for name, diff in zip(grad_names, grad_diffs, strict=True))
    print(  # noqa: T201
        f"[scan-bench] {'packed' if packed else 'single'} {length} check: output max abs "
        f"{(fused - eager).abs().max().item():.2e} ({(fused - eager).abs().max().item() / output_scale:.2e} rel), "
        f"grads rel [{per_input}]"
    )


def _debug_x_residual() -> None:
    """The x/residual Function alone: forward values, and its gradient split into the two terms
    the kernel computes (2x·dt from the x path, 2·residual·D from the residual path), against the
    eager reference, for a shape that divides the chunk and one that pads."""
    batch, heads, head_dim, chunk = 1, 8, 16, 32
    generator = torch.Generator().manual_seed(7)
    for valid_rows in (96, 100):
        hidden = torch.randn(batch, valid_rows, heads, head_dim, generator=generator).cuda()
        dt_proc = torch.rand(batch, valid_rows, heads, generator=generator).cuda()
        d = torch.randn(heads, generator=generator).cuda()
        hidden = hidden.requires_grad_(True)
        x, residual = fused_scan.x_residual(hidden, dt_proc, d, chunk)
        # x is head-major chunked; the rows view puts the position axis back where the eager
        # reference builds it.
        x_flat = x.permute(0, 1, 3, 2, 4).reshape(batch, -1, heads, head_dim)
        grad = torch.autograd.grad(x.float().pow(2).sum() + residual.float().pow(2).sum(), hidden)[0]

        hidden_eager = hidden.detach().clone().requires_grad_(True)
        padded_rows, _ = fused_scan.chunk_pad(valid_rows, chunk)

        def pad_to(t, padded_rows=padded_rows, valid_rows=valid_rows):
            return torch.cat([t, torch.zeros(batch, padded_rows - valid_rows, *t.shape[2:], device=t.device)], 1)

        x_eager = pad_to(hidden_eager * dt_proc[..., None])
        residual_eager = d[..., None] * pad_to(hidden_eager)
        grad_eager = torch.autograd.grad(x_eager.pow(2).sum() + residual_eager.pow(2).sum(), hidden_eager)[0]
        term_x = 2 * x_flat[:, :valid_rows].detach() * dt_proc[..., None]
        term_res = 2 * residual[:, :valid_rows].detach() * d[..., None]
        print(f"[scan-bench] unit {valid_rows}: x fwd {(x_flat - x_eager).abs().max().item():.2e}, residual fwd {(residual - residual_eager).abs().max().item():.2e}")  # noqa: T201
        kernel_diff = (grad - (term_x + term_res)).abs().max().item()
        print(f"[scan-bench] unit {valid_rows}: grad vs analytic terms {kernel_diff:.2e}, term_x max {term_x.abs().max().item():.3e}, term_res max {term_res.abs().max().item():.3e}")  # noqa: T201
        print(f"[scan-bench] unit {valid_rows}: grad vs eager {(grad - grad_eager).abs().max().item():.2e} ({(grad - grad_eager).abs().max().item() / max(grad_eager.abs().max().item(), 1.0):.2e} rel)")  # noqa: T201


def _debug_scan_grads() -> None:
    """The scan's hidden-states gradient, fused against eager, with the two product terms split."""
    arguments = _arguments()
    inputs = _inputs(1024, False)
    tensors = _grad_tensors(inputs)
    grads = {}
    outputs = {}
    for flag in ("1", "0"):
        os.environ["HALO_FUSED_SCAN"] = flag
        output = nemotron_h._document_chunk_scan(**inputs, **arguments)
        grads[flag] = torch.autograd.grad(output.float().pow(2).sum(), tensors)[0].detach().clone()
        outputs[flag] = output.detach().clone()
    os.environ.pop("HALO_FUSED_SCAN", None)
    fused, eager = grads["1"], grads["0"]
    print(f"[scan-bench] hidden grad: fused max abs {fused.abs().max().item():.4e}, eager max abs {eager.abs().max().item():.4e}")  # noqa: T201
    where = (fused - eager).abs().argmax().item()
    print(f"[scan-bench] worst element {where}: fused {fused.flatten()[where].item():.4e}, eager {eager.flatten()[where].item():.4e}")  # noqa: T201
    ratio = (fused.flatten()[where] / eager.flatten()[where]).item()
    print(f"[scan-bench] fused/eager at worst element: {ratio:.4f}")  # noqa: T201


def _debug_state_block() -> None:
    """The inter-chunk state recurrence, timed alone: the last unfused block of the scan. Forward and
    backward of pad, segment_sum, exp, transpose and the einsum over all chunk pairs, on synthesized
    cumsums and states of the scan's own shapes, against the whole fused scan at the same shape."""
    generator = torch.Generator().manual_seed(SEED)
    for length in (8192, 16384, 32768):
        chunks = length // CHUNK
        a_cumsum = torch.randn(1, HEADS, chunks, CHUNK, generator=generator).cuda().requires_grad_(True)
        states = torch.randn(1, chunks, HEADS, HEAD_DIM, STATE, generator=generator).cuda().requires_grad_(True)

        def block(block_a, block_states):
            decay = torch.exp(nemotron_h.nemotron_modeling.segment_sum(pad(block_a[:, :, :, -1], (1, 0)))).transpose(1, 3)
            joined = torch.cat([torch.zeros_like(block_states[:, :1]), block_states], dim=1)
            new_states = torch.einsum("bzch,bzhpn->bchpn", decay, joined)
            return new_states[:, :-1], new_states[:, -1]

        def run_block(run_a, run_states):
            new_states, final = block(run_a, run_states)
            torch.autograd.grad(new_states.float().pow(2).sum() + final.float().pow(2).sum(), (run_a, run_states))

        for _ in range(WARMUP):
            run_block(a_cumsum, states)
        torch.cuda.synchronize()
        runs = []
        for _ in range(TIMED):
            torch.cuda.synchronize()
            start = time.perf_counter()
            run_block(a_cumsum, states)
            torch.cuda.synchronize()
            runs.append(time.perf_counter() - start)
        block_time = statistics.median(runs)
        os.environ["HALO_FUSED_SCAN"] = "1"
        scan_time, _ = _time_shape(length, False)
        os.environ.pop("HALO_FUSED_SCAN", None)
        print(  # noqa: T201
            f"[scan-bench] state block {length}: fwd+bwd {block_time:.4f} s, whole scan {scan_time:.4f} s, "
            f"share {block_time / scan_time:.0%}"
        )


def _debug_profile() -> None:
    """The fused scan's op breakdown under the torch profiler: what each remaining kernel family
    costs at a mid and a long shape, so a next region targets the fattest eager leftover, not a guess.
    Shapes are recorded, so a copy row names the tensor it moves. CPU ops without stacks."""
    from torch.profiler import ProfilerActivity, profile

    arguments = _arguments()
    for length in (8192, 32768):
        inputs = _inputs(length, False)
        tensors = _grad_tensors(inputs)
        for _ in range(WARMUP):
            output = nemotron_h._document_chunk_scan(**inputs, **arguments)
            torch.autograd.grad(output.float().pow(2).sum(), tensors)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
            for _ in range(TIMED):
                output = nemotron_h._document_chunk_scan(**inputs, **arguments)
                torch.autograd.grad(output.float().pow(2).sum(), tensors)
            torch.cuda.synchronize()
        table = prof.key_averages(group_by_input_shape=True).table(
            sort_by="self_cuda_time_total", row_limit=30, max_name_column_width=70
        )
        for row in table.splitlines():
            if "aten::" in row or "void " in row or "triton" in row or "_" in row or "Self CUDA" in row:
                print(f"[scan-bench] profile {length}: {row.strip()}")  # noqa: T201


def main() -> None:
    # Warm the fused regions' binaries the way a run does: the bench never passes through a mixer
    # forward, where the warm-up latches, so it compiles here instead. The base tree has no fused
    # regions to warm.
    if fused_scan is not None:
        fused_scan.warm_nemotron_scan_kernels(torch.device("cuda"))
    # `compiled` / `compiled-dynamic` run the same scan under torch.compile: Inductor fuses the elementwise
    # chains into Triton kernels, the ceiling a hand-written kernel could reach, without touching halo/.
    # The dynamic form is the one production would run: a packed row's document batches vary in shape.
    if len(sys.argv) > 1 and sys.argv[1] == "debug":
        _debug_x_residual()
        _debug_scan_grads()
        _debug_state_block()
        _debug_profile()
        return
    if len(sys.argv) > 1 and sys.argv[1] == "profile":
        _debug_profile()
        return
    if len(sys.argv) > 1 and sys.argv[1].startswith("compiled"):
        dynamic = sys.argv[1] == "compiled-dynamic"
        nemotron_h._grouped_chunk_scan = torch.compile(nemotron_h._grouped_chunk_scan, dynamic=dynamic)
    print(f"[scan-bench] device: {torch.cuda.get_device_name(0)}")  # noqa: T201
    for length in LENGTHS:
        for packed in (False, True):
            _check_shape(length, packed)
            median, peak = _time_shape(length, packed)
            print(  # noqa: T201
                f"[scan-bench] {'packed' if packed else 'single'} {length}: median {median:.3f} s/run, peak {peak:.1f} GiB"
            )


if __name__ == "__main__":
    main()
