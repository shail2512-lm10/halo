# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): nemotron-3.5-lightning-sft-ep8
- Best-use tracks: modal, lovable
- Team lead: @shail2512-lm10
- Branch of the public fork that holds the final code: opt

## What changed and why

Halo's chunked scan for Nemotron's hybrid recurrent layers ran as dozens of small ops around einsum calls. Every einsum permute-copied its operands into bmm's operand layout, and a step spent more time in those copies than in the scan's own math.

The scan now runs as eight fused Triton regions in halo/kernels/nemotron_chunk_scan.py. Each region writes its tensors in the exact layout its contraction or consumer reads, and halo/models/families/nemotron_h.py hands them to bmm as plain views, so forward and backward launch no permute or flatten copies. A linear-recurrence kernel replaces the (chunks + 1) squared segment-sum matrix.

The training math is unchanged. The reference kit's checks (finite_loss, batch_digests, order, data, step1_loss, loss_band, loss_mean) pass on every repeat, and a GPU test compares the fused path against the eager one to about 1e-6. The kernels compile and warm at model load, never mid-run.

## Result

The full reference row ran on one 8x B200 node with the kit at 25 steps, seed 42, and 3 interleaved repeats per side after a discarded warm-up each. The geometric mean over the row's 11 points is 8,987.2 tokens per second per GPU on the base and 11,873.4 on this branch. That is a gain of 1.3212, or +32.12%. Peak allocated memory is lower at every multi-batch point, by up to 5.7 GiB. Every point:

- sequence 1k, batch 1: 2,661.4 to 2,874.7
- sequence 1k, largest batch that fits (32): 11,623.0 to 16,502.9
- sequence 2k, batch 1: 5,231.0 to 5,650.8
- sequence 2k, largest batch that fits (20): 11,733.7 to 16,544.7
- sequence 4k, batch 1: 9,133.5 to 11,114.7
- sequence 4k, largest batch that fits (11): 11,628.9 to 16,373.4
- sequence 8k, batch 1: 10,689.8 to 14,496.2
- sequence 8k, largest batch that fits (6): 11,338.2 to 16,114.5
- sequence 16k, batch 1: 10,929.7 to 15,147.6
- sequence 16k, largest batch that fits (3): 10,994.2 to 15,666.4
- sequence 32k, batch 1: 10,518.2 to 14,777.3 (the row caps a 32k micro-batch at one, so this is also its largest batch)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-ep8 --point 8192x1
```

Eight GPUs on one node, B200, about 4 minutes with the model cached; it prints the tokens per second per GPU on the last line. The full row is the same command with `run` in place of `measure`.

## What it builds on

Nothing; all of it is this team's own work on top of Halo at base commit d18283633f241412d888c2d9a3c3858698be38bd.

## Limits

Measured on one 8x B200 node only; no run on H100, H200, B300, RTX 6000 PRO or more than one node. The change touches only Nemotron's recurrent chunk-scan path, and other families keep the eager path. The scan's backward still merges two passes where one would do, and a cumsum fold was left out. Both save about 0.2% of step time together, and re-measuring before the cutoff would have cost more than they save. The row has no 64k or 128k points, so long context is untested.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @shail2512-lm10, 2026-12-03
