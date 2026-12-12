# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @shail2512-lm10
- Branch of the public fork that holds the final code: work

## What changed and why

The experiment post-trains Muse Glimmer across repository repair, terminal workflows, scientific coding, contest programming, simulated services, and artifact workflows. Each team has independent explorers and a reviewer. The task reward comes from the final program or state the reviewer submits. The training data is 144 verified problems: original synthetic designs authored through configured outside models and checked by an independent judge, Codeforces problems for the contest family, and byte-exact reference solutions verified by execution before every training block. Five blocks of environmental GRPO ran on H200 nodes; the frozen development split selected block 4 step 5 as the final checkpoint.

## Result

On the frozen 175-problem LiveCodeBench held-out set (AtCoder and LeetCode only, no overlap with the training pool), the base model scores 0.1581 pass@1 in the swarm workflow and the trained model 0.6038, measured at three seeds each with identical harness, budgets and grading. The swarm training gain is 0.446 with a 95 percent bootstrap interval of [0.383, 0.509], and the per-seed head-to-head comparisons give 235 wins and 1 loss over 525 paired problems. By difficulty (solo), the trained model reaches 1.0 on easy, 0.7308 on medium and 0.3458 on hard, against 0.5581, 0.0513 and 0.0 for the base model.

## How to reproduce

```bash
bash competition/swarm_eval_local.sh "${HALO_EVAL_OUT:?}" "${HALO_EVAL_CHECKPOINT:?}" swarm "${HALO_EVAL_SEED:?}" --revision "${HALO_EVAL_REVISION:?}"
```

One H200 serves the checkpoint; one scoring pass takes about 65 minutes. The command in `run.command` of submission.yaml is the same line.

See the [private run commands](swarm-mixed-run.md) for data preparation, calibration, and the native pilot.

The LiveCodeBench scorer uses the pinned release and a local Halo vLLM server on a Linux evaluation host. Set the output directory, served checkpoint, checkpoint revision, and seed for each comparison.

```bash
bash competition/swarm_eval_local.sh "${HALO_EVAL_OUT:?}" "${HALO_EVAL_CHECKPOINT:?}" swarm \
  "${HALO_EVAL_SEED:?}" --revision "${HALO_EVAL_REVISION:?}"
```

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

Supplemental scores use a frozen subset of each suite. Gaia2 and WildClawBench require separate official runtime and endpoint checks.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @shail2512-lm10, 2026-12-03
