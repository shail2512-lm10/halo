# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: <!-- @github-handle -->
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

The experiment post-trains Muse Glimmer across repository repair, terminal workflows, scientific coding, contest programming, simulated services, and artifact workflows. Each team has independent explorers and a reviewer. The task reward comes from the final program or state the reviewer submits. The held-out comparison uses the same generation budget for the team and the solo solver.

## Result

All 144 training and 36 development references passed the isolated grader. The base-model pilot fell short of the mixed-reward threshold. Full training and held-out comparisons are pending.

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

See the [private run commands](swarm-mixed-run.md) for data preparation, calibration, and the native pilot.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

Supplemental scores use a frozen subset of each suite. Gaia2 and WildClawBench require separate official runtime and endpoint checks.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @shail2512-lm10, 2026-12-03
