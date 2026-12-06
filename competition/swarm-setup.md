# Swarm setup and evaluation

The six original standard-I/O tasks exercise the data builder, sandbox and reward pipeline. Three supply training prompts and three supply development prompts. They cover data processing, numerical computation and simulation. They are too few to measure learning by family, and they provide no repository editing, terminal or service-use practice.

## Training data and environments

| Capability | Training source and reward | Environment |
|---|---|---|
| Contest programming and standalone scientific code | Use the audited Codeforces pool and independently authored numerical programs. Check submitted programs on hidden cases, with separate inputs for regrading. Add genuine numerical tasks involving tolerances, convergence and boundary conditions as the grader supports them. | Current swarm uses a Python sandbox and binary execution reward. |
| Repository repair and terminal work | Use original starter repositories or unrelated licensed projects. Write independent failing tests and regression checks. For terminal work, use disposable file trees and grade the resulting files or artifacts. | Persistent workspace, native file and shell tools, and hidden workspace checks. [Halo SWE environment](../agent-docs/training-methods/async-grpo/environments/tasks/swe.md) |
| Service workflows | Author workflows over controlled mail, calendar, documents or similar fixtures. Verify state changes, outputs and required side effects. | Resettable simulated services, per-episode permissions, tool-call logging and a final-state grader. |

Add independent task specifications and starter fixtures across difficulty levels. Seeding more test cases for one specification makes its grader stronger. Increasing the number of independently authored specifications teaches a wider range of behaviors. For each training family, measure reference pass rates and how often four base-policy rollouts produce both a pass and a fail. An all-pass or all-fail group has zero relative outcome advantage. Use held-out development tasks and the matched base-versus-trained score to decide how much further to scale. The right size depends on the reward signal, rollout cost and measured transfer.

Start with a development pilot of about 30 distinct tasks per family when enough independent tasks are available. Treat that as a check of grader behavior and reward variation. Reserve separate prompts for checkpoint selection and keep all seven target suites for evaluation.

## Existing setup and remaining dependencies

Run `python -m competition.swarm_setup status --out <run-directory>` from the checkout root. Inside a configured controller, `SWARM_OUT` supplies the run directory. The status command reports credential presence by variable name and lists local artifacts. It can also read a catalog directory supplied with `--catalog-dir`.

- The original coding swarm has pinned data preparation, a reference preflight, a White Circle calibration flow and a fixed-checkpoint pilot. Use a fresh output directory for the [expanded dataset](swarm-grpo-plan.md#original-standard-io-tasks).
- The expanded build requires the seven benchmark catalogs. Keep those in scratch. Use the same revisions and task coverage in the evaluation run, including the benchmark subset if applicable. Keep benchmark solutions, tests, fixtures and trajectories out of training data and tuning inputs. Exclude source repositories and forks for future repository training.
- White Circle calibration needs a key, environment ID and both assigned policy IDs in the ignored root `.env`. Run `python -m competition.swarm_setup policy-config` in the controller. The artifact contains the environment and policy IDs and definitions. The API key stays in the process environment. Review the calibration results before freezing vetoes.
- Modal hosts two vLLM replicas that load immutable exports from `halo-runs`. The team GRPO entry point can prefetch one audited batch during each optimizer update and verifies the published checkpoint on both replicas after the last update. Complete the 30-problem reward-variation pilot before scaling. [Modal configuration](swarm-grpo-plan.md#training-and-serving-on-modal)

In a local Halo image with a scratch mount, export the pinned task catalogs and build the expanded data:

```bash
python -m competition.swarm_benchmark_catalogs --out "$SWARM_OUT/benchmark-catalogs"
python competition/swarm_data.py --output-dir "$SWARM_OUT/data-expanded" \
  --benchmark-catalog-dir "$SWARM_OUT/benchmark-catalogs" --include-authored-tasks
```

Keep the catalogs in local scratch. Transfer the prepared dataset and its provenance to Modal for rollouts.

On December 5, 2026, the audit compared 2,942 existing training prompts, 37 development prompts and the six authored standard-I/O prompts against all seven exported catalogs. It found zero canonical IDs or exact or near statement matches. Both original workspace prompts also passed statement matching. The audit indexes the publicly accessible snapshots, including Gaia2 validation and its mini subset. Hidden leaderboard items and pretraining exposure remain outside its coverage.

The private `halo-runs` Modal Volume contains the original dataset at `/swarm/data`, the rebuilt expanded dataset at `/swarm/data-expanded` and the workspace fixtures at `/swarm/workspace-data`. The expanded build retained 2,945 training rows and 40 development rows. Its file hashes and public/private alignment were verified. The catalog audit counts and checksums are at `/swarm/benchmark-catalog-audit.json`.

A live Modal CPU sandbox accepted an original reference and rejected an incorrect submission. The workspace smoke returned reward 1 on the repaired fixture and 0 on the unchanged fixture.

The private `halo-swarm-vllm` app, expanded data and workspace fixtures are staged in the Modal workspace that owns `huggingface-secret`. Use the same `MODAL_PROFILE` for deployment and for local controller requests so they resolve to the same app and volume.

White Circle calibration returned both policy verdicts on every labeled fixture. Each policy flagged its intended violation, with zero flags on the three clear cases and the ambiguous case. Both policies were reviewed and frozen for the pilot. The frozen configuration and review live in scratch under `calibration/`.

The first pilot's reference screen covers the first 48 Codeforces rows in the expanded dataset's rating-band order and the three authored training rows. Of those 51 references, 43 passed the public and private checks, including all three authored references. The private Volume holds the subset under `/swarm/data-pilot-screen` and the report at `/swarm/reference-pilot-screen/preflight.json`. The pilot can select its 30 problems from these verified candidates. A training run on the expanded pool still needs its own reference preflight.

On December 5, both replicas served the pinned Glimmer base. Replica 0 completed a live three-role episode on the original shipment reconciliation task. All three roles returned aligned sampled token IDs and log probabilities, with 4,893 sampled tokens total. The committed program passed private grading and White Circle returned clear verdicts for all three roles, giving a team reward of 1. Generation and draft feedback took about 44 seconds, excluding cold start and final grading. Replica 1 passed a separate 64-token serving check with aligned sampled IDs and log probabilities. The 30-problem reward-variation pilot is pending.

The workspace smoke fixtures use a separate Halo environment. Run `python -m competition.swarm_workspace build-data --output-dir "$SWARM_OUT/workspace-data"` to write a training and a development row. To register the environment in Halo, use `torchrun --module competition.swarm_workspace train <config.yaml>` with `environment_type: swarm_workspace`, `context_fields: [workspace_task_id]`, and the generated training JSONL. The config needs an isolated sandbox and a Halo-compatible native rollout and weight-sync server. The current Modal RPC gateway serves evaluation requests.

## Online checkpoint handoff smoke

The Modal smoke uses a small, randomly initialized Glimmer model with the released tokenizer. Each round samples four one-token answers from the current checkpoint, requires mixed outcomes, and uses Halo's group advantages and the sampled behavior log probabilities for an optimizer step on the language-model head. The trainer publishes an immutable checkpoint to the Volume. Two independent vLLM starts must load that directory, agree on the probe distribution and increase the rewarded action's log probability before the next round.

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/swarm_online_smoke.py::main
```

Run it from the same Modal profile as `halo-runs` and `huggingface-secret`. It uses one B200 at a time. The trainer and vLLM run in separate Modal Sandboxes, each of which shuts down before the next starts. Inside each rollout Sandbox, the vLLM processes start sequentially. The production 30B multi-role GRPO trainer, concurrent replicas, and native NCCL synchronization require their own tests.

The December 5 run passed both handoffs. The rewarded answer's probability rose from 50.18% to 52.02% after the first update and to 54.14% after the second. Both vLLM starts agreed at each checkpoint. The trainer's second step loaded the same weight digest that the first step published. [Modal run](https://modal.com/apps/shail251298/main/ap-9W9tyOGcALBiO3cmtbYldq)

## Live weight transfer test

Run Halo's weight-transfer test on the cached 30B Glimmer release with two trainer ranks and one vLLM worker on three B200s. The test checks that an unchanged push preserves the served distribution, a real optimizer step changes it, and the updated server agrees with the trainer. The sandbox binds the API and NCCL rendezvous to loopback.

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run -m competition.swarm_nccl_smoke
```

Pass `--probe-image` to check the separate trainer and server Python environments without allocating GPUs. The launcher places kernel caches on writable sandbox storage and fixes the NCCL rendezvous port below Modal's ephemeral range. The test uses Halo's cross-entropy optimizer step.

The December 5 run passed all ten checks. Each push transferred 1,436 tensors. Pushing unchanged weights and restoring the base both reproduced all 2,025 served log probabilities exactly. After the optimizer step, the mean gap between the updated trainer and vLLM fell from 0.81653 nats with the old weights to 0.00388 nats with the new weights. [Modal run](https://modal.com/apps/shail251298/main/ap-Y8nx99ek0qwfZIXzfJQMMh)

vLLM logged a port-inspection error during shutdown after the checks passed. The Modal run exited successfully and released the GPU sandbox.

## Team GRPO on Modal

The training entry point reads one to four reference-checked training problems and collects four teams per problem. It trains on the exact sampled token IDs, using one advantage for all three roles on a team. It divides each team's loss by that team's sampled token count and averages over teams. A batch with only tied groups stops before an optimizer step.

This launcher runs async online GRPO with one batch of prefetch. While the optimizer updates the current policy, two vLLM replicas collect and audit the next batch from the current weights. The next update accepts that batch only if its behavior revision is the trainer checkpoint's immediate parent. The clipped per-token policy ratio uses the sampled behavior log probabilities. A prefetched batch with tied rewards triggers a fresh batch from the new checkpoint. The last serving check samples from the final published checkpoint. Use `--prefetch-depth 0` for a serial run.

Deploy the private rollout app and export `WHITECIRCLE_API_KEY` from the existing ignored `.env`. Use a unique run ID and preserve the rollout settings when resuming it. The launcher reads `data-pilot-screen` and its matching reference report by default. `--mixed-reward-retries 2` allows up to two fresh batches from the same checkpoint after a tied training round. Each retry uses new seeds and its own round directory. To start a new run with different rollout settings, use a new run ID and pass the published checkpoint name to `--start-checkpoint`. The trainer restores that checkpoint's optimizer shards before updating the policy.

```bash
modal deploy competition/swarm_modal.py
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run -m competition.swarm_training_modal \
  --run-id team-async-smoke --steps 2 \
  --problems authored:reconcile-shipments,authored:service-desks \
  --calibration-file "$SWARM_OUT/calibration/frozen.json"
```

Each rollout replica uses one H200 by default. The Hopper profile serves text with a 16,384-token context, up to four sequences, and a 4,096-token scheduler budget. Use `--rollout-gpu 'H100!'` to require an H100 for a controlled comparison. A serial run can use `--rollout-gpu ''` for the original two-B200 profile per replica. A completed round records its sampled tokens and integrity verdicts under `/swarm/training/<run-id>/`. The update record identifies the behavior revision and lag. [Modal GPU selection](https://modal.com/docs/guide/gpu)

The trainer defaults to four B200s with FSDP2 and requests 192 GiB of host RAM to restore the optimizer shards. `--trainer-gpu H200` selects the Hopper image and four H200 ranks. The measured model and optimizer sizes put resident weights, gradients and optimizer state at roughly 60–72 GiB per rank with four-way sharding. That estimate leaves room on H200 for activations, parameter gathers and logits. The peak for long roles still needs to be measured. At Modal's current GPU rates, the four-H200 trainer is cheaper if its GPU runtime is less than 1.50 times the four-B200 trainer's. [Halo's Glimmer support](../agent-docs/models/muse-glimmer.md#parallelism), [NVIDIA memory specifications](https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/components), [Modal GPU rates](https://modal.com/pricing)

On December 6, each profile served `swarm-train-team-smoke-02-1` for two serial requests with 60 and 9,860 input tokens. Each request generated 512 tokens with aligned sampled IDs and log probabilities. The Hopper profiles loaded 52.07 GiB of model weights each in text-only mode. vLLM reserved 17.79 GiB for KV cache on the H100, 73.55 GiB on the H200 and 128.77 GiB per B200. The full B200 profile loaded 29.44 GiB of model weights per GPU. [H100 run](https://modal.com/apps/shail251298/main/ap-32UB4Q7AzflfYUwwudDJ1p), [H200 run](https://modal.com/apps/shail251298/main/ap-TgKDfwzvnZj8zHQAnwirgd), [B200 run](https://modal.com/apps/shail251298/main/ap-EONLUXs2duSitjGxC2Qo0a)

| Rollout profile | Short request | Long request | GPU cost per million sampled tokens |
|---|---:|---:|---:|
| One H100 | 46.06 tokens/s | 43.28 tokens/s | $26.72 |
| One H200 | 61.93 tokens/s | 56.92 tokens/s | $23.38 |
| Two B200s | 120.36 tokens/s | 113.88 tokens/s | $35.56 |

Times cover prefill and generation after startup. The cost estimate uses the two observed request times and Modal's GPU rates. It excludes startup, idle time, CPU, memory and grading. [Modal pricing](https://modal.com/pricing)

On December 6, the first batch scored 16 teams over 118,562 sampled tokens. All four teams passed the authored shipment task and all teams failed each of the three contest tasks. The zero mixed groups stopped the run before allocating trainer GPUs. The smaller optimizer smoke uses the shipment task and a 2,275-token reviewer budget. The four successful reviewers in the first batch had used between 1,956 and 2,385 tokens. [First Modal run](https://modal.com/apps/shail251298/main/ap-7XVqyFJRYTKtbArYcPbNBk)

The smaller run's first group scored 1, 0, 1 and 0 across 20,068 sampled tokens. The update's gradient norm was 5.0 before clipping and the mean sampled log probability gap was 0.01315 nats. Halo saved the updated weights and all four optimizer shards as `swarm-train-team-smoke-02-1`. Both vLLM replicas served that checkpoint for the next group of four teams. All four reviewers hit the 2,275-token cap before committing a solution, so the 19,314-token batch had four zero rewards and triggered the tied-group guard. [Smaller Modal run](https://modal.com/apps/shail251298/main/ap-nCllukjoPbxjyvz7FVuaWD)

Two retries at the 2,275-token cap scored four zero rewards each, over 20,233 and 18,967 sampled tokens. Halo kept the first published checkpoint. [Retry run](https://modal.com/apps/shail251298/main/ap-S3ZBAtK0M4dRvZZK1JhQyz)

The restart used the first checkpoint, a 2,800-token reviewer budget and two original training tasks. The first eight teams earned zero across 46,397 sampled tokens. In the retry, the shipment group still earned zero, and the service-desk group scored 0, 1, 1 and 1. The retry used 45,229 sampled tokens. [Restart run](https://modal.com/apps/shail251298/main/ap-ZFiw4EihQX10cYAvNACjJp)

The second trainer's first attempt exited after loading the first update's model. Its four optimizer shards total about 104 GiB and are read on the host before Halo applies the state. The first resume requested 96 GiB of host RAM. The workspace spend limit delayed the next attempt. With 192 GiB reserved, Halo restored the optimizer shards and published `swarm-train-team-resume-smoke-1`. The gradient norm was 2.140625 before clipping and the mean sampled log probability gap was 0.01282 nats. The command below reuses the two recorded batches. [Completed update](https://modal.com/apps/shail251298/main/ap-NVHIQdXoJxTqVpsbmLH3D7)

Both B200 replicas loaded the second checkpoint and finished the four-team handoff check with 16,750 sampled tokens. The compact deployment also loaded the second checkpoint on one H100 and captured all 128 sampled token IDs and log probabilities for a live request. [Two-replica handoff](https://modal.com/apps/shail251298/main/ap-NVHIQdXoJxTqVpsbmLH3D7), [Compact checkpoint check](https://modal.com/apps/shail251298/main/ap-5AvOqPDD6hAq5FRAUTqgkp)

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run -m competition.swarm_training_modal \
  --run-id team-resume-smoke --start-checkpoint swarm-train-team-smoke-02-1 \
  --steps 1 --problems authored:reconcile-shipments,authored:service-desks \
  --prefetch-depth 0 --rollout-gpu '' \
  --seed 110 --reviewer-tokens 2800 --mixed-reward-retries 1 \
  --calibration-file "$SWARM_OUT/calibration/frozen.json"
```

## Evaluation routes

Freeze one task revision, one harness version, one tool configuration and one budget per suite before comparing the base and trained checkpoints. Use a development run to debug the harness. Record the exact task IDs, judge settings, metrics, latency and cost. A subset score needs its task coverage reported alongside it.

For a trusted harness client running on the same controller, open a non-streaming OpenAI-compatible endpoint for a single replica:

```bash
python -m competition.swarm_eval_gateway \
  --checkpoint meta-models/Muse-Glimmer-30B \
  --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 --port 8765
```

Point that client at `http://127.0.0.1:8765/v1` with the same checkpoint name. For an exported checkpoint, use the immutable directory name as both arguments. Use a harness-native adapter when a client requires streaming or runs outside the controller's network namespace.

| Suite | Scoring route |
|---|---|
| SWE-bench Verified | Use the pinned Verified test split. Generate patches through the chosen agent and grade them using the official SWE-bench image-based evaluator. [SWE-bench evaluator](https://github.com/SWE-bench/SWE-bench/blob/main/docs/guides/evaluation.md) |
| SWE-bench Pro | Use the public V2 test split and V2 pristine patch replay workflow. [SWE-bench Pro V2](https://github.com/scaleapi/SWE-bench_Pro-os/tree/main/v2) |
| Terminal-Bench 2.1 | Use the pinned Harbor registry dataset and its task verifiers. [Terminal-Bench 2.1 on Harbor](https://hub.harborframework.com/orgs/terminal-bench/datasets/terminal-bench-2-1/6) |
| LiveCodeBench Pro | Use the official C++ judge and the pinned problem and test releases. Request access to the prompt dataset on Hugging Face. [LiveCodeBench Pro runner](https://github.com/GavinZhengOI/LiveCodeBench-Pro) · [Prompt dataset](https://huggingface.co/datasets/QAQAQAQAQ/LiveCodeBench-Pro) |
| SciCode | Freeze the scientific background setting and use the official test split and scorer in disposable execution environments. [SciCode Inspect evaluator](https://github.com/scicode-bench/SciCode/tree/main/eval/inspect_ai) |
| Gaia2 | Use Meta ARE with the same scenario split and judge for both checkpoints. Name the public validation suite or the leaderboard test suite in the score report. [Gaia2 evaluation](https://github.com/facebookresearch/meta-agents-research-environments/blob/main/docs/user_guide/gaia2_evaluation.rst) |
| WildClawBench | Use the official runtime and judge or the official Harbor packaging. Record the agent, tool permissions and input modalities. [WildClawBench](https://github.com/internlm/WildClawBench) |
