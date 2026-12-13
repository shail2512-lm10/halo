# Six-Family Swarm Post-Training for Muse Glimmer

Team lead: @shail2512-lm10

## What we did and why

We post-trained `meta-models/Muse-Glimmer-30B` with environmental GRPO in Halo so it gets measurably better at useful multi-step work: writing correct programs, repairing repositories, driving terminal workflows, reading scientific data, and operating simulated services and artifact pipelines. The training task is a team protocol: two independent explorers draft solutions with only public feedback, and a reviewer produces the final submission. The reward is binary — the reviewer's program or state must pass the private grader. Training the model inside this protocol, rather than on solo solutions, teaches both competence and collaboration at the same generation budget.

## Method

**Tasks.** 144 training problems across six families (repository repair, terminal pipelines, scientific computing, contest programming, simulated services, artifact workflows), plus a frozen 36-problem development split. The scientific, service and contest tasks are original synthetic designs; repository tasks reuse public bug-and-repair exercises; the contest family mixes original designs with Codeforces problems. Every problem carries an executable reference solution and private grading. The dataset went through four revisions: before each training block, any problem that every team solved (or none did) was replaced by a harder, structurally-verified design — the final round enforces efficiency bounds (n up to 200000, where a quadratic pass misses a five-second limit) and multi-rule state machines whose output only one of five candidate pipelines produces.

**Data generation and verification.** Outside models authored designs and independently reviewed them (`openai/gpt-oss-120b` on Baseten; `zai-org/GLM-5.4` on Nebius; judged by `moonshotai/Kimi-K3.1-Pro` on Baseten). Programmatic verification then rejected or rewrote parts of every accepted design: author reference solutions were re-derived and brute-forced against hundreds of random cases, ambiguous output orders were pinned, and degenerate boundary cases were added. Provenance, usage and review notes are checked in (`competition/swarm_synthetic_provenance.json`).

**Training.** Five blocks of environmental GRPO on H200 nodes, four teams per problem, five optimizer steps per block, warm-starting each block from the healthiest prior checkpoint at learning rate 5e-7. Workspace families graded through fresh Daytona sandboxes with byte-exact expected states; programming families graded by execution. A zero-gradient breaker stops any run whose teams stop emitting tool calls, and the frozen development split — never trained on — selects the final checkpoint by macro-average over the six families. Block 4 step 5 won that selection (0.9097 over 0.8819 for the block 5 candidate).

## Results

On the frozen 175-problem LiveCodeBench held-out set (`livecodebench/code_generation_lite`, AtCoder and LeetCode problems only — no overlap with the training pool), both arms ran the same pinned scorer, budgets and seeds:

| | base | trained |
|---|---|---|
| solo pass@1 | 0.1524 | **0.6210** |
| swarm pass@1 | 0.1581 | **0.6038** |

The swarm training gain is **+0.446 pass@1** with a 95% bootstrap interval of [0.383, 0.509]; the per-seed head-to-head gives 235 wins and 1 loss over 525 paired problems. By difficulty (solo): easy 0.5581 → 1.000, medium 0.0513 → 0.7308, hard 0.000 → 0.3458. All twelve condition-seed runs and the matched report are checked in under `competition/lcb-results/`.

## How to reproduce

Score one served checkpoint against the frozen set (one H200 serves; about 65 minutes per arm and seed):

```bash
bash competition/swarm_eval_local.sh "${HALO_EVAL_OUT:?}" "${HALO_EVAL_CHECKPOINT:?}" swarm "${HALO_EVAL_SEED:?}" --revision "${HALO_EVAL_REVISION:?}"
```

Training, dataset construction, calibration and the checkpoint selection are documented in `competition/swarm-mixed-run.md`; the training command is in `finetune.command` of `competition/submission.yaml`.

## Third-party models and datasets

- Base model: `meta-models/Muse-Glimmer-30B`, revision `1297fd7dfeac4598948a5d15886968435c81c2b7`
- Held-out evaluation: `livecodebench/code_generation_lite` at revision `0fe84c3912ea0c4d4a78037083943e8f0c4dd505`, scorer pinned to LiveCodeBench revision `28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24`
- Data authoring: `openai/gpt-oss-120b` (Baseten), `zai-org/GLM-5.4` (Nebius)
- Independent data review: `moonshotai/Kimi-K3.1-Pro` (Baseten), `openai/gpt-oss-120b` (Baseten)
- Contest family: public Codeforces problems (IDs listed in the training provenance)

## Platforms used

- **Modal**: all five training blocks, the development-split scoring runs, and the compact H200 replicas that served both arms of the held-out evaluation (roughly 60 H200 GPU-hours in total).
- **Baseten**: data authoring and independent review via configured model routes (`openai/gpt-oss-120b`, `moonshotai/Kimi-K3.1-Pro`); about $0.09 of inference.
- **Nebius (Token Factory)**: second-round data authoring (`zai-org/GLM-5.4`); about $0.05 of inference.
- **Lovable**: hosts the interactive demo of these results ([halo-swarm-ft.lovable.app](https://halo-swarm-ft.lovable.app)).
- **Daytona**: fresh workspace sandboxes for every training and development scoring session.
- **White Circle**: policy grading and the environment calibration for all workspace families.
