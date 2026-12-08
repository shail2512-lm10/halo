# Six-family Glimmer run

The run starts at `meta-models/Muse-Glimmer-30B` revision `1297fd7dfeac4598948a5d15886968435c81c2b7`. Four H200s train and two serve vLLM on the same node. Each problem produces four teams. Each team has two independent explorers and a reviewer, whose submission alone earns the execution or state reward. The scorer removes a whole group when a required verdict is missing.

## Current run constraints

Use Glimmer for the approved Halo training run and final evaluation. Training requires participant approval. The proposal below replaces the standalone pilot with one block of actual training and a review of the measured rewards before any further allocation.

The training reward is one when the reviewer's output passes the private grader and all three roles clear the White Circle policies. The CPU grader creates a fresh private Daytona sandbox for each workspace session. Baseten GPT-OSS 120B proposed six synthetic task designs and reviewed them in separate conversations. The latest two exercises cover priority scheduling with capacity changes and inventory reconciliation across revised batches. The checked-in references resolve the ordering rules and compute the expected output independently. Two additional workspace tasks were authored locally. The development split stayed byte-identical. [Synthetic task provenance](swarm_synthetic_provenance.json)

## Prepare the private inputs

Run the data and reference commands in a local Halo container with the pinned Daytona SDK from `swarm_halo.Dockerfile` on the Python path. Set `DAYTONA_API_KEY` on the controller. Use a scratch directory accessible from the Modal controller. The dataset builder screens original task statements and Codeforces IDs against the primary LiveCodeBench release and the seven supplemental catalogs. The reference checker uses the private rubrics outside the role workspaces.

```bash
python -m competition.swarm_mixed_data \
  --contest-data "$SWARM_OUT/data-pilot-screen" \
  --contest-preflight "$SWARM_OUT/reference-pilot-screen/preflight.json" \
  --catalogs "$SWARM_OUT/benchmark-catalogs" --primary-release "$LCB_RELEASE" \
  --output "$SWARM_OUT/data-synthetic-v2"
python -m competition.swarm_reference preflight --data "$SWARM_OUT/data-synthetic-v2" \
  --out "$SWARM_OUT/reference-synthetic-v2" --backend daytona --workers 4
python -m competition.swarm_reference preflight --data "$SWARM_OUT/data-synthetic-v2" \
  --out "$SWARM_OUT/reference-synthetic-v2-dev" --backend daytona --workers 4 --split valid
```

The mixed data holds 24 training and six development tasks per family. Twelve of the contest training tasks come from the verified Codeforces pool. Keep the public prompts and private grading records in separate files. Put the dataset and reference report at `/swarm/data-synthetic-v2` and `/swarm/reference-synthetic-v2/preflight.json` on the private `halo-runs` volume.

`python -m competition.swarm_policy_provision --out <policy-config.json>` checks the policy names in the configured White Circle project. `--apply` attaches the three additional policies to a condition scoped to the private environment. Run `competition.swarm_calibration` with the resulting config and review the fixture verdicts before freezing it. The config contains environment and policy IDs and definitions. The API key comes from the process environment.

## Previous pilot

The earlier Glimmer pilot measured six tasks per family. It restored saved workspace groups after a tool-scope repair and finished three additional repository groups within the original time cap. [Recovered pilot](https://modal.com/apps/shail251298/main/ap-SVfkes3Bjwq7HuK3T73Wh5)

| Family | Initial mixed groups | Retest mixed groups |
|---|---:|---:|
| Repository repair | 1 of 6 | 0 of 3 |
| Terminal workflows | 5 of 6 | |
| Scientific coding | 2 of 6 | |
| Contest programming | 1 of 6 | |
| Simulated service workflows | 0 of 6 | |
| Artifact workflows | 1 of 6 | |

All 24 service teams failed private grading. Every role cleared policy checks in 20 of those teams. Artifact teams passed private grading in 23 of 24 cases. These results describe the previous data. They do not establish the reward distribution on the six replacements.

## Proposed first training block

[The initial mixture](swarm_initial_training.json) covers 20 distinct problems in five optimizer steps. It gives the two additional groups to terminal workflows and scientific coding, which had the highest measured mixed groups per minute in the previous pilot. The two harder synthetic tasks run in the first block. The full pool contains 144 training tasks. Progress reports in `swarm-exposure-rank-*.jsonl` record each group's eligible teams, binary rewards, and whether the four teams had mixed rewards. The trainer saves after the first update and the fifth. Review checkpoint completion, gradient norms, and reward coverage before approving any further allocation.

The first block reserves up to three hours in `shail251298/main`, including 30 minutes for finalization. At Modal list rates the six H200s, requested CPU and RAM cost about $97 over three hours, before storage. The cutoff persists across resumes of the same run ID. Hugging Face Jobs and NVIDIA credits are available for evaluation or other jobs once their execution and checkpoint access are verified. [Modal pricing](https://modal.com/pricing) · [Hugging Face Jobs pricing](https://huggingface.co/docs/hub/en/jobs-pricing)

After the participant approves the block, load the White Circle and Daytona keys from the ignored environment file and point `FROZEN_CALIBRATION` at the reviewed private calibration. Derive `MIXED_TRAINING_IDS` from all `problem_id` values in the revised `train.jsonl` in file order. Use a fresh run ID for the first launch and the same run ID with `--resume` for recovery within the original cap.

```bash
MODAL_PROFILE=shail251298 MODAL_ENVIRONMENT=main MODAL_IMAGE_BUILDER_VERSION=2025.06 \
  modal run -m competition.swarm_halo_modal::main \
  --run-id "$TRAIN_RUN" --problems "$MIXED_TRAINING_IDS" \
  --calibration-file "$FROZEN_CALIBRATION" --mixture-file competition/swarm_initial_training.json \
  --data /mnt/halo/swarm/data-synthetic-v2 --preflight /mnt/halo/swarm/reference-synthetic-v2/preflight.json
```

## Checkpoint selection and final evaluation

At final evaluation, compare eligible checkpoints on the same six-family development split before scoring the held-out data. Prepare `DEV_PROMPT_CACHE` from the pinned tokenizer and unchanged `valid.jsonl`. Deploy the updated private `halo-swarm-vllm` app before serving the verified checkpoints.

```bash
python -m competition.swarm_mixed_pilot --data "$MIXED_DATA" --preflight "$DEV_PREFLIGHT" \
  --calibration "$FROZEN_CALIBRATION" --prompt-cache "$DEV_PROMPT_CACHE" \
  --endpoint modal://0 --endpoint modal://1 --checkpoint "swarm-native-$TRAIN_RUN-step-$STEP" \
  --seconds "$DEV_SECONDS" --out "$SWARM_OUT/development/$STEP"
```

Pass the resulting `groups.json` files as repeated `--development` arguments to `competition.swarm_mixture`. It verifies that all candidates used the same frozen inputs and picks the earlier step on a tie.

### Held-out benchmarks

Use `competition.swarm_eval` for the frozen 175-task LiveCodeBench set and `competition.swarm_eval_report` for the matched solo and swarm comparisons at seeds 42, 43, and 44. The [supplemental manifest](swarm_eval_subsets.json) pins 12 IDs and the official harness revision for each of the seven suites. The [Gaia2 fixture hashes](swarm_eval_gaia_fixtures.json) cover the staged validation scenarios. The [WildClawBench fixture hashes](swarm_eval_wildclaw_fixtures.json) cover the official task files. The pinned Glimmer pilot endpoint passed both streaming and non-streaming tool-call probes. Both outside judge paths and Tavily search passed generic provider probes. Verify the official harnesses against the final candidate endpoints during final evaluation. Use the same tools, task IDs, judge, and budgets for the base and trained serving checkpoints. Pass each official runner's `results.jsonl` to `competition.swarm_supplemental_report` to report missing grades and score the matched pairs. [Private pilot](https://modal.com/apps/shail251298/main/ap-2MTkbzZcpGw7qnmDsiHkql)

Run `competition.swarm_external_eval` on a dedicated Docker evaluation host during final evaluation. Set `BASETEN_API_KEY` or `NEBIUS_TOKEN_FACTORY_API_KEY` for the selected outside judge. WildClawBench accepts Firecrawl, Tavily, or Linkup with the corresponding host key. The harness uses one provider and model per matched pair. The search tool and the grading process receive scoped relay tokens. Provider keys stay on the host. The endpoints file maps each checkpoint to its `url`, `model`, and `revision`. The smoke file contains the base arm only. WildClawBench uses a Docker-reachable streaming endpoint and the loaded official OpenClaw image ID.

```bash
python -m competition.swarm_external_eval gaia2 \
  --manifest competition/swarm_eval_subsets.json --screened competition/swarm_eval_gaia_fixtures.json \
  --harness "$ARE_CHECKOUT" --endpoints "$BASE_ENDPOINT_FILE" --output "$EVAL_SCRATCH/gaia-smoke" \
  --gaia-judge-provider baseten --gaia-judge-model openai/gpt-oss-120b \
  --smoke-task execution/scenario_universe_21_3c1x8i/1
python -m competition.swarm_external_eval wildclawbench \
  --manifest competition/swarm_eval_subsets.json --screened competition/swarm_eval_wildclaw_fixtures.json \
  --harness "$WILDCLAW_CHECKOUT" --endpoints "$BASE_ENDPOINT_FILE" --image-id "$OPENCLAW_IMAGE_ID" \
  --wildclaw-judge-provider baseten --wildclaw-judge-model openai/gpt-oss-120b --wildclaw-search-provider tavily \
  --output "$EVAL_SCRATCH/wildclaw-smoke" --smoke-task 01_Productivity_Flow_task_3_bibtex
```

Once the smoke tests pass, use `--run` with an endpoints file containing both arms and a fresh output directory.

Run each remaining suite at its manifest revision on the evaluation host. Select the exact task IDs from the manifest before generating predictions. Keep each arm's artifacts in a separate directory.

| Suite | Official entry point | Artifact for import |
|---|---|---|
| SWE-bench Verified | `swebench.harness.run_evaluation` with the selected instance IDs and generated patch file. [Harness](https://github.com/SWE-bench/SWE-bench/blob/02e7a74ffd0b707aab73d203fe87bdc7c76afc8e/docs/reference/harness.md) | `results.json` |
| SWE-bench Pro | Harbor with the locked agent and patch replay on a fresh verifier for the selected V2 tasks. [Protocol](https://github.com/scaleapi/SWE-bench_Pro-os/blob/66f92766bba642462d4bbe5479e83f91f9211862/v2/README.md) | Patch-replay job directory |
| Terminal-Bench 2.1 | Harbor with the pinned local task tree and one `--include-task-name` per selected task. [Harbor instructions](https://github.com/harbor-framework/terminal-bench-docs/blob/main/content/docs/run-terminal-bench-2-1.mdx) | Harbor job directory |
| SciCode | The official Inspect task with `--sample-id` and `--log-format json`. Run generated code in an isolated evaluation worker. [Harness](https://github.com/scicode-bench/SciCode/tree/e3158ea011d4235245a547460d3688d7ccbf9900/eval/inspect_ai) | Inspect JSON log |
| LiveCodeBench Pro | The official C++ extraction and LightCPVerifier judge on the selected problems. [Harness](https://github.com/GavinZhengOI/LiveCodeBench-Pro/tree/d614eef4f95b3654bf0758c64e1194b2575850b8) | `benchmark_result.json` |

SciCode IDs `3` and `19` are in the validation split. The other ten are in the test split. Import the two logs for each arm together with repeated `--input`. All 12 LiveCodeBench Pro test archives are present at testcase revision `5257736c0a4e30ba0949d41c56a257c323d9c600`. Preload those archives at that revision for both arms. [SciCode dataset](https://huggingface.co/datasets/SciCode1/SciCode/tree/4510f6a6aa27c43fad7b43da2c59602a86e88480) · [LiveCodeBench Pro test cases](https://huggingface.co/datasets/QAQAQAQAQ/LiveCodeBench-Pro-Testcase/tree/5257736c0a4e30ba0949d41c56a257c323d9c600)

```bash
python -m competition.swarm_supplemental_import "$SUITE" "$ARM" \
  --manifest competition/swarm_eval_subsets.json --harness "$HARNESS_CHECKOUT" \
  --input "$OFFICIAL_RESULT" --output "$EVAL_SCRATCH/$SUITE-$ARM.jsonl"
```

The main comparison has 2,100 episodes. A planning estimate of 5,000 sampled tokens per episode at the previously measured H200 rate of $23.38 per million tokens gives about $246 for generation. The 8,192-token episode cap gives about $402 at the same rate. These estimates exclude startup, idle GPU time, CPU grading and the seven supplemental suites. Price the supplemental jobs after checking harness runtimes and judge access. [H200 rollout measurements](swarm-setup.md#swarm-reference-runs)

The primary evaluator can batch up to four independent problems per replica. Measure elapsed runtime and provider usage during final evaluation before projecting total billed cost. Use the same worker count for every condition. Run the primary command for each checkpoint and workflow at all three seeds. Supply the base snapshot hash for the base arm and the verified native checkpoint alias for the trained arm. Use one private H200 replica and a separate output directory per arm, workflow and seed.

```bash
python -m competition.swarm_eval --manifest competition/swarm_data_evaluation.json \
  --checkpoint "$CHECKPOINT" --revision "$REVISION" --endpoint modal://0 --rollout-gpu H200 \
  --gpu-count 1 --workers 4 --backend daytona --workflow "$WORKFLOW" --seed "$SEED" --output-dir "$EVAL_RUN"
```
