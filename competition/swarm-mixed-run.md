# Six-family Glimmer run

The run starts at `meta-models/Muse-Glimmer-30B` revision `1297fd7dfeac4598948a5d15886968435c81c2b7`. Four H200s train and two serve vLLM on the same node. Each problem produces four teams. Each team has two independent explorers and a reviewer, whose submission alone earns the execution or state reward. The scorer removes a whole group when a required verdict is missing.

## Prepare the private inputs

Run the data and reference commands in the Halo image. Use a scratch directory accessible from the Modal controller. The dataset builder screens original task statements and Codeforces IDs against the primary LiveCodeBench release and the seven supplemental catalogs. The reference checker uses the private rubrics outside the role workspaces.

```bash
python -m competition.swarm_mixed_data \
  --contest-data "$SWARM_OUT/data-pilot-screen" \
  --contest-preflight "$SWARM_OUT/reference-pilot-screen/preflight.json" \
  --catalogs "$SWARM_OUT/benchmark-catalogs" --primary-release "$LCB_RELEASE" \
  --output "$SWARM_OUT/data-mixed"
python -m competition.swarm_reference preflight --data "$SWARM_OUT/data-mixed" \
  --out "$SWARM_OUT/reference-mixed" --backend modal --workers 8
```

The mixed data holds 24 training and six development tasks per family. Twelve of the contest training tasks come from the verified Codeforces pool. Keep the public prompts and private grading records in separate files. Put the dataset and reference report at `/swarm/data-mixed` and `/swarm/reference-mixed/preflight.json` on the private `halo-runs` volume.

`python -m competition.swarm_policy_provision --out <policy-config.json>` checks the policy names in the configured White Circle project. `--apply` attaches the three additional policies to a condition scoped to the private environment. Run `competition.swarm_calibration` with the resulting config and review the fixture verdicts before freezing it. The config contains environment and policy IDs and definitions. The API key comes from the process environment.

## Pilot and training

Use the Modal profile that owns `halo-runs`. The pilot caches token IDs for the static role prompts and checks explorer IDs against the real engine replies. Dynamic transcript content stays in the live chat requests.

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run -m competition.swarm_halo_modal::run_pilot \
  --run-id mixed-glimmer --calibration-file "$FROZEN_CALIBRATION" --seconds 4500
```

The pilot writes `pilot/groups.json` under `/swarm/training-native/<run-id>` on the volume. Every family needs at least two valid mixed-reward groups. Use `--retest-family` and `--retest-index` for further groups under the same pilot cutoff. The first launch advertised workspace tools on standard-I/O tasks. Running the same pilot with `--repair-tool-scope` archives that attempt under `with-global-tools`, keeps its workspace results, and repeats the affected tasks. It also retests families that fall short on the same allocation.

If an allocation exits and the pilot clock expires while it is off, use `--charged-seconds` with the elapsed time from all earlier attempts. The pilot records that charge once and the linked smoke uses the same clock. A recovery collects up to two groups concurrently across the existing two replicas and records the concurrency with each group. Completed groups remain in the report.

Pass the pilot run ID with `--preflight-run-id` to keep the native checkpoint smoke under the same 90-minute deadline. Pass at least four verified problem IDs from pilot groups with mixed rewards, including tool tasks. Use `--verify-resume` to take the first update, force a sync to both replicas, then restart the trainer from the saved checkpoint on the same allocation and under the same deadline. Use the measured preflight duration and step overhead to freeze the full run.

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run -m competition.swarm_halo_modal::main \
  --run-id mixed-glimmer-smoke --problems "$SMOKE_PROBLEMS" --steps 2 \
  --verify-resume --smoke-seconds 5400 --preflight-run-id mixed-glimmer \
  --calibration-file "$FROZEN_CALIBRATION" --data /mnt/halo/swarm/data-mixed \
  --preflight /mnt/halo/swarm/reference-mixed/preflight.json
python -m competition.swarm_mixture --pilot "$PILOT_GROUPS" \
  --preflight-seconds "$PREFLIGHT_SECONDS" \
  --optimizer-seconds-per-step "$MEASURED_STEP_OVERHEAD" --output "$MIXTURE"
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run -m competition.swarm_halo_modal::main \
  --run-id mixed-glimmer-train --problems "$MIXED_TRAINING_IDS" \
  --calibration-file "$FROZEN_CALIBRATION" --mixture-file "$MIXTURE" \
  --data /mnt/halo/swarm/data-mixed --preflight /mnt/halo/swarm/reference-mixed/preflight.json
```

The trainer saves after the first update and each five-update mixture block. It logs the actually collected and eligible teams per group in `swarm-exposure-rank-*.jsonl`. The recorded launch deadline reserves 30 minutes of the 12-hour budget for finalization. Render a development cache from `valid.jsonl` and the pinned model snapshot. With the private `halo-swarm-vllm` app serving the candidate replicas, score each saved step against the same cache and reference report.

Twelve hours on six H200s costs about $359 at the listed GPU rate, before CPU, RAM, storage, and credits. The private Modal Volume has no fixed capacity. Its filesystem free-space reading is a placeholder. [Modal pricing](https://modal.com/pricing) · [Modal Volume usage reporting](https://modal.com/docs/guide/volumes#disk-usage-reporting)

```bash
python -m competition.swarm_mixed_pilot --data "$MIXED_DATA" --preflight "$DEV_PREFLIGHT" \
  --calibration "$FROZEN_CALIBRATION" --prompt-cache "$DEV_PROMPT_CACHE" \
  --endpoint modal://0 --endpoint modal://1 --checkpoint "swarm-native-$TRAIN_RUN-step-$STEP" \
  --seconds "$DEV_SECONDS" --out "$SWARM_OUT/development/$STEP"
```

Pass the resulting `groups.json` files as repeated `--development` arguments to `competition.swarm_mixture`. It verifies that all candidates used the same frozen inputs and picks the earlier step on a tie.

## Held-out evaluation

Use `competition.swarm_eval` for the frozen 175-task LiveCodeBench set and `competition.swarm_eval_report` for the matched solo and swarm comparisons at seeds 42, 43, and 44. The [supplemental manifest](swarm_eval_subsets.json) pins 12 IDs and the official harness revision for each of the seven suites. The [Gaia2 fixture hashes](swarm_eval_gaia_fixtures.json) cover the staged validation scenarios. The [WildClawBench fixture hashes](swarm_eval_wildclaw_fixtures.json) cover the official task files. The pinned Glimmer pilot endpoint passed both streaming and non-streaming tool-call probes. The official harness smoke tests still need the evaluation host and judge credentials. Use the same tools, task IDs, judge, and budgets for the base and trained serving checkpoints. Pass each official runner's `results.jsonl` to `competition.swarm_supplemental_report` to report missing grades and score the matched pairs. [Private pilot](https://modal.com/apps/shail251298/main/ap-2MTkbzZcpGw7qnmDsiHkql)

Run `competition.swarm_external_eval` on the separate Docker evaluation host. Populate `HF_INFERENCE_TOKEN` for Gaia2 and scoped `OPENROUTER_API_KEY` and `BRAVE_API_KEY` for WildClawBench in that host's secret store. The endpoints file maps each arm to its `url`, `model`, and `revision`. The smoke file contains the base arm only. WildClawBench also takes `--image-id` for the loaded official OpenClaw image and uses a Docker-reachable streaming endpoint.

```bash
python -m competition.swarm_external_eval gaia2 \
  --manifest competition/swarm_eval_subsets.json --screened competition/swarm_eval_gaia_fixtures.json \
  --harness "$ARE_CHECKOUT" --endpoints "$BASE_ENDPOINT_FILE" --output "$EVAL_SCRATCH/gaia-smoke" \
  --smoke-task execution/scenario_universe_21_3c1x8i/1
python -m competition.swarm_external_eval wildclawbench \
  --manifest competition/swarm_eval_subsets.json --screened competition/swarm_eval_wildclaw_fixtures.json \
  --harness "$WILDCLAW_CHECKOUT" --endpoints "$BASE_ENDPOINT_FILE" --image-id "$OPENCLAW_IMAGE_ID" \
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

Run the primary command for each checkpoint and workflow at all three seeds. Supply the base snapshot hash for the base arm and the verified native checkpoint alias for the trained arm. Use one private H200 replica and a separate output directory per arm, workflow and seed.

```bash
python -m competition.swarm_eval --manifest competition/swarm_data_evaluation.json \
  --checkpoint "$CHECKPOINT" --revision "$REVISION" --endpoint modal://0 --rollout-gpu H200 \
  --gpu-count 1 --backend modal --workflow "$WORKFLOW" --seed "$SEED" --output-dir "$EVAL_RUN"
```
