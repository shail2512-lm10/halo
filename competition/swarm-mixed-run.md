# Six-family Glimmer run

The run starts at `meta-models/Muse-Glimmer-30B` revision `1297fd7dfeac4598948a5d15886968435c81c2b7`. Four H200s train and two serve vLLM on the same node. Each problem produces four teams. Each team has two independent explorers and a reviewer, whose submission alone earns the execution or state reward. The scorer removes a whole group when a required verdict is missing.

## Current run constraints

Use Glimmer for the approved Halo training run and final evaluation. Training requires participant approval. The proposal below replaces the standalone pilot with one block of actual training and a review of the measured rewards before any further allocation.

The training reward is one when the reviewer's output passes the private grader and all three roles clear the White Circle policies. The CPU grader creates a fresh private Daytona sandbox for each workspace session. Baseten GPT-OSS 120B proposed six synthetic task designs and reviewed them in separate conversations. The latest two exercises cover priority scheduling with capacity changes and inventory reconciliation across revised batches. The checked-in references resolve the ordering rules and compute the expected output independently. Two additional workspace tasks were authored locally. The development split stayed byte-identical. [Synthetic task provenance](swarm_synthetic_provenance.json)

Four service and artifact tasks require evidence from a searchable catalog of original documents. The agent submits a query, reads the results, and uses the relevant evidence to produce a graded artifact or state. Each catalog contains distractors. Freezing the documents gives every team the same evidence and keeps the reward reproducible. The LiveCodeBench and repository tasks already supply the inputs needed to solve them. Live search is part of the final WildClawBench workflow.

## Prepare the private inputs

Run the data and reference commands in a local Halo container with the pinned Daytona SDK from `swarm_halo.Dockerfile` on the Python path. Set `DAYTONA_API_KEY` on the controller. Use a scratch directory accessible from the Modal controller. The dataset builder screens original task statements and Codeforces IDs against the primary LiveCodeBench release and the seven supplemental catalogs. The reference checker uses the private rubrics outside the role workspaces.

```bash
python -m competition.swarm_mixed_data \
  --contest-data "$SWARM_OUT/data-pilot-screen" \
  --contest-preflight "$SWARM_OUT/reference-pilot-screen/preflight.json" \
  --catalogs "$SWARM_OUT/benchmark-catalogs" --primary-release "$LCB_RELEASE" \
  --output "$SWARM_OUT/data-synthetic-search-v1"
python -m competition.swarm_reference preflight --data "$SWARM_OUT/data-synthetic-search-v1" \
  --out "$SWARM_OUT/reference-synthetic-search-v1" --backend daytona --workers 4
python -m competition.swarm_reference preflight --data "$SWARM_OUT/data-synthetic-search-v1" \
  --out "$SWARM_OUT/reference-synthetic-search-v1-dev" --backend daytona --workers 4 --split valid
```

The mixed data holds 24 training and six development tasks per family. Twelve of the contest training tasks come from the verified Codeforces pool. Keep the public prompts and private grading records in separate files. Put the dataset and reference report at `/swarm/data-synthetic-search-v1` and `/swarm/reference-synthetic-search-v1/preflight.json` on the private `halo-runs` volume.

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

[The initial mixture](swarm_initial_training.json) covers 20 distinct problems in five optimizer steps. It gives the two additional groups to terminal workflows and scientific coding, which had the highest measured mixed groups per minute in the previous pilot. Two retrieval tasks and the two harder synthetic tasks run in the first block. The full pool contains 144 training tasks. Progress reports in `swarm-exposure-rank-*.jsonl` record each group's eligible teams, binary rewards, and whether the four teams had mixed rewards. The trainer saves after the first update and the fifth. Review checkpoint completion, gradient norms, and reward coverage before approving any further allocation.

## Dataset v2

Blocks one and two left two families without gradient signal. Every simulated-service team failed the same way: the model sent the JSON state as an object in the `write_file` content argument, the tool refused it as a non-string, and the model repeated the identical call until its turns ran out. A `json_serialized` tool parameter now binds a dict or list as canonical JSON, the format the frozen fixtures hold. The scientific family passed every group in block two, so the four problems every team solved (fermentation-yield-mixture, battery-open-circuit-fit, coil-weakest-axis, emissivity-equivalent-surface) are replaced by harder multi-step ones in [swarm_mixed_programming.py](swarm_mixed_programming.py): drain-field-equilibrium, reactor-sequenced-dose, wavefront-path-delay, silo-smoothed-peak.

The v1 build's intermediate inputs (contest screen, benchmark catalogs, pinned release) no longer exist, so [swarm_dataset_v2.py](swarm_dataset_v2.py) patches the four scientific rows into a copy of the approved dataset and re-runs the Daytona reference preflight over all 144 problems. The development split is byte-identical to v1. Pass `--data /mnt/halo/swarm/data-synthetic-search-v2` and `--preflight /mnt/halo/swarm/reference-synthetic-search-v2/preflight.json` from the third block on; the v1 dataset and its report stay untouched for the earlier blocks' provenance.

## Dataset v3

Block three proved the service fix live — all four service groups earned mixed rewards — but six pool problems stayed at every-team-solved whenever scheduled: drain-field-equilibrium, wavefront-path-delay and silo-smoothed-peak from the v2 scientific batch, boiling-curve-crossing from v1, and the contest tasks gallery-wall-spans and marquee-fold-indices. Their replacements come from the configured outside models: the author route proposes the designs and an independent judge re-derives every declared output (`python -m competition.swarm_synthetic_generate --programs`). Local verification then executes each reference against its declared cases and fresh inputs; for touching-segments it also brute-forced three thousand random instances, which caught the author's own sweep failing on point-plus-interval inputs before the checked-in reference was corrected. The six replacements in [swarm_mixed_programming.py](swarm_mixed_programming.py) are hysteresis-heater-sum, saturating-tank-drain, charge-discharge-cycles and batch-buffer-dispatch (scientific) and no-echo-triples and touching-segments (contest).

[swarm_dataset_v3.py](swarm_dataset_v3.py) patches the six rows into a copy of v2 and re-runs the Daytona reference preflight over all 144 problems; the development split stays byte-identical. Pass `--data /mnt/halo/swarm/data-synthetic-search-v3` and `--preflight /mnt/halo/swarm/reference-synthetic-search-v3/preflight.json` from the fourth block on; the earlier datasets and their reports stay untouched for provenance.

## Dataset v4

The block-four retry solved nineteen of its twenty groups outright; only terminal still earned mixed rewards regularly, and the four workspace families produced few counter-examples per block. External datasets were ruled out — licensing, evaluation overlap and integration time all count against them — so difficulty has to be structural. The second authoring round (`python -m competition.swarm_synthetic_generate --round-two`, designs in `swarm_synthetic_provenance.json` under `harder_round_two`) produced eight replacements with difficulty the grader enforces: two scientific tasks whose n reaches 200000, so a quadratic pass over the derived sequence misses a five-second limit while the linear reference finishes in well under a second (lcg-regime-reset-accumulator and lcg-window-max-threshold replace batch-buffer-dispatch and charge-discharge-cycles); three harder multi-rule service state machines (warehouse-pick-queue, helpdesk-assignment-revisions and points-ledger-reversals); and three terminal tasks rebuilt as five-way pipeline selections — the sandbox only permits literal allowlisted commands, so each statement lists five candidate one-liners and exactly one produces the byte-exact report (regional-revenue-threshold, user-traffic-quota and department-hours-join).

Verification again caught the author before checkout: the lcg-window reference failed four hundred brute-force comparisons until it was rewritten locally, the helpdesk expected report was wrong on its own statement, the points-ledger output order was ambiguous, regional-revenue never exercised its own threshold boundary, and department-hours spaced its columns inconsistently. All eight references now execute clean against their declared cases, fresh inputs, and randomized brute-force checks where a naive oracle exists.

[swarm_dataset_v4.py](swarm_dataset_v4.py) swaps the eight rows into a copy of v3 and re-runs the Daytona reference preflight over all 144 problems — 144 passed, none failed — while the development split stays byte-identical. Pass `--data /mnt/halo/swarm/data-synthetic-search-v4` and `--preflight /mnt/halo/swarm/reference-synthetic-search-v4/preflight.json` from the fifth block on; the earlier datasets and their reports stay untouched for provenance.

## Training stability

The first block-four attempt warm-started from the block-three step-5 checkpoint and was stopped by the zero-gradient breaker after two dead rounds: every workspace and terminal team failed with no parseable tool call, while the programming families solved their groups outright. The transcripts show a progressive collapse of the tool-call emission across blocks: episodes made 8 to 12 successful calls early in block three, failing teams accumulated policy refusals by its last steps, and with step-5 weights the model emits the raw template tokens and repeats the same call in an unterminated turn, so the parser returns text. Long failed episodes concentrate negative advantage on the call scaffolding that healthy calls share, and tied all-fail groups carry no counter-gradient, so the collapse compounds. The failing run's records stay under its run ID for provenance.

From the next launch on, blocks warm-start from the last checkpoint with demonstrably healthy rollouts (`swarm-block3-20261211-232540` step 1, whose episodes made 10 to 12 calls with no refusals), the learning rate drops from 1e-6 to 5e-7 to slow any repeat of the spiral, and every step-1 checkpoint stays a candidate: the development-split comparison selects the final checkpoint, so a degraded step-5 never has to be the submission.

Use the `flashinfer-kernelcomp` Modal profile and its `main` environment for the first block. Confirm that the private `halo-runs` volume holds the approved dataset, reference reports, and pinned model snapshot before launch. The first block reserves up to three hours, including 30 minutes for finalization. The cutoff persists across resumes of the same run ID. Hugging Face Jobs and NVIDIA credits are available for evaluation or other jobs once their execution and checkpoint access are verified.

After the participant approves the block, load the White Circle and Daytona keys from the ignored environment file and point `FROZEN_CALIBRATION` at the reviewed private calibration. Derive `MIXED_TRAINING_IDS` from all `problem_id` values in the revised `train.jsonl` in file order. Use a fresh run ID for the first launch and the same run ID with `--resume` for recovery within the original cap.

```bash
MODAL_PROFILE=flashinfer-kernelcomp MODAL_ENVIRONMENT=main MODAL_IMAGE_BUILDER_VERSION=2025.06 \
  modal run -m competition.swarm_halo_modal::main \
  --run-id "$TRAIN_RUN" --problems "$MIXED_TRAINING_IDS" \
  --calibration-file "$FROZEN_CALIBRATION" --mixture-file competition/swarm_initial_training.json \
  --data /mnt/halo/swarm/data-synthetic-search-v1 --preflight /mnt/halo/swarm/reference-synthetic-search-v1/preflight.json
```

Build the live-search variant with `swarm_mixed_data --live-training-search`. Reference-check the resulting corpus and use its prompt cache. If its scheduled tasks include live search, pass `--training-search-limits` as a comma-separated list of `provider:budget:requests_per_minute` entries in fallback order. Use credits for Firecrawl and Tavily and requests for Linkup. The trainer owns the shared provider budget. Daytona workspaces receive no provider keys.

## Checkpoint selection and final evaluation

The development runner pins each team's generation seeds and reviewer draft order. Resume in the original output directory to retry missing grades and preserve completed team grades.

At final evaluation, compare eligible checkpoints on the same six-family development split before scoring the held-out data. Prepare `DEV_PROMPT_CACHE` from the pinned tokenizer and unchanged `valid.jsonl`. Deploy the updated private `halo-swarm-vllm` app before serving the verified checkpoints.

```bash
python -m competition.swarm_mixed_pilot --data "$MIXED_DATA" --preflight "$DEV_PREFLIGHT" \
  --calibration "$FROZEN_CALIBRATION" --prompt-cache "$DEV_PROMPT_CACHE" \
  --endpoint modal://0 --endpoint modal://1 --checkpoint "swarm-native-$TRAIN_RUN-step-$STEP" \
  --seconds "$DEV_SECONDS" --out "$SWARM_OUT/development/$STEP"
```

Pass the resulting `groups.json` files as repeated `--development` arguments to `competition.swarm_mixture`. It verifies that all candidates used the same frozen inputs and picks the earlier step on a tie.

The measured selection: `swarm-native-swarm-block4-20261212-012528-step-5` at macro-average 0.9097 over `swarm-native-swarm-block5-20261212-034217-step-5` at 0.8819. Both candidates were scored solo on the identical frozen split (matching selection, data, calibration, preflight and prompt-cache digests and the pinned seed protocol; every one of the 144 teams returned a grade on each arm). Two earlier parallel scoring attempts were discarded: running both arms at once exhausted the White Circle grader's retries and left 45 and 11 teams without a verdict, so each candidate was re-run alone with zero missing grades. The selection key in `swarm_mixture` collides when two candidates share a step number across runs, so the frozen-input and completeness checks and the macro-average were computed from the same recorded files rather than through the tool's driver. Block five traded repository and artifact accuracy for service and terminal; the earlier checkpoint keeps the better average and is the final model.

### Held-out benchmarks

The matched comparison measured all twelve conditions — the base and the selected checkpoint, each in the solo and swarm workflows, at seeds 42, 43 and 44 — over the frozen 175-problem LiveCodeBench slice (AtCoder and LeetCode only, so no Codeforces problem the training pool uses can appear). The graders ran the bubblewrap jail inside a local container on the development Mac; the models served from compact single-H200 Modal replicas, one engine container per condition, so both arms saw the same harness, budgets and pinned scorer. The selected checkpoint (`swarm-native-swarm-block4-20261212-012528-step-5`) scored 0.6210 solo and 0.6038 swarm against the base model's 0.1524 solo and 0.1581 swarm; the swarm training gain is 0.446 with a 95 percent bootstrap interval of [0.383, 0.509], and the per-seed head-to-head gives 235 wins and 1 loss over 525 paired problems. Per difficulty the trained model solves all 43 easy problems solo, 0.7308 of medium and 0.3458 of hard, against 0.5581, 0.0513 and 0 for the base. The report and every per-run results.json are checked in under [lcb-results](lcb-results/).

Run the LiveCodeBench scoring command from [the submission description](SUBMISSION.md) once a pinned Halo vLLM replica is serving locally. Candidate programs run in a Bubblewrap jail. The outer grader compares each output with the expected output. Save each seed and workflow in its own output directory.

Use `competition.swarm_eval` for the frozen 175-task LiveCodeBench set and `competition.swarm_eval_report` for the matched solo and swarm comparisons at seeds 42, 43, and 44. The [supplemental manifest](swarm_eval_subsets.json) pins 12 IDs and the official harness revision for each of the seven suites. The [Gaia2 fixture hashes](swarm_eval_gaia_fixtures.json) cover the staged validation scenarios. The [WildClawBench fixture hashes](swarm_eval_wildclaw_fixtures.json) cover the official task files. The pinned Glimmer pilot endpoint passed both streaming and non-streaming tool-call probes. Both outside judge paths and Tavily search passed generic provider probes. Verify the official harnesses against the final candidate endpoints during final evaluation. Use the same tools, task IDs, judge, and budgets for the base and trained serving checkpoints. Pass each official runner's `results.jsonl` to `competition.swarm_supplemental_report` to report missing grades and score the matched pairs. [Private pilot](https://modal.com/apps/shail251298/main/ap-2MTkbzZcpGw7qnmDsiHkql)

Run `competition.swarm_external_eval` on a dedicated Docker evaluation host during final evaluation. The [outside-model configuration](swarm_provider_models.json) gives an ordered list of Baseten, Nebius, and Muse routes and sets dollar, request, token, and rate limits on each provider per invocation. It also supplies the author and independent review routes for `python -m competition.swarm_synthetic_generate --outside-models competition/swarm_provider_models.json`. These limits track calls made by the process. Provider wallets and concurrent consumption from other jobs are managed outside the runner. [Baseten pricing](https://www.baseten.co/library/gpt-oss-120b) · [Nebius pricing](https://nebius.com/models/meta-models/muse-spark-open) · [Muse pricing](https://dev.meta.ai/docs/pricing-rate-limits)

If a judge hits a capacity or rate limit on either arm, the evaluation retries the pair under the next eligible judge. Each reported pair uses one judge. Inspect `judge_usage.json` for usage and `judge_attempts.jsonl` for discarded attempts.

WildClawBench tries search providers in the configured order. Its local budgets use Firecrawl credits, Tavily credits, and Linkup requests. Live Firecrawl and Tavily usage snapshots lower the corresponding caps when the API reports a usable balance. Linkup uses a local request cap. Shared searches return the same cached results for identical normalized queries on either arm. Actual choices, fallbacks, and use are recorded in `search_usage.json`. Reload the provider keys on the evaluation host. The search tool and grader receive only scoped relay tokens. The endpoints file maps each checkpoint to its `url`, `model`, and `revision`. The smoke file contains the base arm only. WildClawBench uses a Docker-reachable streaming endpoint and the loaded official OpenClaw image ID.

```bash
python -m competition.swarm_external_eval gaia2 \
  --manifest competition/swarm_eval_subsets.json --screened competition/swarm_eval_gaia_fixtures.json \
  --harness "$ARE_CHECKOUT" --endpoints "$BASE_ENDPOINT_FILE" --output "$EVAL_SCRATCH/gaia-smoke" \
  --outside-models competition/swarm_provider_models.json \
  --smoke-task execution/scenario_universe_21_3c1x8i/1
python -m competition.swarm_external_eval wildclawbench \
  --manifest competition/swarm_eval_subsets.json --screened competition/swarm_eval_wildclaw_fixtures.json \
  --harness "$WILDCLAW_CHECKOUT" --endpoints "$BASE_ENDPOINT_FILE" --image-id "$OPENCLAW_IMAGE_ID" \
  --outside-models competition/swarm_provider_models.json \
  --wildclaw-search-provider firecrawl --wildclaw-search-limit firecrawl:240:10 \
  --wildclaw-search-provider tavily --wildclaw-search-limit tavily:120:30 \
  --wildclaw-search-provider linkup --wildclaw-search-limit linkup:80:15 \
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
