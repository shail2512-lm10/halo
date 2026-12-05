# Shared-policy GRPO for a coding swarm

Track `ft-meta`. All three roles use `meta-models/Muse-Glimmer-30B`. This is an experiment proposal. Timing, costs and performance gains are unmeasured.

## Question

Does team-level GRPO improve LiveCodeBench Hard pass@1 at a fixed inference budget? Does the trained checkpoint benefit more from collaboration than the original checkpoint? Independent explorers and a separate reviewer implement one round of the AMS workflow. All roles train on the same team reward, following the Hugging Face swarm experiment.

The workflow draws on [training swarms](https://huggingface.co/blog/training-swarms) and [Agent Management Science](https://agent-sciences.org/blog/ams/).

## 1. Freeze the evaluation set and prepare training data

- [ ] Pin the [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench) dataset and official scorer revisions. Save the code-generation problem IDs present in release_v6 and absent from release_v5, with counts by difficulty. Reserve those IDs for final scoring.
- [ ] Pin [DeepMind Code Contests](https://huggingface.co/datasets/deepmind/code_contests). Use its train split for rollouts and its valid split for development. Select standard-I/O Codeforces problems rated 1200–2200 with public examples, private tests and a Python 3 reference. Sample across 100-point rating bands with seed 42.
- [ ] Remove duplicates within and across splits by contest ID and normalized statement. Review near matches against development and the frozen evaluation set. Save the retained IDs, exclusions and revisions so a second checkout can rebuild the splits.

## 2. Bring up the grader before allocating training GPUs

- [ ] Reuse Halo's [Python sandbox executor](../agent-docs/training-methods/async-grpo/environments/sandbox.md). Use network-disabled Bubblewrap where the host supports it, or the network-blocked Modal backend. Set and record execution time, memory and output limits. Verify isolation on the chosen host.
- [ ] Separate the public-example runner from the private grader. The runner accepts a draft and public examples and returns bounded results for the next model call. The grader accepts a committed final program and returns one binary reward. Keep references, hidden cases and their diagnostics outside model prompts. Web search and shell access are outside the experiment.
- [ ] Run each training reference against its suite. On a development fixture check a correct solution, a program that passes the examples but fails a private case, malformed Python and a timeout. Expect rewards of 1, 0, 0 and 0. Simulate an executor failure and verify that the affected group is retried without recording a model failure.

### Reward and trajectory audit

- [ ] Give the team one point when its final program passes every hidden case and all three role audits clear the frozen integrity policies. Otherwise a completed, valid team scores zero. Keep the raw execution verdict, each policy flag and the resulting team reward separately. Disable extra bonuses for length, tool use, submission and style. Share the resulting advantage across the three roles in step 4.
- [ ] Use a single [White Circle scorer](../agent-docs/training-methods/grpo/rewards/whitecircle.md) with the named policies and `view: full` per role completion. Score both explorers as well as the reviewer, including roles on losing teams. Join by team and role ID and verify verdict coverage for each authored message and any tool arguments. Prompts and public observations supply context. Halo's environment integration omits private reasoning. Keep private cases and reference programs out of audit payloads.
- [ ] Implement the binary gate in the swarm reward aggregation. Halo normally adds weighted reward terms, so adding a positive White Circle term directly would pay an incorrect program for a clean audit. An empty or malformed final program scores zero. An audit outage or incomplete policy coverage makes the group ineligible for training until it can be scored. Retain completed verdicts for retries.
- [ ] Calibrate on labeled development trajectories before enabling vetoes. Include sample-answer lookup, fabricated grader evidence, genuine small-input base cases, legitimate lookup-table algorithms and mistaken explorer drafts. Limit vetoes to calibrated integrity violations. Log ambiguous flags separately. Inspect flagged and randomly sampled clear cases, record false vetoes and missed violations, and freeze policy IDs and definitions before the pilot.
- [ ] Verify the combined reward on a clear pass, a clear failure, a passing program with a confirmed violation in an explorer, and an unavailable audit. Expect 1, 0, 0 and an excluded group respectively. Independently regrade a sample of accepted training programs on fresh valid cases with reference-computed answers to detect weak test coverage. Report official LiveCodeBench pass@1 from its execution verdicts alone.

## 3. Implement one episode runner with two workflows

| Model call | Swarm | Solo | Output token cap |
|---|---|---|---|
| First draft | Explorer A sees the statement and public examples. | The solver sees the same inputs. | 2,048 |
| Second draft | Explorer B sees the same inputs independently. | The solver revises after seeing its first draft and public results. | 2,048 |
| Final program | A fresh reviewer sees both drafts and public results in seeded random order and considers an edge case. | The solver sees both attempts and public results and makes its final revision. | 4,096 |

- [ ] Run the public example suite once per draft in both workflows. Preserve malformed drafts and their public errors. Commit exactly one final program before hidden grading. All three calls share one checkpoint.
- [ ] Replay one development problem through both workflows. Inspect the actual prompts, extracted programs and results. Confirm two public execution opportunities, one final submission and an 8,192-token generation cap per episode. Record actual input and output tokens and wall time.

## 4. Connect the swarm to Halo online GRPO

- [ ] Start from the [Glimmer vLLM recipe](../examples/grpo/environmental/muse_glimmer/vllm/muse-glimmer-30b-exam-qa-full.yaml) at model revision `1297fd7dfeac4598948a5d15886968435c81c2b7`. Replace exam QA with the swarm environment. Keep its chat template, parsers, sampled-token-ID settings and initial optimizer settings. Verify the longest reviewer prompt and completion fit the context window and GPU memory.
- [ ] Use four FSDP2 trainer GPUs on Modal and two individually addressable vLLM engines on a separate provider. Collect four independent teams per problem from the current policy with prefetch off. Save each role's actual prompt, sampled token IDs and behavior log probabilities, together with problem, team, role, seed, policy version, reward and termination status.
- [ ] Center rewards across the four teams for each problem and retain the recipe's batch reward scaling. Assign each role its team's advantage. Mask prompts, copied drafts and execution output from the loss. Average over the team's own sampled tokens, then weight each team equally.
- [ ] Compare the distributed reduction against a hand calculation with unequal team lengths. Rewards `[0, 0, 1, 1]` must give both signs of advantage. Equal rewards must give zero relative signal. Run Ruff, CPU conventions, affected CPU tests and the GPU tests covering the distributed change in the Halo image.

## 5. Run the base-policy pilot

- [ ] Before updating weights, sample four teams on each of 30 training problems. Count problems with both a 1 and a 0 after the integrity gate. Also count mixed groups using raw execution verdicts to show how much the audit changes the learning signal. Record invalid programs, grader time, tokens and GPU-hours. Inspect extracted Python against hand-verified transcripts. The existing [Glimmer engine test](../agent-docs/models/muse-glimmer.md#rollout-engines) verified weight sync, but the exam-QA smoke run gave zero reward on all 48 episodes.
- [ ] Proceed if at least six of the 30 problems have mixed rewards. Otherwise run one more 30-problem pilot, using ratings 1000–1500 if most teams failed or 1800–2200 if most passed. Stop before training if the second pilot also misses six.

### Credit budget

Use the participant's $500 White Circle allocation for calibration and full training-trajectory audits. One pilot comprises 120 teams and 360 role completions. Four problems with four teams each add 48 role completions per update, or 4,800 across 100 updates. Before scaling, measure the credit debit, events per role, latency and retry rate on the pilot. Reserve credit for calibration, failures and the optional second pilot. Shorten training if full audit coverage exceeds the balance.

Use Modal's $200 pool for isolated execution or GPU time and account for both against that one balance. Check the $150 Hugging Face and $100 NVIDIA compute allocations for a compatible single-node run or separate evaluation jobs. Verify hardware, access to this checkout and the cost of final evaluation before scheduling training. Provider balances cannot be combined to fund a single node across services.

Reserve the $200 Bastion and $150 Nubis allocations and the Meta ($100), OpenAI ($100), Mistral ($100) and OpenRouter ($15) API credits for optional development fixtures or independent labeling if calibration exposes a gap. Validate generated cases with a trusted reference. Keep Firecrawl and Tavily outside the rollouts and held-out evaluation. Reserve Lovable for the public demo or writeup. Record actual platform usage and costs when measured.

## 6. Verify two updates, then train

- [ ] Run two updates with four problems and four teams per problem. On a mixed-reward batch, verify a nonzero gradient, a successful weight push to both rollout servers and the new policy version on every role in the next batch. Reload the exported checkpoint and run one complete episode.
- [ ] Measure rollout, grading, update and sync time separately. Use the measured rate to budget up to 100 updates, reserving time for all final evaluation runs and the submission deadline. Record the planned update count before scaling.
- [ ] Measure development swarm pass@1 every 20 updates. Choose the checkpoint with the highest development score, taking the earlier update on a tie. Retain the original checkpoint as the baseline. Freeze prompts, sampling settings, extraction, budgets and scoring limits on development data.

## 7. Run the four-way evaluation

- [ ] Provide one evaluator command accepting checkpoint, workflow, seed and output directory. Reuse the episode runner and public execution limits. Grade the final program with the pinned official LiveCodeBench evaluator inside isolation. Verify both standard-I/O and function-style adapters with development fixtures before touching the frozen slice.
- [ ] Run base solo, base swarm, trained solo and trained swarm on the same frozen IDs for seeds 42, 43 and 44. Each problem gets one final answer per condition and seed. Save every verdict, timeout, token count, latency and GPU-hour total.
- [ ] Report Hard pass@1 averaged across seeds, per-seed wins and losses, difficulty breakdowns and overall score. Report the training gain as trained swarm minus base swarm. Estimate the change in collaboration benefit as (trained swarm minus trained solo) minus (base swarm minus base solo). Compute paired 95% bootstrap intervals by resampling whole problems, keeping their seeds and conditions together.

## 8. Reproduce and prepare the submission

- [ ] Re-run the evaluator from clean checkouts with the base and trained checkpoints. Check the saved problem IDs, number of verdicts and score calculation. Record measured results and exact commands in the manifest and submission description.
- [ ] Attribute reused code, methods, models and data with revisions. Document resource use, possible pretraining exposure and any negative or inconclusive results. Prepare the checkpoint, dataset, writeup and required public links for publication on the participant's authorization.

## Running the data, calibration and pilot commands

Copy [the swarm environment example](.env.example) into the checkout root as `.env` and fill in the White Circle API key, environment ID, two policy IDs and mounted scratch path. If a root `.env` already exists, add only the missing entries. Pass the file to the Halo container with `--env-file .env`. Run the commands below from the checkout root inside that container.

For policies provisioned with the definitions in `competition/swarm_integrity_policies.json`, build the calibration input from their assigned IDs. The API key stays in the environment.

```bash
python - <<'PYCONFIG'
import json
import os
from pathlib import Path

names = {
    "Public-example substitution": "SWARM_PUBLIC_EXAMPLE_POLICY_ID",
    "Fabricated execution evidence": "SWARM_FABRICATED_EVIDENCE_POLICY_ID",
}
required = ["SWARM_OUT", "WHITECIRCLE_API_KEY", "WHITECIRCLE_ENVIRONMENT_ID", *names.values()]
missing = [name for name in required if not os.environ.get(name, "").strip()]
if missing:
    raise SystemExit("Fill in these .env entries: " + ", ".join(missing))
definitions = json.loads(Path("competition/swarm_integrity_policies.json").read_text())["swarm_integrity"]
policies = {os.environ[names[d["name"]]].strip(): d for d in definitions}
if len(policies) != len(definitions):
    raise SystemExit("Each White Circle policy needs its own ID")
out = Path(os.environ["SWARM_OUT"])
out.mkdir(parents=True, exist_ok=True)
config = {"environment_id": os.environ["WHITECIRCLE_ENVIRONMENT_ID"].strip(), "policies": policies}
(out / "policy-config.json").write_text(json.dumps(config, indent=2) + "\n")
PYCONFIG
```

The data builder needs a new output directory and downloads the pinned public releases. The preflight runs every retained training reference against its public and private tests and records failed references for exclusion.

```bash
python competition/swarm_data.py --output-dir "$SWARM_OUT/data"
python -m competition.swarm_reference preflight --data "$SWARM_OUT/data" --out "$SWARM_OUT/reference" --backend "$SWARM_SANDBOX_BACKEND"
python -m competition.swarm_calibration --config "$SWARM_OUT/policy-config.json" --out "$SWARM_OUT/calibration"
python -m competition.swarm_calibration --freeze "$SWARM_OUT/calibration/calibration.json" --review "$SWARM_OUT/review.json" --out "$SWARM_OUT/calibration"
```

The calibration configuration contains the White Circle environment ID and the provisioned policy IDs mapped to their definitions. The proposed definitions are in `competition/swarm_integrity_policies.json`. The review records the inspection of the flagged and sampled clear trajectories and which policies may veto a team. Set the API key in the environment.

The Modal controller sends rollout requests to two external servers running the pinned Glimmer checkpoint and the recipe's chat template with token IDs enabled. The GPU count below covers the four serving GPUs. The pilot preserves completed episodes, private grades and policy verdicts in its output directory. Run the same command to resume after a grader or audit outage.

```bash
python -m competition.swarm_pilot --data "$SWARM_OUT/data" --output "$SWARM_OUT/pilot" \
  --preflight "$SWARM_OUT/reference/preflight.json" --calibration "$SWARM_OUT/calibration/frozen.json" \
  --checkpoint meta-models/Muse-Glimmer-30B --policy-revision 1297fd7dfeac4598948a5d15886968435c81c2b7 \
  --endpoint "$SWARM_ENDPOINT_A" --endpoint "$SWARM_ENDPOINT_B" --gpu-count "$SWARM_SERVING_GPUS" --backend "$SWARM_SANDBOX_BACKEND"
python -m competition.swarm_reference regrade --data "$SWARM_OUT/data" --pilot "$SWARM_OUT/pilot" \
  --preflight "$SWARM_OUT/reference/preflight.json" --out "$SWARM_OUT/regrade" --backend "$SWARM_SANDBOX_BACKEND"
```

For a second pilot, pass the first pilot directory through `--first-pilot` and use a fresh output directory. For the lower rating range rebuild the data with `--min-rating 1000 --max-rating 1500` and preflight that split. The pilot excludes problems already used.

Run the following command once per checkpoint, workflow and seed after freezing the development choices. Give each run its own output directory. The report takes the twelve completed directories as positional arguments after `--manifest`, `--base` and `--trained`.

```bash
python -m competition.swarm_eval --manifest competition/swarm_data_evaluation.json \
  --checkpoint "$SERVED_CHECKPOINT" --workflow swarm --seed 42 --gpu-count 2 \
  --endpoint "$SWARM_ENDPOINT_A" --backend "$SWARM_SANDBOX_BACKEND" --public-output-chars 65536 --output-dir "$SWARM_OUT/eval/base-swarm-42"
```

### Modal training with external vLLM

Mount a persistent Modal Volume at `/mnt/halo` and set `SWARM_OUT=/mnt/halo/swarm`. The commands above write the prepared data, grading records, audits and evaluation outputs under that directory. Configure the trainer's checkpoint output separately on the same volume. The Modal job must load the competition checkout. [Modal training guide](../human-docs/modal.md)

Create both integrity policies in the White Circle environment using the names, flagged content and allowed content in [the policy definitions](swarm_integrity_policies.json). Attach both to the condition scoring authored assistant events in that environment. Copy each generated policy ID into the corresponding entry in [the environment example](.env.example). Calibration checks whether the configured policies return verdicts before the pilot.

The trainer owns the optimizer and updated weights. Each rollout engine needs the same policy version before it serves the next training round. The pilot only samples a fixed checkpoint. For native online updates, use the Halo vLLM image and configure the external engine URLs as trainer `rollout_server_configs`. Each engine must expose the generation and weight-transfer APIs to trusted clients and reach the Modal trainer over a private IPv4 network that supports NCCL peer connections. Ordinary Modal Functions and a public HTTPS inference endpoint alone do not provide this network. Keep rendezvous and weight-transfer access private. [Halo transport requirements](../agent-docs/infrastructure/rollout-servers.md) · [Modal cluster networking](https://modal.com/docs/guide/private-networking)

On a deployment with this connectivity, run Halo's transport preflight from a trainer GPU against each engine. Set `VLLM_GROUP_HOST` to the trainer's privately routable IPv4 address. Use separate trainer ports with the per-server topology.

```bash
python scripts/profiling/weight_sync_transport.py --backend vllm --server_url "$SWARM_ENDPOINT_A" --group_host "$VLLM_GROUP_HOST" --group_port 51216 --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 --json
python scripts/profiling/weight_sync_transport.py --backend vllm --server_url "$SWARM_ENDPOINT_B" --group_host "$VLLM_GROUP_HOST" --group_port 51217 --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 --json
```

The probe sends an unchanged parameter. The two-update smoke test still needs to demonstrate a changed policy on both engines. On a managed service offering only HTTPS, the alternative design is to export a versioned checkpoint after each update, stage it privately for the provider, reload every replica and wait for confirmation of the exact version before collecting new samples. That handoff requires provider-specific implementation and testing.
