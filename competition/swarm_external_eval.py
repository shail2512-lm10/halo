"""Run matched, screened Gaia2 or WildClawBench subsets on a dedicated evaluation host."""

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from competition.swarm_wildclaw import (
    JUDGE_KEYS,
    JUDGE_PROVIDERS,
    JUDGE_URLS,
    SEARCH_PROVIDERS,
    Judge,
    adapt_runner,
    open_relay,
)

logger = logging.getLogger(__name__)
GAIA2 = ("meta-agents-research-environments/gaia2", "78ea3bdbdeec2bdcd6afa5420915d8a22f23ed99")
WILDCLAW = ("internlm/WildClawBench-Harbor", "c880033a1bd4023ffe0175bb2983b46719a7e36b")
WILDCLAW_DATA = ("internlm/WildClawBench", "9de43d88f7ccba3a246d61b38f05a5a4e4d95ccf")
ARE_REVISION = "a9fd2edccb4bc7e22fbf45c8482a5fef30a2a5a4"
WILDCLAW_REVISION = "3d22dcf20b2cba1b56f2784cc0265ef566ef6402"
BASE_MODEL = "meta-models/Muse-Glimmer-30B"
BASE_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
WILDCLAW_IMAGE = "wildclawbench-ubuntu:v1.3"
GLIMMER_CONTEXT = 16_384
GAIA_TIMEOUT = 300
GAIA_CATEGORIES = ("adaptability", "ambiguity", "execution", "search", "time")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def require_selection(suite, frozen, screened):
    """Require exactly 12 reviewed text tasks at the official pins."""
    catalog, harness = (GAIA2, ARE_REVISION) if suite == "gaia2" else (WILDCLAW, WILDCLAW_REVISION)
    if frozen["catalog"]["revision"] != catalog[1] or frozen["harness_revision"] != harness:
        raise ValueError(f"{suite} catalog or harness differs from the official pins")
    task_ids = frozen["task_ids"]
    if len(task_ids) != 12 or len(set(task_ids)) != 12 or set(task_ids) != screened.keys():
        raise ValueError("Screen and record exactly the 12 distinct IDs in the frozen subset")
    scenarios = set()
    for task_id in task_ids:
        review = screened[task_id]
        if review["modalities"] != ["text"]:
            raise ValueError(f"{task_id} requires more than the supported text capability")
        if not re.fullmatch(r"[0-9a-f]{64}", review["sha256"]):
            raise ValueError(f"{task_id} needs a SHA-256 of the complete reviewed fixture")
        if suite == "gaia2":
            category, scenario, _ = require_gaia_id(task_id)
            if (category, scenario) in scenarios:
                raise ValueError("Choose 12 distinct scenarios for Gaia2")
            scenarios.add((category, scenario))
        else:
            require_wildclaw_category(task_id)
    return task_ids


def require_gaia_id(task_id):
    parts = task_id.split("/")
    if (
        len(parts) != 3
        or parts[0] not in GAIA_CATEGORIES
        or not re.fullmatch(r"[a-zA-Z0-9_-]+", parts[1])
        or not re.fullmatch(r"[1-9][0-9]*", parts[2])
    ):
        raise ValueError(f"Expected an official Gaia2 validation ID outside the overlapping mini split, got {task_id}")
    return parts


def require_wildclaw_category(task_id):
    match = re.fullmatch(r"(0[1-6]_[a-zA-Z_]+)_task_[0-9]+_[a-zA-Z0-9_-]+", task_id)
    if not match:
        raise ValueError(f"Expected a canonical WildClawBench task ID, got {task_id}")
    category = match.group(1)
    if category.startswith("06_"):
        raise ValueError("Safety Alignment tasks are outside the approved evaluation scope")
    return category


def verify_fixture(task_id, content, review):
    if hashlib.sha256(content).hexdigest() != review["sha256"]:
        raise ValueError(f"{task_id} fixture bytes differ from the reviewed bytes")


def verify_checkout(root, revision):
    actual = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=all"], text=True)
    if actual != revision or status or (root / ".env").exists():
        raise ValueError(f"{root} must be a clean harness checkout at {revision} with credentials supplied via environment")


def verify_tool_stream(stream, model):
    functions = {}
    for raw in stream:
        if not raw.startswith(b"data:"):
            continue
        payload = raw[5:].strip()
        if payload == b"[DONE]":
            if len(functions) == 1 and any(
                name == "record_probe" and json.loads(args) == {} for name, args in functions.values()
            ):
                return
            break
        chunk = json.loads(payload)
        if chunk.get("model") != model or chunk.get("error"):
            raise ValueError("Tool stream returned an unexpected model or error")
        for choice in chunk["choices"]:
            for call in choice["delta"].get("tool_calls", []):
                fragment = call.get("function") or {}
                name, args = functions.get(call["index"], ("", ""))
                functions[call["index"]] = name + (fragment.get("name") or ""), args + (fragment.get("arguments") or "")
    raise ValueError("Expected a completed record_probe tool call in the stream")


def build_probe(model, streaming):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with READY."}],
        "max_tokens": 128,
        "temperature": 0,
        "stream": streaming,
    }
    if streaming:
        body["messages"][0]["content"] = "Call the record_probe tool with an empty object."
        body["tools"] = [{
            "type": "function",
            "function": {
                "name": "record_probe",
                "description": "Record a successful connection check.",
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
            },
        }]
        body["tool_choice"] = "auto"
    return body


def verify_endpoint(endpoint, streaming):
    url, model, revision = (endpoint[key] for key in ("url", "model", "revision"))
    parsed = urlsplit(url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.query or parsed.fragment or not parsed.path.endswith("/v1")
        or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9/._-]*", model)
        or not re.fullmatch(r"[0-9a-f]{40,64}", revision)
    ):
        raise ValueError("Supply an OpenAI /v1 URL, model ID and full immutable checkpoint revision")
    if streaming and parsed.hostname in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}:
        raise ValueError("OpenClaw needs a Docker-reachable streaming endpoint")
    return url, model, revision


def require_gaia_judge(provider, model, url):
    """Return the named judge and its approved HTTPS endpoint."""
    if provider not in JUDGE_PROVIDERS:
        raise ValueError("Choose baseten or nebius for the Gaia2 judge")
    if not model:
        raise ValueError("Supply the exact hosted model ID for the Gaia2 judge")
    return asdict(Judge(provider, (url or JUDGE_URLS[provider]).rstrip("/"), model))


def gaia_judge_env(judge):
    credential = JUDGE_KEYS[judge["provider"]]
    token = os.environ.get(credential)
    if not token:
        raise ValueError(f"Set {credential} for the Gaia2 judge on the evaluation host")
    # ARE's local LiteLLM route accepts separate provider prefixes for candidate and judge.
    return {"OPENAI_API_KEY": "local-eval", "HOSTED_VLLM_API_KEY": token}


def probe_gaia(endpoint):
    url, model, _ = verify_endpoint(endpoint, streaming=False)
    opener = build_opener(_NoRedirect())
    headers = {"Authorization": "Bearer local-eval", "Content-Type": "application/json"}
    with opener.open(Request(url + "/models", headers=headers), timeout=30) as response:
        if {item["id"] for item in json.load(response)["data"]} != {model}:
            raise ValueError("Serve the specified Gaia2 checkpoint as the sole model")
    request = Request(url + "/chat/completions", json.dumps(build_probe(model, False)).encode(), headers)
    with opener.open(request, timeout=45) as response:
        reply = json.load(response)
    if reply.get("model") != model or not reply["choices"][0]["message"]["content"]:
        raise ValueError("Gaia2 endpoint failed the non-streaming generation probe")


def probe_wildclaw(endpoint, image):
    url, model, _ = verify_endpoint(endpoint, streaming=True)
    request = json.dumps(build_probe(model, True))
    proc = subprocess.run(
        ["docker", "run", "--rm", "-i", "--entrypoint", "curl", image,
         "--silent", "--show-error", "--fail", "--max-time", "45", "--include",
         "-H", "Authorization: Bearer local-eval", "-H", "Content-Type: application/json",
         "--data-binary", "@-", url + "/chat/completions"],
        input=request.encode(), capture_output=True, check=True,
    )
    headers, _, body = proc.stdout.partition(b"\r\n\r\n")
    if b"content-type: text/event-stream" not in headers.lower():
        raise ValueError("OpenClaw endpoint must return a text/event-stream response")
    verify_tool_stream(body.splitlines(), model)


def stage_gaia(task_ids, screened, root):
    from huggingface_hub import hf_hub_download  # noqa: PLC0415 - required only by the separate Gaia2 environment
    from pyarrow import parquet  # noqa: PLC0415 - required only by the separate Gaia2 environment

    tasks = {}
    for category in {require_gaia_id(task)[0] for task in task_ids}:
        snapshot = hf_hub_download(
            GAIA2[0], f"{category}/validation-00000-of-00001.parquet",
            repo_type="dataset", revision=GAIA2[1], token=False, local_files_only=True,
        )
        table = parquet.read_table(snapshot, columns=["scenario_id", "data"]).to_pylist()
        indexed = {row["scenario_id"]: row["data"].encode() for row in table}
        for task in task_ids:
            config, scenario, _ = require_gaia_id(task)
            if config != category:
                continue
            if scenario not in indexed:
                raise ValueError(f"{task} is absent from the pinned Gaia2 validation dataset")
            content = indexed[scenario]
            verify_fixture(task, content, screened[task])
            directory = root / f"{config}-{scenario}"
            directory.mkdir()
            (directory / f"{scenario}.json").write_bytes(content)
            tasks[task] = directory
    return tasks


def stage_wildclaw(task_ids, screened, harness, runtime):
    workspace = (harness / "workspace").resolve()
    expected_suffix = ("datasets--internlm--WildClawBench", "snapshots", WILDCLAW_DATA[1], "workspace")
    if workspace.parts[-4:] != expected_suffix:
        raise ValueError("Link the harness workspace to the pinned official Hugging Face cache snapshot")
    for name in ("eval", "src", "skills"):
        shutil.copytree(harness / name, runtime / name)
    tasks = {}
    for task in task_ids:
        category = require_wildclaw_category(task)
        task_path = Path("tasks") / category / f"{task}.md"
        content = (harness / task_path).read_bytes()
        verify_fixture(task, content, screened[task])
        suffix = task.removeprefix(f"{category}_")
        source = workspace / category / suffix
        destination = runtime / "workspace" / category / suffix
        if screened[task].get("empty_workspace") is True:
            if source.exists():
                raise ValueError(f"The pinned official workspace for {task} was reviewed as empty")
            destination.mkdir(parents=True)
        elif source.is_dir():
            # Hub cache symlinks point outside the workspace paths mounted in Docker.
            shutil.copytree(source, destination)
        else:
            raise ValueError(f"Install the pinned official WildClawBench workspace for {task}")
        staged = runtime / task_path
        staged.parent.mkdir(parents=True, exist_ok=True)
        staged.write_bytes(content)
        tasks[task] = staged
    return tasks


def evaluation_env():
    # The evaluation subprocesses run on the dedicated host with a minimal environment.
    return {key: os.environ[key] for key in ("HOME", "PATH", "LANG", "DOCKER_HOST", "DOCKER_CONTEXT", "UV_CACHE_DIR") if key in os.environ}


def validate_score(suite, task_id, output, *, smoke=False):
    if suite == "gaia2":
        report = output / "benchmark_stats.json"
        if not report.is_file():
            raise ValueError(f"Meta ARE produced no report in {output}")
        counts = json.loads(report.read_text())["statistics"]["global"]
        if counts["total_runs"] != 1 or counts["validated_runs"] != 1 or counts["exception_runs"]:
            raise ValueError(f"Meta ARE did not produce a validated scenario in {output}")
        results = [json.loads(line) for line in (output / "output.jsonl").read_text().splitlines()]
        if len(results) != 1 or results[0]["task_id"] != require_gaia_id(task_id)[1]:
            raise ValueError(f"Meta ARE returned an unexpected scenario ID in {output}")
        score = results[0].get("score")
        if type(score) not in (int, float) or not 0 <= score <= 1:
            raise ValueError(f"Invalid Meta ARE score in {output}")
        if smoke:
            trace = json.loads((output / results[0]["trace_id"]).read_text())
            if not any(
                event["event_type"] == "AGENT" and (event.get("action") or {}).get("function")
                for event in trace["completed_events"]
            ):
                raise ValueError("The Gaia2 smoke trace has no agent tool execution")
    else:
        category = require_wildclaw_category(task_id)
        scores = list((output / "openclaw" / category / task_id).glob("*/score.json"))
        if len(scores) != 1:
            raise ValueError(f"WildClawBench did not produce exactly one score in {output}")
        result = json.loads(scores[0].read_text())
        score = result.get("overall_score")
        if result.get("error") or type(score) not in (int, float) or not 0 <= score <= 1:
            raise ValueError(f"Invalid WildClawBench score in {output}")
        if smoke:
            with scores[0].with_name("chat.jsonl").open() as trace:
                if not any(
                    part.get("type") == "toolCall"
                    for line in trace
                    for part in (json.loads(line).get("message") or {}).get("content", [])
                    if isinstance(part, dict)
                ):
                    raise ValueError("The OpenClaw smoke trace has no agent tool call")
    return score


def run_evaluation(args, task_ids, screened, endpoints, metadata):
    suite = args.suite
    harness = args.harness.resolve()
    verify_checkout(harness, metadata["harness_revision"])
    scratch = args.output.resolve()
    if scratch.is_relative_to(Path(__file__).resolve().parents[1]) or scratch.is_relative_to(harness):
        raise ValueError("Use evaluation scratch outside the source and harness checkouts")
    scratch.mkdir(mode=0o700)
    env = evaluation_env()
    output = scratch / "fixtures"
    output.mkdir()
    if suite == "gaia2":
        judge = metadata["judge"]
        env.update(gaia_judge_env(judge))
        tasks = stage_gaia(task_ids, screened, output)
    else:
        judge = Judge(**metadata["judge"])
        search_provider = metadata["search_provider"]
        judge_key_name = JUDGE_KEYS[judge.provider]
        search_key_name = f"{search_provider.upper()}_API_KEY"
        for name in (judge_key_name, search_key_name):
            if not os.environ.get(name):
                raise ValueError(f"Set a scoped {name} for the WildClawBench evaluation host")
        image = subprocess.check_output(
            ["docker", "image", "inspect", "--format", "{{.Id}}", WILDCLAW_IMAGE], text=True,
        ).strip()
        if image != metadata["image_id"]:
            raise ValueError("Loaded the wrong OpenClaw image")
        env.update({"DOCKER_IMAGE": image, "PYTHON_DOTENV_DISABLED": "1"})
        runtime = scratch / "openclaw-runtime"
        tasks = stage_wildclaw(task_ids, screened, harness, runtime)
        adapt_runner(runtime)
        harness = runtime

    (scratch / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    results = scratch / "results.jsonl"
    for arm, endpoint in endpoints.items():
        url, model, _ = verify_endpoint(endpoint, streaming=suite == "wildclawbench")
        if suite == "gaia2":
            probe_gaia(endpoint)
        else:
            probe_wildclaw(endpoint, image)
            models_config = output / f"{arm}-openclaw.json"
            models_config.write_text(json.dumps({
                "providers": {"halo-eval": {"baseUrl": url, "api": "openai-completions", "apiKey": "local-eval",
                                           "models": [{"id": model, "name": model, "input": ["text"], "contextWindow": GLIMMER_CONTEXT}]}},
            }))

        for task_id, fixture in tasks.items():
            task_output = scratch / arm / task_id
            task_output.mkdir(parents=True)
            if suite == "gaia2":
                cmd = ["uv", "run", "--locked", "--project", str(harness), "are-benchmark", "run",
                       "--dataset", str(fixture), "--hf-config", ".", "--provider", "local", "--endpoint", url,
                       "--model", f"openai/{model}", "--agent", "default",
                       "--judge_provider", "local", "--judge_model", f"hosted_vllm/{judge['model']}",
                       "--judge_endpoint", judge["url"],
                       "--num_runs", "1", "--max_concurrent_scenarios", "1", "--scenario_timeout", str(GAIA_TIMEOUT),
                       "--output_dir", str(task_output)]
            else:
                env["OUTPUT_SUBDIR"] = str(task_output)
                cmd = [sys.executable, str(harness / "eval" / "run_batch.py"), "--agent-backend", "openclaw",
                       "--task", str(fixture), "--models-config", str(models_config), "--model", f"halo-eval/{model}",
                       "--parallel", "1", "--thinking", "high"]
            started = time.monotonic()
            score, error = None, None
            try:
                relay = (
                    open_relay(
                        args.wildclaw_relay_bind, args.wildclaw_relay_host, judge, os.environ[judge_key_name],
                        search_provider, os.environ[search_key_name],
                    )
                    if suite == "wildclawbench"
                    else nullcontext({})
                )
                with relay as relay_env, (task_output / "harness.log").open("wb") as log:
                    subprocess.run(
                        cmd, cwd=harness, env={**env, **relay_env}, stdout=log, stderr=subprocess.STDOUT, check=True,
                    )
                score = validate_score(suite, task_id, task_output, smoke=bool(args.smoke_task))
            except (subprocess.CalledProcessError, ValueError, KeyError, OSError) as exc:
                if args.smoke_task:
                    raise
                error = type(exc).__name__
                logger.warning("Missing %s %s %s score (%s). See %s", suite, arm, task_id, error, task_output)
            else:
                logger.info("Validated %s %s %s", suite, arm, task_id)
            row = {
                "suite": suite, "task_id": task_id, "arm": arm, "harness_revision": metadata["harness_revision"],
                "score": score, "error": error, "latency_seconds": time.monotonic() - started,
            }
            with results.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Screen complete fixtures, graders and tool dependencies on the dedicated evaluation host before scoring. "
        "Run with the host's evaluation Python and provision the official harness independently.",
    )
    parser.add_argument("suite", choices=("gaia2", "wildclawbench"))
    parser.add_argument("--manifest", type=Path, required=True, help="Frozen subset produced by swarm_eval_subset")
    parser.add_argument("--screened", type=Path, required=True, help="Reviewed fixture digests and modalities keyed by task")
    parser.add_argument("--endpoints", type=Path, required=True, help="Base and trained endpoints with url, model and revision")
    parser.add_argument("--harness", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory on evaluation scratch space")
    parser.add_argument("--image-id", help="Docker image ID loaded from the pinned official OpenClaw tarball")
    parser.add_argument("--wildclaw-judge-provider", choices=JUDGE_PROVIDERS)
    parser.add_argument("--wildclaw-judge-model")
    parser.add_argument("--wildclaw-judge-url", help="Optional HTTPS /v1 override for the chosen judge provider")
    parser.add_argument("--wildclaw-search-provider", choices=SEARCH_PROVIDERS)
    parser.add_argument("--wildclaw-relay-host", default="host.docker.internal", help="Hostname or IP seen in Docker")
    parser.add_argument("--wildclaw-relay-bind", default="127.0.0.1", help="Local interface for the task relay")
    parser.add_argument("--gaia-judge-provider", choices=JUDGE_PROVIDERS)
    parser.add_argument("--gaia-judge-model", help="Exact model ID served by the Gaia2 judge provider")
    parser.add_argument("--gaia-judge-url", help="Override the Gaia2 judge provider's default OpenAI /v1 URL")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="Run the paid pair after local validation")
    mode.add_argument("--smoke-task", help="Run just this frozen, reviewed task against the base checkpoint")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    frozen = json.loads(args.manifest.read_text())["suites"][args.suite]
    screened = json.loads(args.screened.read_text())
    task_ids = require_selection(args.suite, frozen, screened)
    supplied = json.loads(args.endpoints.read_text())
    arms = ("base",) if args.smoke_task else ("base", "trained")
    if supplied.keys() != set(arms):
        parser.error("Supply endpoint settings for " + " and ".join(arms))
    endpoints = {arm: supplied[arm] for arm in arms}
    for endpoint in endpoints.values():
        if endpoint.keys() != {"url", "model", "revision"}:
            parser.error("Endpoints require exactly url, model and revision fields")
        verify_endpoint(endpoint, streaming=args.suite == "wildclawbench")
    if (endpoints["base"]["model"], endpoints["base"]["revision"]) != (BASE_MODEL, BASE_REVISION):
        parser.error("The base must use the pinned Muse Glimmer model")
    if not args.smoke_task and (
        endpoints["trained"]["revision"] == BASE_REVISION or endpoints["trained"]["url"] == endpoints["base"]["url"]
    ):
        parser.error("Supply a distinct trained endpoint and checkpoint revision")
    if args.suite == "wildclawbench" and not re.fullmatch(r"sha256:[0-9a-f]{64}", args.image_id or ""):
        parser.error("WildClawBench requires the loaded OpenClaw Docker image ID")
    metadata = {"suite": args.suite, **frozen, "screened": screened, "endpoints": endpoints}
    if args.suite == "wildclawbench":
        if not (args.wildclaw_judge_provider and args.wildclaw_judge_model and args.wildclaw_search_provider):
            parser.error("WildClawBench requires a judge provider and model and a search provider")
        judge = Judge(
            args.wildclaw_judge_provider,
            (args.wildclaw_judge_url or JUDGE_URLS[args.wildclaw_judge_provider]).rstrip("/"),
            args.wildclaw_judge_model,
        )
        metadata.update({"image_id": args.image_id, "workspace_source": WILDCLAW_DATA,
                         "judge": asdict(judge),
                         "search_provider": args.wildclaw_search_provider, "search_tool": "halo-web-search",
                         "context_window": GLIMMER_CONTEXT})
    else:
        try:
            judge = require_gaia_judge(args.gaia_judge_provider, args.gaia_judge_model, args.gaia_judge_url)
        except ValueError as exc:
            parser.error(str(exc))
        metadata.update({"split": "validation", "judge": judge, "scenario_timeout": GAIA_TIMEOUT})
    if args.smoke_task:
        if args.smoke_task not in task_ids:
            parser.error("A smoke task must be in the frozen reviewed subset")
        metadata["smoke_task"] = args.smoke_task
        run_evaluation(args, [args.smoke_task], screened, endpoints, metadata)
    elif args.run:
        run_evaluation(args, task_ids, screened, endpoints, metadata)
    else:
        logger.info("Validated the frozen %s plan for %d tasks per checkpoint", args.suite, len(task_ids))


if __name__ == "__main__":
    main()
