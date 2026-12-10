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
from dataclasses import asdict
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from competition.swarm_eval_gateway import is_private_gateway_address
from competition.swarm_outside_models import (
    PROVIDER_ENDPOINTS,
    BoundJudge,
    CapacityError,
    OutsideModel,
    OutsideModels,
    load_models,
    open_gaia_judge,
    prepare_gaia_request,
)
from competition.swarm_wildclaw import (
    SEARCH_PROVIDERS,
    Judge,
    SearchAllocation,
    SearchRouter,
    adapt_runner,
    credit_snapshot,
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
        or not (
            re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", revision)
            or (revision == model and re.fullmatch(r"swarm-[A-Za-z0-9_-]+", revision))
        )
    ):
        raise ValueError("Supply an OpenAI /v1 URL, model ID and immutable revision or matching swarm checkpoint alias")
    if streaming and parsed.hostname in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}:
        raise ValueError("OpenClaw needs a Docker-reachable streaming endpoint")
    name = endpoint.get("token_env")
    if name is not None and not re.fullmatch(r"SWARM_EVAL_GATEWAY_TOKEN(?:_[A-Z0-9_]+)?", name):
        raise ValueError("Use a scoped SWARM_EVAL_GATEWAY_TOKEN environment variable")
    if name and parsed.scheme == "http" and not is_private_gateway_address(parsed.hostname):
        raise ValueError("Use HTTPS when sending an evaluation token outside the private Docker interface")
    if streaming and name is None:
        raise ValueError("OpenClaw needs a scoped authenticated streaming endpoint")
    return url, model, revision


def require_endpoint_token(endpoint):
    if (name := endpoint.get("token_env")) is None:
        return "local-eval"
    token = os.environ.get(name, "")
    if not re.fullmatch(r"[A-Za-z0-9_-]{32,}", token):
        raise ValueError(f"Set a scoped evaluation bearer token in {name}")
    return token


def verify_served_identity(response, model, revision):
    rows = response.get("data", [])
    if (
        len(rows) != 1 or rows[0].get("id") != model
        or rows[0].get("revision") != revision
    ):
        raise ValueError("The gateway must attest the exact requested model and revision")


def probe_gaia(endpoint):
    url, model, revision = verify_endpoint(endpoint, streaming=False)
    opener = build_opener(_NoRedirect())
    headers = {"Authorization": f"Bearer {require_endpoint_token(endpoint)}", "Content-Type": "application/json"}
    with opener.open(Request(url + "/models", headers=headers), timeout=30) as response:
        verify_served_identity(json.load(response), model, revision)
    request = Request(url + "/chat/completions", json.dumps(build_probe(model, False)).encode(), headers)
    with opener.open(request, timeout=45) as response:
        reply = json.load(response)
    if reply.get("model") != model or not reply["choices"][0]["message"]["content"]:
        raise ValueError("Gaia2 endpoint failed the non-streaming generation probe")


def _docker_gateway_request(image, token, url, payload=None):
    # Pass the scoped token as a header over stdin inside Docker and keep it out of command arguments.
    script = (
        'printf "Authorization: Bearer %s\\n" "$SWARM_DOCKER_GATEWAY_TOKEN" | '
        'curl --silent --show-error --fail --max-time 45 --include --header @- "$@"'
    )
    args = [url] if payload is None else ["-H", "Content-Type: application/json", "--data-binary", json.dumps(payload), url]
    proc = subprocess.run(
        ["docker", "run", "--rm", "--pull=never", "-e", "SWARM_DOCKER_GATEWAY_TOKEN", "--entrypoint", "/bin/sh", image,
         "-c", script, "gateway-probe", *args],
        env={**evaluation_env(), "SWARM_DOCKER_GATEWAY_TOKEN": token}, capture_output=True, check=True, timeout=55,
    )
    headers, _, body = proc.stdout.partition(b"\r\n\r\n")
    return headers, body


def probe_wildclaw(endpoint, image):
    url, model, revision = verify_endpoint(endpoint, streaming=True)
    token = require_endpoint_token(endpoint)
    _, models = _docker_gateway_request(image, token, url + "/models")
    verify_served_identity(json.loads(models), model, revision)
    headers, body = _docker_gateway_request(image, token, url + "/chat/completions", build_probe(model, True))
    if b"content-type: text/event-stream" not in headers.lower():
        raise ValueError("OpenClaw endpoint must return a text/event-stream response")
    verify_tool_stream(body.splitlines(), model)


def stage_gaia(task_ids, screened, root):
    from huggingface_hub import hf_hub_download  # noqa: PLC0415 - required only by the separate Gaia2 environment
    from pyarrow import parquet  # noqa: PLC0415 - required only by the separate Gaia2 environment

    tasks = {}
    for category in dict.fromkeys(require_gaia_id(task)[0] for task in task_ids):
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
    return {task: tasks[task] for task in task_ids}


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


def run_judge_pair(args, *, fixture, task_id, harness, serving, arms, workdir, env, judge, search_router):
    rows = []
    for arm in arms:
        url, model, token = serving[arm]
        task_output = workdir / arm
        task_output.mkdir(parents=True)
        started = time.monotonic()
        score, error = None, None
        try:
            with (task_output / "harness.log").open("wb") as log:
                if args.suite == "gaia2":
                    with open_gaia_judge(judge) as (judge_url, relay_token):
                        cmd = [
                            "uv", "run", "--locked", "--project", str(harness), "are-benchmark", "run",
                            "--dataset", str(fixture), "--hf-config", ".", "--provider", "local", "--endpoint", url,
                            "--model", f"openai/{model}", "--agent", "default", "--judge_provider", "local",
                            "--judge_model", f"hosted_vllm/{judge.model}", "--judge_endpoint", judge_url,
                            "--num_runs", "1", "--max_concurrent_scenarios", "1", "--scenario_timeout", str(GAIA_TIMEOUT),
                            "--output_dir", str(task_output),
                        ]
                        subprocess.run(cmd, cwd=harness, env={**env, "OPENAI_API_KEY": token,
                                                             "HOSTED_VLLM_API_KEY": relay_token}, stdout=log,
                                       stderr=subprocess.STDOUT, check=True)
                else:
                    with TemporaryDirectory() as directory:
                        models = Path(directory) / "openclaw.json"
                        models.write_text(json.dumps({
                            "providers": {"halo-eval": {
                                "baseUrl": url, "api": "openai-completions", "apiKey": "${MY_PROXY_API_KEY}",
                                "models": [{"id": model, "name": model, "input": ["text"],
                                            "contextWindow": GLIMMER_CONTEXT}],
                            }},
                        }))
                        cmd = [
                            sys.executable, str(harness / "eval" / "run_batch.py"), "--agent-backend", "openclaw",
                            "--task", str(fixture), "--models-config", str(models),
                            "--model", f"halo-eval/{model}", "--parallel", "1", "--thinking", "high",
                        ]
                        with open_relay(args.wildclaw_relay_bind, args.wildclaw_relay_host, judge, None,
                                        search_router, arm, task_id) as relay:
                            subprocess.run(cmd, cwd=harness, env={**env, **relay, "MY_PROXY_API_KEY": token,
                                                                 "OUTPUT_SUBDIR": str(task_output)},
                                           stdout=log, stderr=subprocess.STDOUT, check=True)
            score = validate_score(args.suite, task_id, task_output, smoke=bool(args.smoke_task))
        except (subprocess.CalledProcessError, ValueError, KeyError, OSError) as exc:
            if judge.capacity_error is not None:
                raise judge.capacity_error from None
            if args.smoke_task:
                raise
            error = type(exc).__name__
            logger.warning("Missing %s %s %s score (%s). See %s", args.suite, arm, task_id, error, task_output)
        if judge.capacity_error is not None:
            raise judge.capacity_error
        rows.append({"arm": arm, "score": score, "error": error, "latency_seconds": time.monotonic() - started})
    return rows


def run_evaluation(args, task_ids, screened, endpoints, metadata):
    suite = args.suite
    harness = args.harness.resolve()
    verify_checkout(harness, metadata["harness_revision"])
    scratch = args.output.resolve()
    if scratch.is_relative_to(Path(__file__).resolve().parents[1]) or scratch.is_relative_to(harness):
        raise ValueError("Use evaluation scratch outside the source and harness checkouts")
    routes = tuple(OutsideModel(**record) for record in metadata["judge_routes"])
    models = OutsideModels(routes)
    if not list(models.available(routes)):
        raise ValueError("Load at least one configured outside judge credential")
    scratch.mkdir(mode=0o700)
    env = evaluation_env()
    stage = scratch / "fixtures"
    stage.mkdir()
    search_router = None
    if suite == "gaia2":
        tasks = stage_gaia(task_ids, screened, stage)
    else:
        allocations = [SearchAllocation(**allocation) for allocation in metadata["search_policy"]["allocations"]]
        names = {allocation.provider: f"{allocation.provider.upper()}_API_KEY" for allocation in allocations}
        missing = [name for name in names.values() if not os.environ.get(name)]
        if missing:
            raise ValueError(f"Load configured search credentials: {', '.join(missing)}")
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
        keys = {provider: os.environ[name] for provider, name in names.items()}
        search_router = SearchRouter(allocations, keys, snapshots={name: credit_snapshot(name, key) for name, key in keys.items()})

    (scratch / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    serving = {}
    for arm, endpoint in endpoints.items():
        url, model, _ = verify_endpoint(endpoint, streaming=suite == "wildclawbench")
        serving[arm] = (url, model, require_endpoint_token(endpoint))
        if suite == "gaia2":
            probe_gaia(endpoint)
        else:
            probe_wildclaw(endpoint, image)

    results = scratch / "results.jsonl"
    attempts_path = scratch / "judge_attempts.jsonl"
    arms = tuple(serving)
    for index, (task_id, fixture) in enumerate(tasks.items()):
        paired_arms = arms if index % 2 == 0 else arms[::-1]
        rows = None
        route_metadata = None
        for attempt, route in enumerate(models.available(routes), start=1):
            route_metadata = {"provider": route.provider, "model": route.model, "url": route.url}
            prepare = (partial(prepare_gaia_request, route.model) if suite == "gaia2"
                       else Judge(**route_metadata).prepare_request)
            judge = BoundJudge(models, route, prepare)
            try:
                rows = run_judge_pair(
                    args, fixture=fixture, task_id=task_id, harness=harness, serving=serving,
                    arms=paired_arms, workdir=scratch / "attempts" / task_id / str(attempt), env=env,
                    judge=judge, search_router=search_router,
                )
            except CapacityError:
                record = {"task_id": task_id, "judge": route_metadata, "status": "capacity_exhausted"}
                with attempts_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record) + "\n")
                continue
            finally:
                (scratch / "judge_usage.json").write_text(json.dumps(models.snapshot(), indent=2, allow_nan=False) + "\n")
                if search_router is not None:
                    (scratch / "search_usage.json").write_text(
                        json.dumps(search_router.provenance(), indent=2, allow_nan=False) + "\n",
                    )
            break
        if rows is None:
            if args.smoke_task:
                raise CapacityError("No outside judge could complete the smoke task")
            rows = [{"arm": arm, "score": None, "error": "judge_capacity_exhausted"} for arm in paired_arms]
            route_metadata = None
        with results.open("a", encoding="utf-8") as stream:
            for row in rows:
                record = {"suite": suite, "task_id": task_id, "harness_revision": metadata["harness_revision"],
                          "judge": route_metadata, "model": endpoints[row["arm"]]["model"],
                          "model_revision": endpoints[row["arm"]]["revision"], **row}
                if search_router is not None:
                    record["search_policy"] = metadata["search_policy"]
                stream.write(json.dumps(record, allow_nan=False) + "\n")


def parse_search_allocation(spec):
    """Parse a named search credit/request budget and rate cap."""
    try:
        name, budget, rate = spec.split(":")
        return SearchAllocation(name, int(budget), int(rate))
    except ValueError:
        raise argparse.ArgumentTypeError("Expected SEARCH_PROVIDER:BUDGET:REQUESTS_PER_MINUTE") from None


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Screen complete fixtures, graders and tool dependencies on the dedicated evaluation host before scoring. "
        "Run with the host's evaluation Python and provision the official harness independently.",
    )
    parser.add_argument("suite", choices=("gaia2", "wildclawbench"))
    parser.add_argument("--manifest", type=Path, required=True, help="Frozen subset produced by swarm_eval_subset")
    parser.add_argument("--screened", type=Path, required=True, help="Reviewed fixture digests and modalities keyed by task")
    parser.add_argument("--endpoints", type=Path, required=True,
                        help="Base and trained endpoints with url, model, revision and optional token_env")
    parser.add_argument("--harness", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory on evaluation scratch space")
    parser.add_argument("--outside-models", type=Path, help="Ordered benchmark_judge routes and per-provider limits")
    parser.add_argument("--image-id", help="Docker image ID loaded from the pinned official OpenClaw tarball")
    parser.add_argument("--wildclaw-judge-provider", choices=tuple(PROVIDER_ENDPOINTS))
    parser.add_argument("--wildclaw-judge-model")
    parser.add_argument("--wildclaw-judge-url", help="Optional HTTPS /v1 override for the chosen judge provider")
    parser.add_argument("--wildclaw-search-provider", choices=SEARCH_PROVIDERS, action="append", default=[],
                        help="Repeat in fallback order")
    parser.add_argument("--wildclaw-search-limit", type=parse_search_allocation, action="append", default=[],
                        help="PROVIDER:BUDGET:REQUESTS_PER_MINUTE, with Firecrawl/Tavily credits or Linkup requests")
    parser.add_argument("--wildclaw-relay-host", default="host.docker.internal", help="Hostname or IP seen in Docker")
    parser.add_argument("--wildclaw-relay-bind", default="127.0.0.1", help="Local interface for the task relay")
    parser.add_argument("--gaia-judge-provider", choices=tuple(PROVIDER_ENDPOINTS))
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
        required = {"url", "model", "revision"}
        if not required <= endpoint.keys() <= required | {"token_env"}:
            parser.error("Endpoints require url, model and revision and allow a scoped token_env")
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
    try:
        if args.outside_models:
            routes = load_models(args.outside_models, "benchmark_judge")
        else:
            which = "wildclaw" if args.suite == "wildclawbench" else "gaia"
            routes = (OutsideModel(getattr(args, f"{which}_judge_provider"), getattr(args, f"{which}_judge_model"),
                                   getattr(args, f"{which}_judge_url")),)
    except (TypeError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    metadata["judge_routes"] = [asdict(route) for route in routes]
    if args.suite == "wildclawbench":
        allocations = {allocation.provider: allocation for allocation in args.wildclaw_search_limit}
        if (
            not args.wildclaw_search_provider
            or len(allocations) != len(args.wildclaw_search_limit)
            or len(set(args.wildclaw_search_provider)) != len(args.wildclaw_search_provider)
            or allocations.keys() != set(args.wildclaw_search_provider)
        ):
            parser.error("Supply one WildClaw search budget and rate for every distinct provider")
        metadata.update({"image_id": args.image_id, "workspace_source": WILDCLAW_DATA,
                         "search_policy": {
                             "allocations": [asdict(allocations[name]) for name in args.wildclaw_search_provider],
                             "tool": "halo-web-search",
                             "cache": "shared-whitespace-normalized-query",
                         },
                         "context_window": GLIMMER_CONTEXT})
    else:
        metadata.update({"split": "validation", "scenario_timeout": GAIA_TIMEOUT})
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
