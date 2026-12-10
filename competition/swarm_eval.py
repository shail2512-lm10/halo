"""Evaluate one served checkpoint and workflow on the frozen LiveCodeBench release slice."""

import argparse
import ast
import fcntl
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests
from huggingface_hub import hf_hub_download

from competition.swarm_data_selection import LCB_DATASET, LCB_REVISION, SCORER_REVISION, evaluation_key
from competition.swarm_daytona import build_competition_grading
from competition.swarm_eval_client import VllmGenerator
from competition.swarm_eval_report import GRADING_PROTOCOL, SEEDS, WORKFLOWS, frozen_problems
from competition.swarm_lcb_isolation import CandidateProtocolError, candidate_channel, matches_output
from halo.environments.tasks.coding.contest_datasets import decode_test_payload, format_titled_statement
from halo.environments.tasks.coding.swarm_episode import run_episode
from halo.environments.tasks.coding.swarm_grading import private_passed, public_feedback

SCORER_BLOB = "ecc89474b813cb552ae060a53b3a7da534476968"
DATA_SHA256 = "bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5"
_OFFICIAL_FIXTURE_RUNNER = """
import json
import sys

from testing_util import run_test

request = json.load(sys.stdin)
results, _ = run_test(
    {"input_output": json.dumps(request["suite"])}, test=request["program"], timeout=request["timeout"],
)
print(len(results) == len(request["suite"]["inputs"]) and all(float(value) > 0 for value in results))
"""


def scorer_source(path=None):
    if path is None:
        root = "https://raw.githubusercontent.com/LiveCodeBench/LiveCodeBench"
        url = f"{root}/{SCORER_REVISION}/lcb_runner/evaluation/testing_util.py"
        with requests.Session() as session:
            session.trust_env = False
            response = session.get(url, timeout=30)
            response.raise_for_status()
            source = response.content
    else:
        source = path.read_bytes()
    blob = b"blob " + str(len(source)).encode() + b"\0" + source
    if hashlib.sha1(blob).hexdigest() != SCORER_BLOB:
        raise ValueError("official scorer differs from pinned git blob")
    return source.decode()


def grade(sandbox, source, program, tests, fn_name, timeout):
    if not sandbox.isolated:
        raise ValueError("LiveCodeBench requires a network-isolated sandbox")
    if not tests:
        raise ValueError("LiveCodeBench suite is empty")
    expected_type = "functional" if fn_name else "stdin"
    if any(test["testtype"] != expected_type for test in tests):
        raise ValueError("LiveCodeBench test type disagrees with function metadata")
    if fn_name:
        for test in tests:
            json.loads(test["output"])
            for line in test["input"].split("\n"):
                json.loads(line)
    if not program:
        return {"passed": False, "timeout": False}
    with candidate_channel(sandbox, source, timeout, len(tests)) as channel:
        try:
            ready = channel.exchange(None, 10)
        except (CandidateProtocolError, TimeoutError) as exc:
            raise RuntimeError("isolated scorer did not start") from exc
        if ready != {"state": "ready"}:
            raise RuntimeError("isolated scorer did not report ready")
        try:
            meta = {"program": program, "fn_name": fn_name, "timeout": timeout}
            compiled = channel.exchange(meta, timeout + 1)
            if compiled != {"state": "compiled"}:
                return {"passed": False, "timeout": compiled == {"state": "timeout"}}
            for test in tests:
                reply = channel.exchange(test["input"], timeout + 1)
                if reply == {"state": "unsupported"}:
                    raise RuntimeError("could not verify the official semantics for this functional return type")
                if (
                    reply.keys() != {"state", "value"} or reply["state"] != "output"
                    or not isinstance(reply["value"], str)
                ):
                    return {"passed": False, "timeout": reply == {"state": "timeout"}}
                if not matches_output(reply["value"], test["output"], functional=bool(fn_name)):
                    return {"passed": False, "timeout": False}
        except TimeoutError:
            return {"passed": False, "timeout": True}
        except CandidateProtocolError:
            return {"passed": False, "timeout": False}
    return {"passed": True, "timeout": False}


def function_prelude(source):
    # The pinned grader prepends its standard-library imports to every callable answer.
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "import_string" for t in node.targets
        ):
            value = ast.literal_eval(node.value)
            if isinstance(value, str):
                return value
    raise ValueError("pinned scorer has no function prelude")


def verify_grader(spec, source, timeout, prelude):
    fixtures = [
        ("print(int(input()) + 1)", None, "stdin"),
        ("class Solution:\n def increment(self, n: Union[int, float]): return n + 1", "increment", "functional"),
    ]
    for program, fn_name, kind in fixtures:
        for expected, passed in [("3", True), ("4", False)]:
            tests = [{"input": "2", "output": expected, "testtype": kind}]
            feedback = observe_public(program, tests=tests, fn_name=fn_name, spec=spec, prelude=prelude)
            public_grade = observe_public(
                program, tests=tests, fn_name=fn_name, spec=spec, prelude=prelude, verdict_only=True
            )
            if not feedback or public_grade != passed:
                raise RuntimeError(f"public {kind} development fixture failed")
            verify_pinned_fixture(spec.sandbox, source, program, tests, fn_name, timeout, passed)
    stateful = "class Solution:\n def __init__(self): self.total = 0\n def add(self, n):\n  self.total += n\n  return self.total"
    tests = [{"input": value, "output": result, "testtype": "functional"} for value, result in [("2", "2"), ("4", "6")]]
    verify_pinned_fixture(spec.sandbox, source, stateful, tests, "add", timeout, True)
    tests = [{"input": "", "output": "50000000000000001", "testtype": "stdin"}]
    verify_pinned_fixture(spec.sandbox, source, "print(50000000000000000)", tests, None, timeout, False)


def verify_pinned_fixture(sandbox, source, program, tests, fn_name, timeout, expected):
    """Compare an authored fixture with the pinned scorer before querying the model."""
    suite = {"inputs": [case["input"] for case in tests], "outputs": [case["output"] for case in tests],
             "fn_name": fn_name}
    result = sandbox.run(
        _OFFICIAL_FIXTURE_RUNNER, stdin=json.dumps({"suite": suite, "program": program, "timeout": timeout}),
        files={"testing_util.py": source}, timeout=(timeout + 1) * len(tests) + 5,
    )
    if not result.ok or result.stdout.strip() != str(expected):
        raise RuntimeError("pinned LiveCodeBench scorer disagrees with an authored fixture or its runtime is unavailable")
    if grade(sandbox, source, program, tests, fn_name, timeout)["passed"] != expected:
        raise RuntimeError("isolated LiveCodeBench grader does not match the pinned scorer on an authored fixture")


def save_json(path, value):
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, path)


def read_rows(manifest, data_file=None):
    expected = frozen_problems(manifest)
    if (
        manifest["scorer_revision"] != SCORER_REVISION
        or manifest["revision"] != LCB_REVISION
        or manifest["dataset"] != LCB_DATASET
    ):
        raise ValueError("frozen manifest names an unexpected scorer or dataset revision")
    path = data_file or Path(hf_hub_download(
        manifest["dataset"], "test6.jsonl", repo_type="dataset", revision=LCB_REVISION, token=False,
    ))
    with path.open("rb") as binary:
        if hashlib.file_digest(binary, "sha256").hexdigest() != DATA_SHA256:
            raise ValueError("LiveCodeBench data differs from the pinned dataset bytes")
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = evaluation_key(row)
            if key in expected:
                if row["difficulty"] != expected[key] or key in seen:
                    raise ValueError("pinned row metadata differs from frozen slice or repeats")
                seen.add(key)
                yield row
    if seen != expected.keys():
        raise ValueError("missing frozen problems in pinned dataset")


def observe_public(program, *, tests, fn_name, spec, prelude, verdict_only=False):
    if not tests:
        return "No public test cases."
    judge = private_passed if verdict_only else public_feedback
    if not fn_name or not program:
        return judge(program, tests, spec)
    # Feed one JSON argument per line, as the official call-based tests do.
    # Both result and expected value get one canonical JSON representation for Halo's public checker.
    invocation = (
        "\nimport json, sys\n"
        "args = [json.loads(line) for line in sys.stdin.read().splitlines()]\n"
        "owner = Solution() if 'Solution' in globals() else sys.modules[__name__]\n"
        f"print(json.dumps(getattr(owner, {fn_name!r})(*args), sort_keys=True, separators=(',', ':')))\n"
    )
    cases = [
        {
            "input": case["input"],
            "output": json.dumps(json.loads(case["output"]), sort_keys=True, separators=(",", ":")),
        }
        for case in tests
    ]
    return judge(prelude + "\n" + program + invocation, cases, spec)


def evaluate(args, spec):
    sandbox = spec.sandbox
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text())
    config = {
        "grading_protocol": GRADING_PROTOCOL,
        "checkpoint": args.checkpoint,
        "backend": args.backend,
        "workflow": args.workflow,
        "seed": args.seed,
        "timeout": args.timeout,
        "memory_mb": args.memory_mb,
        "gpu_count": args.gpu_count,
        "public_timeout": args.public_timeout,
        "public_output_chars": args.public_output_chars,
        "manifest": manifest,
    }
    if args.workers != 1:
        config["workers"] = args.workers
    if args.revision:
        config["revision"] = args.revision
    if args.rollout_gpu:
        config["rollout_gpu"] = args.rollout_gpu
    # flock covers concurrent invocations. Persist a committed generation before private grading so an
    # infrastructure retry cannot generate a second candidate for the same condition.
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config_path = root / "config.json"
        if config_path.exists() and json.loads(config_path.read_text()) != config:
            raise ValueError("output directory belongs to a different evaluation run")
        save_json(config_path, config)
        source = scorer_source(args.scorer_file) if getattr(args, "scorer_file", None) else scorer_source()
        prelude = function_prelude(source)
        verify_grader(spec, source, args.timeout, prelude)
        generate = VllmGenerator(args.endpoint, args.checkpoint, rollout_gpu=args.rollout_gpu)
        if args.revision:
            generate.verify_revision(args.revision)
        def evaluate_problem(row):
            key = evaluation_key(row)
            key_bytes = json.dumps(key, separators=(",", ":")).encode()
            prefix = hashlib.sha256(key_bytes).hexdigest()
            path = root / (prefix + ".json")
            candidate_path = root / (prefix + ".candidate.json")
            if path.exists():
                return json.loads(path.read_text())
            public = decode_test_payload(row["public_test_cases"])
            fn_name = json.loads(row["metadata"]).get("func_name")
            if not candidate_path.exists():
                statement = format_titled_statement(row)
                if row.get("starter_code"):
                    statement += "\n\nStarter code:\n```python\n" + row["starter_code"] + "\n```"
                for test in public:
                    statement += f"\n\nExample input:\n{test['input']}\nExpected output:\n{test['output']}"
                observe = partial(observe_public, tests=public, fn_name=fn_name, spec=spec, prelude=prelude)

                episode_seed = int.from_bytes(hashlib.sha256(key_bytes + str(args.seed).encode()).digest()[:4], "big")
                episode = run_episode(statement, args.workflow, episode_seed, generate, observe)
                save_json(candidate_path, asdict(episode))
            candidate = json.loads(candidate_path.read_text())
            private = decode_test_payload(row["private_test_cases"])
            start = time.monotonic()
            verdict = grade(
                sandbox, source, candidate["turns"][-1]["program"], public + private, fn_name, args.timeout
            )
            seconds = candidate["wall_seconds"] + time.monotonic() - start
            completions = [turn["completion"] for turn in candidate["turns"]]
            record = dict(
                checkpoint=args.checkpoint,
                workflow=args.workflow,
                seed=args.seed,
                platform=key[0],
                question_id=key[1],
                difficulty=row["difficulty"],
                seconds=seconds,
                input_tokens=sum(len(c["prompt_token_ids"]) for c in completions),
                output_tokens=sum(len(c["sampled_token_ids"]) for c in completions),
                **verdict,
            )
            if args.workers == 1:
                record["serving_gpu_hours"] = args.gpu_count * seconds / 3600
            save_json(path, record)
            return record

        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            data_file = getattr(args, "data_file", None)
            rows = read_rows(manifest, data_file) if data_file else read_rows(manifest)
            records = list(pool.map(evaluate_problem, rows))
        save_json(
            root / "results.json",
            {
                "manifest": manifest,
                "config": config,
                "verdicts": records,
                "pass_at_1": sum(r["passed"] for r in records) / len(records),
                "evaluation_invocation_seconds": time.monotonic() - started,
                **({"serving_gpu_hours": sum(r["serving_gpu_hours"] for r in records)} if args.workers == 1 else {}),
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True, help="Model name of the running vLLM server")
    parser.add_argument("--revision", help="Expected immutable model revision or native checkpoint alias")
    parser.add_argument("--backend", choices=("bubblewrap",), default="bubblewrap")
    parser.add_argument("--scorer-file", type=Path, help="Local copy of the pinned LiveCodeBench scorer")
    parser.add_argument("--data-file", type=Path, help="Local copy of the pinned test6.jsonl dataset")
    parser.add_argument("--endpoint", default="http://localhost:8000/v1")
    parser.add_argument("--workflow", choices=WORKFLOWS, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu-count", type=int, required=True, help="Number of GPUs dedicated to serving this run")
    parser.add_argument("--rollout-gpu", choices=("H100", "H200", "B200"), help="GPU for one compact private Modal replica")
    parser.add_argument("--timeout", type=int, default=6)
    parser.add_argument("--public-timeout", type=float, default=5.0)
    parser.add_argument("--public-output-chars", type=int, default=65536)
    parser.add_argument("--memory-mb", type=int, default=1024)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1, help="Concurrent problems per replica")
    args = parser.parse_args()
    if min(args.timeout, args.memory_mb, args.gpu_count) <= 0:
        parser.error("timeout, memory, and serving GPU count must be positive")
    if args.rollout_gpu and (not args.endpoint.startswith("modal://") or args.gpu_count != 1):
        parser.error("--rollout-gpu requires a Modal replica endpoint and --gpu-count 1")
    spec = build_competition_grading(
        args.backend,
        timeout=args.public_timeout,
        memory_limit_mb=args.memory_mb,
        max_output_size=args.public_output_chars,
    )
    try:
        evaluate(args, spec)
    finally:
        spec.sandbox.close()


if __name__ == "__main__":
    main()
