"""Convert pinned official harness artifacts to the paired supplemental report format."""

import argparse
import json
import math
from datetime import datetime
from itertools import chain
from pathlib import Path

from competition.swarm_external_eval import verify_checkout
from competition.swarm_supplemental_report import ARMS

HARBOR = ("swe-bench-pro", "terminal-bench-2.1")
SUITES = ("swe-bench-verified", *HARBOR, "scicode", "livecodebench-pro")
FAILED_SUBMISSION = {
    "Wrong Answer", "Presentation Error", "Compile Error", "Compilation Error", "Runtime Error",
    "Time Limit Exceeded", "Memory Limit Exceeded", "Output Limit Exceeded",
}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _verified(report):
    for status, score in (("resolved", 1), ("unresolved", 0), ("empty_patch", 0), ("error", None)):
        for key in report[f"{status}_ids"]:
            if key in report["infra_failure_ids"] or key in report["ambiguous_failure_ids"]:
                yield key, {"score": None, "error": "unverified infrastructure outcome"}
            else:
                yield key, {"score": score, "error": status if score is None else None}


def _harbor(job):
    for path in sorted(job.glob("*/result.json")):
        trial = _read(path)
        start, finish = trial.get("started_at"), trial.get("finished_at")
        latency = (datetime.fromisoformat(finish) - datetime.fromisoformat(start)).total_seconds() if start and finish else None
        score = ((trial.get("verifier_result") or {}).get("rewards") or {}).get("reward")
        yield trial["task_name"], {
            "score": score, "latency_seconds": latency, "cost_usd": (trial.get("agent_result") or {}).get("cost_usd"),
            "error": (trial.get("exception_info") or {}).get("exception_type") if score is None else None,
        }


def _scicode(log):
    for sample in log["samples"]:
        scores = sample.get("scores") or {}
        score = (scores.get("scicode_scorer") or {}).get("value", {}).get("Problem Correctness")
        yield str(sample["id"]), {
            "score": None if sample.get("error") else score,
            "latency_seconds": sample.get("total_time"),
        }


def _livecodebench_pro(results):
    for record in results:
        verdict = record["judge_result"]
        score = None
        if verdict == "Accepted":
            score = 1
        elif verdict in FAILED_SUBMISSION or (
            verdict == "Judge Failed" and isinstance(record.get("text_response"), str) and not record.get("code")
        ):
            score = 0
        yield f"{record['platform']}:{record['problem_id']}", {"score": score, "error": verdict if score is None else None}


def import_results(suite, frozen, arm, *input_paths):
    if suite in HARBOR:
        raw = chain.from_iterable(map(_harbor, input_paths))
    else:
        parse = {"swe-bench-verified": _verified, "scicode": _scicode, "livecodebench-pro": _livecodebench_pro}[suite]
        raw = chain.from_iterable(parse(_read(path)) for path in input_paths)
    frozen_ids = frozen["task_ids"]
    by_task = {}
    for key, values in raw:
        if key not in frozen_ids or key in by_task:
            raise ValueError(f"{suite} artifact has an unfrozen or duplicate task ID: {key}")
        score = values.get("score")
        if score is not None and (type(score) not in (int, float) or not 0 <= score <= 1):
            raise ValueError(f"{suite}/{key} has an out-of-range score")
        for field in ("latency_seconds", "cost_usd"):
            metric = values.get(field)
            if metric is not None and (type(metric) not in (int, float) or not math.isfinite(metric) or metric < 0):
                raise ValueError(f"{suite}/{key} has an invalid {field}")
        by_task[key] = values
    return [
        {"suite": suite, "task_id": key, "arm": arm, "harness_revision": frozen["harness_revision"],
         **by_task.get(key, {"score": None, "error": "missing harness result"})}
        for key in frozen_ids
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("arm", choices=ARMS)
    for flag in ("manifest", "harness", "output"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path, action="append", help="Repeat for split-specific artifacts")
    args = parser.parse_args()
    frozen = _read(args.manifest)["suites"][args.suite]
    verify_checkout(args.harness, frozen["harness_revision"])
    rows = import_results(args.suite, frozen, args.arm, *args.input)
    with args.output.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
