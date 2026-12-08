"""Verify the training references and regrade accepted pilot programs on withheld generated inputs."""

import argparse
import fcntl
import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from functools import partial
from itertools import batched
from pathlib import Path
from tempfile import NamedTemporaryFile

from competition.swarm_daytona import build_competition_grading
from competition.swarm_role_workspaces import WORKSPACE_FAMILIES, RoleWorkspaces
from halo.environments.sandbox.results import SandboxInfraError, run_reporting_faults
from halo.environments.tasks.coding.grading import GradingSpec
from halo.environments.tasks.coding.swarm_grading import private_passed
from halo.environments.tasks.coding.verdicts import find_stated_float_tolerance


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _save(path: Path, data: dict) -> None:
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as stream:
        temp = Path(stream.name)
        try:
            json.dump(data, stream, sort_keys=True, indent=2)
            stream.write("\n")
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _pairs(directory: Path, split: str = "train"):
    with (directory / f"{split}.jsonl").open() as public, (directory / f"{split}.private.jsonl").open() as private:
        seen = set()
        for public_line, private_line in zip(public, private, strict=True):
            row, hidden = json.loads(public_line), json.loads(private_line)
            key = row["problem_id"]
            if key != hidden["problem_id"] or key in seen:
                raise ValueError(f"unaligned or duplicate training problem ID {key}")
            seen.add(key)
            yield row, hidden
        if not seen:
            raise ValueError(f"the {split} split is empty")


def require_reference_preflight(
    path: Path,
    *,
    problem_ids,
    public_sha256: str,
    private_sha256: str,
    backend: str,
    timeout: float,
    memory_mb: int,
    output_chars: int,
) -> set[str]:
    report = _read(path)
    settings = {
        "public_sha256": public_sha256,
        "private_sha256": private_sha256,
        "backend": backend,
        "timeout": timeout,
        "memory_mb": memory_mb,
        "output_chars": output_chars,
    }
    if report["settings"] != settings:
        raise ValueError("preflight settings or data hashes differ from this run")
    passed, failed = set(report["passed"]), set(report["failed"])
    if (
        not passed | failed
        or passed & failed
        or passed | failed != set(problem_ids)
        or len(passed) != len(report["passed"])
        or len(failed) != len(report["failed"])
    ):
        raise ValueError("reference verdict coverage differs from the retained training split")
    return passed


def _grade_reference(row, hidden, spec):
    if row.get("family") in WORKSPACE_FAMILIES:
        fixture = row["workspace"]
        rubric = hidden["workspace"]

        def matches(action):
            with closing(spec.sandbox.open_session()) as session:
                for path, content in fixture["files"].items():
                    session.write_file(path, content)
                action(session)
                return RoleWorkspaces.grade(session, rubric, spec.sandbox)

        if matches(lambda session: None):
            return False
        if "advance_time" in fixture["tools"]:
            def advance(session, *, ticks):
                RoleWorkspaces._clock(fixture).advance(ticks, session)

            times = sorted({event["at"] for event in fixture["schedule"]})
            return sum(matches(partial(advance, ticks=tick)) for tick in times) == 1
        if "run_bash_command" in fixture["tools"] and "write_file" not in fixture["tools"]:
            def run(session, command):
                result = session.run(command, language="bash", timeout=5.0)
                if result.error:
                    raise SandboxInfraError("the terminal reference command could not run")

            return sum(matches(partial(run, command=command)) for command in fixture["commands"]) == 1

        def write_reference(session):
            for path, content in hidden["reference_files"].items():
                if "write_file" not in fixture["tools"] or path not in fixture["writable"]:
                    raise ValueError(f"the reference modifies a file outside the writable scope: {path}")
                session.write_file(path, content)

        return matches(write_reference)
    cases = row["public_tests"] + hidden["private_tests"]
    if row.get("family") == "scientific":
        tolerance = find_stated_float_tolerance(row["statement"])
        if tolerance is None:
            raise ValueError(f"scientific task {row['problem_id']} requires a declared numerical tolerance")
        return private_passed(hidden["reference"], cases, spec, tolerance=tolerance)
    return private_passed(hidden["reference"], cases, spec)


def preflight(data: Path, out: Path, settings: dict, spec: GradingSpec, workers: int = 1, split: str = "train") -> None:
    run, progress = out / "run.json", out / "verdicts.jsonl"
    if run.exists() and _read(run) != settings:
        raise ValueError("preflight resume settings differ; choose a new output directory")
    _save(run, settings)
    decisions = {}
    if progress.exists():
        for line in progress.read_text().splitlines():
            key, passed = json.loads(line)
            if key in decisions or type(passed) is not bool:
                raise ValueError("invalid reference preflight progress")
            decisions[key] = passed
    totals = {}
    with progress.open("a", encoding="utf-8") as stream, ThreadPoolExecutor(workers) as pool:
        for batch in batched(_pairs(data, split), workers * 2):
            pending = {}
            for row, hidden in batch:
                key = row["problem_id"]
                if key in decisions:
                    totals[key] = decisions[key]
                else:
                    future = pool.submit(_grade_reference, row, hidden, spec)
                    pending[future] = key
            for future in as_completed(pending):
                key = pending[future]
                passed = future.result()
                stream.write(json.dumps([key, passed]) + "\n")
                stream.flush()
                totals[key] = decisions[key] = passed
    if totals.keys() != decisions.keys():
        raise ValueError("the preflight cache contains IDs absent from this training split")
    _save(
        out / "preflight.json",
        {
            "settings": settings,
            "passed": sorted(k for k, v in totals.items() if v),
            "failed": sorted(k for k, v in totals.items() if not v),
        },
    )


def grade_fresh_cases(reference: str, candidate: str, fresh_inputs: list[str], spec: GradingSpec) -> bool:
    """Derive expected outputs inside isolation, then grade the committed candidate in fresh sessions."""
    if not spec.sandbox.isolated or not fresh_inputs:
        raise ValueError("independent regrading needs isolation and at least one fresh input")
    cases = []
    for stdin in fresh_inputs:
        run = run_reporting_faults(
            spec.sandbox.run, reference, stdin=stdin, timeout=spec.default_timeout, language="python"
        )
        if run.error:
            raise SandboxInfraError("reference backend unavailable; retry independent grading")
        if not run.ok or len(run.stdout) > spec.max_output_size:
            raise ValueError("reference failed on withheld input or exceeded the independent output limit")
        cases.append({"input": stdin, "output": run.stdout})
    return private_passed(candidate, cases, spec)


def _fresh(public: dict, private: dict) -> list[str]:
    seen = {" ".join(case["input"].split()) for case in public["public_tests"] + private["private_tests"]}
    distinct = []
    for stdin in private["fresh_inputs"]:
        normalized = " ".join(stdin.split())
        if normalized not in seen:
            seen.add(normalized)
            distinct.append(stdin)
    return distinct


def regrade(args, settings: dict, spec: GradingSpec) -> None:
    pilot = _read(args.pilot / "run.json")
    if any(pilot.get(key) != value for key, value in settings.items()):
        raise ValueError("pilot and independent regrade data or grading settings differ")
    summary = _read(args.pilot / "summary.json")
    if summary["problem_ids"] != pilot["problem_ids"]:
        raise ValueError("pilot summary and manifest have different problem IDs")
    accepted = []
    for index, problem_id in enumerate(pilot["problem_ids"]):
        for team in range(4):
            folder = args.pilot / f"p{index}-t{team}"
            verdict = _read(folder / "team.json")
            if verdict["problem_id"] != problem_id or verdict["reward"] not in (0, 1):
                raise ValueError(f"invalid team verdict in {folder}")
            if verdict["reward"] == 1:
                accepted.append((problem_id, folder))
    accepted_ids = {key for key, _ in accepted}
    available = {}
    ids = set()
    for row, hidden in _pairs(args.data):
        key = row["problem_id"]
        ids.add(key)
        if key in accepted_ids:
            inputs = _fresh(row, hidden)
            if inputs:
                available[key] = (hidden["reference"], inputs)
    eligible = require_reference_preflight(args.preflight, problem_ids=ids, **settings)
    if not eligible.issuperset(pilot["problem_ids"]):
        raise ValueError("pilot includes problems without passing preflight references")
    rng = random.Random(args.seed)
    pool = [(key, folder) for key, folder in accepted if key in available]
    sample = rng.sample(pool, min(args.sample_size, len(pool)))
    rows = []
    for key, folder in sample:
        reference, inputs = available[key]
        selected = rng.sample(inputs, min(len(inputs), args.max_cases))
        source = _read(folder / "episode.json")["turns"][-1]["program"]
        passed = grade_fresh_cases(reference, source, selected, spec)
        rows.append(
            {
                "problem_id": key,
                "team": folder.name,
                "program_sha256": hashlib.sha256(source.encode()).hexdigest(),
                "fresh_input_sha256": [hashlib.sha256(x.encode()).hexdigest() for x in selected],
                "passed": passed,
            }
        )
    _save(
        args.out / "regrade.json",
        {
            "settings": settings,
            "pilot_sha256": _digest(args.pilot / "run.json"),
            "preflight_sha256": _digest(args.preflight),
            "seed": args.seed,
            "requested_sample_size": args.sample_size,
            "max_cases": args.max_cases,
            "accepted": len(accepted),
            "accepted_without_fresh_inputs": len(accepted) - len(pool),
            "eligible": len(pool),
            "sample": rows,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "regrade"))
    for key in ("data", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--backend", choices=("bubblewrap", "modal", "daytona"), required=True)
    parser.add_argument("--timeout", type=float, default=5)
    parser.add_argument("--memory-mb", type=int, default=1024)
    parser.add_argument("--output-chars", type=int, default=65536)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--preflight", type=Path)
    parser.add_argument("--sample-size", type=int, default=10)
    parser.add_argument("--max-cases", type=int, default=4)
    parser.add_argument("--workers", type=int, default=1, help="Concurrent reference programs for preflight")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", choices=("train", "valid"), default="train")
    args = parser.parse_args()
    if args.workers < 1 or (args.mode == "regrade" and args.workers != 1):
        parser.error("--workers must be positive and applies to preflight only")
    if args.mode == "regrade" and not (
        args.split == "train" and args.pilot and args.preflight and args.sample_size > 0 and args.max_cases > 0
    ):
        parser.error("regrade requires --pilot, --preflight and positive sample-size and max-cases")
    settings = {
        "public_sha256": _digest(args.data / f"{args.split}.jsonl"),
        "private_sha256": _digest(args.data / f"{args.split}.private.jsonl"),
        "backend": args.backend,
        "timeout": args.timeout,
        "memory_mb": args.memory_mb,
        "output_chars": args.output_chars,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = build_competition_grading(
            args.backend,
            timeout=args.timeout,
            memory_limit_mb=args.memory_mb,
            max_output_size=args.output_chars,
            modal_workers=args.workers if args.backend == "modal" and args.workers > 4 else None,
        )
        with closing(spec.sandbox):
            if args.mode == "preflight":
                preflight(args.data, args.out, settings, spec, args.workers, args.split)
            else:
                regrade(args, settings, spec)


if __name__ == "__main__":
    main()
