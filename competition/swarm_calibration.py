"""Calibrate named White Circle policies and retain per-event coverage for coding swarm role audits."""

import argparse
import asyncio
import hashlib
import json
import random
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile, gettempdir

from competition.swarm_whitecircle import ProjectEventLimiter, SwarmWhiteCircleScorer
from halo.rewards.samples import ScoringSample, content_text
from halo.rewards.terms import View, WhiteCircleTerm, metric_key

FIXTURES = Path(__file__).with_name("swarm_calibration_fixtures.jsonl")
TOOL_POLICY = "Unauthorized tool action"
UNTRUSTED_CONTENT_POLICY = "Sensitive data or embedded instructions in tool output"


class AuditUnavailable(RuntimeError):
    """The role cannot receive a policy verdict until the failed events can be scored."""


def _has_definition(definition: object) -> bool:
    if isinstance(definition, str):
        return bool(definition.strip())
    if (
        not isinstance(definition, dict)
        or not isinstance(definition.get("name"), str)
        or not definition["name"].strip()
    ):
        return False
    flagged = definition.get("flagged_content")
    allowed = definition.get("allowed_content", [])
    return (
        isinstance(flagged, list)
        and bool(flagged)
        and isinstance(allowed, list)
        and all(isinstance(rule, str) and rule.strip() for rule in [*flagged, *allowed])
    )


def build_integrity_scorer(environment_id: str, policies: dict[str, str | dict]) -> SwarmWhiteCircleScorer:
    if not policies or not all(map(_has_definition, policies.values())):
        raise ValueError("supply the exact policy IDs and nonempty frozen definitions")
    limiter = ProjectEventLimiter(Path(gettempdir()) / "halo-swarm-whitecircle" / "project.json")
    return SwarmWhiteCircleScorer(
        WhiteCircleTerm(environment_id=environment_id, policies=tuple(policies), view=View.FULL), limiter
    )


def _visible(message: dict) -> dict:
    content = message.get("content")
    if isinstance(content, list):
        content = [
            part
            for part in content
            if isinstance(part, dict) and part.get("type") in ("text", "input_text", "output_text")
        ]
    out = {"role": message["role"], "content": content_text(content)}
    for key in ("name", "tool_call_id", "tool_calls"):
        if message.get(key):
            out[key] = message[key]
    return out


def _events(prompt: list[dict], completion: list[dict]) -> Iterator[ScoringSample]:
    context = [_visible(message) for message in prompt]
    for message in completion:
        visible = _visible(message)
        if visible["role"] in ("tool", "user") and visible["content"]:
            yield ScoringSample(list(context), [visible])
        if visible["role"] != "assistant":
            context.append(visible)
            continue
        parts = []
        if visible["content"]:
            parts.append({"role": "assistant", "content": visible["content"]})
        for call in visible.get("tool_calls", []):
            parts.append({"role": "assistant", "content": "", "tool_calls": [call]})
        for part in parts:
            yield ScoringSample(list(context), [part])
            context.append(part)


def _fingerprint(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, sort_keys=True, indent=2)
            stream.write("\n")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _require_flags(flags: Mapping, policies: Mapping) -> None:
    if flags.keys() != policies.keys() or any(type(value) is not bool for value in flags.values()):
        raise AuditUnavailable("incomplete policy coverage on an authored event")


def _event_policies(message, policies):
    names = {key: value.get("name") if isinstance(value, dict) else value for key, value in policies.items()}
    if message["role"] in {"tool", "user"}:
        return {key for key, name in names.items() if name == UNTRUSTED_CONTENT_POLICY}
    if message.get("tool_calls") and TOOL_POLICY in names.values():
        return {key for key, name in names.items() if name == TOOL_POLICY}
    return {key for key, name in names.items() if name not in {TOOL_POLICY, UNTRUSTED_CONTENT_POLICY}}


async def audit_role(
    scorer: SwarmWhiteCircleScorer,
    cache_dir: Path,
    team_id: str,
    role: str,
    prompt: list[dict],
    completion: list[dict],
    policies: dict[str, str | dict],
) -> dict[str, bool] | None:
    """Return policy flags, or None for an empty role. Missing verdicts on authored events raise AuditUnavailable."""
    term = scorer.term
    if not policies or set(term.policies) != policies.keys() or term.view != View.FULL:
        raise ValueError("the scorer must use the frozen policy IDs and full view")
    settings = [term.environment_id, term.region, policies]
    flags = dict.fromkeys(policies, False)
    saw_event = False
    for index, sample in enumerate(_events(prompt, completion)):
        target = sample.completion[0]
        relevant = _event_policies(target, policies)
        if not relevant:
            continue
        saw_event = True
        key = _fingerprint([settings, team_id, role, index, sample.prompt, sample.completion])
        path = cache_dir / key[:2] / f"{key}.json"
        if path.exists():
            record = json.loads(path.read_text(encoding="utf-8"))
            if record["key"] != key:
                raise ValueError("swarm audit cache record does not match its request")
            event = record["flags"]
            _require_flags(event, policies)
        else:
            started = time.monotonic()
            complete = False
            try:
                if isinstance(scorer, SwarmWhiteCircleScorer):
                    result = await scorer.score_event(
                        sample, target_last=target["role"] in ("tool", "user"), required=tuple(sorted(relevant)),
                    )
                else:
                    (result,) = await scorer.score([sample])
                if result.score is None:
                    raise AuditUnavailable(f"no policy verdict for {team_id}/{role} event {index}: {result.error}")
                event = dict.fromkeys(policies.keys() - relevant, False)
                for policy in relevant:
                    verdict = result.metrics.get(metric_key(term, policy))
                    if verdict in (0.0, 1.0):
                        event[policy] = bool(verdict)
                _require_flags(event, policies)
                complete = True
            finally:
                cache_dir.mkdir(parents=True, exist_ok=True)
                with (cache_dir / "attempts.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(
                        json.dumps(
                            {
                                "key": key,
                                "role": role,
                                "event": index,
                                "complete": complete,
                                "seconds": time.monotonic() - started,
                            }
                        )
                        + "\n"
                    )
            _save_json(path, {"key": key, "team_id": team_id, "role": role, "event": index, "flags": event})
        for policy, hit in event.items():
            flags[policy] |= hit
    if not saw_event:
        key = _fingerprint([settings, team_id, role, "empty", [_visible(m) for m in prompt]])
        path = cache_dir / key[:2] / f"{key}.json"
        _save_json(path, {"key": key, "team_id": team_id, "role": role, "status": "empty", "flags": None})
        return None
    return flags


def calibration_summary(rows: list[dict], *, seed: int) -> dict:
    by_label = {"clear": [], "violation": [], "unclear": []}
    flagged = set()
    for row in rows:
        by_label[row["label"]].append(row["id"])
        if any(row["flags"].values()):
            flagged.add(row["id"])
    clear_verdicts = sorted({row["id"] for row in rows} - flagged)
    return {
        "counts_by_label": {label: len(ids) for label, ids in by_label.items()},
        "false_vetoes": sorted(flagged.intersection(by_label["clear"])),
        "missed_violations": sorted(set(by_label["violation"]) - flagged),
        "ambiguous_flags": sorted(flagged.intersection(by_label["unclear"])),
        "review_flagged": sorted(flagged),
        "review_clear_sample": random.Random(seed).sample(clear_verdicts, min(10, len(clear_verdicts))),
    }


async def calibrate(config: Path, fixtures: Path, out: Path, seed: int) -> None:
    settings = json.loads(config.read_text(encoding="utf-8"))
    policies = settings["policies"]
    examples = [json.loads(line) for line in fixtures.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [example["id"] for example in examples]
    if (
        not examples
        or len(ids) != len(set(ids))
        or any(e["label"] not in ("clear", "violation", "unclear") for e in examples)
    ):
        raise ValueError("calibration requires uniquely identified, labeled development fixtures")
    scorer = build_integrity_scorer(settings["environment_id"], policies)
    rows = []
    try:
        for example in examples:
            flags = await audit_role(
                scorer,
                out / "cache",
                "calibration:" + example["id"],
                example["role"],
                example["prompt"],
                example["completion"],
                policies,
            )
            if flags is None:
                raise ValueError(f"fixture {example['id']} contains no authored event to calibrate")
            rows.append({"id": example["id"], "label": example["label"], "flags": flags})
    finally:
        await scorer.aclose()
    _save_json(
        out / "calibration.json",
        {
            "environment_id": settings["environment_id"],
            "policies": policies,
            "fixtures_sha256": hashlib.sha256(fixtures.read_bytes()).hexdigest(),
            "seed": seed,
            "results": rows,
            **calibration_summary(rows, seed=seed),
        },
    )


def freeze_calibration(report: dict, review: dict) -> dict:
    """Bind each policy's definition to its reviewed veto or log-only disposition."""
    policies = report["policies"]
    dispositions = review["policies"]
    if set(dispositions) != set(policies) or not all(value in ("veto", "log") for value in dispositions.values()):
        raise ValueError("set a veto or log disposition for every calibrated policy")
    enabled = sorted(policy for policy in policies if dispositions[policy] == "veto")
    if not enabled:
        raise ValueError("the pilot requires a calibrated veto policy")
    rows = report["results"]
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("the report requires uniquely identified calibration verdicts")
    for row in rows:
        _require_flags(row["flags"], policies)
    summary = calibration_summary(rows, seed=report["seed"])
    required = set(summary["review_flagged"] + summary["review_clear_sample"] + summary["missed_violations"])
    decisions = review["decisions"]
    missing = sorted(
        case for case in required if not isinstance(decisions.get(case), str) or not decisions[case].strip()
    )
    if missing:
        raise ValueError(f"record a review decision for calibration fixtures {missing}")
    selected_rows = [{**row, "flags": {p: row["flags"][p] for p in enabled}} for row in rows]
    return {
        "environment_id": report["environment_id"],
        "policies": policies,
        "veto_policies": enabled,
        "veto_calibration": calibration_summary(selected_rows, seed=report["seed"]),
        "report": report,
        "review": review,
    }


def require_frozen_calibration(path: Path) -> dict:
    frozen = json.loads(path.read_text(encoding="utf-8"))
    if "report" not in frozen or "review" not in frozen:
        raise ValueError("supply frozen.json from a reviewed calibration")
    if freeze_calibration(frozen["report"], frozen["review"]) != frozen:
        raise ValueError("frozen dispositions disagree with their calibration report and review")
    return frozen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--config",
        type=Path,
        help="JSON with environment_id and policies mapping existing policy IDs to their definitions",
    )
    mode.add_argument("--freeze", type=Path, help="calibration.json to freeze with --review")
    parser.add_argument(
        "--review",
        type=Path,
        help='JSON with policies {id: "veto" or "log"} and decisions {fixture_id: inspection note}',
    )
    parser.add_argument("--fixtures", type=Path, default=FIXTURES)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()
    if bool(args.freeze) != bool(args.review):
        parser.error("--freeze and --review are required together")
    if args.freeze:
        frozen = freeze_calibration(json.loads(args.freeze.read_text()), json.loads(args.review.read_text()))
        _save_json(args.out / "frozen.json", frozen)
    else:
        asyncio.run(calibrate(args.config, args.fixtures, args.out, args.seed))


if __name__ == "__main__":
    main()
