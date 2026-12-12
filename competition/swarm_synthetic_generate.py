"""Request original task proposals and an independent review from budgeted outside models."""

import argparse
import json
from pathlib import Path

from competition.swarm_outside_models import OutsideModels, load_models

PROVENANCE = Path(__file__).with_name("swarm_synthetic_provenance.json")
OUTSIDE_MODELS = Path(__file__).with_name("swarm_provider_models.json")


def _request(instruction, data, *, max_tokens, temperature, reasoning_effort):
    return {
        "max_tokens": max_tokens, "temperature": temperature, "reasoning_effort": reasoning_effort,
        "messages": [{"role": "system", "content": instruction}, {"role": "user", "content": data}],
        "response_format": {"type": "json_object"},
    }


_TASK_KEYS = {"slug", "statement", "public", "private", "fresh", "reference"}
_ROUND_TWO_KEYS = {
    "scientific": _TASK_KEYS,
    "service": {"slug", "statement", "fixture_files", "expected_files", "rules"},
    "terminal": {"slug", "statement", "fixture_files", "expected_files", "solution_commands"},
}


def _checked_tasks(reply, expected, family):
    candidates = json.loads(reply["choices"][0]["message"]["content"])
    tasks = candidates["tasks"]
    slugs = {task["slug"] for task in tasks}
    if len(tasks) != expected or len(slugs) != expected or any(set(task) != _TASK_KEYS for task in tasks):
        raise ValueError(f"Expected {expected} distinct complete {family} task proposals")
    for task in tasks:
        task["family"] = family
    return tasks


def _checked_reviews(reply, slugs):
    reviews = json.loads(reply["choices"][0]["message"]["content"])
    if len(reviews["reviews"]) != len(slugs) or {review["slug"] for review in reviews["reviews"]} != slugs:
        raise ValueError("Expected one independent review for each proposal")
    return reviews["reviews"]


def _generate_programs(config, authors, judges, routes):
    """Author and independently review harder scientific and contest program tasks."""
    result = {"tasks": [], "reviews": [], "author": {}, "judge": {}, "usage": {}}
    for family, expected in config["families"].items():
        section = config[family]
        settings = {name: section[name] for name in ("temperature", "reasoning_effort")}
        author, author_reply = routes.run(authors, _request(
            section["author_instruction"],
            section.get("author_input", "Generate the independent original designs."),
            max_tokens=section["author_max_tokens"], **settings,
        ))
        tasks = _checked_tasks(author_reply, expected, family)
        judge, judge_reply = routes.run(judges, _request(
            section["judge_instruction"], json.dumps({"tasks": tasks}),
            max_tokens=section["judge_max_tokens"], **settings,
        ), exclude=author.identity)
        result["tasks"].extend(tasks)
        result["reviews"].extend(_checked_reviews(judge_reply, {task["slug"] for task in tasks}))
        result["author"][family] = {"provider": author.provider, "model": author.model}
        result["judge"][family] = {"provider": judge.provider, "model": judge.model}
        result["usage"][family] = {"author": author_reply.get("usage"), "judge": judge_reply.get("usage")}
    result["provider_accounting"] = routes.snapshot()
    return result


def _generate_round_two(config, authors, judges, routes):
    """Author and independently review the second round of harder designs, one request per family."""
    result = {family: {"tasks": [], "reviews": []} for family in config["families"]}
    meta = {"author": {}, "judge": {}, "usage": {}}
    for family, expected in config["families"].items():
        section = config[family]
        settings = {name: section[name] for name in ("temperature", "reasoning_effort")}
        author, author_reply = routes.run(authors, _request(
            section["author_instruction"], section["author_input"],
            max_tokens=section["author_max_tokens"], **settings,
        ))
        candidates = json.loads(author_reply["choices"][0]["message"]["content"])
        tasks = candidates["tasks"]
        keys = _ROUND_TWO_KEYS[family]
        if len(tasks) != expected or len({task["slug"] for task in tasks}) != expected:
            raise ValueError(f"Expected {expected} distinct {family} task proposals")
        if any(set(task) != keys for task in tasks):
            raise ValueError(f"Each {family} proposal must hold exactly the keys {sorted(keys)}")
        judge, judge_reply = routes.run(judges, _request(
            section["judge_instruction"], json.dumps({"tasks": tasks}),
            max_tokens=section["judge_max_tokens"], **settings,
        ), exclude=author.identity)
        reviews = json.loads(judge_reply["choices"][0]["message"]["content"])
        slugs = {task["slug"] for task in tasks}
        if len(reviews["reviews"]) != expected or {review["slug"] for review in reviews["reviews"]} != slugs:
            raise ValueError("Expected one independent review for each proposal")
        result[family]["tasks"] = tasks
        result[family]["reviews"] = reviews["reviews"]
        meta["author"][family] = {"provider": author.provider, "model": author.model}
        meta["judge"][family] = {"provider": judge.provider, "model": judge.model}
        meta["usage"][family] = {"author": author_reply.get("usage"), "judge": judge_reply.get("usage")}
    return {**result, **meta, "provider_accounting": routes.snapshot()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--harder", action="store_true", help="Request the scheduling and reconciliation designs")
    mode.add_argument("--programs", action="store_true", help="Request harder scientific and contest program designs")
    mode.add_argument(
        "--round-two", action="store_true", help="Request the efficiency-bound and workspace designs of round two"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--outside-models", type=Path, default=OUTSIDE_MODELS,
        help="JSON lists named author and synthesis_judge, in fallback order",
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output file")
    config = json.loads(PROVENANCE.read_text())
    if args.programs:
        authors = load_models(args.outside_models, "author")
        judges = load_models(args.outside_models, "synthesis_judge")
        routes = OutsideModels(authors + judges)
        with args.out.open("x") as stream:
            json.dump(_generate_programs(config["programmatic_harder"], authors, judges, routes), stream, indent=2)
            stream.write("\n")
        return
    if args.round_two:
        authors = load_models(args.outside_models, "author")
        judges = load_models(args.outside_models, "synthesis_judge")
        routes = OutsideModels(authors + judges)
        with args.out.open("x") as stream:
            json.dump(_generate_round_two(config["harder_round_two"], authors, judges, routes), stream, indent=2)
            stream.write("\n")
        return
    if args.harder:
        config = config["harder_tasks"]
    settings = {name: config[name] for name in ("temperature", "reasoning_effort")}
    authors = load_models(args.outside_models, "author")
    judges = load_models(args.outside_models, "synthesis_judge")
    routes = OutsideModels(authors + judges)
    author, author_reply = routes.run(authors, _request(
        config["author_instruction"],
        config.get("author_input", "Generate the four independent original designs."),
        max_tokens=config["author_max_tokens"], **settings,
    ))
    candidates = json.loads(author_reply["choices"][0]["message"]["content"])
    tasks = candidates["tasks"]
    slugs = {task["slug"] for task in tasks}
    expected = 2 if args.harder else 4
    if len(tasks) != expected or len(slugs) != expected:
        raise ValueError(f"Expected {expected} distinct original task proposals")
    if args.harder:
        for family, task in zip(("service", "artifact"), tasks, strict=True):
            task["family"] = family
    judge, judge_reply = routes.run(judges, _request(
        config["judge_instruction"], json.dumps(candidates),
        max_tokens=config["judge_max_tokens"], **settings,
    ), exclude=author.identity)
    reviews = json.loads(judge_reply["choices"][0]["message"]["content"])
    if len(reviews["reviews"]) != expected or {review["slug"] for review in reviews["reviews"]} != slugs:
        raise ValueError("Expected one independent review for each proposal")
    with args.out.open("x") as stream:
        json.dump(
            {
                "model": author.model, **candidates, **reviews,
                "author": {"provider": author.provider, "model": author.model},
                "judge": {"provider": judge.provider, "model": judge.model},
                "usage": {"author": author_reply.get("usage"), "judge": judge_reply.get("usage")},
                "provider_accounting": routes.snapshot(),
            },
            stream, indent=2,
        )
        stream.write("\n")


if __name__ == "__main__":
    main()
