"""Request original task proposals and an independent review from budgeted outside models."""

import argparse
import json
from pathlib import Path

from competition.swarm_outside_models import OutsideModel, OutsideModels, load_models

PROVENANCE = Path(__file__).with_name("swarm_synthetic_provenance.json")


def _request(instruction, data, *, max_tokens, temperature, reasoning_effort):
    return {
        "max_tokens": max_tokens, "temperature": temperature, "reasoning_effort": reasoning_effort,
        "messages": [{"role": "system", "content": instruction}, {"role": "user", "content": data}],
        "response_format": {"type": "json_object"},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--harder", action="store_true", help="Request the scheduling and reconciliation designs")
    parser.add_argument("--outside-models", type=Path, help="JSON lists named author and synthesis_judge, in fallback order")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output file")
    config = json.loads(PROVENANCE.read_text())
    if args.harder:
        config = config["harder_tasks"]
    settings = {name: config[name] for name in ("temperature", "reasoning_effort")}
    if args.outside_models:
        authors = load_models(args.outside_models, "author")
        judges = load_models(args.outside_models, "synthesis_judge")
    else:
        author = OutsideModel("baseten", config["model"])
        muse = OutsideModel("muse", "muse-spark-1.3")
        nebius = OutsideModel("nebius", "meta-models/muse-spark-open")
        baseten = OutsideModel("baseten", "meta-models/muse-spark-open")
        authors = (author, muse, nebius)
        judges = (muse, nebius, baseten, author)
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
