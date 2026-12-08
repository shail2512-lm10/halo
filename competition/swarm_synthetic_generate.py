"""Request original task proposals and a separate design review from Baseten."""

import argparse
import json
import os
from pathlib import Path

from competition.swarm_wildclaw import JUDGE_KEYS, JUDGE_URLS, _post

PROVENANCE = Path(__file__).with_name("swarm_synthetic_provenance.json")


def _request(model, key, instruction, data, *, max_tokens, temperature, reasoning_effort):
    payload = {
        "model": model, "max_tokens": max_tokens, "temperature": temperature, "reasoning_effort": reasoning_effort,
        "messages": [{"role": "system", "content": instruction}, {"role": "user", "content": data}],
        "response_format": {"type": "json_object"},
    }
    reply = _post(JUDGE_URLS["baseten"] + "/chat/completions", key, payload)
    return json.loads(reply["choices"][0]["message"]["content"]), reply["usage"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--harder", action="store_true", help="Request the scheduling and reconciliation designs")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output file")
    key = os.environ.get(JUDGE_KEYS["baseten"])
    if not key:
        parser.error("set BASETEN_API_KEY")
    config = json.loads(PROVENANCE.read_text())
    if args.harder:
        config = config["harder_tasks"]
    settings = {name: config[name] for name in ("temperature", "reasoning_effort")}
    model = config["model"]
    candidates, author_usage = _request(
        model, key, config["author_instruction"],
        config.get("author_input", "Generate the four independent original designs."),
        max_tokens=config["author_max_tokens"], **settings,
    )
    tasks = candidates["tasks"]
    slugs = {task["slug"] for task in tasks}
    expected = 2 if args.harder else 4
    if len(tasks) != expected or len(slugs) != expected:
        raise ValueError(f"Expected {expected} distinct original task proposals")
    if args.harder:
        for family, task in zip(("service", "artifact"), tasks, strict=True):
            task["family"] = family
    reviews, judge_usage = _request(
        model, key, config["judge_instruction"], json.dumps(candidates),
        max_tokens=config["judge_max_tokens"], **settings,
    )
    if len(reviews["reviews"]) != expected or {review["slug"] for review in reviews["reviews"]} != slugs:
        raise ValueError("Expected one independent review for each proposal")
    with args.out.open("x") as stream:
        json.dump(
            {"model": model, **candidates, **reviews, "usage": {"author": author_usage, "judge": judge_usage}},
            stream, indent=2,
        )
        stream.write("\n")


if __name__ == "__main__":
    main()
