"""Render static swarm role prompts on CPU and compare with engine-captured IDs."""

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path

from competition.swarm_pilot import _rows, _statement
from competition.swarm_role_workspaces import WORKSPACE_FAMILIES, RoleWorkspaces, workspace_prompt
from halo.data.chat_render import render_generation_prompt, tokenize_rendered
from halo.environments.tasks.coding.swarm_episode import coding_role_messages

TEMPLATE = "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
CONTEXT_LIMIT = 16384
logger = logging.getLogger(__name__)


def _sha256(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=True, sort_keys=True).encode()).hexdigest()


def build_prompt_cache(tokenizer, rows, *, tools, template_kwargs, context_limit, reviewer_tokens):
    """Cache only static prompts. The reviewer entry omits the drafts and is a context budget check."""
    records = {}
    for problem, row in rows.items():
        entries = {}
        task_tools = tools if row.get("family") in WORKSPACE_FAMILIES else None
        for role, final, budget in (("explorer", False, 2048), ("reviewer", True, reviewer_tokens)):
            if row.get("family") in WORKSPACE_FAMILIES:
                prompt = workspace_prompt(_statement(row), row["workspace"], [], final)
            else:
                prompt = coding_role_messages(_statement(row), "swarm", [], final)
            rendered = render_generation_prompt(tokenizer, prompt, tools=task_tools, **template_kwargs)
            ids = tokenize_rendered(tokenizer, rendered, for_generation=True, truncation=False, padding=False)["input_ids"]
            if len(ids) + budget > context_limit:
                raise ValueError(f"{problem}/{role} exceeds the context limit before any dynamic observations")
            entries[role] = {"prompt_sha256": _sha256(prompt), "token_ids": ids, "length": len(ids)}
        records[problem] = entries
    return {
        "tokenizer_sha256": _sha256([tokenizer.backend_tokenizer.to_str(), tokenizer.special_tokens_map]),
        "template_sha256": _sha256(tokenizer.chat_template),
        "tool_schema_sha256": _sha256(tools),
        "template_kwargs": template_kwargs,
        "problems": records,
    }


def verify_first_turn(cache, problem, prompt_ids):
    expected = cache["problems"][problem]["explorer"]["token_ids"]
    if list(prompt_ids) != expected:
        raise ValueError(f"{problem} explorer prompt token IDs differ between the cache and vLLM")


def prepare_prompt_cache(model, rows, *, reviewer_tokens):
    from transformers import AutoTokenizer  # noqa: PLC0415 - tokenizers are only loaded when building the CPU cache.

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    tokenizer.chat_template = (Path(__file__).resolve().parents[1] / TEMPLATE).read_text()
    workspace_tools = any(row.get("family") in WORKSPACE_FAMILIES for row in rows.values())
    live_search = any("search_web" in row.get("workspace", {}).get("tools", ()) for row in rows.values())
    tools = RoleWorkspaces(live_search=live_search).registry.to_openai_tools() if workspace_tools else None
    return build_prompt_cache(
        tokenizer, rows, tools=tools, template_kwargs={}, context_limit=CONTEXT_LIMIT, reviewer_tokens=reviewer_tokens,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local pinned Glimmer snapshot")
    parser.add_argument("--public-data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reviewer-tokens", type=int, default=4096)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    rows = _rows(args.public_data)
    started = time.monotonic()
    cache = prepare_prompt_cache(args.model, rows, reviewer_tokens=args.reviewer_tokens)
    elapsed = time.monotonic() - started
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(cache, stream, sort_keys=True)
        stream.write("\n")
    logger.info("CPU tokenizer load, render, and tokenization for %d problems took %.3fs", len(rows), elapsed)


if __name__ == "__main__":
    main()
