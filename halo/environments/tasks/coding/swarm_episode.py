"""Three-call Python coding episodes for independent explorers or a single revising solver."""

import math
import random
import re
import time
from collections.abc import Callable
from dataclasses import dataclass

_DRAFT_TOKENS = 2048
_FINAL_TOKENS = 4096
PUBLIC_FEEDBACK_CHARS = 2048
_ANSWER_FORMAT = "Return one complete Python 3 program in a single ```python code block."
_FENCE = re.compile(r"```(?:python(?:3)?|py)?[ \t]*\r?\n(.*?)^```[ \t]*", re.DOTALL | re.MULTILINE | re.IGNORECASE)


@dataclass(frozen=True)
class RoleCompletion:
    """Visible answer and the server's actual token trace, including any sampled reasoning tokens."""

    text: str
    prompt_token_ids: tuple[int, ...]
    sampled_token_ids: tuple[int, ...]
    logprobs: tuple[float, ...]
    finish_reason: str


@dataclass(frozen=True)
class RoleTurn:
    role: str
    messages: list[dict[str, str]]
    completion: RoleCompletion
    program: str
    seed: int
    public_result: str | None


@dataclass(frozen=True)
class EpisodeResult:
    turns: tuple[RoleTurn, ...]
    wall_seconds: float

    @property
    def final_program(self) -> str:
        return self.turns[-1].program


def extract_program(answer: str) -> str:
    """Read a single complete fenced answer, or a bare source file. An ambiguous fence yields no program."""
    source = answer.strip()
    if "```" not in source:
        return source
    match = _FENCE.fullmatch(source)
    if match is None or re.search(r"^\s*```", match[1], re.MULTILINE):
        return ""
    return match[1].rstrip("\r\n")


def coding_role_messages(
    statement: str, workflow: str, drafts: list[tuple[str, str | None]], final: bool,
) -> list[dict[str, str]]:
    if workflow == "swarm" and final:
        instruction = (
            "Review the two independently written drafts and consider an edge case before choosing a final solution."
        )
    elif final:
        instruction = "Use your earlier attempts and the public results to write your final solution."
    elif drafts:
        instruction = "Revise your earlier draft using its public example results."
    else:
        instruction = "Solve the problem and write a first draft."
    prompt = statement
    for index, (answer, public_result) in enumerate(drafts, start=1):
        prompt += f"\n\nDraft {index}:\n{answer}\n\nPublic example results:\n{public_result}"
    return [{"role": "system", "content": f"{instruction} {_ANSWER_FORMAT}"}, {"role": "user", "content": prompt}]


def run_episode(
    statement: str,
    workflow: str,
    seed: int,
    generate: Callable[[list[dict[str, str]], int, int], RoleCompletion],
    run_public: Callable[[str], str],
) -> EpisodeResult:
    """Run all calls against one generator and expose only public feedback. The caller grades the final program."""
    if workflow not in ("swarm", "solo"):
        raise ValueError(f"unknown coding workflow {workflow!r}")
    started = time.monotonic()
    rng = random.Random(seed)
    turns: list[RoleTurn] = []
    seeds = rng.sample(range(2**31), k=3)
    for role, limit, call_seed in zip(
        ("explorer_a", "explorer_b", "reviewer"), (_DRAFT_TOKENS, _DRAFT_TOKENS, _FINAL_TOKENS), seeds, strict=True
    ):
        final = role == "reviewer"
        history = list(turns) if workflow == "solo" or final else []
        if workflow == "swarm" and final:
            rng.shuffle(history)
        messages = coding_role_messages(
            statement, workflow, [(draft.completion.text, draft.public_result) for draft in history], final,
        )
        completion = generate(messages, limit, call_seed)
        if completion.finish_reason not in ("stop", "length"):
            raise RuntimeError(f"generation ended with {completion.finish_reason!r}")
        if not completion.prompt_token_ids or len(completion.sampled_token_ids) > limit:
            raise ValueError("missing prompt token IDs or generation exceeded its token cap")
        if len(completion.logprobs) != len(completion.sampled_token_ids) or not all(
            map(math.isfinite, completion.logprobs)
        ):
            raise ValueError("sampled token IDs require aligned, finite behavior log probabilities")
        program = extract_program(completion.text)
        observation = None if final else run_public(program)[:PUBLIC_FEEDBACK_CHARS]
        turns.append(RoleTurn(role, messages, completion, program, call_seed, observation))
    return EpisodeResult(tuple(turns), time.monotonic() - started)
