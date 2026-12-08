"""Isolated public example feedback and binary private grading for standard-I/O swarm tasks."""

from dataclasses import replace

from halo.environments.sandbox.factory import build_sandbox
from halo.environments.sandbox.limits import SANDBOX_DEFAULT_COMPILE_MEMORY_MB, SANDBOX_DEFAULT_MEMORY_MB
from halo.environments.sandbox.results import SandboxInfraError
from halo.environments.tasks.coding.grading import DEFAULT_MAX_OUTPUT_SIZE, GradeResult, GradingSpec, grade_solution
from halo.environments.tasks.coding.swarm_episode import PUBLIC_FEEDBACK_CHARS
from halo.environments.tasks.coding.verdicts import VERDICT_DETAIL_FULL, VERDICT_DETAIL_OUTCOME, FloatTolerance


def build_swarm_grading(
    backend: str,
    *,
    timeout: float = 5.0,
    memory_limit_mb: int = SANDBOX_DEFAULT_MEMORY_MB,
    max_output_size: int = DEFAULT_MAX_OUTPUT_SIZE,
    modal_image: object | None = None,
    modal_workers: int | None = None,
) -> GradingSpec:
    """Build a network-isolated Python grader. Its owner closes ``spec.sandbox`` after use."""
    if backend not in ("bubblewrap", "modal") or memory_limit_mb <= 0:
        raise ValueError("swarm grading requires bubblewrap or modal and a positive memory limit")
    if modal_image is not None and backend != "modal":
        raise ValueError("modal_image requires the modal sandbox backend")
    options = {"image": modal_image} if modal_image is not None else {}
    if modal_workers is not None:
        if backend != "modal" or modal_workers < 1:
            raise ValueError("modal_workers requires a positive worker count and the modal backend")
        options.update(
            cpu=modal_workers,
            max_concurrency=modal_workers,
            memory_mb=modal_workers * max(memory_limit_mb, SANDBOX_DEFAULT_COMPILE_MEMORY_MB),
        )
    sandbox = build_sandbox(backend, memory_limit_mb=memory_limit_mb, **options)
    try:
        return GradingSpec(
            sandbox,
            comparison="tokens",
            default_timeout=timeout,
            max_time_limit=timeout,
            max_output_size=max_output_size,
        )
    except Exception:
        sandbox.close()
        raise


def _grade(
    program: str, cases: list[dict[str, str]], spec: GradingSpec, tolerance: FloatTolerance | None,
) -> GradeResult | None:
    if not spec.sandbox.isolated:
        raise ValueError("swarm grading requires an isolated sandbox")
    if not cases or any(not isinstance(case.get(key), str) for case in cases for key in ("input", "output")):
        raise ValueError("a swarm suite requires at least one case with input and output strings")
    if not program.strip():
        return None
    result = grade_solution(program, cases, spec, stated_tolerance=tolerance)
    if result.infra_errors or (result.budget_hit and result.graded == result.passed):
        raise SandboxInfraError("the sandbox could not determine a verdict; retry the group")
    return result


def public_feedback(
    program: str, cases: list[dict[str, str]], spec: GradingSpec, *, tolerance: FloatTolerance | None = None,
) -> str:
    """Run every public example and bound the diagnostics included with the next draft."""
    result = _grade(program, cases, replace(spec, stop_on_first_failure=False, verdict_detail=VERDICT_DETAIL_FULL), tolerance)
    return result.details[:PUBLIC_FEEDBACK_CHARS] if result else "No complete Python program was submitted."


def private_passed(
    program: str, cases: list[dict[str, str]], spec: GradingSpec, *, tolerance: FloatTolerance | None = None,
) -> bool:
    """Return whether the committed program passed the private suite. Raise on an inconclusive grade."""
    result = _grade(program, cases, replace(spec, stop_on_first_failure=True, verdict_detail=VERDICT_DETAIL_OUTCOME), tolerance)
    return result is not None and result.passed == result.total
