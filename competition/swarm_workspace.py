"""Original Python repair workspaces with independently graded final files.

Use build-data --output-dir DIR to write prompts and task IDs, then train CONFIG
to call Halo's environmental GRPO entry point with environment_type swarm_workspace
and context_fields containing workspace_task_id.
"""

import argparse
import json
import runpy
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from halo.environments.episodes.episode_keys import CONTEXT_KEY
from halo.environments.registry import register_environment
from halo.environments.sandbox.results import SandboxAgentFault
from halo.environments.tasks.coding.grading import GradingSpec
from halo.environments.tasks.coding.swarm_grading import private_passed
from halo.environments.tasks.coding.swe import SweEnvironment

TASK_ID_FIELD = "workspace_task_id"
ENVIRONMENT_TYPE = "swarm_workspace"
SUBMISSION_FILE = "main.py"


@dataclass(frozen=True)
class WorkspaceTask:
    split: str
    issue: str
    starter: str
    public_example: tuple[str, str]
    hidden_examples: tuple[tuple[str, str], ...]


TASKS = {
    "workspace:intake-order": WorkspaceTask(
        "train",
        "Fix the intake queue formatter. The input starts with an integer count, followed by that many single-word "
        "package IDs on separate lines. Output each distinct ID on its own line, in order of first arrival. "
        "For zero packages, produce empty output. Package IDs are case-sensitive.",
        """import sys


def accepted_ids(package_ids):
    return sorted(set(package_ids))


if __name__ == "__main__":
    count = int(sys.stdin.readline())
    items = [sys.stdin.readline().strip() for _ in range(count)]
    for package_id in accepted_ids(items):
        print(package_id)
""",
        ("4\nb2\na1\nb2\nc3\n", "b2\na1\nc3\n"),
        (
            ("5\nz9\nq3\na0\nz9\nq3\n", "z9\nq3\na0\n"),
            ("0\n", ""),
            ("4\nax\nAX\nax\nAX\n", "ax\nAX\n"),
        ),
    ),
    "workspace:station-high": WorkspaceTask(
        "valid",
        "Fix the survey summary. The first line gives the number of records. Each record has a station ID "
        "and signed integer elevation separated by whitespace. Output each station's highest reported elevation. "
        "Print one line per station in alphabetical order, with the ID and elevation separated by a space. "
        "With no records, produce no output.",
        """import sys


def peaks(records):
    values = {}
    for station, elevation in records:
        values[station] = values.get(station, 0) + elevation
    return sorted(values.items())


if __name__ == "__main__":
    count = int(sys.stdin.readline())
    rows = (sys.stdin.readline().split() for _ in range(count))
    for station, elevation in peaks((station, int(value)) for station, value in rows):
        print(station, elevation)
""",
        ("3\nbay 6\npark 4\nbay 3\n", "bay 6\npark 4\n"),
        (
            ("0\n", ""),
            ("4\nz -3\na -12\na -1\nz -15\n", "a -1\nz -3\n"),
            ("5\nx 9\nx 2\nx 9\na 0\nx 1\n", "a 0\nx 9\n"),
        ),
    ),
}


def _public_check(task: WorkspaceTask) -> str:
    stdin, stdout = task.public_example
    return (
        "import subprocess\nimport sys\n\n"
        f"result = subprocess.run([sys.executable, {SUBMISSION_FILE!r}], "
        f"input={stdin!r}, text=True, capture_output=True, check=True)\n"
        f"assert result.stdout == {stdout!r}, result.stdout\n"
        "print('Public example passed')\n"
    )


class SwarmWorkspaceEnvironment(SweEnvironment):
    """Start an original fixture per episode and grade only the committed Python source."""

    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0

    def __init__(self, *, code_timeout: float = 5.0, **kwargs):
        super().__init__(code_timeout=code_timeout, test_function=self._grade_patch, **kwargs)
        if not self.sandbox.isolated:
            self.close()
            raise ValueError("swarm workspace tasks require an isolated sandbox")
        self._grading = GradingSpec(
            self.sandbox, default_timeout=code_timeout, max_time_limit=code_timeout, comparison="tokens"
        )

    def _reset_single(self, prompt, context=None):
        task_id = (context or {}).get(TASK_ID_FIELD)
        if task_id not in TASKS:
            raise ValueError(f"set {TASK_ID_FIELD} to an original workspace task ID")
        return super()._reset_single(prompt, context)

    def _session_for(self, trajectory):
        episode_id = trajectory.info["episode_id"]
        existing = episode_id in self._sessions
        session = super()._session_for(trajectory)
        if not existing:
            task = TASKS[trajectory.info[CONTEXT_KEY][TASK_ID_FIELD]]
            try:
                session.write_file(SUBMISSION_FILE, task.starter)
                session.write_file("README.md", task.issue + "\n")
                session.write_file("test_public.py", _public_check(task))
            except Exception:
                self._release_episode(episode_id)
                raise
        return session

    def _grade_patch(self, trajectory):
        try:
            source = self._session_for(trajectory).read_file(SUBMISSION_FILE)
        except SandboxAgentFault:
            return False
        if source is None:
            return False
        task = TASKS[trajectory.info[CONTEXT_KEY][TASK_ID_FIELD]]
        cases = [{"input": stdin, "output": stdout} for stdin, stdout in (task.public_example, *task.hidden_examples)]
        return private_passed(source, cases, self._grading)


def write_workspace_data(directory: Path) -> None:
    """Write prompts and task IDs in a new directory, excluding starter code and expected outputs."""
    if directory.exists():
        raise FileExistsError(directory)
    with tempfile.TemporaryDirectory(dir=directory.parent) as temporary:
        staging = Path(temporary) / "data"
        staging.mkdir()
        for split in ("train", "valid"):
            with (staging / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
                for task_id, task in TASKS.items():
                    if task.split == split:
                        prompt = (
                            f"{task.issue} Repair {SUBMISSION_FILE} in the workspace. "
                            "Run python test_public.py to check the public example, then report what changed."
                        )
                        stream.write(json.dumps({"prompt": prompt, TASK_ID_FIELD: task_id}) + "\n")
        staging.rename(directory)


def _build_environment(config):
    return SwarmWorkspaceEnvironment(**config)


def main():
    if sys.argv[1:2] == ["train"]:
        del sys.argv[1]
        register_environment(ENVIRONMENT_TYPE, _build_environment)
        runpy.run_module("scripts.training.grpo.environmental", run_name="__main__")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    builder = subcommands.add_parser("build-data")
    builder.add_argument("--output-dir", required=True, type=Path)
    subcommands.add_parser("train", help="Run Halo environmental GRPO with the workspace environment registered.")
    args = parser.parse_args()
    write_workspace_data(args.output_dir)


if __name__ == "__main__":
    main()
