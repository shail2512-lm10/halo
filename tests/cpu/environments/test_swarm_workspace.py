import json
import subprocess
import sys

import pytest

from competition.swarm_workspace import TASKS, SwarmWorkspaceEnvironment, write_workspace_data
from halo.environments.episodes.episode_keys import EPISODE_INVALID_REASON_KEY
from halo.environments.sandbox.base import SandboxExecutor, SandboxSession
from halo.environments.sandbox.results import SandboxResult


class _Session(SandboxSession):
    def __init__(self, sandbox):
        self.sandbox = sandbox
        self.files = {}
        self.closed = False

    def write_file(self, path, content):
        self.files[path] = content

    def read_file(self, path):
        return self.files.get(path)

    def list_files(self):
        return list(self.files)

    def run(self, code, *, stdin="", timeout=1, language="python", files=None):
        self.sandbox.runs.append((self, code, stdin))
        if self.sandbox.unavailable:
            return SandboxResult(error="offline")
        if code == "accepted patch":
            tokens = stdin.split()[1:]
            return SandboxResult(stdout="\n".join(dict.fromkeys(tokens)) + "\n", returncode=0)
        return SandboxResult(stdout="unrepaired\n", returncode=0)

    def close(self):
        self.closed = True


class _Sandbox(SandboxExecutor):
    isolated = True

    def __init__(self):
        self.runs = []
        self.unavailable = False

    def open_session(self):
        return _Session(self)


def _call(name, **arguments):
    return {"tool_calls": [{"id": f"call_{name}", "function": {"name": name, "arguments": json.dumps(arguments)}}]}


def test_final_patch_receives_hidden_grade_in_separate_workspace(tmp_path):
    write_workspace_data(tmp_path / "data")
    row, = [json.loads(line) for line in (tmp_path / "data" / "train.jsonl").read_text().splitlines()]
    assert set(row) == {"prompt", "workspace_task_id"}
    sandbox = _Sandbox()
    env = SwarmWorkspaceEnvironment(sandbox=sandbox)
    try:
        ids, _ = env.reset([row["prompt"]] * 2, [{"workspace_task_id": row["workspace_task_id"]}] * 2)
        edited, unchanged = ids
        opened = env.step([edited], ["Inspect"], [_call("read_file", path="main.py")])[0]
        assert "def " in opened.trajectory.messages[-1].content
        env.step([edited], ["Patch"], [_call("write_file", path="main.py", content="accepted patch")])
        env.step([edited], ["Spoof public tests"], [_call("write_file", path="test_public.py", content="pass")])
        accepted, rejected = env.step([edited, unchanged], ["Done", "Done"])
        assert accepted.done and accepted.trajectory.total_reward == 1
        assert rejected.done and rejected.trajectory.total_reward == 0
        assert sandbox.runs
        assert all(not session.files for session, _, _ in sandbox.runs)
        assert all(session.closed for session, _, _ in sandbox.runs)
    finally:
        env.close()


def test_grading_fault_voids_episode_and_unconfined_backend_is_refused(tmp_path):
    write_workspace_data(tmp_path / "data")
    row = json.loads((tmp_path / "data" / "train.jsonl").read_text())
    sandbox = _Sandbox()
    sandbox.isolated = False
    with pytest.raises(ValueError, match="isolated"):
        SwarmWorkspaceEnvironment(sandbox=sandbox)
    sandbox.isolated = True
    sandbox.unavailable = True
    env = SwarmWorkspaceEnvironment(sandbox=sandbox)
    try:
        ids, _ = env.reset([row["prompt"]], [{"workspace_task_id": row["workspace_task_id"]}])
        result = env.step(ids, ["Done"])[0]
        assert result.trajectory.total_reward == 0
        assert "sandbox could not determine a verdict" in result.trajectory.info[EPISODE_INVALID_REASON_KEY]
    finally:
        env.close()


@pytest.mark.parametrize(
    ("task_id", "broken", "fixed"),
    [
        ("workspace:intake-order", "sorted(set(package_ids))", "list(dict.fromkeys(package_ids))"),
        ("workspace:station-high", "values.get(station, 0) + elevation", "max(values.get(station, elevation), elevation)"),
    ],
)
def test_original_fixture_reproduces_bug_and_correct_patch(task_id, broken, fixed):
    task = TASKS[task_id]
    assert broken in task.starter
    patched = task.starter.replace(broken, fixed)
    for stdin, expected in (task.public_example, *task.hidden_examples):
        result = subprocess.run(
            [sys.executable, "-c", patched], input=stdin, capture_output=True, text=True, timeout=2, check=True
        )
        assert result.stdout == expected
    stdin, expected = task.public_example
    broken_result = subprocess.run(
        [sys.executable, "-c", task.starter], input=stdin, capture_output=True, text=True, timeout=2, check=True
    )
    assert broken_result.stdout != expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
