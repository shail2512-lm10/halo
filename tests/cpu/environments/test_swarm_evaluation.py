import json
import threading
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from competition import swarm_eval
from competition.swarm_eval import grade
from competition.swarm_eval_client import VllmGenerator
from competition.swarm_eval_report import paired_report


def test_paired_intervals_resample_problems_with_all_seeds_together():
    rows = [
        {
            "platform": "fixture",
            "question_id": str(problem),
            "difficulty": "hard",
            "seed": seed,
            "checkpoint": checkpoint,
            "workflow": workflow,
            "passed": (problem == 1 and checkpoint == "after" and workflow == "swarm"),
        }
        for problem in (0, 1)
        for seed in (42, 43, 44)
        for checkpoint in ("before", "after")
        for workflow in ("solo", "swarm")
    ]
    expected = {("fixture", str(i)): "hard" for i in (0, 1)}
    report = paired_report(rows, expected, "before", "after", resamples=500)
    hard = report["hard"]
    assert hard["pass_at_1"]["trained_swarm"] == 0.5
    assert hard["training_gain"]["mean"] == hard["collaboration_change"]["mean"] == 0.5
    assert hard["training_gain"]["interval_95"] == [0.0, 1.0]
    assert hard["per_seed"]["42"]["wins"] == 1
    with pytest.raises(ValueError, match="incomplete"):
        paired_report(rows[:-1], expected, "before", "after")
    with pytest.raises(ValueError, match="duplicate"):
        paired_report(rows + rows[:1], expected, "before", "after")


def test_scorer_and_server_faults_cannot_become_model_verdicts():

    tests = [{"input": "2", "output": "3", "testtype": "functional"}]
    sandbox = Mock(isolated=False)
    with pytest.raises(ValueError, match="isolated"):
        grade(sandbox, "source", "candidate", tests, "increment", 6)
    sandbox.run.assert_not_called()
    sandbox.isolated = True
    sandbox.run.return_value = SimpleNamespace(error="unavailable")
    with pytest.raises(RuntimeError, match="unavailable"):
        grade(sandbox, "source", "candidate", tests, "increment", 6)
    sandbox.run.return_value = SimpleNamespace(error=None, timed_out=False, ok=True, stdout="unexpected output")
    with pytest.raises(RuntimeError, match="usable verdict"):
        grade(sandbox, "source", "candidate", tests, "increment", 6)


def test_engine_requires_complete_token_trace_and_checkpoint_identity(monkeypatch):

    choice = {
        "message": {"content": "answer", "reasoning": "private"},
        "finish_reason": "stop",
        "logprobs": {"content": [{"token": "token_id:7", "logprob": -1.0}]},
    }
    payload = {
        "model": "checkpoint",
        "choices": [choice],
        "prompt_token_ids": [1, 2],
        "usage": {"completion_tokens": 1, "prompt_tokens": 2},
    }
    response = Mock()
    response.json.return_value = payload
    post = Mock(return_value=response)
    monkeypatch.setattr("competition.swarm_eval_client.requests.post", post)
    generator = VllmGenerator("http://localhost:8000/v1", "checkpoint")
    turn = generator([{"role": "user", "content": "test"}], 3, 42)
    assert turn.text == "answer"
    assert turn.sampled_token_ids == (7,)
    assert turn.logprobs == (-1.0,)
    assert post.call_args.kwargs["json"]["seed"] == 42
    payload["usage"]["completion_tokens"] = 2
    with pytest.raises(ValueError, match="incomplete"):
        generator([], 3, 42)
    payload["model"] = "different"
    with pytest.raises(ValueError, match="different checkpoint"):
        generator([], 3, 42)


def test_modal_replica_pins_checkpoint_and_checks_returned_trace():
    engine = Mock()
    with patch("modal.Cls.from_name", return_value=engine) as lookup:
        generator = VllmGenerator("modal://1", "swarm-step-2")
    lookup.assert_called_once_with("halo-swarm-vllm", "SwarmEngine")
    engine.assert_called_once_with(checkpoint="swarm-step-2", replica=1)
    worker = engine.return_value
    worker.revision.remote.return_value = "swarm-step-1"
    with pytest.raises(ValueError, match="expected swarm-step-2"):
        generator.verify_revision("swarm-step-2")
    worker.generate.remote.return_value = {"model": "swarm-step-1", "choices": []}
    with pytest.raises(ValueError, match="different checkpoint"):
        generator([], 3, 42)
    assert worker.generate.remote.call_args.args[0]["model"] == "swarm-step-2"


def test_modal_training_can_select_a_single_hopper_gpu():
    engine = Mock()
    with patch("modal.Cls.from_name", return_value=engine):
        VllmGenerator("modal://1", "swarm-step-2", training=True, rollout_gpu="H100")

    engine.with_options.assert_called_once_with(gpu="H100", scaledown_window=60, max_containers=1)
    engine.with_options.return_value.assert_called_once_with(checkpoint="swarm-step-2", replica=1, compact=True)


def test_parallel_evaluation_keeps_pairing_and_resumes_without_new_candidates(monkeypatch, tmp_path):
    @dataclass
    class FixtureEpisode:
        turns: list
        wall_seconds: float = 1.0

    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    rows = [
        {
            "platform": "fixture", "question_id": str(index), "difficulty": "easy", "metadata": "{}",
            "public_test_cases": [], "private_test_cases": [],
        }
        for index in range(2)
    ]
    barrier = threading.Barrier(2)
    commits = []

    def episode(statement, workflow, seed, generate, observe):
        barrier.wait(timeout=5)
        commits.append((statement, seed))
        return FixtureEpisode([{"program": "x", "completion": {"prompt_token_ids": [1], "sampled_token_ids": [2]}}])

    monkeypatch.setattr(swarm_eval, "read_rows", lambda manifest: rows)
    monkeypatch.setattr(swarm_eval, "scorer_source", lambda: "fixture")
    monkeypatch.setattr(swarm_eval, "function_prelude", lambda _: "")
    monkeypatch.setattr(swarm_eval, "verify_grader", Mock())
    monkeypatch.setattr(swarm_eval, "VllmGenerator", Mock())
    monkeypatch.setattr(swarm_eval, "decode_test_payload", lambda tests: tests)
    monkeypatch.setattr(swarm_eval, "format_titled_statement", lambda row: row["question_id"])
    monkeypatch.setattr(swarm_eval, "run_episode", episode)
    monkeypatch.setattr(swarm_eval, "grade", lambda *args: {"passed": True})
    args = SimpleNamespace(
        output_dir=tmp_path / "output", manifest=manifest, checkpoint="fixture", backend="modal", workflow="solo",
        seed=42, timeout=6, memory_mb=1024, gpu_count=1, public_timeout=5.0, public_output_chars=65536,
        workers=2, revision=None, rollout_gpu=None, endpoint="http://localhost:8000/v1",
    )
    spec = SimpleNamespace(sandbox=object())
    swarm_eval.evaluate(args, spec)
    swarm_eval.evaluate(args, spec)
    result = json.loads((args.output_dir / "results.json").read_text())
    assert len(commits) == 2
    assert len({seed for _, seed in commits}) == 2
    assert [row["question_id"] for row in result["verdicts"]] == ["0", "1"]
    assert result["config"]["workers"] == 2
    assert "serving_gpu_hours" not in result


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
