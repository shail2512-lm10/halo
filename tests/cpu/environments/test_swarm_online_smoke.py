from io import StringIO
from types import SimpleNamespace

import pytest
import torch

from competition import swarm_online_smoke
from competition.swarm_online_smoke import verify_handoff
from competition.swarm_online_update import action_loss


def test_online_loss_uses_sampled_actions_and_rejects_uniform_rewards():
    logits = torch.tensor([[[0.0, 0.0]]], requires_grad=True)
    logp = float(torch.log(torch.tensor(0.5)))
    loss = action_loss(logits, [0, 1, 0, 1], [logp] * 4)
    loss.backward()
    assert logits.grad[0, 0, 0] < 0 < logits.grad[0, 0, 1]
    with pytest.raises(ValueError, match="mixed rewards"):
        action_loss(logits, [0, 0], [logp] * 2)
    with pytest.raises(ValueError, match="behavior log probabilities"):
        action_loss(logits, [0, 1], [0.0, 0.0])


def test_handoff_checks_agreement_and_rejects_a_stale_replica():
    before = [-0.69, -0.69]
    verify_handoff(before, [-0.59, -0.59])
    with pytest.raises(ValueError, match="replicas disagree"):
        verify_handoff(before, [-0.59, -0.69])
    with pytest.raises(ValueError, match="did not increase"):
        verify_handoff(before, before)


def test_failed_gpu_stage_releases_its_single_gpu(monkeypatch):
    released = []
    process = SimpleNamespace(stdout=StringIO(""), stderr=StringIO("worker error"), wait=lambda: 1)
    sandbox = SimpleNamespace(exec=lambda *args, **kwargs: process, terminate=lambda *, wait: released.append(wait))

    def create(*args, gpu, **kwargs):
        assert gpu == "B200"
        return sandbox

    monkeypatch.setattr(swarm_online_smoke.modal.Sandbox, "create", create)
    with pytest.raises(RuntimeError, match="worker error"):
        swarm_online_smoke._run_gpu(swarm_online_smoke.train_image, "swarm_online_update")
    assert released == [True]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
