"""vLLM chat sampler shared by the coding-swarm pilot and held-out evaluator."""

import math
from pathlib import PurePosixPath

import modal
import requests

from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.engine_wire import build_payload, capture_generation_tokens
from halo.environments.tasks.coding.swarm_episode import RoleCompletion
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient


class VllmGenerator:
    def __init__(
        self, endpoint: str, checkpoint: str, *, temperature: float = 1.0, training: bool = False,
        rollout_gpu: str = "",
    ):
        self.modal_engine = None
        if endpoint.startswith("modal://"):
            if endpoint not in {"modal://0", "modal://1"}:
                raise ValueError("Expected modal://0 or modal://1")
            engine = modal.Cls.from_name("halo-swarm-vllm", "SwarmEngine")
            if rollout_gpu:
                engine = engine.with_options(gpu=rollout_gpu, scaledown_window=60, max_containers=1)
                self.modal_engine = engine(checkpoint=checkpoint, replica=int(endpoint[-1]), compact=True)
            else:
                if training:
                    engine = engine.with_options(scaledown_window=60, max_containers=1)
                self.modal_engine = engine(checkpoint=checkpoint, replica=int(endpoint[-1]))
        self.endpoint = endpoint.rstrip("/").removesuffix("/v1") + "/v1/chat/completions"
        self.checkpoint = checkpoint
        self.temperature = temperature
        self.training = training

    def verify_revision(self, revision: str) -> None:
        if self.modal_engine is not None:
            actual = self.modal_engine.revision.remote()
            if actual != revision:
                raise ValueError(f"Modal engine reports {actual}, expected {revision}")
            return
        client = VLLMWeightSyncClient(self.endpoint.removesuffix("/v1/chat/completions"))
        try:
            base = client.served_base()
        finally:
            client.close_http_session()
        snapshot = PurePosixPath(base.path or "")
        served_revision = base.revision or (snapshot.name if snapshot.parent.name == "snapshots" else None)
        if base.model_id != self.checkpoint or served_revision != revision:
            raise ValueError(f"server reports {base}, expected {self.checkpoint} at {revision}")

    def __call__(self, messages: list[dict], max_tokens: int, seed: int) -> RoleCompletion:
        config = RolloutConfig(
            model_name=self.checkpoint,
            max_tokens=max_tokens,
            capture_token_ids=True,
            temperature=self.temperature,
            top_p=1.0,
        )
        payload = build_payload(messages, config)
        payload["seed"] = seed
        if self.training:
            payload["top_k"] = -1
            payload["min_p"] = 0.0
        if self.modal_engine is None:
            response = requests.post(self.endpoint, json=payload, timeout=config.request_timeout)
            response.raise_for_status()
            data = response.json()
        else:
            data = self.modal_engine.generate.remote(payload)
        if data.get("model") != self.checkpoint or len(data["choices"]) != 1:
            raise ValueError("vLLM responded for a different checkpoint or with multiple choices")
        choice = data["choices"][0]
        if choice["message"].get("tool_calls") or choice["finish_reason"] not in {"stop", "length"}:
            raise ValueError("unexpected tool call or termination from tool-free vLLM generation")
        ids, logprobs, prompt = capture_generation_tokens(choice, data, config.backend)
        usage = data["usage"]
        if (
            ids is None
            or logprobs is None
            or not prompt
            or len(ids) != len(logprobs)
            or len(ids) != usage["completion_tokens"]
            or len(prompt) != usage["prompt_tokens"]
            or len(ids) > max_tokens
            or not all(map(math.isfinite, logprobs))
        ):
            raise ValueError("vLLM token capture incomplete; serve with --return-tokens-as-token-ids")
        return RoleCompletion(
            choice["message"].get("content") or "", tuple(prompt), tuple(ids), tuple(logprobs), choice["finish_reason"]
        )
