"""Sample the Glimmer smoke fixture from fresh vLLM processes."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

MESSAGES = [{"role": "user", "content": "Which comes first in the English alphabet, A or B? Reply A or B."}]
URL = "http://127.0.0.1:8000"


def _request(name, choices, seed):
    payload = {
        "model": name, "messages": MESSAGES, "max_tokens": 1, "temperature": 1.0, "seed": seed,
        "allowed_token_ids": choices, "logprobs": True, "top_logprobs": 2, "return_tokens_as_token_ids": True,
        "return_token_ids": True,
    }
    request = Request(
        URL + "/v1/chat/completions", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=30) as response:
        data = json.load(response)
    if data["model"] != name:
        raise ValueError("rollout replied from a different checkpoint")
    (choice,) = data["choices"]
    (item,) = choice["logprobs"]["content"]
    token = int(item["token"].removeprefix("token_id:"))
    logps = {int(row["token"].removeprefix("token_id:")): row["logprob"] for row in item["top_logprobs"]}
    prompt = data["prompt_token_ids"]
    if not prompt or set(logps) != set(choices) or token not in logps:
        raise ValueError("rollout did not return the requested prompt, action and distribution")
    return prompt, choices.index(token), item["logprob"], logps[choices[0]]


def _group(name, choices, prompt, step):
    for attempt in range(6):
        seeds = range(100 * step + 4 * attempt + 1, 100 * step + 4 * attempt + 5)
        samples = [_request(name, choices, seed) for seed in seeds]
        if any(row[0] != prompt for row in samples):
            raise ValueError("sampled prompt differs from the verified checkpoint probe")
        actions = [row[1] for row in samples]
        if set(actions) == {0, 1}:
            return actions, [row[2] for row in samples]
    raise ValueError("no mixed reward group was sampled")


@contextmanager
def _engine(checkpoint, template):
    command = [
        "vllm", "serve", str(checkpoint), "--served-model-name", checkpoint.name,
        "--host", "127.0.0.1", "--port", "8000", "--max-model-len", "512",
        "--gpu-memory-utilization", "0.15", "--enforce-eager", "--limit-mm-per-prompt", '{"image":0,"video":0}',
        "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs",
        "--reasoning-parser", "muse_glimmer", "--chat-template", template,
    ]
    with subprocess.Popen(command, stdout=sys.stderr, start_new_session=True) as process:
        try:
            deadline = time.monotonic() + 150
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    with urlopen(URL + "/server_info?config_format=json", timeout=5) as response:
                        config = json.load(response)["vllm_config"]["model_config"]
                    if config["model"] != str(checkpoint):
                        raise ValueError("vLLM loaded an unexpected checkpoint")
                    break
                except URLError:
                    time.sleep(2)
            else:
                raise RuntimeError(f"vLLM failed to start. Exit status {process.returncode}")
            yield
        finally:
            # A single GPU hosts two independent engines, one process group at a time.
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


def rollout(checkpoint, choices, step, template):
    with _engine(checkpoint, template):
        prompt, _, _, first = _request(checkpoint.name, choices, seed=0)
        actions, logps = _group(checkpoint.name, choices, prompt, step) if step else ([], [])
    with _engine(checkpoint, template):
        other_prompt, _, _, second = _request(checkpoint.name, choices, seed=0)
    if prompt != other_prompt:
        raise ValueError("replicas disagree on the prompt token IDs")
    return {"prompt": prompt, "actions": actions, "behavior_logps": logps, "probes": [first, second]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("choices", type=json.loads)
    parser.add_argument("step", type=int)
    parser.add_argument("template")
    args = parser.parse_args()
    sys.stdout.write(json.dumps(rollout(args.checkpoint, args.choices, args.step, args.template)) + "\n")
