"""Reference-kit driver for opt-nemotron on Modal's 8x B200, and the profiling job that reads the Mamba scan.

Modal's Halo jobs run the Halo 1.3.0 the image holds at /workspace (human-docs/modal.md), so this
driver clones the private copy instead and runs the kit from the clone: base and head both come
from the branch. The kit writes under /mnt/halo, a Modal Volume v2, so the data build, the model
cache and the results survive the container.

One-time setup on the host (Modal Image Builder 2025.06 or newer, or MODAL_IMAGE_BUILDER_VERSION):

    modal secret create huggingface-secret HF_TOKEN=hf_...          # the token needs the Nemotron release
    modal secret create github-secret GITHUB_TOKEN=<fine-grained PAT, read contents on the private repo>

Run from the root of this checkout on the host (the remote function clones origin/opt itself, so
push the branch first):

    modal run competition/modal_opt.py --task show                 # the row, its launch counts
    modal run competition/modal_opt.py --task data                 # build the row's data once, on the volume
    modal run competition/modal_opt.py --task tests                # ruff + CPU equivalence tests, on the clone
    modal run competition/modal_opt.py --task scanbench             # the scan alone, base vs head, one GPU
    modal run competition/modal_opt.py --task run --points 8192x1  # one point, base vs head
    modal run competition/modal_opt.py --task run                   # the full row, more than an hour
    modal run competition/modal_opt.py --task measurepoint --points 8192x1  # the reproduce command, both sides
    modal run competition/modal_opt.py --task report               # the result block
    modal run competition/modal_opt.py --task profile               # the scan under the torch profiler
    modal volume get halo-opt /profiling/torch ./torch-traces       # bring the traces to the host

Cost: an 8x B200 node bills per second; iterate on --points and run the full row once.
"""

import os
import subprocess

import modal

app = modal.App("halo-opt-nemotron")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
)

volume = modal.Volume.from_name("halo-opt", create_if_missing=True, version=2)

BASE_COMMIT = "d18283633f241412d888c2d9a3c3858698be38bd"
ROW = "nemotron-3.5-lightning-sft-ep8"
REPO_URL = "https://github.com/shail2512-lm10/halo-private.git"
CHECKOUT = "/root/halo-opt"

PROFILE_OVERRIDES = [
    "--attn_implementation=sdpa",
    "--enable_torch_profiler=true",
    "--profiler_output_dir=/mnt/halo/profiling/torch",
    "--profiler_wait=5",
    "--profiler_warmup=1",
    "--profiler_active=3",
    "--profiler_ranks=0",
    "--max_steps=30",
    "--save_strategy=no",
    "--eval_strategy=no",
    "--report_to=none",
]


def _clone(env: dict) -> None:
    """A clean checkout of origin/opt on the node's local disk: the kit reads the head's git state.
    The token reaches git through a credential helper, never through a URL, argv or a config file,
    so a failed command cannot print it."""
    credentials = "/root/.halo-git-credentials"
    with open(credentials, "w") as helper:
        helper.write('#!/bin/sh\necho "username=x"\necho "password=$GITHUB_TOKEN"\n')
    os.chmod(credentials, 0o700)
    env = env | {
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "credential.helper",
        "GIT_CONFIG_VALUE_0": credentials,
    }
    if not os.path.exists(CHECKOUT):
        subprocess.run(["git", "clone", "--quiet", REPO_URL, CHECKOUT], check=True, env=env)
    subprocess.run(["git", "-C", CHECKOUT, "fetch", "--quiet", REPO_URL, "opt"], check=True, env=env)
    subprocess.run(["git", "-C", CHECKOUT, "checkout", "--quiet", "--force", "FETCH_HEAD"], check=True, env=env)
    subprocess.run(["git", "-C", CHECKOUT, "reset", "--hard", "--quiet", "FETCH_HEAD"], check=True, env=env)


def _run(command: list[str], env: dict) -> None:
    subprocess.run(command, check=True, cwd=CHECKOUT, env=env)


def _prepare(env: dict) -> None:
    for directory in ("hf", "hf/datasets", "tmp", "reference", "profiling/torch"):
        os.makedirs(f"/mnt/halo/{directory}", exist_ok=True)
    _raise_ephemeral_port_range()
    _clone(env)


def _raise_ephemeral_port_range() -> None:
    """The kit allocates torchrun's master port between 20000 and the kernel's ephemeral floor, and a Modal
    container starts its range at 16000, below that pool. The write is the fix the kit's own error names, and
    it stays inside this container's network namespace."""
    with open("/proc/sys/net/ipv4/ip_local_port_range", "w") as handle:
        handle.write("32768 60999")
    with open("/proc/sys/net/ipv4/ip_local_port_range") as handle:
        if handle.read().split()[0] != "32768":
            raise SystemExit("the container's net.ipv4.ip_local_port_range did not move to 32768")


@app.function(
    image=image,
    cpu=8,
    memory=32768,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret"), modal.Secret.from_name("github-secret")],
    timeout=4 * 3600,
)
def measure(task: str, points: str) -> None:
    """The reference kit's no-GPU tasks, on CPU only: show, list, data and report. The data build is
    the one worth pulling off the GPU node, as `run` builds the row's data itself when it is missing."""
    env = dict(os.environ) | {
        "REF_ROOT": "/mnt/halo/reference",
        "PYTHONPATH": CHECKOUT,
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    _prepare(env)
    kit = ["python", "scripts/benchmarks/reference/compare.py"]
    if task == "show":
        _run(kit + ["show", ROW], env)
    elif task == "list":
        _run(kit, env)
    elif task == "data":
        _run(kit + ["data", ROW], env)
    elif task == "report":
        _run(kit + ["report", f"/mnt/halo/reference/results/{ROW}"], env)
    elif task == "tests":
        _run(
            [
                "ruff",
                "check",
                "halo/models/families/nemotron_h.py",
                "halo/kernels/nemotron_chunk_scan.py",
                "competition/modal_opt.py",
                "competition/scan_bench.py",
            ],
            env,
        )
        _run(["pytest", "-q", "-m", "cpu", "tests/cpu/conventions", "tests/cpu/models/test_nemotron_h_patches.py"], env)
    elif task == "upstream":
        _run(
            [
                "python",
                "-c",
                "import inspect; from transformers.models.nemotron_h import modeling_nemotron_h as m; "
                "print(inspect.getsource(m.segment_sum)); "
                "print(inspect.getsource(m.reshape_into_chunks)); "
                "print(inspect.getsource(m.pad_tensor_by_size))",
            ],
            env,
        )
    elif task == "tail-log":
        _run(
            [
                "bash",
                "-c",
                "L=/mnt/halo/reference/results/nemotron-3.5-lightning-sft-ep8/8192x1/warm-up-head/launch.log; "
                "grep -a -n -E 'Error|Exception|assert' \"$L\" | tail -6",
            ],
            env,
        )
    else:
        raise SystemExit(f"unknown task: {task}")
    volume.commit()


@app.function(
    image=image,
    cpu=2,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret"), modal.Secret.from_name("github-secret")],
    timeout=900,
)
def manifest_check() -> None:
    """submission.yaml parses and holds exactly the template's keys with matching value types.
    The template is the competition branch tip's copy, fetched into the clone."""
    env = dict(os.environ) | {"PYTHONDONTWRITEBYTECODE": "1"}
    _prepare(env)
    subprocess.run(
        ["git", "-C", CHECKOUT, "fetch", "--quiet", "https://github.com/whitecircle/halo.git", "competition"],
        check=True,
        env=env,
    )
    check = (
        "import subprocess, yaml\n"
        "cur = yaml.safe_load(open('competition/submission.yaml'))\n"
        "tpl = yaml.safe_load(subprocess.check_output(\n"
        "    ['git', 'show', 'FETCH_HEAD:competition/submission.yaml'], text=True))\n"
        "assert cur['schema'] == tpl['schema']\n"
        "assert set(cur) == set(tpl), sorted(set(cur) ^ set(tpl))\n"
        "for key in ('run', 'result', 'optimization', 'finetune', 'partner'):\n"
        "    assert set(cur[key]) == set(tpl[key]), (key, sorted(set(cur[key]) ^ set(tpl[key])))\n"
        "for key, want in tpl.items():\n"
        "    if want is None or isinstance(want, dict):\n"
        "        continue\n"
        "    got = cur[key]\n"
        "    assert isinstance(got, type(want)) or (want == [] and isinstance(got, list)), (key, got)\n"
        "assert all(isinstance(v, str) for v in cur['extra'].values()), cur['extra']\n"
        "for key in ('command', 'config', 'hardware'):\n"
        "    assert isinstance(cur['run'][key], str), key\n"
        "assert isinstance(cur['run']['gpus'], int) and isinstance(cur['run']['minutes'], (int, float))\n"
        "for key in ('baseline', 'value', 'repeats', 'seed'):\n"
        "    assert isinstance(cur['result'][key], (int, float)), key\n"
        "for p in cur['result']['points']:\n"
        "    assert set(p) == {'label', 'baseline', 'value'} and isinstance(p['label'], str), p\n"
        "    assert isinstance(p['baseline'], (int, float)) and isinstance(p['value'], (int, float)), p\n"
        "assert isinstance(cur['result']['points'], list) and cur['result']['points']\n"
        "assert cur['final_review'] is False or cur['final_review'] is True\n"
        "print('manifest ok: keys and types match the tip template')  # noqa: T201\n"
    )
    subprocess.run(["python", "-c", check], check=True, cwd=CHECKOUT, env=env)


@app.function(
    image=image,
    gpu="B200:8",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret"), modal.Secret.from_name("github-secret")],
    timeout=4 * 3600,
)
def measure_run(points: str) -> None:
    """The row itself, base against head. PYTHONPATH puts the clone's halo ahead of the image's.
    The kit stops before any launch when it sees fewer GPUs than the row's 8 ranks."""
    env = dict(os.environ) | {
        "REF_ROOT": "/mnt/halo/reference",
        "PYTHONPATH": CHECKOUT,
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    _prepare(env)
    command = ["python", "scripts/benchmarks/reference/compare.py", "run", ROW, "--base", BASE_COMMIT]
    if points != "all":
        command += ["--points", points]
    _run(command, env)
    volume.commit()


@app.function(
    image=image,
    gpu="B200:8",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret"), modal.Secret.from_name("github-secret")],
    timeout=4 * 3600,
)
def profile() -> None:
    """The recipe under the torch profiler, rank 0, steps 8 to 11. SDPA, as FA4's CuTe-DSL JIT blocks
    CUPTI on a multi-GPU EP run, and attention is 3% of the step."""
    env = dict(os.environ) | {"PYTHONPATH": CHECKOUT, "PYTHONDONTWRITEBYTECODE": "1"}
    _prepare(env)
    _run(
        ["torchrun", "--nproc_per_node=8", "scripts/training/sft.py"]
        + ["examples/sft/nemotron_h/nemotron-3.5-lightning-ep8-full.yaml"]
        + PROFILE_OVERRIDES,
        env,
    )
    volume.commit()


BASE_CHECKOUT = "/root/halo-base"


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret"), modal.Secret.from_name("github-secret")],
    timeout=4 * 3600,
)
def gputest() -> None:
    """The fused scan's GPU test, one rank, the manifest's own launcher."""
    env = dict(os.environ) | {"PYTHONPATH": CHECKOUT, "PYTHONDONTWRITEBYTECODE": "1"}
    _prepare(env)
    _run(["torchrun", "--nproc_per_node=1", f"{CHECKOUT}/tests/gpu/kernels/test_nemotron_scan_fusion.py"], env)
    volume.commit()


@app.function(
    image=image,
    gpu="B200:8",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret"), modal.Secret.from_name("github-secret")],
    timeout=4 * 3600,
)
def measure_point(point: str) -> None:
    """The manifest's reproduce command: one launch of the kit's `measure` at one point, once on the
    head and once on a worktree of the base commit, as the judges run it on a clean checkout."""
    env = dict(os.environ) | {"PYTHONDONTWRITEBYTECODE": "1"}
    _prepare(env)
    subprocess.run(
        ["git", "-C", CHECKOUT, "worktree", "add", "--quiet", "--force", BASE_CHECKOUT, BASE_COMMIT],
        check=True,
        env=env,
    )
    try:
        kit = ["python", "scripts/benchmarks/reference/compare.py", "measure", ROW, "--point", point]
        for side, tree in (("head", CHECKOUT), ("base", BASE_CHECKOUT)):
            print(f"[measure-point] side: {side} ({tree})")  # noqa: T201
            subprocess.run(
                kit,
                check=True,
                cwd=tree,
                env=env | {"REF_ROOT": "/mnt/halo/reference", "PYTHONPATH": tree},
            )
    finally:
        subprocess.run(
            ["git", "-C", CHECKOUT, "worktree", "remove", "--force", BASE_CHECKOUT], check=False, env=env
        )
    volume.commit()


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret"), modal.Secret.from_name("github-secret")],
    timeout=4 * 3600,
)
def scanbench_debug() -> None:
    """The bench's debug mode on the head tree alone: the fused regions' backwards split apart."""
    env = dict(os.environ) | {"PYTHONDONTWRITEBYTECODE": "1"}
    _prepare(env)
    subprocess.run(
        ["python", f"{CHECKOUT}/competition/scan_bench.py", "debug"],
        check=True,
        cwd=CHECKOUT,
        env=env | {"PYTHONPATH": CHECKOUT},
    )
    volume.commit()


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret"), modal.Secret.from_name("github-secret")],
    timeout=4 * 3600,
)
def scanbench() -> None:
    """The Mamba chunk scan alone, base against head, on one GPU: an engineering gauge, not a judged
    number. Both sides run the head's competition/scan_bench.py, with halo imported from each tree."""
    env = dict(os.environ) | {"PYTHONDONTWRITEBYTECODE": "1"}
    _prepare(env)
    subprocess.run(
        ["git", "-C", CHECKOUT, "worktree", "add", "--quiet", "--force", BASE_CHECKOUT, BASE_COMMIT],
        check=True,
        env=env,
    )
    try:
        for side, tree in (
            ("base", BASE_CHECKOUT),
            ("head", CHECKOUT),
        ):
            print(f"[scan-bench] side: {side} ({tree})")  # noqa: T201
            subprocess.run(
                ["python", f"{CHECKOUT}/competition/scan_bench.py"],
                check=True,
                cwd=tree,
                env=env | {"PYTHONPATH": tree},
            )
    finally:
        subprocess.run(
            ["git", "-C", CHECKOUT, "worktree", "remove", "--force", BASE_CHECKOUT], check=False, env=env
        )
    volume.commit()


@app.local_entrypoint()
def main(task: str = "show", points: str = "all") -> None:
    if task == "run":
        measure_run.remote(points=points)
    elif task == "profile":
        profile.remote()
    elif task == "scanbench":
        scanbench.remote()
    elif task == "debug":
        scanbench_debug.remote()
    elif task == "gputest":
        gputest.remote()
    elif task == "measurepoint":
        measure_point.remote(point=points)
    elif task == "manifestcheck":
        manifest_check.remote()
    else:
        measure.remote(task=task, points=points)
