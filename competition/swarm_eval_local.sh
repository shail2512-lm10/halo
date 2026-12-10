#!/usr/bin/env bash
# Run LiveCodeBench against a local Halo vLLM server on one Linux evaluation host.
set -euo pipefail

if [[ $# -lt 4 ]]; then
    printf 'Usage: bash competition/swarm_eval_local.sh OUTPUT_DIR CHECKPOINT WORKFLOW SEED [EVAL_OPTIONS ...]\n' >&2
    exit 2
fi
if [[ "$(uname -s):$(uname -m)" != Linux:x86_64 ]]; then
    printf 'LiveCodeBench requires a native x86_64 Linux host with Bubblewrap namespaces.\n' >&2
    exit 2
fi

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
mkdir -p -- "$1"
output="$(cd -- "$1" && pwd -P)"
checkpoint="$2"
workflow="$3"
seed="$4"
shift 4

case "$output/" in
    "$repo/"*) printf 'Choose an evaluation output directory outside the checkout.\n' >&2; exit 2 ;;
esac

docker run --rm --network host --cap-add SYS_ADMIN \
    --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
    --env PYTHONDONTWRITEBYTECODE=1 --env HF_HOME=/scratch/hf \
    --mount "type=bind,source=$repo,target=/workspace,readonly" \
    --mount "type=bind,source=$output,target=/scratch" \
    --workdir /workspace --entrypoint bash public.ecr.aws/whitecircle/halo:hopper-1.3.0 \
    -ec 'mkdir -p /run/fullproc && mount -t proc proc /run/fullproc
        exec python -m competition.swarm_eval --manifest competition/swarm_data_evaluation.json \
            --backend bubblewrap --endpoint http://127.0.0.1:8000/v1 --gpu-count 1 \
            --output-dir /scratch/results "$@"' halo-lcb-eval \
    --checkpoint "$checkpoint" --workflow "$workflow" --seed "$seed" "$@"
