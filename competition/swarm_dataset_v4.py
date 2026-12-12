"""Patch the eight replaced train tasks into dataset v4 and preflight it on Daytona.

Block four left the workspace families all-pass (service and terminal solved by every team) and the two
model-designed scientific simulations solved outright. The eight replacements come from the round-two
outside-model designs: two efficiency-bound scientific tasks whose derived sequences force a linear or
monotone-deque pass at n up to 200000, three harder multi-rule service state machines, and three terminal
pipeline selections where exactly one of five literal commands meets a byte-exact report. The development
split is copied byte-identical from v3, and the Daytona reference preflight re-verifies all 144 training
problems against v4's digests.
"""

import hashlib
import json
import os
import subprocess
import sys
from itertools import chain
from pathlib import Path

checkout = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(checkout))

import modal  # noqa: E402

from competition.swarm_halo_modal import image, volume  # noqa: E402

app = modal.App("swarm-dataset-v4")

SWAPS = {
    "authored:batch-buffer-dispatch": "authored:lcg-regime-reset-accumulator",
    "authored:charge-discharge-cycles": "authored:lcg-window-max-threshold",
    "authored:cabinet-rotate-stock": "authored:warehouse-pick-queue",
    "authored:calendar-cutoff": "authored:helpdesk-assignment-revisions",
    "authored:confirm-tree-delivery": "authored:points-ledger-reversals",
    "authored:launch-blank-rows": "authored:regional-revenue-threshold",
    "authored:leaf-size-highwater": "authored:user-traffic-quota",
    "authored:ledger-pair-swap": "authored:department-hours-join",
}


def _rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def _digest(path):
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


@app.function(image=image, timeout=3600, volumes={"/mnt/halo": volume})
def build():
    from competition.swarm_mixed_programming import authored_programming
    from competition.swarm_mixed_workspace_tasks import authored_workspaces

    v3 = Path("/mnt/halo/swarm/data-synthetic-search-v3")
    v4 = Path("/mnt/halo/swarm/data-synthetic-search-v4")
    if v4.exists():
        raise SystemExit("dataset v4 already exists; move it aside to rebuild")
    v4.mkdir()

    authored = chain(authored_programming(), authored_workspaces())
    replacements = {
        record["public"]["problem_id"]: record for record in authored
        if record["public"]["problem_id"] in SWAPS.values()
    }
    assert set(replacements) == set(SWAPS.values()), sorted(replacements)

    for name in ("valid.jsonl", "valid.private.jsonl"):
        (v4 / name).write_bytes((v3 / name).read_bytes())
        assert _digest(v4 / name) == _digest(v3 / name), name

    replaced = 0
    for name in ("train.jsonl", "train.private.jsonl"):
        key = "public" if name == "train.jsonl" else "private"
        with (v4 / name).open("x") as target:
            for row in _rows(v3 / name):
                pid = row["problem_id"]
                if pid in SWAPS:
                    row = replacements[SWAPS[pid]][key]
                    replaced += 1
                target.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")
    assert replaced == 2 * len(SWAPS), replaced

    provenance = json.loads((v3 / "provenance.json").read_text())
    authored_text = "\n".join(
        json.dumps(task, allow_nan=False, sort_keys=True)
        for task in chain(authored_programming(), authored_workspaces())
    )
    provenance["authored_sha256"] = hashlib.sha256(authored_text.encode()).hexdigest()
    provenance["files"] = {path.name: _digest(path) for path in sorted(v4.glob("*.jsonl"))}
    (v4 / "provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    print("dataset v4 written; replaced", replaced // 2, "train tasks per split file")

    out = Path("/mnt/halo/swarm/reference-synthetic-search-v4")
    result = subprocess.run(
        [sys.executable, "-m", "competition.swarm_reference", "preflight",
         "--data", str(v4), "--out", str(out), "--backend", "daytona", "--workers", "4"],
        cwd="/workspace", capture_output=True, text=True,
        env=dict(os.environ, PYTHONPATH="/workspace"),
    )
    print(result.stdout[-6000:])
    if result.returncode != 0:
        print(result.stderr[-4000:])
        raise SystemExit("reference preflight failed")
    report = json.loads((out / "preflight.json").read_text())
    assert not report["failed"], report["failed"]
    assert len(report["passed"]) == 144, len(report["passed"])
    volume.commit()
    print("PREFLIGHT PASSED:", len(report["passed"]), "problems")


@app.local_entrypoint()
def main():
    key = os.environ.get("DAYTONA_API_KEY")
    if not key:
        raise SystemExit("load DAYTONA_API_KEY from the ignored .env")
    build.with_options(secrets=[modal.Secret.from_dict({"DAYTONA_API_KEY": key})]).remote()
