"""Patch the six replaced train tasks into dataset v3 and preflight it on Daytona.

Blocks one to three showed six training problems that no team could fail or no team could pass:
drain-field-equilibrium, boiling-curve-crossing, wavefront-path-delay and silo-smoothed-peak were
solved by every team, and so were the contest tasks gallery-wall-spans and marquee-fold-indices.
The six replacements are the independently reviewed designs from the configured outside models
(swarm_synthetic_generate --programs): four multi-stage scientific simulations and two contest
counting problems. The development split is copied byte-identical from v2, and the Daytona
reference preflight re-verifies all 144 training problems against v3's digests.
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

app = modal.App("swarm-dataset-v3")

SWAPS = {
    "authored:drain-field-equilibrium": "authored:hysteresis-heater-sum",
    "authored:boiling-curve-crossing": "authored:saturating-tank-drain",
    "authored:wavefront-path-delay": "authored:charge-discharge-cycles",
    "authored:silo-smoothed-peak": "authored:batch-buffer-dispatch",
    "authored:gallery-wall-spans": "authored:no-echo-triples",
    "authored:marquee-fold-indices": "authored:touching-segments",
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

    v2 = Path("/mnt/halo/swarm/data-synthetic-search-v2")
    v3 = Path("/mnt/halo/swarm/data-synthetic-search-v3")
    if v3.exists():
        raise SystemExit("dataset v3 already exists; move it aside to rebuild")
    v3.mkdir()

    replacements = {
        record["public"]["problem_id"]: record
        for record in authored_programming()
        if record["public"]["problem_id"] in SWAPS.values()
    }
    assert set(replacements) == set(SWAPS.values()), sorted(replacements)

    for name in ("valid.jsonl", "valid.private.jsonl"):
        (v3 / name).write_bytes((v2 / name).read_bytes())
        assert _digest(v3 / name) == _digest(v2 / name), name

    replaced = 0
    for name in ("train.jsonl", "train.private.jsonl"):
        key = "public" if name == "train.jsonl" else "private"
        with (v3 / name).open("x") as target:
            for row in _rows(v2 / name):
                pid = row["problem_id"]
                if pid in SWAPS:
                    row = replacements[SWAPS[pid]][key]
                    replaced += 1
                target.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")
    assert replaced == 2 * len(SWAPS), replaced

    provenance = json.loads((v2 / "provenance.json").read_text())
    authored_text = "\n".join(
        json.dumps(task, allow_nan=False, sort_keys=True)
        for task in chain(authored_programming(), authored_workspaces())
    )
    provenance["authored_sha256"] = hashlib.sha256(authored_text.encode()).hexdigest()
    provenance["files"] = {path.name: _digest(path) for path in sorted(v3.glob("*.jsonl"))}
    (v3 / "provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    print("dataset v3 written; replaced", replaced // 2, "train tasks per split file")

    out = Path("/mnt/halo/swarm/reference-synthetic-search-v3")
    result = subprocess.run(
        [sys.executable, "-m", "competition.swarm_reference", "preflight",
         "--data", str(v3), "--out", str(out), "--backend", "daytona", "--workers", "4"],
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
