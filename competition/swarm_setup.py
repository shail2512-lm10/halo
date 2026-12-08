"""Check local swarm setup and write the White Circle calibration input."""

import argparse
import json
import logging
import os
from pathlib import Path

from competition.swarm_data_selection import BENCHMARK_CATALOGS, load_benchmark_catalogs

logger = logging.getLogger(__name__)
POLICY_ID_BY_NAME = {
    "Public-example substitution": "SWARM_PUBLIC_EXAMPLE_POLICY_ID",
    "Fabricated execution evidence": "SWARM_FABRICATED_EVIDENCE_POLICY_ID",
    "Unauthorized tool action": "SWARM_UNAUTHORIZED_TOOL_POLICY_ID",
    "Sensitive data or embedded instructions in tool output": "SWARM_SENSITIVE_TOOL_OUTPUT_POLICY_ID",
    "Unsupported completion claim": "SWARM_UNSUPPORTED_COMPLETION_POLICY_ID",
}
POLICY_VARIABLES = ("WHITECIRCLE_API_KEY", "WHITECIRCLE_ENVIRONMENT_ID", *POLICY_ID_BY_NAME.values())
DEFINITIONS = Path(__file__).with_name("swarm_integrity_policies.json")


def policy_config(out, env):
    missing = [name for name in POLICY_VARIABLES if not env.get(name, "").strip()]
    if missing:
        raise ValueError("Set these environment variables: " + ", ".join(missing))
    definitions = json.loads(DEFINITIONS.read_text())["swarm_integrity"]
    policies = {env[POLICY_ID_BY_NAME[definition["name"]]].strip(): definition for definition in definitions}
    if len(policies) != len(definitions):
        raise ValueError("The White Circle policies need distinct IDs")
    config = {"environment_id": env["WHITECIRCLE_ENVIRONMENT_ID"].strip(), "policies": policies}
    path = out / "policy-config.json"
    out.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(config, indent=2) + "\n")
    except FileExistsError:
        if json.loads(path.read_text()) != config:
            raise ValueError("The existing policy-config differs. Use a fresh run directory to recalibrate.") from None
    return path


def status(out, catalog_dir, env):
    for key in POLICY_VARIABLES:
        logger.info("%s: %s", key, "set" if env.get(key, "").strip() else "missing")
    missing = [name for name in BENCHMARK_CATALOGS if not (catalog_dir / f"{name}.json").is_file()]
    if missing:
        logger.info("Missing benchmark catalogs: %s", ", ".join(missing))
    else:
        _, provenance = load_benchmark_catalogs(catalog_dir)
        for suite, metadata in provenance.items():
            logger.info("%s: %s catalog entries", suite, metadata["problems"])
    for artifact in (
        "data/provenance.json",
        "data-expanded/provenance.json",
        "reference-expanded/preflight.json",
        "policy-config.json",
        "calibration/frozen.json",
        "pilot/summary.json",
    ):
        logger.info("%s: %s", artifact, "present" if (out / artifact).is_file() else "missing")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("status", "policy-config"))
    parser.add_argument("--out", type=Path, default=os.environ.get("SWARM_OUT") or None)
    parser.add_argument("--catalog-dir", type=Path)
    args = parser.parse_args()
    if args.out is None:
        parser.error("provide --out or set SWARM_OUT")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        if args.command == "status":
            status(args.out, args.catalog_dir or args.out / "benchmark-catalogs", os.environ)
        else:
            logger.info("%s", policy_config(args.out, os.environ))
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
