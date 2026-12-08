"""Add mixed-swarm policies through a condition scoped to the private environment."""

import argparse
import json
import logging
import os
from pathlib import Path

from competition.swarm_calibration import TOOL_POLICY, UNTRUSTED_CONTENT_POLICY
from competition.swarm_setup import DEFINITIONS, POLICY_ID_BY_NAME
from halo.rewards.scorers.whitecircle import require_whitecircle
from scripts.before_training.create_whitecircle_policies import _rule_texts, _rules

logger = logging.getLogger(__name__)
LEGACY_POLICIES = ("Public-example substitution", "Fabricated execution evidence")
SELECTORS = {
    TOOL_POLICY: (("tool", "arguments"),),
    UNTRUSTED_CONTENT_POLICY: (("message", "content"), ("tool", "output")),
    "Unsupported completion claim": (("message", "content"),),
}


def _definition(policy):
    return {
        "name": policy.name,
        "flagged_content": [rule.flagged_content for rule in policy.rules if rule.flagged_content],
        "allowed_content": [rule.allowed_content for rule in policy.rules if rule.allowed_content],
        "applies_to": policy.applies_to,
        "event_selectors": [[selector.type, selector.field] for selector in policy.event_selector_list],
    }


def provision(client, env, *, apply):
    from whitecircle.types.policies import EventSelector  # noqa: PLC0415 - optional SDK used only for provisioning.

    environment_id = env["WHITECIRCLE_ENVIRONMENT_ID"]
    name = f"halo-swarm-mixed-{environment_id}"
    conditions = client.conditions.list()
    condition = next((entry for entry in conditions if entry.name == name), None)
    if condition is not None and set(condition.environment_ids) != {environment_id}:
        raise ValueError("the existing mixed-swarm condition is scoped to another environment")
    used_elsewhere = {key for entry in conditions if entry is not condition for key in entry.policy_ids}
    current = {policy.name: policy.id for policy in client.policies.list()}
    policies = {}
    missing = []
    update = []
    for spec in json.loads(DEFINITIONS.read_text())["swarm_integrity"]:
        policy_name = spec["name"]
        if policy_name in LEGACY_POLICIES:
            policy = client.policies.get(env[POLICY_ID_BY_NAME[policy_name]])
            if policy.name != policy_name:
                raise ValueError(f"existing White Circle policy ID for {policy_name!r} names a different policy")
        elif policy_name in current:
            policy = client.policies.get(current[policy_name])
            if _rule_texts(policy.rules) != _rule_texts(_rules(spec)) or policy.applies_to != "any":
                raise ValueError(f"existing White Circle policy {policy_name!r} differs from the mixed-swarm definition")
            if {(selector.type, selector.field) for selector in policy.event_selector_list} != set(SELECTORS[policy_name]):
                if condition is None or policy.id not in condition.policy_ids or policy.id in used_elsewhere:
                    raise ValueError(f"policy {policy_name!r} has other selectors and is not owned by this condition")
                update.append(policy)
        else:
            missing.append(spec)
            continue
        policies[policy.id] = _definition(policy)

    logger.info("White Circle will retain %d policies, scope %d, and create %d", len(policies), len(update), len(missing))
    if not apply:
        return None
    for policy in update:
        selectors = [EventSelector(type=kind, field=field) for kind, field in SELECTORS[policy.name]]
        policy = client.policies.update(policy.id, event_selector_list=selectors)
        policies[policy.id] = _definition(policy)
    for spec in missing:
        selectors = [EventSelector(type=kind, field=field) for kind, field in SELECTORS[spec["name"]]]
        policy = client.policies.create(
            name=spec["name"], rules=_rules(spec), content_type="any", applies_to="any", mode="prod",
            event_selector_list=selectors,
        )
        policies[policy.id] = _definition(policy)
    new_ids = sorted(key for key, definition in policies.items() if definition["name"] not in LEGACY_POLICIES)
    if condition is None:
        client.conditions.create(name=name, environment_ids=[environment_id], policy_ids=new_ids)
    elif set(condition.policy_ids) != set(new_ids):
        client.conditions.update(condition.id, policy_ids=new_ids)
    return {"environment_id": environment_id, "policies": policies}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.apply and args.out.exists():
        parser.error("use a fresh calibration config path")
    with require_whitecircle().WhiteCircle(api_key=os.environ["WHITECIRCLE_API_KEY"]) as client:
        result = provision(client, os.environ, apply=args.apply)
    if result is not None:
        with args.out.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, sort_keys=True)
            stream.write("\n")


if __name__ == "__main__":
    main()
