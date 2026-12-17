"""Replay the frozen hybrid comparison using a rule on the same recorded settings."""

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE = "experiments/reversal_data.py"
FIELD_DIAGNOSES = {
    "width": "layer_fault",
    "loss": "loss_fault",
    "optimizer_step": "optimization_fault",
    "initialization": "weight_fault",
    "dropout": "regularization_fault",
}


def diagnose_changed_setting(reference, target):
    changes = {key for key, value in reference.items() if target[key] != value}
    if not changes:
        return "no_injected_fault"
    if len(changes) == 1:
        return FIELD_DIAGNOSES.get(changes.pop())
    return None


def main():
    root = ROOT / "research/results/hybrid_v2"
    # Read the actual settings used by the frozen job, without importing the
    # training harness or using its expected category as a rule input.
    manifest = json.loads((root / "freeze.json").read_text(encoding="utf-8"))
    source = (ROOT / "research/frozen/reversal_data.py").read_bytes()
    if hashlib.sha256(source).hexdigest() != manifest["checksums"][SOURCE]:
        raise SystemExit(f"{SOURCE} does not match the SHA-256 in the frozen hybrid manifest.")
    tree = ast.parse(source, filename=SOURCE)
    assignments = {node.targets[0].id: node.value for node in ast.walk(tree)
                   if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
    treatments = ast.literal_eval(assignments["TREATMENTS"])
    reference = {ast.literal_eval(key): ast.literal_eval(value)
                 for key, value in zip(assignments["config"].keys, assignments["config"].values, strict=True)
                 if isinstance(value, ast.Constant)}
    saved = json.loads((root / "reserved_programs.json").read_text(encoding="utf-8"))
    pairs = []
    for row in saved["predictions"]:
        edit = treatments[row["treatment"]][1]
        if edit.keys() - FIELD_DIAGNOSES.keys():
            continue
        pairs.append((row["expected"], row["prediction"], diagnose_changed_setting(reference, {**reference, **edit})))
    controls = [pair for pair in pairs if pair[0] == "no_injected_fault"]
    print(json.dumps({
        "pairs": len(pairs),
        "controls": len(controls),
        "llama_correct": sum(expected == llama for expected, llama, _ in pairs),
        "rule_correct": sum(expected == rule for expected, _, rule in pairs),
        "llama_control_alerts": sum(expected != llama for expected, llama, _ in controls),
        "rule_control_alerts": sum(expected != rule for expected, _, rule in controls),
    }, indent=2))


if __name__ == "__main__":
    main()
