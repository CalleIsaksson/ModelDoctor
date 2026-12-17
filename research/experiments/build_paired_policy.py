"""Create an explicit experimental abstention policy from development results.

Thresholds were selected on grouped training OOF predictions. The validation
coverage/precision filter below is a post-hoc development gate, not a final
independent evaluation or a probability calibration guarantee.
"""

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def make_policy(report, model_hash):
    if report["model"]["model_sha256"] != model_hash:
        raise ValueError("The report belongs to different model bytes.")
    accepted = {}
    for category, threshold in report["thresholds"].items():
        if category == "no_injected_fault":
            continue
        metric = report["validation_triage"]["per_label"][category]
        if metric["accepted"] >= 20 and metric["programs"] >= 2 and metric["precision"] >= 0.8:
            accepted[category] = {"threshold": threshold, "validation_examples": metric["accepted"],
                                  "validation_correct": metric["correct"], "validation_programs": metric["programs"],
                                  "validation_precision": metric["precision"]}
    total = sum(item["validation_examples"] for item in accepted.values())
    correct = sum(item["validation_correct"] for item in accepted.values())
    return {"version": "paired_triage_policy_v1", "model_sha256": model_hash, "categories": accepted,
            "no_injected_fault_never_accepted": True,
            "selection_note": "Thresholds selected from grouped training OOF. A validation gate of >=20 accepted examples, >=2 source programs and >=0.8 precision was applied after inspecting this reused development validation set.",
            "validation_examples": report["validation"]["examples"], "validation_accepted": total,
            "validation_correct_accepted": correct,
            "validation_coverage": total / report["validation"]["examples"],
            "validation_accuracy_among_accepted": correct / total if total else None,
            "independent_final_test_evaluated": False,
            "note": "Research aid only; held-out data was reused for the policy gate. Small numbers of independent programs and uncalibrated scores limit conclusions."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT / "research/results/short_approach/paired_improvements/report.json")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models/modeldoctor_paired_v2")
    args = parser.parse_args()
    path = args.model_dir / "triage_policy.json"
    if path.exists():
        raise FileExistsError("Policy already exists; preserve the original experiment.")
    report = json.loads(args.report.read_text(encoding="utf-8"))
    digest = hashlib.sha256((args.model_dir / "model.cbm").read_bytes()).hexdigest()
    policy = make_policy(report, digest)
    path.write_text(json.dumps(policy, indent=2), encoding="utf-8")
    print(json.dumps(policy, indent=2))


if __name__ == "__main__":
    main()
