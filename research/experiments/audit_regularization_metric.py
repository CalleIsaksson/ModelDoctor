"""Replay held-out regularization pairs with balanced validation accuracy logged."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn.modules.module import register_module_forward_hook

from research.experiments.audit_incidents import ROOT, digest, save
from research.experiments.collect_diagnosis_v3 import WORK, changes, original_data, reference_config
from research.experiments.network_benchmark import BenchNet, trajectory
from research.experiments.reversal_data import partitions
from src.modeldoctor.telemetry.fault_data import compact_number, input_hash
from src.modeldoctor.diagnostics.model_change_diagnostics import MODEL_PATH, ModelChangeDiagnostic


REGULARIZATION = "regularization_fault"
PUBLISHED = ROOT / "research/results/diagnosis_v3"


def replay(data, config, seed):
    features, targets = data[1]
    classes = [targets == label for label in targets.unique()]
    balanced = []

    def measure(module, inputs, outputs):
        if isinstance(module, BenchNet) and not module.training and inputs[0] is features:
            hits = outputs.argmax(dim=1) == targets
            balanced.append(float(torch.stack([hits[group].float().mean() for group in classes]).mean()))

    hook = register_module_forward_hook(measure)
    try:
        original, probe, context, assessment = trajectory(data, config, seed)
    finally:
        hook.remove()
    if len(balanced) != config["epochs"]:
        raise ValueError("Expected one matched validation measurement per epoch.")
    sampled = [compact_number(balanced[epoch]) for epoch in json.loads(original["sampled_epochs"])]
    return original, {"val_acc": json.dumps(sampled)}, probe, context, assessment


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def published_pairs(heldout):
    scores_path = PUBLISHED / "heldout_scores.json"
    freeze_path = PUBLISHED / "freeze.json"
    scores, freeze = read(scores_path), read(freeze_path)
    if digest(heldout) != scores["benchmark_sha256"] or digest(freeze_path) != scores["freeze_sha256"]:
        raise ValueError("The audit requires the published final test and freeze manifest.")
    for path in ("experiments/collect_diagnosis_v3.py", "experiments/network_benchmark.py",
                 "experiments/reversal_data.py", "model_change_diagnostics.py", "network_diagnostics.py"):
        # These checksums belong to the historical evaluation, never silently re-freeze.
        source = ROOT / ("research" if path.startswith("experiments/") else "src/modeldoctor/diagnostics") / path
        if digest(source) != freeze["checksums"][path]:
            raise ValueError(f"Frozen source changed: {path}")
    if digest(MODEL_PATH) != freeze["checksums"][(WORK / "model_change.json").as_posix()]:
        raise ValueError("The measured-change model differs from the frozen evaluation.")
    return [(row, prediction) for row, prediction in zip(read(heldout), scores["predictions"], strict=True)
            if row["intervention_category"] == REGULARIZATION]


def tail_gap(target, reference):
    return (sum(json.loads(reference["val_acc"])[-3:]) - sum(json.loads(target["val_acc"])[-3:])) / 3.


def summarize(results):
    faults = [row for row in results if row["expected"] == REGULARIZATION]
    summary = {"pairs": len(results), "faults": len(faults), "controls": len(results) - len(faults)}
    for name in ("ordinary", "balanced"):
        alerts = [row for row in results if row[name]["specialist_alert"]]
        summary[name] = {
            "faults_with_gap_of_at_least_five_points": sum(row[name]["last_three_gap"] >= .05 for row in faults),
            "correct_alerts": sum(row["expected"] == REGULARIZATION for row in alerts),
            "false_alerts": sum(row["expected"] != REGULARIZATION for row in alerts),
        }
    return summary


def audit(heldout, archives):
    pairs = published_pairs(heldout)
    classifier = ModelChangeDiagnostic()
    references, datasets = {}, {}
    results = []
    for row, previous in pairs:
        if (row["example_id"], row["diagnosis"]) != (previous["example_id"], previous["diagnosis"]):
            raise ValueError("Published predictions are not aligned with the test rows.")
        name, kind, seed, intervention = row["example_id"].split("_", 3)
        seed = int(seed)
        if name not in datasets:
            datasets[name] = original_data(name, archives)
        x, y, sha = datasets[name]
        if sha != row["source_sha256"]:
            raise ValueError(f"Source archive differs from the frozen test: {name}")
        data = partitions(x, y, seed)
        config = reference_config(kind, seed)
        key = name, kind, seed
        if key not in references:
            references[key] = replay(data, config, seed)
        reference, balanced_reference, ref_probe, ref_context, ref_assessment = references[key]
        change = {name: override for name, category, override in changes(config) if category == REGULARIZATION}
        target, balanced_target, probe, context, assessment = replay(data, {**config, **change[intervention]}, seed)
        if (input_hash(target) != row["input_sha256"] or input_hash(reference) != row["reference_sha256"]
                or (probe, ref_probe, context, ref_context, assessment, ref_assessment)
                != (row["probe"], row["reference_probe"], row["model_context"], row["reference_context"],
                    row["target_assessment"], row["reference_assessment"])):
            raise ValueError(f"Original measurements did not reproduce: {row['example_id']}")
        outcome = {"example_id": row["example_id"], "program": name, "expected": row["diagnosis"],
                   "assessment_gap": ref_assessment - assessment}
        for label, a, b in (("ordinary", target, reference),
                            ("balanced", target | balanced_target, reference | balanced_reference)):
            prediction = classifier.predict(a, b, context, ref_context) if previous["before"] is None else None
            alert = prediction[0] if prediction is not None else None
            if label == "ordinary" and (previous["before"] or alert) != previous["after"]:
                raise ValueError(f"Original model decision changed: {row['example_id']}")
            outcome[label] = {"last_three_gap": tail_gap(a, b), "specialist_alert": alert == REGULARIZATION}
        results.append(outcome)
    return {"benchmark_sha256": digest(heldout), "model_sha256": digest(MODEL_PATH),
            "summary": summarize(results),
            "programs": {name: summarize([row for row in results if row["program"] == name]) for name in sorted(datasets)},
            "cases": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heldout", type=Path, default=WORK / "heldout.json")
    parser.add_argument("--archives", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=WORK / "regularization_metric_audit.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    report = audit(args.heldout, args.archives)
    save(args.out, report)
    print(json.dumps({"summary": report["summary"], "programs": report["programs"]}, indent=2), flush=True)
