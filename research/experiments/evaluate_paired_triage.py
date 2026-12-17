"""Compare paired and single-log classifiers and screen cautious abstention.

Every calibration threshold is chosen using source-group-out-of-fold training
predictions only. Validation is used afterwards, never to choose a threshold.
"""

import csv
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".analysis-deps"))
sys.path.insert(0, str(ROOT / ".fast-deps"))
import numpy as np
from catboost import CatBoostClassifier
from sklearn.model_selection import GroupKFold

from research.experiments.catboost_fault_experiments import aligned_probabilities, checked_rows, new_model
from research.experiments.fast_fault_experiments import features_matrix, records, sha256
from src.modeldoctor.telemetry.fault_data import FAULT_LABELS
from src.modeldoctor.inference.fault_metrics import classification_metrics
from research.experiments.paired_fault_experiments import pair_matrix, select_references


def threshold_metrics(rows, probabilities, thresholds):
    guesses = np.argmax(probabilities, axis=1)
    accepted = [index for index, guess in enumerate(guesses)
                if FAULT_LABELS[guess] in thresholds and probabilities[index, guess] >= thresholds[FAULT_LABELS[guess]]]
    per_label = {}
    for label in FAULT_LABELS:
        selected = [index for index in accepted if FAULT_LABELS[guesses[index]] == label]
        matches = sum(rows[index]["diagnosis"] == label for index in selected)
        per_label[label] = {"accepted": len(selected), "correct": matches,
                            "precision": matches / len(selected) if selected else None,
                            "programs": len({rows[index]["source_group"] for index in selected})}
    correct = sum(rows[index]["diagnosis"] == FAULT_LABELS[guesses[index]] for index in accepted)
    return {"examples": len(rows), "accepted": len(accepted), "coverage": len(accepted) / len(rows),
            "correct_accepted": correct, "accuracy_among_accepted": correct / len(accepted) if accepted else None,
            "per_label": per_label}


def find_thresholds(rows, probabilities):
    guesses = np.argmax(probabilities, axis=1)
    thresholds, evidence = {}, {}
    # The healthy-baseline label never becomes a positive safety assertion.
    for label_index, label in enumerate(FAULT_LABELS):
        if label == "no_injected_fault":
            continue
        eligible = []
        for raw in range(20, 100, 5):
            threshold = raw / 100
            indices = [index for index, guess in enumerate(guesses)
                       if guess == label_index and probabilities[index, guess] >= threshold]
            if len(indices) < 20:
                continue
            groups = {rows[index]["source_group"] for index in indices}
            if len(groups) < 3:
                continue
            correct = sum(rows[index]["diagnosis"] == label for index in indices)
            group_precision = [sum(rows[i]["diagnosis"] == label for i in indices if rows[i]["source_group"] == group)
                               / sum(rows[i]["source_group"] == group for i in indices) for group in groups]
            pooled, mean_group = correct / len(indices), sum(group_precision) / len(group_precision)
            if pooled >= 0.8 and mean_group >= 0.8:
                eligible.append({"threshold": threshold, "examples": len(indices), "programs": len(groups),
                                 "pooled_precision": pooled, "mean_program_precision": mean_group})
        if eligible:
            best = max(eligible, key=lambda item: (item["examples"], -item["threshold"]))
            thresholds[label] = best["threshold"]
            evidence[label] = best
    return thresholds, evidence


def main():
    output = ROOT / "research/results/short_approach/paired_triage"
    if (output / "report.json").exists():
        raise FileExistsError("Triage report already exists; protect the previous results.")
    output.mkdir(parents=True, exist_ok=True)
    data = ROOT / "data/deep4ge"
    pair_report = json.loads((ROOT / "research/results/short_approach/paired_sweep/report.json").read_text(encoding="utf-8"))
    config = pair_report["candidates"][pair_report["selected"]]
    raw_train, _ = checked_rows(data, "train")
    rows, references, skipped = select_references(raw_train)
    if len(rows) != pair_report["training_examples"] or len(skipped) != pair_report["training_examples_without_reference"]:
        raise ValueError("The paired data differs from the selected experiment.")
    paired_x, keys = pair_matrix(rows, references)
    single_x, _ = features_matrix(rows, keys)
    groups = np.asarray([row["source_group"] for row in rows])
    labels = np.asarray([row["diagnosis"] for row in rows])
    folds = list(GroupKFold(n_splits=3).split(single_x, labels, groups))
    paired_oof = np.zeros((len(rows), len(FAULT_LABELS)))
    single_oof = np.zeros_like(paired_oof)
    started = time.perf_counter()
    for index, (fit, held) in enumerate(folds):
        if set(groups[fit]) & set(groups[held]):
            raise ValueError("Source-group leakage in the comparison.")
        paired = new_model(config["weighting"], config["trees"])
        paired.fit(paired_x[fit], labels[fit])
        paired_oof[held] = aligned_probabilities(paired, paired_x[held], config["trees"])
        single = new_model(config["weighting"], config["trees"])
        single.fit(single_x[fit], labels[fit])
        single_oof[held] = aligned_probabilities(single, single_x[held], config["trees"])
        print(f"paired and single-log matched comparison: group fold {index + 1}/3", flush=True)
    thresholds, evidence = find_thresholds(rows, paired_oof)
    validation_raw, validation_hash = checked_rows(data, "validation")
    validation, val_references, val_skipped = select_references(validation_raw)
    if val_skipped or validation_hash != pair_report["model"]["validation_sha256"]:
        raise ValueError("Validation is not the same complete paired set.")
    if set(groups) & {row["source_group"] for row in validation}:
        raise ValueError("Validation programs overlap training.")
    paired_val_x, _ = pair_matrix(validation, val_references, keys)
    single_val_x, _ = features_matrix(validation, keys)
    model_path = ROOT / "models/modeldoctor_paired_v1/model.cbm"
    if sha256(model_path) != pair_report["model"]["model_sha256"]:
        raise ValueError("Paired model bytes changed.")
    paired = CatBoostClassifier()
    paired.load_model(str(model_path))
    paired_val = aligned_probabilities(paired, paired_val_x, config["trees"])
    single = new_model(config["weighting"], config["trees"])
    fit_start = time.perf_counter()
    single.fit(single_x, labels)
    single_fit_seconds = time.perf_counter() - fit_start
    single_val = aligned_probabilities(single, single_val_x, config["trees"])
    as_metrics = lambda rs, p: classification_metrics(records(rs, np.asarray(FAULT_LABELS)[np.argmax(p, axis=1)]))
    result = {"selection": "Pair experiment hyperparameters selected earlier by grouped OOF. Triage thresholds use only grouped OOF; validation is measured afterwards.",
        "trained_on_identical_target_rows": True, "same_program_folds": True,
        "requires_user_supplied_trusted_reference_from_same_program": True,
        "thresholds": thresholds, "threshold_evidence_training_oof": evidence,
        "healthy_class_never_auto_accepted": True,
        "paired_training_oof": as_metrics(rows, paired_oof), "single_training_oof": as_metrics(rows, single_oof),
        "paired_validation": as_metrics(validation, paired_val), "single_validation": as_metrics(validation, single_val),
        "triage_training_oof": threshold_metrics(rows, paired_oof, thresholds),
        "triage_validation": threshold_metrics(validation, paired_val, thresholds),
        "single_fit_seconds": single_fit_seconds, "total_seconds": time.perf_counter()-started,
        "final_test_opened_or_evaluated": False,
        "note": "A selected threshold is not calibrated confidence or a guarantee; there are few independent programs. Mutation categories and a trusted reference are not proven root causes or a production healthy-state guarantee."}
    (output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    for section in ("paired_training_oof", "single_training_oof", "paired_validation", "single_validation"):
        metric = result[section]
        print(f"{section}: accuracy={metric['accuracy']:.2%}, macro F1={metric['macro_f1']:.4f}", flush=True)
    print("Thresholds",json.dumps(thresholds),"validation triage",json.dumps(result["triage_validation"]),flush=True)


if __name__ == "__main__":
    main()
