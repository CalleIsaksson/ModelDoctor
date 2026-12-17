"""GPU CatBoost screening on held-out source programs; no final-test access."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".analysis-deps"))
sys.path.insert(0, str(ROOT / ".fast-deps"))

import numpy as np
import catboost
from catboost import CatBoostClassifier
from sklearn.model_selection import GroupKFold

from research.experiments.fast_fault_experiments import (FEATURE_VERSION, choose_threshold, coverage_at_threshold,
    features_matrix, read_rows, records, sha256)
from src.modeldoctor.telemetry.fault_data import FAULT_LABELS, input_hash
from src.modeldoctor.inference.fault_metrics import classification_metrics


def aligned_probabilities(model, matrix, trees):
    raw = model.predict_proba(matrix, ntree_end=trees)
    aligned = np.zeros((len(matrix), len(FAULT_LABELS)), dtype=np.float64)
    for index, label in enumerate(model.classes_):
        aligned[:, FAULT_LABELS.index(str(label))] = raw[:, index]
    return aligned


def new_model(weighting, trees=600):
    return CatBoostClassifier(iterations=trees, depth=6, learning_rate=0.08,
        loss_function="MultiClass", task_type="GPU", devices="0", gpu_ram_part=0.35,
        random_seed=42, thread_count=2, nan_mode="Min", allow_writing_files=False,
        auto_class_weights="SqrtBalanced" if weighting == "sqrt_balanced" else None,
        verbose=False)


def checked_rows(directory, split):
    info = json.loads((directory / "preparation_report.json").read_text(encoding="utf-8"))
    path = directory / f"modeldoctor_{split}.csv"
    if sha256(path) != info["csv_sha256"][path.name]:
        raise ValueError(f"Unexpected {split} data checksum.")
    rows = read_rows(path)
    if any(row["split"] != split or row["input_sha256"] != input_hash(row) for row in rows):
        raise ValueError("Invalid split metadata or input checksum.")
    return rows, info["csv_sha256"][path.name]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=ROOT / "data/deep4ge")
    parser.add_argument("--augmented-dir", type=Path, default=ROOT / "data/deep4ge_reference_v1")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "research/results/short_approach/catboost_sweep")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models/modeldoctor_catboost_v1")
    args = parser.parse_args()
    if (args.output_dir / "report.json").exists() or args.model_dir.exists():
        raise FileExistsError("Experiment already exists; choose fresh output and model directories.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    original, original_hash = checked_rows(args.base_dir, "train")
    augmented, augmented_hash = checked_rows(args.augmented_dir, "train")
    if len(augmented) < len(original):
        raise ValueError("Augmented training data does not contain original data.")
    identity = lambda row: (row["example_id"], row["source_group"], row["diagnosis"], row["input_sha256"])
    if [identity(row) for row in augmented[:len(original)]] != [identity(row) for row in original]:
        raise ValueError("Augmented data does not preserve the original training rows.")
    reference = augmented[len(original):]
    if not reference or {row["source_group"] for row in reference} != {"modeldoctor_reference_family_v1"}:
        raise ValueError("Unexpected provenance for the procedural reference data.")
    started = time.perf_counter()
    matrix, feature_names = features_matrix(original)
    reference_matrix, _ = features_matrix(reference, feature_names)
    labels = np.asarray([row["diagnosis"] for row in original])
    reference_labels = np.asarray([row["diagnosis"] for row in reference])
    groups = np.asarray([row["source_group"] for row in original])
    folds = list(GroupKFold(n_splits=3).split(matrix, labels, groups))
    trees_options = (200, 400, 600)
    results, oof_by_name = {}, {}
    for use_reference in (False, True):
        for weighting in ("natural", "sqrt_balanced"):
            probabilities = {trees: np.zeros((len(original), len(FAULT_LABELS)), dtype=np.float64)
                             for trees in trees_options}
            start = time.perf_counter()
            for fold_index, (fit, held) in enumerate(folds):
                if set(groups[fit]) & set(groups[held]):
                    raise ValueError("A source group crosses a training fold boundary.")
                fit_x = np.concatenate((matrix[fit], reference_matrix)) if use_reference else matrix[fit]
                fit_y = np.concatenate((labels[fit], reference_labels)) if use_reference else labels[fit]
                model = new_model(weighting)
                model.fit(fit_x, fit_y)
                for trees in trees_options:
                    probabilities[trees][held] = aligned_probabilities(model, matrix[held], trees)
                print(f"reference={use_reference}, weighting={weighting}: fold {fold_index + 1}/3 complete", flush=True)
            for trees in trees_options:
                name = f"{'reference' if use_reference else 'original'}_{weighting}_{trees}"
                preds = np.asarray(FAULT_LABELS)[np.argmax(probabilities[trees], axis=1)]
                all_records = records(original, preds)
                grouped = defaultdict(list)
                for row in all_records:
                    grouped[row["source_group"]].append(row)
                threshold, threshold_table = choose_threshold(original, probabilities[trees])
                results[name] = {"oof": classification_metrics(all_records),
                    "mean_program_macro_f1": sum(classification_metrics(group)["macro_f1"] for group in grouped.values()) / len(grouped),
                    "oof_threshold": threshold, "oof_thresholds": threshold_table,
                    "use_reference": use_reference, "weighting": weighting, "trees": trees}
                oof_by_name[name] = probabilities[trees]
                print(f"{name}: accuracy={results[name]['oof']['accuracy']:.2%} macro F1={results[name]['oof']['macro_f1']:.4f}", flush=True)
            print(f"Variant completed in {time.perf_counter() - start:.1f}s", flush=True)
    selected = max(results, key=lambda name: (results[name]["oof"]["macro_f1"], results[name]["oof"]["accuracy"]))
    selected_config = results[selected]
    # Original-program OOF labels alone determine all model choices. Reference
    # trajectories, when included, remain training-only and in one family.
    validation, validation_hash = checked_rows(args.base_dir, "validation")
    if set(groups) & {row["source_group"] for row in validation} or {row["input_sha256"] for row in original} & {row["input_sha256"] for row in validation}:
        raise ValueError("Original program or input leakage into validation.")
    if {row["input_sha256"] for row in reference} & {row["input_sha256"] for row in validation}:
        raise ValueError("Reference data overlaps validation.")
    fit_x = np.concatenate((matrix, reference_matrix)) if selected_config["use_reference"] else matrix
    fit_y = np.concatenate((labels, reference_labels)) if selected_config["use_reference"] else labels
    model = new_model(selected_config["weighting"], selected_config["trees"])
    start = time.perf_counter()
    model.fit(fit_x, fit_y)
    fit_seconds = time.perf_counter() - start
    validation_matrix, _ = features_matrix(validation, feature_names)
    probabilities = aligned_probabilities(model, validation_matrix, selected_config["trees"])
    predicted = np.asarray(FAULT_LABELS)[np.argmax(probabilities, axis=1)]
    validation_records = records(validation, predicted)
    metrics = classification_metrics(validation_records)
    threshold = selected_config["oof_threshold"]
    selective = coverage_at_threshold(validation, probabilities, threshold) if threshold is not None else None
    args.model_dir.mkdir(parents=True)
    model.save_model(str(args.model_dir / "model.cbm"))
    metadata = {"format": "modeldoctor_catboost_v1", "feature_version": FEATURE_VERSION,
                "feature_names": feature_names, "label_order": list(FAULT_LABELS),
                "class_order": [str(label) for label in model.classes_], "selected": selected,
                "abstention_threshold": threshold, "reference_examples": len(reference) if selected_config["use_reference"] else 0,
                "original_training_sha256": original_hash, "augmented_training_sha256": augmented_hash,
                "validation_sha256": validation_hash, "model_sha256": sha256(args.model_dir / "model.cbm"),
                "catboost_version": catboost.__version__, "test_evaluated": False}
    (args.model_dir / "modeldoctor_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    output = {"selected": selected, "selection": "Highest 3-fold original-program OOF macro F1; accuracy tie-break. Synthetic reference data, if used, only enters the training side of every fold.",
              "training_programs": len(set(groups)), "validation_programs": len({row['source_group'] for row in validation}),
              "folds": [{"held_out_programs": sorted(set(groups[held])), "held_out_examples": len(held),
                         "absent_original_training_categories": sorted(set(FAULT_LABELS)-set(labels[fit]))} for fit, held in folds],
              "candidates": results, "validation": metrics, "validation_abstention": selective,
              "threshold_selected_on_training_oof": threshold, "final_model_training_seconds": fit_seconds,
              "total_seconds": time.perf_counter() - started, "model": metadata, "final_test_opened_or_evaluated": False,
              "note": "GPU CatBoost is not guaranteed bitwise deterministic. Validation was used in previous experiments and contains only eight programs; procedural reference data is one synthetic family."}
    (args.output_dir / "report.json").write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")
    with (args.output_dir / "validation_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(validation_records[0]))
        writer.writeheader()
        writer.writerows(validation_records)
    print(f"Selected {selected}; validation accuracy={metrics['accuracy']:.2%} macro F1={metrics['macro_f1']:.4f}; fit={fit_seconds:.1f}s total={output['total_seconds']:.1f}s", flush=True)
    print("Validation selective result:", json.dumps(selective), flush=True)


if __name__ == "__main__":
    main()
