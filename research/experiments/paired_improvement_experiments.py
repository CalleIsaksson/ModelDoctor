"""Screen paired numerical models, including measured synthetic reference pairs.

Model selection uses held-out original source programs only. All procedural
reference examples remain exclusively in the training side of each fold.
"""

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".analysis-deps"))
sys.path.insert(0, str(ROOT / ".fast-deps"))
import catboost
import numpy as np
from catboost import CatBoostClassifier
from sklearn.model_selection import GroupKFold

from research.experiments.catboost_fault_experiments import aligned_probabilities, checked_rows
from research.experiments.evaluate_paired_triage import find_thresholds, threshold_metrics
from research.experiments.fast_fault_experiments import FEATURE_VERSION, records, sha256
from src.modeldoctor.telemetry.fault_data import FAULT_LABELS
from src.modeldoctor.inference.fault_metrics import classification_metrics
from research.experiments.paired_fault_experiments import PAIR_VERSION, pair_matrix, select_references


def procedural_reference_pairs(rows, manifest):
    """Use paired task/seed baselines for injections; another seed for baselines."""
    entries = {"reference_v1_" + Path(item["file"]).stem: item for item in manifest["records"]}
    if len(entries) != len(manifest["records"]) or len(rows) != len(entries):
        raise ValueError("Unexpected procedural reference provenance.")
    by_id = {row["example_id"]: row for row in rows}
    if set(entries) != set(by_id) or len(by_id) != len(rows):
        raise ValueError("Procedural rows and recorded manifest IDs do not match.")
    baseline = {}
    for name, item in entries.items():
        row = by_id[name]
        if (row["source_group"] != "modeldoctor_reference_family_v1" or row["diagnosis"] != item["diagnosis"]
                or row["source_sha256"] != item["source_sha256"]):
            raise ValueError("Procedural data labels or origin do not match the source manifest.")
        if item["injection"] == "baseline":
            key = (item["program"], item["seed"])
            if key in baseline:
                raise ValueError("Duplicate procedural baseline task/seed.")
            baseline[key] = row
    targets, references = [], []
    for row in rows:
        item = entries[row["example_id"]]
        if item["injection"] != "baseline":
            ref = baseline[(item["program"], item["seed"])]
        else:
            ref = next((candidate for (program, seed), candidate in sorted(baseline.items())
                        if program == item["program"] and seed != item["seed"]), None)
        if ref is None or ref["example_id"] == row["example_id"] or ref["input_sha256"] == row["input_sha256"]:
            raise ValueError("Procedural baseline must be an independent run with distinct observed input.")
        targets.append(row)
        references.append(ref)
    return targets, references


def view(matrix, feature_count, name):
    if name == "full":
        return matrix
    if name == "target_delta":
        return np.concatenate((matrix[:, :feature_count], matrix[:, 2 * feature_count:]), axis=1)
    raise ValueError("Unknown paired feature view.")


def model_for(weighting, trees):
    return CatBoostClassifier(iterations=trees, depth=6, learning_rate=0.08,
        loss_function="MultiClass", task_type="GPU", devices="0", gpu_ram_part=0.35,
        random_seed=42, thread_count=2, nan_mode="Min", allow_writing_files=False,
        auto_class_weights={"sqrt": "SqrtBalanced", "balanced": "Balanced"}[weighting], verbose=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=ROOT / "data/deep4ge")
    parser.add_argument("--augmented-dir", type=Path, default=ROOT / "data/deep4ge_reference_v1")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "research/results/short_approach/paired_improvements")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models/modeldoctor_paired_v2")
    args = parser.parse_args()
    if (args.output_dir / "report.json").exists() or args.model_dir.exists():
        raise FileExistsError("Experiment already exists; choose fresh output and model directories.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    original, train_hash = checked_rows(args.base_dir, "train")
    augmented, augmented_hash = checked_rows(args.augmented_dir, "train")
    identity = lambda row: (row["example_id"], row["source_group"], row["diagnosis"], row["input_sha256"])
    if [identity(row) for row in augmented[:len(original)]] != [identity(row) for row in original]:
        raise ValueError("Original training rows changed in the augmentation.")
    reference_rows = augmented[len(original):]
    source_report = json.loads((args.augmented_dir / "preparation_report.json").read_text(encoding="utf-8"))
    manifest_path = ROOT / "data/reference_faults_v1/collection_manifest.json"
    if sha256(manifest_path) != source_report["reference_manifest_sha256"]:
        raise ValueError("Procedural source manifest checksum changed.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    synthetic, synthetic_baselines = procedural_reference_pairs(reference_rows, manifest)
    original_inputs = {row["input_sha256"] for row in original}
    if original_inputs & {row["input_sha256"] for row in synthetic}:
        raise ValueError("Procedural training input duplicates original data.")
    rows, baselines, skipped = select_references(original)
    started = time.perf_counter()
    matrix, feature_names = pair_matrix(rows, baselines)
    synthetic_matrix, _ = pair_matrix(synthetic, synthetic_baselines, feature_names)
    labels = np.asarray([row["diagnosis"] for row in rows])
    synthetic_labels = np.asarray([row["diagnosis"] for row in synthetic])
    groups = np.asarray([row["source_group"] for row in rows])
    folds = list(GroupKFold(n_splits=3).split(matrix, labels, groups))
    counts, results, probabilities_by_name = (200, 400), {}, {}
    for feature_set in ("full", "target_delta"):
        x = view(matrix, len(feature_names), feature_set)
        synthetic_x = view(synthetic_matrix, len(feature_names), feature_set)
        for include_synthetic in (False, True):
            for weighting in ("sqrt", "balanced"):
                probabilities = {trees: np.zeros((len(rows), len(FAULT_LABELS))) for trees in counts}
                group_start = time.perf_counter()
                for index, (fit, held) in enumerate(folds):
                    if set(groups[fit]) & set(groups[held]):
                        raise ValueError("Original source group crosses a fold boundary.")
                    fit_x = np.concatenate((x[fit], synthetic_x)) if include_synthetic else x[fit]
                    fit_y = np.concatenate((labels[fit], synthetic_labels)) if include_synthetic else labels[fit]
                    model = model_for(weighting, max(counts))
                    model.fit(fit_x, fit_y)
                    for trees in counts:
                        probabilities[trees][held] = aligned_probabilities(model, x[held], trees)
                    print(f"{feature_set} synthetic={include_synthetic} weight={weighting}: group fold {index+1}/3",flush=True)
                for trees in counts:
                    name = f"{feature_set}_{'synthetic' if include_synthetic else 'original'}_{weighting}_{trees}"
                    predictions = np.asarray(FAULT_LABELS)[np.argmax(probabilities[trees], axis=1)]
                    metrics = classification_metrics(records(rows, predictions))
                    results[name] = {"oof": metrics, "feature_set": feature_set, "use_synthetic": include_synthetic,
                                     "weighting": weighting, "trees": trees}
                    probabilities_by_name[name] = probabilities[trees]
                    print(f"{name}: OOF accuracy={metrics['accuracy']:.2%} macro F1={metrics['macro_f1']:.4f}",flush=True)
                print(f"Variant seconds: {time.perf_counter()-group_start:.1f}",flush=True)
    selected = max(results, key=lambda name: (results[name]["oof"]["macro_f1"], results[name]["oof"]["accuracy"]))
    config, selected_oof = results[selected], probabilities_by_name[selected]
    thresholds, evidence = find_thresholds(rows, selected_oof)
    raw_validation, validation_hash = checked_rows(args.base_dir, "validation")
    validation, val_baselines, val_skipped = select_references(raw_validation)
    if val_skipped or set(groups) & {row["source_group"] for row in validation}:
        raise ValueError("Validation coverage changed or validation program leaked into training.")
    if ({row["input_sha256"] for row in validation} &
            (original_inputs | {row["input_sha256"] for row in synthetic})):
        raise ValueError("Validation inputs overlap training data.")
    val_full, _ = pair_matrix(validation, val_baselines, feature_names)
    val_x = view(val_full, len(feature_names), config["feature_set"])
    x = view(matrix, len(feature_names), config["feature_set"])
    if config["use_synthetic"]:
        x = np.concatenate((x, view(synthetic_matrix, len(feature_names), config["feature_set"])))
        y = np.concatenate((labels, synthetic_labels))
    else:
        y = labels
    model = model_for(config["weighting"], config["trees"])
    fit_start = time.perf_counter()
    model.fit(x, y)
    fit_seconds = time.perf_counter() - fit_start
    val_probabilities = aligned_probabilities(model, val_x, config["trees"])
    prediction = np.asarray(FAULT_LABELS)[np.argmax(val_probabilities, axis=1)]
    metrics = classification_metrics(records(validation, prediction))
    args.model_dir.mkdir(parents=True)
    model.save_model(str(args.model_dir / "model.cbm"))
    metadata = {"format": "modeldoctor_paired_catboost_v2", "feature_version": FEATURE_VERSION,
        "pair_version": PAIR_VERSION, "feature_names": feature_names, "feature_set": config["feature_set"],
        "label_order": list(FAULT_LABELS), "class_order": [str(label) for label in model.classes_],
        "selected": selected, "thresholds": thresholds, "model_sha256": sha256(args.model_dir / "model.cbm"),
        "train_sha256": train_hash, "augmented_train_sha256": augmented_hash, "validation_sha256": validation_hash,
        "synthetic_examples": len(synthetic) if config["use_synthetic"] else 0,
        "requires_user_supplied_trusted_reference_from_same_program": True,
        "catboost_version": catboost.__version__, "final_test_evaluated": False}
    (args.model_dir / "modeldoctor_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    result = {"selected": selected, "selection": "Maximum training-program OOF macro F1, accuracy tie-break. Validation read only after selection.",
        "training_examples": len(rows), "without_trusted_reference": len(skipped),
        "validation_examples": len(validation), "validation_programs": len({row['source_group'] for row in validation}),
        "synthetic_reference_family": "one procedural family, used only on the fitting side when selected",
        "candidates": results, "thresholds": thresholds, "threshold_evidence_training_oof": evidence,
        "training_oof_triage": threshold_metrics(rows, selected_oof, thresholds),
        "validation": metrics, "validation_triage": threshold_metrics(validation, val_probabilities, thresholds),
        "final_model_training_seconds": fit_seconds, "total_seconds": time.perf_counter()-started,
        "model": metadata, "final_test_opened_or_evaluated": False,
        "note": "Requires a known unchanged reference from the same program. Original seed matching is not verified. Synthetic pairs are measured but not independent real-world programs. GPU training can vary."}
    (args.output_dir / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Selected {selected}; validation accuracy={metrics['accuracy']:.2%}; macro F1={metrics['macro_f1']:.4f}; fit={fit_seconds:.1f}s total={result['total_seconds']:.1f}s",flush=True)
    print('Validation triage:', json.dumps(result['validation_triage']),flush=True)


if __name__ == "__main__":
    main()
