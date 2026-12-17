"""Compare runs with a separately supplied, known unchanged reference run.

Program IDs and published labels are used only to simulate a user choosing a
known reference from the same program. They never enter the model features.
Validation programs are held out from training, but each is accompanied by
its own known baseline, as explicitly required at real inference time.
"""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".analysis-deps"))
sys.path.insert(0, str(ROOT / ".fast-deps"))
import catboost
import numpy as np
from sklearn.model_selection import GroupKFold

from research.experiments.catboost_fault_experiments import aligned_probabilities, checked_rows, new_model
from research.experiments.fast_fault_experiments import FEATURE_VERSION, choose_threshold, coverage_at_threshold, features_matrix, records, sha256
from src.modeldoctor.telemetry.fault_data import FAULT_LABELS
from src.modeldoctor.inference.fault_metrics import classification_metrics


PAIR_VERSION = "paired_signed_log_differences_v1"


def select_references(rows):
    baselines = defaultdict(list)
    for row in rows:
        if row["diagnosis"] == "no_injected_fault":
            baselines[row["source_group"]].append(row)
    for group in baselines:
        baselines[group].sort(key=lambda row: row["example_id"])
    kept, references, skipped = [], [], []
    for row in rows:
        # A trusted baseline is supplied independently by the user. Never use
        # the target itself as its own reference, including for baseline targets.
        candidates = baselines[row["source_group"]]
        reference = next((candidate for candidate in candidates
                          if candidate["example_id"] != row["example_id"]
                          and candidate["input_sha256"] != row["input_sha256"]), None)
        if reference is None:
            skipped.append(row["example_id"])
            continue
        kept.append(row)
        references.append(reference)
    return kept, references, skipped


def pair_matrix(targets, references, keys=None):
    if len(targets) != len(references) or not targets:
        raise ValueError("Each target needs one independently supplied reference.")
    target, keys = features_matrix(targets, keys)
    reference, _ = features_matrix(references, keys)
    # Values have undergone the same deterministic signed-log transform. A
    # missing measurement stays missing; no missingness is invented or filled.
    difference = target - reference
    return np.concatenate((target, reference, difference), axis=1), keys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/deep4ge")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "research/results/short_approach/paired_sweep")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models/modeldoctor_paired_v1")
    args = parser.parse_args()
    if (args.output_dir / "report.json").exists() or args.model_dir.exists():
        raise FileExistsError("Experiment already exists; use a fresh output directory.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    original, train_hash = checked_rows(args.data_dir, "train")
    training, references, skipped_training = select_references(original)
    started = time.perf_counter()
    matrix, keys = pair_matrix(training, references)
    labels = np.asarray([row["diagnosis"] for row in training])
    groups = np.asarray([row["source_group"] for row in training])
    folds = list(GroupKFold(n_splits=3).split(matrix, labels, groups))
    counts = (200, 400, 600)
    results, predictions_by_name = {}, {}
    for weighting in ("natural", "sqrt_balanced"):
        probabilities = {trees: np.zeros((len(training), len(FAULT_LABELS)), dtype=np.float64) for trees in counts}
        start = time.perf_counter()
        for fold_index, (fit, held) in enumerate(folds):
            if set(groups[fit]) & set(groups[held]):
                raise ValueError("A program crosses a fold boundary.")
            if any(references[index]["source_group"] != training[index]["source_group"] for index in (*fit, *held)):
                raise ValueError("A reference came from a different program.")
            model = new_model(weighting)
            model.fit(matrix[fit], labels[fit])
            for trees in counts:
                probabilities[trees][held] = aligned_probabilities(model, matrix[held], trees)
            print(f"paired weighting={weighting}: {fold_index + 1}/3 held-out-program folds", flush=True)
        for trees in counts:
            name = f"paired_{weighting}_{trees}"
            predicted = np.asarray(FAULT_LABELS)[np.argmax(probabilities[trees], axis=1)]
            all_records = records(training, predicted)
            grouped = defaultdict(list)
            for row in all_records:
                grouped[row["source_group"]].append(row)
            threshold, threshold_table = choose_threshold(training, probabilities[trees])
            results[name] = {"oof": classification_metrics(all_records),
                "mean_program_macro_f1": sum(classification_metrics(group)["macro_f1"] for group in grouped.values()) / len(grouped),
                "oof_threshold": threshold, "oof_thresholds": threshold_table,
                "weighting": weighting, "trees": trees}
            predictions_by_name[name] = probabilities[trees]
            print(f"{name}: group OOF accuracy={results[name]['oof']['accuracy']:.2%} macro F1={results[name]['oof']['macro_f1']:.4f}", flush=True)
        print(f"Paired {weighting} variant completed in {time.perf_counter()-start:.1f}s", flush=True)
    selected = max(results, key=lambda name: (results[name]["oof"]["macro_f1"], results[name]["oof"]["accuracy"]))
    selected_config = results[selected]
    # The validation programs' trusted baseline records are only provided as
    # independent inference context. No validation row is used for fitting.
    raw_validation, validation_hash = checked_rows(args.data_dir, "validation")
    validation, val_references, skipped_validation = select_references(raw_validation)
    if set(groups) & {row["source_group"] for row in validation}:
        raise ValueError("Validation source groups overlap training.")
    if {row["input_sha256"] for row in training} & {row["input_sha256"] for row in validation}:
        raise ValueError("Validation input overlaps training.")
    validation_matrix, _ = pair_matrix(validation, val_references, keys)
    model = new_model(selected_config["weighting"], selected_config["trees"])
    start = time.perf_counter()
    model.fit(matrix, labels)
    fit_seconds = time.perf_counter() - start
    probabilities = aligned_probabilities(model, validation_matrix, selected_config["trees"])
    predictions = np.asarray(FAULT_LABELS)[np.argmax(probabilities, axis=1)]
    val_records = records(validation, predictions)
    metrics = classification_metrics(val_records)
    threshold = selected_config["oof_threshold"]
    selective = coverage_at_threshold(validation, probabilities, threshold) if threshold is not None else None
    args.model_dir.mkdir(parents=True)
    model.save_model(str(args.model_dir / "model.cbm"))
    metadata = {"format": "modeldoctor_paired_catboost_v1", "feature_version": FEATURE_VERSION,
        "pair_version": PAIR_VERSION, "feature_names": keys, "label_order": list(FAULT_LABELS),
        "class_order": [str(label) for label in model.classes_], "selected": selected,
        "abstention_threshold": threshold, "training_sha256": train_hash, "validation_sha256": validation_hash,
        "model_sha256": sha256(args.model_dir / "model.cbm"), "catboost_version": catboost.__version__,
        "requires_user_supplied_trusted_reference_from_same_program": True, "test_evaluated": False}
    (args.model_dir / "modeldoctor_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    result = {"selected": selected, "selection": "Highest 3-fold held-out-program macro F1 on training programs; accuracy tie-break; validation untouched until selection.",
        "requires_known_independent_baseline_from_same_program": True,
        "training_examples": len(training), "training_examples_without_reference": len(skipped_training),
        "training_groups": len(set(groups)), "validation_examples": len(validation),
        "validation_examples_without_reference": len(skipped_validation),
        "validation_groups": len({row['source_group'] for row in validation}), "candidates": results,
        "folds": [{"held_programs": sorted(set(groups[held])), "held_examples": len(held),
                    "absent_training_categories": sorted(set(FAULT_LABELS)-set(labels[fit]))} for fit, held in folds],
        "validation": metrics, "validation_abstention": selective,
        "final_model_training_seconds": fit_seconds, "total_seconds": time.perf_counter()-started,
        "model": metadata, "final_test_opened_or_evaluated": False,
        "note": "Additional input is a labeled trusted baseline from each held-out source program; results cannot be presented as single-log classification. Baseline pairing is by program, not proven matched seed. GPU training may vary between runs."}
    (args.output_dir / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    with (args.output_dir / "validation_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(val_records[0]))
        writer.writeheader()
        writer.writerows(val_records)
    print(f"Selected {selected}; paired validation accuracy={metrics['accuracy']:.2%}; macro F1={metrics['macro_f1']:.4f}; fit={fit_seconds:.1f}s, total={result['total_seconds']:.1f}s", flush=True)
    print("Validation selective result:", json.dumps(selective), flush=True)


if __name__ == "__main__":
    main()
