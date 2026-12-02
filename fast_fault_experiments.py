"""Short, source-group-held-out numerical classifiers for Deep4ge development.

Only observed log features enter the estimators. Model selection and any
abstention threshold use out-of-fold training-program predictions. The frozen
validation split is read once after selection; the final test is never opened.
"""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import time

from analysis_features import enable_local_analysis_dependencies, observed_features
from fault_data import CURVES, FAULT_LABELS, input_hash
from fault_metrics import classification_metrics


ROOT = Path(__file__).resolve().parent
FEATURE_VERSION = "numeric_curves_v1"


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def numeric_features(row):
    """Expand measured curves without reading targets or source identifiers."""
    result = observed_features(row)
    for name in CURVES:
        values = json.loads(row[name])
        if not values or len(values) > 12:
            raise ValueError("Curves must contain 1–12 observed points.")
        for index in range(12):
            value = values[index] if index < len(values) else None
            result[f"{name}_point_{index:02d}"] = float(value) if value is not None else float("nan")
        first, last = values[0], values[-1]
        if first is not None and last is not None:
            result[f"{name}_relative_change"] = (last - first) / max(abs(first), abs(last), 1e-8)
        else:
            result[f"{name}_relative_change"] = float("nan")
    return result


def features_matrix(rows, keys=None):
    import numpy as np
    features = [numeric_features(row) for row in rows]
    if keys is None:
        keys = sorted(features[0])
    if any(set(row) != set(keys) for row in features):
        raise ValueError("Inconsistent observed feature schema.")
    matrix = np.asarray([[row[key] for key in keys] for row in features], dtype=np.float64)
    matrix[~np.isfinite(matrix)] = np.nan
    # Monotonic signed logarithms retain ordering and tame unusually large
    # gradient/loss values. Missing values remain missing for fitted imputation.
    matrix = np.sign(matrix) * np.log1p(np.abs(matrix))
    return matrix, keys


def records(rows, predictions):
    return [{"example_id": row["example_id"], "source_group": row["source_group"],
             "expected_diagnosis": row["diagnosis"], "predicted_diagnosis": str(prediction)}
            for row, prediction in zip(rows, predictions)]


def coverage_at_threshold(rows, probabilities, threshold):
    import numpy as np
    selected = np.max(probabilities, axis=1) >= threshold
    indexes = np.flatnonzero(selected)
    if not len(indexes):
        return {"threshold": threshold, "coverage": 0.0, "covered": 0, "accuracy_among_covered": None}
    guesses = np.asarray(FAULT_LABELS)[np.argmax(probabilities[indexes], axis=1)]
    truth = np.asarray([rows[index]["diagnosis"] for index in indexes])
    return {"threshold": threshold, "coverage": len(indexes) / len(rows), "covered": len(indexes),
            "accuracy_among_covered": float(np.mean(guesses == truth))}


def choose_threshold(rows, probabilities):
    candidates = [coverage_at_threshold(rows, probabilities, threshold) for threshold in (0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)]
    eligible = [row for row in candidates if row["coverage"] >= 0.1 and row["accuracy_among_covered"] >= 0.7]
    return (max(eligible, key=lambda row: row["coverage"])["threshold"] if eligible else None), candidates


def candidates():
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    def pipeline(model):
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), model)
    return {
        "random_forest_balanced": lambda: pipeline(RandomForestClassifier(n_estimators=160, max_depth=12,
            min_samples_leaf=3, class_weight="balanced_subsample", max_features="sqrt", n_jobs=2, random_state=42)),
        "extra_trees_balanced": lambda: pipeline(ExtraTreesClassifier(n_estimators=160, max_depth=None,
            min_samples_leaf=3, class_weight="balanced", max_features=0.8, n_jobs=2, random_state=42)),
        "extra_trees_natural": lambda: pipeline(ExtraTreesClassifier(n_estimators=160, max_depth=None,
            min_samples_leaf=3, class_weight=None, max_features=0.8, n_jobs=2, random_state=42)),
        "hist_gradient_natural": lambda: pipeline(HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15,
            learning_rate=0.08, l2_regularization=1.0, early_stopping=False, random_state=42)),
    }


def aligned_probabilities(model, matrix):
    import numpy as np
    raw = model.predict_proba(matrix)
    aligned = np.zeros((len(matrix), len(FAULT_LABELS)), dtype=np.float64)
    for index, label in enumerate(model.classes_):
        aligned[:, FAULT_LABELS.index(label)] = raw[:, index]
    return aligned


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/deep4ge")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/short_approach/cpu_sweep")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models/modeldoctor_numeric_v1")
    args = parser.parse_args()
    if (args.output_dir / "report.json").exists() or args.model_dir.exists():
        raise FileExistsError("Choose fresh output and model directories; existing experiments are protected.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    enable_local_analysis_dependencies()
    import joblib
    import numpy as np
    import sklearn
    from sklearn.model_selection import GroupKFold
    from threadpoolctl import threadpool_limits

    report = json.loads((args.data_dir / "preparation_report.json").read_text(encoding="utf-8"))
    path = args.data_dir / "modeldoctor_train.csv"
    if sha256(path) != report["csv_sha256"][path.name]:
        raise ValueError("Training dataset differs from its provenance report.")
    training = read_rows(path)
    if any(row["split"] != "train" or row["input_sha256"] != input_hash(row) for row in training):
        raise ValueError("Invalid training split or feature hash.")
    started = time.perf_counter()
    matrix, keys = features_matrix(training)
    labels = np.array([row["diagnosis"] for row in training])
    groups = np.array([row["source_group"] for row in training])
    folds = list(GroupKFold(n_splits=3).split(matrix, labels, groups))
    fold_summary = []
    for fit, held in folds:
        if set(groups[fit]) & set(groups[held]):
            raise ValueError("Source programs overlap between a fold's training and held-out data.")
        fold_summary.append({"training_programs": len(set(groups[fit])), "held_out_programs": sorted(set(groups[held])),
                             "absent_training_categories": sorted(set(FAULT_LABELS) - set(labels[fit]))})
    candidates_report, predictions_by_name = {}, {}
    for name, make in candidates().items():
        probabilities = np.zeros((len(training), len(FAULT_LABELS)), dtype=np.float64)
        candidate_start = time.perf_counter()
        for fold_index, (fit, held) in enumerate(folds):
            model = make()
            with threadpool_limits(limits=2):
                model.fit(matrix[fit], labels[fit])
                probabilities[held] = aligned_probabilities(model, matrix[held])
            print(f"{name}: {fold_index + 1}/{len(folds)} source-group folds complete", flush=True)
        predicted = np.asarray(FAULT_LABELS)[np.argmax(probabilities, axis=1)]
        metrics = classification_metrics(records(training, predicted))
        groups_records = defaultdict(list)
        for row in records(training, predicted):
            groups_records[row["source_group"]].append(row)
        mean_program_f1 = sum(classification_metrics(items)["macro_f1"] for items in groups_records.values()) / len(groups_records)
        threshold, threshold_table = choose_threshold(training, probabilities)
        candidates_report[name] = {"oof": metrics, "mean_program_macro_f1": mean_program_f1,
                                   "seconds": time.perf_counter() - candidate_start,
                                   "oof_threshold": threshold, "oof_thresholds": threshold_table}
        predictions_by_name[name] = probabilities
        print(f"{name}: group OOF accuracy={metrics['accuracy']:.2%} macro F1={metrics['macro_f1']:.4f}", flush=True)
    # Declared before looking at validation: maximize program-held-out macro F1;
    # use held-out accuracy only as a tie-break.
    selected = max(candidates_report, key=lambda name: (candidates_report[name]["oof"]["macro_f1"],
                                                        candidates_report[name]["oof"]["accuracy"]))
    threshold = candidates_report[selected]["oof_threshold"]
    validation_path = args.data_dir / "modeldoctor_validation.csv"
    if sha256(validation_path) != report["csv_sha256"][validation_path.name]:
        raise ValueError("Validation dataset differs from its provenance report.")
    validation = read_rows(validation_path)
    if any(row["split"] != "validation" or row["input_sha256"] != input_hash(row) for row in validation):
        raise ValueError("Invalid validation split or feature hash.")
    if set(groups) & {row["source_group"] for row in validation} or {row["input_sha256"] for row in training} & {row["input_sha256"] for row in validation}:
        raise ValueError("Training and validation source groups or inputs overlap.")
    fit_start = time.perf_counter()
    model = candidates()[selected]()
    with threadpool_limits(limits=2):
        model.fit(matrix, labels)
    fit_seconds = time.perf_counter() - fit_start
    val_matrix, _ = features_matrix(validation, keys)
    val_probabilities = aligned_probabilities(model, val_matrix)
    predictions = np.asarray(FAULT_LABELS)[np.argmax(val_probabilities, axis=1)]
    val_records = records(validation, predictions)
    val_metrics = classification_metrics(val_records)
    selective = coverage_at_threshold(validation, val_probabilities, threshold) if threshold is not None else None
    args.model_dir.mkdir(parents=True)
    joblib.dump({"format": "modeldoctor_numeric_v1", "feature_version": FEATURE_VERSION,
                 "model": model, "feature_names": keys, "label_order": FAULT_LABELS,
                 "abstention_threshold": threshold, "data_sha256": report["csv_sha256"][path.name],
                 "sklearn_version": sklearn.__version__}, args.model_dir / "model.joblib")
    result = {"selected": selected, "selection": "Highest 3-fold training-program OOF macro F1, accuracy tie-break; validation read only after selection.",
              "feature_version": FEATURE_VERSION, "feature_count_before_imputation": len(keys),
              "train_examples": len(training), "training_programs": len(set(groups)),
              "folds": fold_summary, "candidates": candidates_report, "validation": val_metrics,
              "validation_programs": len({row['source_group'] for row in validation}),
              "validation_abstention": selective, "threshold_selected_on_training_oof": threshold,
              "final_model_training_seconds": fit_seconds, "total_seconds": time.perf_counter() - started,
              "sklearn_version": sklearn.__version__, "dataset_csv_sha256": {path.name: report["csv_sha256"][path.name],
                  validation_path.name: report["csv_sha256"][validation_path.name]},
              "model_sha256": sha256(args.model_dir / "model.joblib"), "final_test_opened_or_evaluated": False,
              "note": "These are mutation categories, not verified root causes. Validation has been used in previous experiments and has only eight source programs."}
    (args.output_dir / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    with (args.output_dir / "validation_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(val_records[0]))
        writer.writeheader()
        writer.writerows(val_records)
    print(json.dumps({key: result[key] for key in ("selected", "final_model_training_seconds", "total_seconds", "validation_abstention")}, indent=2), flush=True)
    print(f"Selected validation accuracy={val_metrics['accuracy']:.2%}, macro F1={val_metrics['macro_f1']:.4f}.", flush=True)


if __name__ == "__main__":
    main()
