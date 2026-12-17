"""Fit CatBoost and estimate a combined abstention policy on Deep4ge."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path

from catboost import CatBoostClassifier
import numpy as np

from research.experiments.evaluate_llama_catboost import read_csv
from src.modeldoctor.telemetry.fault_data import FAULT_LABELS, input_hash
from src.modeldoctor.inference.hybrid_inference import LLAMA_LABELS, decide, hyper_features


ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models/modeldoctor_hybrid_v1"
REPORT = ROOT / "research/results/hybrid_v1"
DATA = ROOT / "data/deep4ge"
HYPER = "hyperparameter_fault"
ACTIVATION = "activation_fault"
MIN_PRECISION = .80
MIN_PROGRAMS = 2
MIN_CORRECT = 10
THRESHOLDS = (.2, .3, .4, .5, .6, .7, .8, .85, .9, .95, .975, .99)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_data(split):
    path = DATA / f"modeldoctor_{split}.csv"
    manifest = json.loads((DATA / "preparation_report.json").read_text())
    if sha(path) != manifest["csv_sha256"][path.name]:
        raise ValueError("Data checksum mismatch")
    rows = read_csv(path)
    if any(row["split"] != split or row["input_sha256"] != input_hash(row) for row in rows):
        raise ValueError("Invalid data")
    return rows


def make_pairs(rows):
    baseline = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["example_id"]):
        if row["diagnosis"] == "no_injected_fault":
            baseline[row["source_group"]].append(row)
    targets, references = [], []
    for row in rows:
        if row["diagnosis"] == ACTIVATION:
            continue
        reference = next((ref for ref in baseline[row["source_group"]]
                          if row["input_sha256"] != ref["input_sha256"]), None)
        if reference is not None:
            targets.append(row)
            references.append(reference)
    return targets, references


def threshold(scores, truth, groups, min_correct=MIN_CORRECT, min_programs=MIN_PROGRAMS):
    for value in THRESHOLDS:
        accepted = scores >= value
        correct = accepted & truth
        if (correct.sum() >= min_correct and len(set(groups[correct])) >= min_programs
                and correct.sum() / accepted.sum() >= MIN_PRECISION):
            return value
    return None


def binary_counts(scores, truth, groups, cutoff):
    accepted = np.zeros(len(truth), dtype=bool) if cutoff is None else scores >= cutoff
    correct = accepted & truth
    return {"suggestions": int(accepted.sum()), "correct": int(correct.sum()), "total_positive": int(truth.sum()),
            "correct_programs": len(set(groups[correct])),
            "precision": float(correct.sum() / accepted.sum()) if accepted.any() else None,
            "recall": float(correct.sum() / truth.sum()) if truth.any() else None}


def fit(matrix, labels, depth):
    model = CatBoostClassifier(iterations=400, depth=depth, learning_rate=.08, thread_count=6,
                               random_seed=42, allow_writing_files=False, verbose=False)
    model.fit(matrix, labels.astype(int))
    return model


def llama_scores(rows):
    recorded = {r["example_id"]: r for r in read_csv(ROOT / "research/results/overnight_v5/fresh_validation_predictions.csv")}
    scores = []
    for row in rows:
        match = recorded[row["example_id"]]
        if (match["source_group"], match["expected_diagnosis"]) != (row["source_group"], row["diagnosis"]):
            raise ValueError("Llama predictions do not match")
        scores.append(json.loads(match["probabilities"]))
    return np.asarray(scores)


def llama_thresholds(scores, labels, groups):
    top = np.argmax(scores, axis=1)
    limits = {}
    for label in LLAMA_LABELS:
        index = FAULT_LABELS.index(label)
        value = threshold(np.where(top == index, scores[:, index], -1), labels == label, groups)
        if value is not None:
            limits[label] = value
    return limits


def metrics(labels, guesses, groups):
    accepted = np.asarray([guess is not None for guess in guesses])
    correct = np.asarray(guesses, dtype=object) == labels
    return {"examples": len(labels), "suggestions": int(accepted.sum()), "correct": int(correct.sum()),
            "coverage": float(accepted.mean()), "precision": float(correct.sum() / accepted.sum()) if accepted.any() else None,
            "per_class": {label: binary_counts(np.asarray([value == label for value in guesses], dtype=float),
                                               labels == label, groups, 1)
                          for label in (*LLAMA_LABELS, HYPER)}}


def main():
    if MODEL.exists() or REPORT.exists():
        raise FileExistsError("Use a new experiment directory")
    train, references = make_pairs(checked_data("train"))
    labels = np.asarray([row["diagnosis"] == HYPER for row in train])
    groups = np.asarray([row["source_group"] for row in train])
    programs = np.unique(groups)
    folds = np.array_split(np.random.default_rng(42).permutation(programs), 5)
    trials = []
    for view, depth in (("target_delta", 4), ("target_delta", 6), ("relative_delta", 6)):
        x = hyper_features(train, references, view)
        scores = np.empty(len(train))
        for fold in folds:
            held = np.isin(groups, fold)
            scores[held] = fit(x[~held], labels[~held], depth).predict_proba(x[held])[:, 1]
        limit = threshold(scores, labels, groups, 30, 3)
        choices = {str(t): binary_counts(scores, labels, groups, t) for t in THRESHOLDS}
        trials.append({"view": view, "depth": depth, "threshold": limit, "threshold_results": choices,
                       "selection_counts": binary_counts(scores, labels, groups, limit)})
        print(view, depth, limit, trials[-1]["selection_counts"], flush=True)
    selected = max(trials, key=lambda t: (t["selection_counts"]["correct"],
                                        t["threshold_results"]["0.5"]["correct"]))
    x = hyper_features(train, references, selected["view"])
    model = fit(x, labels, selected["depth"])
    MODEL.mkdir()
    artifact = MODEL / "hyperparameter.cbm"
    model.save_model(str(artifact))
    validation, references = make_pairs(checked_data("validation"))
    dev_groups = np.asarray([row["source_group"] for row in validation])
    if set(dev_groups) & set(groups):
        raise ValueError("Program leakage")
    dev_labels = np.asarray([row["diagnosis"] for row in validation])
    x_dev = hyper_features(validation, references, selected["view"])
    reload = CatBoostClassifier()
    reload.load_model(str(artifact))
    hyper = reload.predict_proba(x_dev)[:, 1]
    if not np.array_equal(hyper, model.predict_proba(x_dev)[:, 1]):
        raise ValueError("CatBoost reload changed scores")
    llama = llama_scores(validation)
    base_policy = {"version": 1, "catboost_sha256": sha(artifact), "hyper_view": selected["view"],
                   "hyper_min_score": selected["threshold"]}
    guesses = [None] * len(validation)
    for program in np.unique(dev_groups):
        held = dev_groups == program
        limits = llama_thresholds(llama[~held], dev_labels[~held], dev_groups[~held])
        for i in np.flatnonzero(held):
            guesses[i], _ = decide(float(hyper[i]), llama[i], {**base_policy, "llama_min_scores": limits})
    policy = {**base_policy, "llama_min_scores": llama_thresholds(llama, dev_labels, dev_groups),
              "adapter_sha256": sha(ROOT / "models/modeldoctor_overnight_v5/adapter_model.safetensors")}
    (MODEL / "policy.json").write_text(json.dumps(policy, indent=2), encoding="utf-8")
    report = {"method": "Reused development. Llama policy evaluated with a different program excluded per fold. CatBoost threshold and model selected only on grouped training folds.",
              "policy": policy, "catboost_trials": trials,
              "catboost_development": binary_counts(hyper, dev_labels == HYPER, dev_groups, selected["threshold"]),
              "hybrid_development": metrics(dev_labels, guesses, dev_groups),
              "forced_llama": metrics(dev_labels, [FAULT_LABELS[index] for index in llama.argmax(axis=1)], dev_groups)}
    REPORT.mkdir()
    (REPORT / "development.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("policy", "catboost_development", "hybrid_development")}, indent=2))


if __name__ == "__main__":
    main()
