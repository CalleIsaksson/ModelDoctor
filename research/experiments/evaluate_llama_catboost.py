"""Evaluate the saved Llama and CatBoost specialist on the same development rows."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier

from research.experiments.fast_fault_experiments import features_matrix
from src.modeldoctor.telemetry.fault_data import FAULT_LABELS, input_hash


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/deep4ge/modeldoctor_validation.csv"
LLAMA = ROOT / "research/results/overnight_v5/fresh_validation_predictions.csv"
SPECIALIST = ROOT / "models/modeldoctor_hyperparameter_specialist_v2/new_data.cbm"
SPECIALIST_REPORT = ROOT / "research/results/short_approach/hyperparameter_specialist_v2/report.json"
SAVED_DECISIONS = ROOT / "research/results/short_approach/hyperparameter_specialist_v2/new_data_deep4ge_predictions.csv"
OUTPUT = ROOT / "research/results/llama_catboost_comparison_v1.json"
EXCLUDED = {"activation_fault", "hyperparameter_fault"}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(rows, predictions):
    total = len(rows)
    correct = sum(row["diagnosis"] == pred for row, pred in zip(rows, predictions))
    per_class = {}
    for label in FAULT_LABELS:
        if label == "activation_fault":
            continue
        support = sum(row["diagnosis"] == label for row in rows)
        hits = sum(row["diagnosis"] == label and pred == label for row, pred in zip(rows, predictions))
        predicted = sum(pred == label for pred in predictions)
        per_class[label] = {"support": support, "correct": hits, "predictions": predicted,
                            "recall": hits / support if support else None,
                            "precision": hits / predicted if predicted else None}
    return {"examples": total, "correct": correct, "accuracy": correct / total, "per_class": per_class}


def main():
    if OUTPUT.exists():
        raise FileExistsError("Preserve the previous comparison.")
    rows = read_csv(DATA)
    saved = read_csv(LLAMA)
    decisions = read_csv(SAVED_DECISIONS)
    llama = {r["example_id"]: r for r in saved}
    cat_saved = {r["example_id"]: r for r in decisions}
    if len(rows) != len(llama) or len(rows) != len(cat_saved):
        raise ValueError("Different example counts")
    report = json.loads(SPECIALIST_REPORT.read_text(encoding="utf-8"))
    if digest(DATA) != report["deep4ge_validation_sha256"] or digest(SPECIALIST) != report["outcomes"]["new_data"]["model_sha256"]:
        raise ValueError("Dataset or specialist checksum mismatch")
    baselines = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["example_id"]):
        if row["diagnosis"] == "no_injected_fault":
            baselines[row["source_group"]].append(row)
    references = []
    for row in rows:
        if row["input_sha256"] != input_hash(row):
            raise ValueError("Changed input")
        for recorded in (llama[row["example_id"]], cat_saved[row["example_id"]]):
            if recorded["expected_diagnosis"] != row["diagnosis"] or recorded["source_group"] != row["source_group"]:
                raise ValueError("Prediction alignment mismatch")
        ref = next((b for b in baselines[row["source_group"]]
                    if b["example_id"] != row["example_id"] and b["input_sha256"] != row["input_sha256"]), None)
        if ref is None:
            raise ValueError("Missing known reference")
        references.append(ref)
    x, keys = features_matrix(rows)
    ref_x, _ = features_matrix(references, keys)
    model = CatBoostClassifier()
    model.load_model(str(SPECIALIST))
    probabilities = model.predict_proba(np.concatenate((x, x - ref_x), axis=1))[:, list(model.classes_).index(1)]
    threshold = report["threshold"]
    if any((score >= threshold) != (cat_saved[row["example_id"]]["predicted_diagnosis"] == "hyperparameter_fault")
           for row, score in zip(rows, probabilities)):
        raise ValueError("Reloaded specialist does not match its saved decisions")
    keep = [i for i, row in enumerate(rows) if row["diagnosis"] != "activation_fault"]
    scoped = [rows[i] for i in keep]
    original, scoped_llama, combined = [], [], []
    for i in keep:
        entry = llama[rows[i]["example_id"]]
        scores = json.loads(entry["probabilities"])
        if len(scores) != len(FAULT_LABELS):
            raise ValueError("Unexpected Llama score shape")
        original.append(entry["predicted_diagnosis"])
        supported = [j for j, name in enumerate(FAULT_LABELS) if name not in EXCLUDED]
        answer = FAULT_LABELS[max(supported, key=lambda j: scores[j])]
        scoped_llama.append(answer)
        combined.append("hyperparameter_fault" if probabilities[i] >= threshold else answer)
    result = {
        "note": "Retrospective reused development, not independent. Llama scores are from its full fresh reload; CatBoost reloaded and matched saved decisions. Known same-program reference is an additional input. Activation targets excluded; no model retrained.",
        "threshold": threshold,
        "llama_original": metrics(scoped, original),
        "llama_without_activation_or_hyperparameter_outputs": metrics(scoped, scoped_llama),
        "llama_plus_catboost": metrics(scoped, combined),
    }
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
