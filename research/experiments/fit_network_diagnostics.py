"""Fit two targeted diagnoses and compare against the existing ModelDoctor routes."""

import argparse
import json
from pathlib import Path

import numpy as np

from src.modeldoctor.telemetry.analysis_features import enable_local_analysis_dependencies
from src.modeldoctor.inference.cpu_telemetry import CpuTelemetryModel, MODEL as CPU_PATH
from research.experiments.network_benchmark import ARCHIVES, OUTPUT, ROOT, sha
from src.modeldoctor.diagnostics.network_diagnostics import LABELS, MODEL_PATH, NetworkDiagnosticModel, observations
from src.modeldoctor.diagnostics.step_diagnostics import MODEL_PATH as STEP_PATH, StepDiagnosticModel


THRESHOLDS = (.40, .45, .50, .55, .60, .65, .70, .75, .80, .85, .90, .95, .975)


def load(name):
    return json.loads((OUTPUT / f"{name}.json").read_text(encoding="utf-8"))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")


def confirm_disjoint(*splits):
    for index, first in enumerate(splits):
        for second in splits[index + 1:]:
            if {r["source_sha256"] for r in first} & {r["source_sha256"] for r in second}:
                raise ValueError("A source dataset appears in two splits.")
            a = {r[key] for r in first for key in ("input_sha256", "reference_sha256")}
            b = {r[key] for r in second for key in ("input_sha256", "reference_sha256")}
            if a & b:
                raise ValueError("A measured run appears in two splits.")


def args_for(row):
    return row, row["trusted_reference"], row["model_context"], row["reference_context"]


def collect(rows, label):
    examples = []
    for row in rows:
        observed = observations(*args_for(row))
        if observed is not None and observed[0] == label:
            examples.append((row, observed[1]))
    data, features = zip(*examples, strict=True)
    truth = np.asarray([row["diagnosis"] == label for row in data])
    return data, features, truth


def fit():
    enable_local_analysis_dependencies()
    from sklearn.tree import DecisionTreeClassifier

    if MODEL_PATH.exists() or (OUTPUT / "reserved.json").exists():
        raise FileExistsError("Use a new experiment for additional fitting.")
    train, development = load("train"), load("development")
    confirm_disjoint(train, development)
    categories = {}
    for label in LABELS:
        _, features, truth = collect(train, label)
        fitted = DecisionTreeClassifier(max_depth=2, min_samples_leaf=6, class_weight="balanced",
                                        random_state=7).fit(features, truth)
        rows, dev_features, dev_truth = collect(development, label)
        scores = fitted.predict_proba(dev_features)[:, 1]
        cutoff = None
        for threshold in THRESHOLDS:
            mask = scores >= threshold
            correct = mask & dev_truth
            groups = {row["source_group"] for row, hit in zip(rows, correct, strict=True) if hit}
            if correct.sum() >= 10 and len(groups) >= 3 and correct.sum() / mask.sum() >= .85:
                cutoff = threshold
                break
        tree = fitted.tree_
        values = tree.value[:, 0]
        nodes = zip(tree.feature.tolist(), tree.threshold.tolist(), tree.children_left.tolist(),
                    tree.children_right.tolist(), (values[:, 1] / values.sum(axis=1)).tolist(), strict=True)
        categories[label] = {"tree": list(nodes), "cutoff": cutoff}
    save(MODEL_PATH, {"version": 1, "categories": categories})
    summary = compare(development)
    save(OUTPUT / "development_scores.json", summary)
    paths = (MODEL_PATH, CPU_PATH, STEP_PATH, *(OUTPUT / f"{name}.json" for name in ("train", "development", "development_scores")),
             *sorted(ARCHIVES.glob("*.zip")), Path(__file__), ROOT / "research/experiments/network_benchmark.py",
             ROOT / "src/modeldoctor/diagnostics/network_diagnostics.py", ROOT / "sdk/modeldoctor_client/model_context.py",
             ROOT / "research/experiments/generate_aligned_telemetry_50.py", ROOT / "src/modeldoctor/telemetry/fault_data.py")
    save(OUTPUT / "freeze.json", {"checksums": {path.relative_to(ROOT).as_posix(): sha(path) for path in paths},
                                  "target": "An isolated capacity or regularization change with an assessment drop of at least five points.",
                                  "policy": "Per category: lowest development threshold with at least 85% precision, 10 correct suggestions and three independent source groups."})
    print(summary["metrics"], flush=True)


def verify_freeze():
    for name, digest in load("freeze")["checksums"].items():
        if sha(ROOT / name) != digest:
            raise ValueError(f"Frozen file changed: {name}")


def metrics(predictions, modes):
    results = {}
    for mode in modes:
        suggestions = [row for row in predictions if row[mode] is not None]
        hits = [row for row in suggestions if row[mode] == row["expected"]]
        per_label = {}
        for label in LABELS:
            count = sum(row["expected"] == label for row in predictions)
            correct = sum(row["expected"] == label for row in hits)
            predicted = sum(row[mode] == label for row in suggestions)
            per_label[label] = {"correct": correct, "expected": count, "suggestions": predicted,
                                "precision": correct / predicted if predicted else None, "recall": correct / count if count else None}
        results[mode] = {"cases": len(predictions), "suggestions": len(suggestions), "correct": len(hits),
                         "precision": len(hits) / len(suggestions) if suggestions else None,
                         "false_suggestions_on_controls": sum(row["expected"] == "no_injected_fault" for row in suggestions),
                         "per_label": per_label}
    return results


def compare(rows, llama=None):
    network, step = NetworkDiagnosticModel(), StepDiagnosticModel()
    cpu = CpuTelemetryModel()
    predictions = []
    for row in rows:
        base = cpu.predict(row, row["trusted_reference"]) if llama is None else llama[row["example_id"]]
        step_label = step.predict(row["probe"], row["reference_probe"])
        classified = network.predict(*args_for(row))
        network_label = classified[0] if classified else None
        predictions.append({"example_id": row["example_id"], "source_group": row["source_group"],
                            "expected": row["diagnosis"], "intervention": row["intervention"],
                            "assessment_gap": row["reference_assessment"] - row["target_assessment"],
                            "baseline": step_label or base, "network": network_label,
                            "combined": step_label or network_label or base})
    return {"metrics": metrics(predictions, ("baseline", "network", "combined")), "predictions": predictions}


def llama_predictions(rows):
    import torch
    from research.experiments.fit_paired_evidence_head import check_readout
    from src.modeldoctor.inference.fault_classifier import predict_classifier_rows
    from src.modeldoctor.inference.hybrid_inference import HybridModel, decide

    torch.set_num_threads(2)
    path = ROOT / "research/results/paired_evidence_v1/freeze.json"
    fallback = json.loads(path.read_text(encoding="utf-8"))
    cutoffs = fallback["readout_category_thresholds"]
    prior = HybridModel(ROOT / "models/modeldoctor_hybrid_v2", ROOT / "models/modeldoctor_overnight_v5")
    if prior.policy["hyper_min_score"] is not None:
        raise ValueError("The benchmark assumes separate, configuration-based CatBoost routing.")
    direct = predict_classifier_rows(prior.model, prior.tokenizer, rows, prior.settings["max_length"], batch_size=4)
    first = {row["example_id"]: decide(0, row["probabilities"], prior.policy)[0] for row in direct}
    del prior
    torch.cuda.empty_cache()
    remaining = [row for row in rows if first[row["example_id"]] is None]
    if remaining:
        readout = check_readout(fallback["candidate"], remaining, cutoffs)
        for row in readout["predictions"]:
            label = row["predicted_diagnosis"]
            if label in cutoffs and row["confidence"] >= cutoffs[label]:
                first[row["example_id"]] = label
    return first


def evaluate(use_llama=False):
    verify_freeze()
    rows = load("reserved")
    confirm_disjoint(load("train"), load("development"), rows)
    result = compare(rows, llama_predictions(rows) if use_llama else None)
    result["freeze_sha256"] = sha(OUTPUT / "freeze.json")
    result["reserved_sha256"] = sha(OUTPUT / "reserved.json")
    save(OUTPUT / ("hybrid_scores.json" if use_llama else "reserved_scores.json"), result)
    print(json.dumps(result["metrics"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "reserved", "hybrid"))
    phase = parser.parse_args().phase
    if phase == "fit":
        fit()
    else:
        evaluate(use_llama=phase == "hybrid")
