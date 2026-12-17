"""Fit and evaluate the measured-change specialists against the deployed model."""

import argparse
from pathlib import Path

from src.modeldoctor.telemetry.analysis_features import enable_local_analysis_dependencies
from research.experiments.audit_incidents import ROOT, digest, save
from research.experiments.collect_diagnosis_v3 import WORK
from research.experiments.train_diagnosis_v2 import TRAIN_FILES, check_disjoint, compact, load, metrics, program, sources, training_rows
from src.modeldoctor.diagnostics.model_change_diagnostics import FEATURE_COUNT, LABELS, ModelChangeDiagnostic, change_measurements
from src.modeldoctor.diagnostics.paired_diagnosis_v2 import MODEL_PATH as BASE_MODEL, PairedDiagnosisModel
from src.modeldoctor.diagnostics.step_diagnostics import MODEL_PATH as STEP_MODEL, StepDiagnosticModel


ARTIFACT = "model_change.json"
PARENT_LLAMA = Path("runs/diagnosis_v2/llama_adapter")


def measured(fn, row):
    return fn(row, row["trusted_reference"], row.get("model_context"), row.get("reference_context"))


def baseline_predictions(rows):
    forest, steps = PairedDiagnosisModel(), StepDiagnosticModel()
    return [steps.predict(row["probe"], row["reference_probe"]) or forest.predict(row) for row in rows]


def specialist_examples(rows, label, previous=None):
    selected, x = [], []
    for row, known in zip(rows, previous if previous is not None else [None] * len(rows), strict=True):
        if known is not None:
            continue
        inputs = measured(change_measurements, row)
        if inputs is not None and inputs[0] == label:
            selected.append(row)
            x.append(inputs[1])
    return selected, x


def train_category(train, development, previous, label):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    train_rows, train_x = specialist_examples(train, label)
    dev_rows, dev_x = specialist_examples(development, label, previous)
    scaler = StandardScaler().fit(train_x)
    train_y = [row["diagnosis"] == label for row in train_rows]
    best = (0, 0)
    state = {"weights": [0.] * FEATURE_COUNT, "bias": 0., "cutoff": None}
    for strength in (.05, .25, 1., 4.):
        fitted = LogisticRegression(C=strength, class_weight="balanced", max_iter=500).fit(scaler.transform(train_x), train_y)
        scores = fitted.predict_proba(scaler.transform(dev_x))[:, 1]
        for cutoff in (*np.arange(.5, .981, .02), .99):
            alerts = [row for row, score in zip(dev_rows, scores, strict=True) if score >= cutoff]
            true = [row for row in alerts if row["diagnosis"] == label]
            false = len(alerts) - len(true)
            if len(true) < 4 or len({program(row) for row in true}) < 2 or len(true) / len(alerts) < .90:
                continue
            quality = (len(true) - false, -false)
            if quality > best:
                weights = fitted.coef_[0] / scaler.scale_
                best = quality
                state = {"weights": weights.tolist(), "bias": float(fitted.intercept_[0] - weights @ scaler.mean_),
                         "cutoff": float(cutoff)}
    return state


def score(rows, classifier):
    before = baseline_predictions(rows)
    after = before.copy()
    for index, row in enumerate(rows):
        if before[index] is None:
            answer = measured(classifier.predict, row)
            if answer is not None:
                after[index] = answer[0]
    return {"pairs": len(rows), "metrics": {"before": metrics(rows, before), "after": metrics(rows, after)},
            "predictions": [{key: row[key] for key in ("example_id", "source_group", "diagnosis", "intervention")}
                            | {"before": a, "after": b} for row, a, b in zip(rows, before, after, strict=True)]}


def should_promote(report):
    before, after = (report["metrics"][mode] for mode in ("before", "after"))
    return (after["accuracy"] > before["accuracy"] and after["macro_f1"] > before["macro_f1"]
            and before["alert_precision"] is not None and after["alert_precision"] is not None
            and after["alert_precision"] >= before["alert_precision"] - .01
            and all(after["by_category"][label]["f1"] >= before["by_category"][label]["f1"] for label in LABELS))


def fit(work):
    if any((work / name).exists() for name in (ARTIFACT, "freeze.json", "heldout.json")):
        raise FileExistsError("Use a fresh destination before fitting.")
    train = training_rows() + load(work / "train.json")
    development = load(work / "development.json")
    check_disjoint(sources(train), sources(development))
    previous = baseline_predictions(development)
    categories = {label: train_category(train, development, previous, label) for label in LABELS}
    save(work / ARTIFACT, {"version": 1, "categories": categories})
    result = score(development, ModelChangeDiagnostic(work / ARTIFACT))
    save(work / "development_scores.json", result)
    print({"training_pairs": len(train), "thresholds": {k: v["cutoff"] for k, v in categories.items()},
           "development": compact(result)}, flush=True)


def freeze(work, llama):
    paths = [*TRAIN_FILES, BASE_MODEL, STEP_MODEL, Path("src/modeldoctor/diagnostics/model_change_diagnostics.py"), Path("src/modeldoctor/diagnostics/network_diagnostics.py"),
             Path(__file__), Path("research/experiments/collect_diagnosis_v3.py"), Path("research/experiments/network_benchmark.py"),
             Path("research/experiments/collect_diagnosis_v2.py"), Path("research/experiments/reversal_data.py"), *(work / name for name in
             ("train.json", "development.json", "development_scores.json", ARTIFACT))]
    if llama:
        paths.extend((work / "llama_training.json", Path("research/experiments/continue_diagnosis_v3.py"),
                      PARENT_LLAMA / "adapter_model.safetensors", work / "llama_adapter/adapter_model.safetensors"))
    save(work / "freeze.json", {"training": sources(training_rows() + load(work / "train.json")),
                               "development": sources(load(work / "development.json")), "llama": llama,
                               "acceptance": "Require higher accuracy and macro F1, no more than one percentage point "
                                             "loss in alert precision, and no regression in either focused category F1.",
                               "checksums": {path.resolve().relative_to(ROOT).as_posix(): digest(path) for path in paths}})


def heldout(work):
    manifest = load(work / "freeze.json")
    for path, want in manifest["checksums"].items():
        if digest(ROOT / path) != want:
            raise ValueError(f"Frozen input changed: {path}")
    path = work / "heldout.json"
    rows = load(path)
    for phase in ("training", "development"):
        check_disjoint(manifest[phase], sources(rows))
    result = score(rows, ModelChangeDiagnostic(work / ARTIFACT))
    if manifest["llama"]:
        from research.experiments.continue_diagnosis_v3 import evaluate_llama

        evaluate_llama(work, rows, result)
    result.update(evaluation_sources=sources(rows), benchmark_sha256=digest(path), promotion_passed=should_promote(result),
                  freeze_sha256=digest(work / "freeze.json"))
    save(work / "heldout_scores.json", result)
    print(compact(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "freeze", "heldout"))
    parser.add_argument("--out", type=Path, default=WORK)
    parser.add_argument("--llama", action="store_true")
    args = parser.parse_args()
    enable_local_analysis_dependencies()
    if args.phase == "fit":
        fit(args.out)
    elif args.phase == "freeze":
        freeze(args.out, args.llama)
    else:
        heldout(args.out)
