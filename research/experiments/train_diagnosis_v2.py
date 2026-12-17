"""Fit, freeze and evaluate ModelDoctor on disjoint training programs."""

import argparse
from collections import Counter
import json
from pathlib import Path

from src.modeldoctor.telemetry.analysis_features import enable_local_analysis_dependencies
from src.modeldoctor.inference.cpu_telemetry import CpuTelemetryModel, LABELS, MODEL as CPU_ARTIFACT
from research.experiments.audit_incidents import ADAPTER, FREEZE, HYBRID, ROOT, digest, save
from src.modeldoctor.diagnostics.paired_diagnosis_v2 import NO_FAULT, PairedDiagnosisModel, paired_features
from src.modeldoctor.diagnostics.step_diagnostics import MODEL_PATH as STEP_ARTIFACT, StepDiagnosticModel


WORK = Path("runs/diagnosis_v2")
ARTIFACT = "paired_diagnosis.npz"
LLAMA_PARENT = Path("models/llama_paired_evidence_v1")
TRAIN_FILES = tuple(map(Path, (
    "research/results/network_v1/train.json", "research/results/network_v1/reserved.json", "research/results/network_v2/reserved.json",
    "research/results/step_probe_v1/train.json", "research/results/step_probe_v1/reserved.json",
    "research/results/paired_evidence_v1/train.json", "research/results/paired_evidence_v1/reserved.json",
)))


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def program(row):
    return row["source_group"].split("/")[0].split(":")[0]


def sources(rows):
    return {"programs": sorted({program(row) for row in rows}),
            "data_sha256": sorted({row["source_sha256"] for row in rows})}


def check_disjoint(first, second):
    for key in first:
        if set(first[key]) & set(second[key]):
            raise ValueError(f"Overlap between training, development or held-out splits: {key}")


def training_rows():
    pairs = {}
    for path in TRAIN_FILES:
        for row in load(path):
            label = row["diagnosis"]
            if label not in LABELS:
                continue
            if label in ("layer_fault", "regularization_fault") and row["reference_assessment"] - row["target_assessment"] < .05:
                label = NO_FAULT
            key = row["input_sha256"], row["reference_sha256"]
            if key in pairs and pairs[key]["diagnosis"] != label:
                raise ValueError("Identical training observations have conflicting labels.")
            pairs[key] = {**row, "diagnosis": label}
    return list(pairs.values())


def cpu_predictions(rows, step):
    cpu = CpuTelemetryModel()
    return [known or cpu.predict(row, row["trusted_reference"]) for row, known in zip(rows, step, strict=True)]


def hybrid_predictions(rows, step):
    import torch

    from research.experiments.fit_paired_evidence_head import features, representations
    from src.modeldoctor.inference.fault_classifier import predict_classifier_rows
    from src.modeldoctor.inference.hybrid_inference import HybridModel, LLAMA_LABELS, decide, head_probabilities
    from src.modeldoctor.inference.paired_telemetry_inference import PairedTelemetryModel

    pending = [row for row, known in zip(rows, step, strict=True) if known is None]
    model = HybridModel(HYBRID, ADAPTER)
    if model.policy["hyper_min_score"] is not None:
        raise ValueError("Expected the recorded-hyperparameter policy.")
    direct = predict_classifier_rows(model.model, model.tokenizer, pending, model.settings["max_length"], batch_size=8)
    labels = [decide(0, score["probabilities"], model.policy)[0] for score in direct]
    del model
    torch.cuda.empty_cache()
    indexes = [index for index, label in enumerate(labels) if label is None]
    if indexes:
        fallback = PairedTelemetryModel(FREEZE)
        embeddings, observed = representations(fallback.model, fallback.tokenizer, fallback.settings,
                                                [pending[index] for index in indexes])
        probabilities = head_probabilities(features(embeddings, observed, fallback.head), fallback.head)
        for index, scores in zip(indexes, probabilities, strict=True):
            confidence, winner = scores.max(dim=0)
            label = LLAMA_LABELS[int(winner)]
            if label in fallback.thresholds and float(confidence) >= fallback.thresholds[label]:
                labels[index] = label
        del fallback
        torch.cuda.empty_cache()
    pending_labels = iter(labels)
    return [known or next(pending_labels) for known in step]


def metrics(rows, predictions):
    from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

    expected = [r["diagnosis"] for r in rows]
    effective = [label or NO_FAULT for label in predictions]
    precision, recall, f1, support = precision_recall_fscore_support(expected, effective, labels=LABELS, zero_division=0)
    correct = sum(want == got and got not in (None, NO_FAULT)
                  for want, got in zip(expected, predictions, strict=True))
    alerts = sum(label not in (None, NO_FAULT) for label in predictions)
    return {"accuracy": accuracy_score(expected, effective),
            "macro_f1": f1_score(expected, effective, labels=LABELS, average="macro", zero_division=0),
            "alerts": alerts, "correct_alerts": correct, "alert_precision": correct / alerts if alerts else None,
            "false_alerts_on_controls": sum(want == NO_FAULT and got != NO_FAULT
                                            for want, got in zip(expected, effective, strict=True)),
            "by_category": {label: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(n)}
                            for label, p, r, f, n in zip(LABELS, precision, recall, f1, support, strict=True)}}


def thresholds(rows, probabilities, baseline):
    import numpy as np

    winners = probabilities.argmax(axis=1)
    cutoffs = np.full(len(LABELS), 2.)
    for index, label in enumerate(LABELS):
        if label == NO_FAULT:
            continue
        eligible = [(row, scores[index]) for row, scores, winner, known
                    in zip(rows, probabilities, winners, baseline, strict=True) if known is None and winner == index]
        for cutoff in np.arange(.45, .991, .025):
            selected = [row for row, score in eligible if score >= cutoff]
            correct = [row for row in selected if row["diagnosis"] == label]
            if len(correct) >= 4 and len({program(row) for row in correct}) >= 2 and len(correct) / len(selected) >= .85:
                cutoffs[index] = float(cutoff)
                break
    return cutoffs


def export_forest(path, forest, cutoffs):
    import numpy as np

    roots, values, splits, features, left, right = [], [], [], [], [], []
    offset = 0
    for fitted in forest.estimators_:
        tree = fitted.tree_
        roots.append(offset)
        values.append(tree.value[:, 0, :] / tree.value[:, 0, :].sum(axis=1, keepdims=True))
        splits.append(tree.threshold)
        features.append(tree.feature)
        left.append(np.where(tree.children_left < 0, -1, tree.children_left + offset))
        right.append(np.where(tree.children_right < 0, -1, tree.children_right + offset))
        offset += tree.node_count
    np.savez_compressed(path, version=1, labels=LABELS, width=forest.n_features_in_, cutoffs=cutoffs,
                        roots=np.asarray(roots, dtype=np.int32), split=np.concatenate(splits),
                        feature=np.concatenate(features).astype(np.int16), values=np.concatenate(values).astype(np.float32),
                        left=np.concatenate(left).astype(np.int32), right=np.concatenate(right).astype(np.int32))


def evaluate(rows, classifier, baseline, *, hybrid=False):
    step_model = StepDiagnosticModel()
    step = [step_model.predict(row.get("probe"), row.get("reference_probe")) for row in rows]
    before = cpu_predictions(rows, step)
    guesses = [classifier.predict(row) for row in rows]
    after = [known or new for known, new in zip(step, guesses, strict=True)]
    predictions = {
        "cpu_before": before,
        "instrumented_after": after,
        "step_only": step,
        "cpu_forced": [LABELS[int(score.argmax())] for score in map(baseline.probabilities, rows)],
        "forest_forced": [LABELS[int(score.argmax())] for score in map(classifier.probabilities, rows)],
    }
    if hybrid:
        predictions["hybrid_before"] = hybrid_predictions(rows, step)
    return {"pairs": len(rows), "metrics": {name: metrics(rows, labels) for name, labels in predictions.items()},
            "predictions": [{key: row[key] for key in ("example_id", "source_group", "diagnosis", "intervention")}
                            | {name: labels[index] for name, labels in predictions.items()}
                            for index, row in enumerate(rows)]}


def fit(work):
    import numpy as np
    from sklearn.ensemble import ExtraTreesClassifier

    if any((work / name).exists() for name in ("freeze.json", "heldout.json", ARTIFACT)):
        raise FileExistsError("Use a new experiment directory to train again.")
    train, development = training_rows(), load(work / "development.json")
    check_disjoint(sources(train), sources(development))
    step_model = StepDiagnosticModel()
    step = [step_model.predict(r["probe"], r["reference_probe"]) for r in development]
    # Include cases with incomplete optional SDK instrumentation during fitting.
    masked = [{**row, "probe": None, "reference_probe": None} if index % 2 else
              {**row, "model_context": None, "reference_context": None}
              for index, row in enumerate(train) if row.get("model_context") is not None and row.get("probe") is not None]
    fit_rows = train + masked
    y = [LABELS.index(row["diagnosis"]) for row in fit_rows]
    forest = ExtraTreesClassifier(n_estimators=144, max_depth=13, min_samples_leaf=2, max_features=.8,
                                  class_weight="balanced", random_state=812, n_jobs=4)
    forest.fit([paired_features(row) for row in fit_rows], y)
    if list(forest.classes_) != list(range(len(LABELS))):
        raise ValueError("Every category must appear in training.")
    probabilities = forest.predict_proba([paired_features(row) for row in development])
    cutoffs = thresholds(development, probabilities, step)
    export_forest(work / ARTIFACT, forest, cutoffs)
    classifier = PairedDiagnosisModel(work / ARTIFACT)
    np.testing.assert_allclose([classifier.probabilities(row) for row in development], probabilities, atol=1e-6)
    score = evaluate(development, classifier, CpuTelemetryModel())
    save(work / "development_scores.json", score)
    print({"training": len(train), "masked": len(masked), "counts": dict(Counter(r["diagnosis"] for r in train)),
           "thresholds": dict(zip(LABELS, cutoffs)), "development": compact(score)}, flush=True)


def freeze(work, llama):
    paths = [*TRAIN_FILES, CPU_ARTIFACT, STEP_ARTIFACT, Path("src/modeldoctor/diagnostics/paired_diagnosis_v2.py"), Path(__file__),
             Path("research/experiments/collect_diagnosis_v2.py"), work / "development.json", work / "development_scores.json",
             work / ARTIFACT]
    if llama:
        paths.extend((work / "llama_training.json",
                      Path("research/experiments/finetune_diagnosis_v2.py"), LLAMA_PARENT / "adapter_model.safetensors",
                      work / "llama_adapter" / "adapter_model.safetensors"))
    save(work / "freeze.json", {"training": sources(training_rows()), "development": sources(load(work / "development.json")),
                               "llama": llama,
                               "policy": "Measured step diagnoses take priority. For eligible, instrumented pairs the forest "
                                         "decides whether to issue a calibrated diagnosis.",
                               "acceptance": "Require higher accuracy and macro F1 than the current policy, alert precision "
                                             "within one percentage point and no more than three percentage points higher "
                                             "false-alert rate on controls.",
                               "checksums": {path.resolve().relative_to(ROOT).as_posix(): digest(path) for path in paths}})


def compact(report):
    return {name: {key: round(value, 4) if isinstance(value, float) else value for key, value in score.items()
                   if key != "by_category"} for name, score in report["metrics"].items()}


def heldout(work, hybrid, llama):
    manifest = load(work / "freeze.json")
    if manifest["llama"] != llama:
        raise ValueError("The evaluation modes must match the freeze.")
    for path, want in manifest["checksums"].items():
        if digest(ROOT / path) != want:
            raise ValueError(f"Frozen input changed: {path}")
    rows = load(work / "heldout.json")
    for phase in ("training", "development"):
        check_disjoint(manifest[phase], sources(rows))
    score = evaluate(rows, PairedDiagnosisModel(work / ARTIFACT), CpuTelemetryModel(), hybrid=hybrid)
    if llama:
        from research.experiments.finetune_diagnosis_v2 import evaluate_llama

        evaluate_llama(work, rows, score)
    score["evaluation_sources"] = sources(rows)
    score["benchmark_sha256"] = digest(work / "heldout.json")
    score["freeze_sha256"] = digest(work / "freeze.json")
    save(work / "heldout_scores.json", score)
    print(compact(score), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "freeze", "heldout"))
    parser.add_argument("--out", type=Path, default=WORK)
    parser.add_argument("--hybrid", action="store_true")
    parser.add_argument("--llama", action="store_true")
    args = parser.parse_args()
    enable_local_analysis_dependencies()
    if args.phase == "fit":
        fit(args.out)
    elif args.phase == "freeze":
        freeze(args.out, args.llama)
    else:
        heldout(args.out, args.hybrid, args.llama)
