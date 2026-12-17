"""Fit on training runs, freeze on development, and score reserved programs once."""

import argparse
from collections import Counter
import json

from src.modeldoctor.telemetry.analysis_features import enable_local_analysis_dependencies
from src.modeldoctor.inference.cpu_telemetry import CpuTelemetryModel, MODEL as BASE_MODEL
from research.experiments.paired_evidence_benchmark import ROOT, sha
from src.modeldoctor.diagnostics.step_diagnostics import LABELS, MODEL_PATH, PROBE_SIGNALS, StepDiagnosticModel, probe_features


OUTPUT = ROOT / "research/results/step_probe_v1"
THRESHOLDS = (.50, .55, .60, .65, .70, .75, .80, .85, .90, .95, .975)
SOURCES = ("src/modeldoctor/diagnostics/step_diagnostics.py", "sdk/modeldoctor_client/step_probe.py", "src/modeldoctor/inference/cpu_telemetry.py",
           "research/experiments/step_probe_benchmark.py", "research/experiments/fit_step_diagnostics.py",
           "research/experiments/paired_evidence_benchmark.py", "research/experiments/paired_replay_inputs.py",
           "research/experiments/replay_missing_backward_incident.py", "src/modeldoctor/telemetry/fault_data.py",
           "research/experiments/generate_aligned_telemetry_50.py")


def load(name):
    return json.loads((OUTPUT / f"{name}.json").read_text(encoding="utf-8"))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")


def check_separation(*splits):
    for index, first in enumerate(splits):
        for second in splits[index + 1:]:
            for key in ("example_id", "input_sha256", "reference_sha256", "source_sha256"):
                if {row[key] for row in first} & {row[key] for row in second}:
                    raise ValueError(f"Dataset split overlap: {key}")


def paired_predict(step, row):
    return step.predict(row["probe"], row["reference_probe"])


def score(labelled, step):
    base = CpuTelemetryModel()
    predictions = []
    for row in labelled:
        before = base.predict(row, row["trusted_reference"])
        extra = paired_predict(step, row)
        predictions.append({"example_id": row["example_id"], "expected": row["diagnosis"],
                            "intervention": row["intervention"], "source_group": row["source_group"],
                            "assessment_delta": row["target_assessment"] - row["reference_assessment"],
                            "baseline": before, "step_probe": extra, "combined": extra or before})
    return predictions


def metrics(predictions):
    report = {}
    for key in ("baseline", "step_probe", "combined"):
        suggested = [row for row in predictions if row[key] is not None]
        correct = sum(row[key] == row["expected"] for row in suggested)
        report[key] = {"cases": len(predictions), "suggestions": len(suggested), "correct": correct,
                       "precision": correct / len(suggested) if suggested else None,
                       "coverage": len(suggested) / len(predictions),
                       "false_suggestions_on_controls": sum(row["expected"] == "no_injected_fault" for row in suggested),
                       "correct_by_category": dict(Counter(row["expected"] for row in suggested if row[key] == row["expected"]))}
    return report


def fit():
    enable_local_analysis_dependencies()
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    train, development = load("train"), load("development")
    check_separation(train, development)
    x = [probe_features(row["probe"], row["reference_probe"]) for row in train]
    y = [row["diagnosis"] if row["diagnosis"] in LABELS else "other" for row in train]
    scaler = StandardScaler().fit(x)
    fitted = LogisticRegression(C=.5, max_iter=500, class_weight="balanced").fit(scaler.transform(x), y)
    order = [list(fitted.classes_).index(label) for label in LABELS]
    dev_x = [probe_features(row["probe"], row["reference_probe"]) for row in development]
    probabilities = fitted.predict_proba(scaler.transform(dev_x))[:, order]
    thresholds = {}
    for index, label in enumerate(LABELS[:-1]):
        eligible = [(row, scores[index]) for row, scores in zip(development, probabilities, strict=True)
                    if scores.argmax() == index and row["probe"] != row["reference_probe"]
                    and row["reference_probe"]["probe_grad_fraction"] > 0
                    and row["reference_probe"]["probe_update_fraction"] > 0]
        thresholds[label] = None
        for cutoff in THRESHOLDS:
            suggested = [row for row, prob in eligible if prob >= cutoff]
            if (len(suggested) >= 6 and len({row["source_group"] for row in suggested}) >= 3
                    and sum(row["diagnosis"] == label for row in suggested) / len(suggested) >= .9):
                thresholds[label] = cutoff
                break
    save(MODEL_PATH, {"version": 1, "signals": PROBE_SIGNALS, "labels": LABELS, "thresholds": thresholds,
                      "center": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                      "weights": fitted.coef_[order].tolist(), "bias": fitted.intercept_[order].tolist()})
    predictions = score(development, StepDiagnosticModel())
    save(OUTPUT / "development_scores.json", {"thresholds": thresholds, "metrics": metrics(predictions),
                                               "predictions": predictions})
    checks = [*(ROOT / name for name in SOURCES), MODEL_PATH, BASE_MODEL,
              *(OUTPUT / f"{split}.json" for split in ("train", "development", "development_scores")),
              *sorted((ROOT / "data/step_probe_holdout_v1").glob("*.zip"))]
    save(OUTPUT / "freeze.json", {"checksums": {path.relative_to(ROOT).as_posix(): sha(path) for path in checks},
                                  "development_rule": "Per category: lowest cutoff with >=90% precision, >=6 suggestions and >=3 source groups.",
                                  "composition": "A confident step diagnosis wins; otherwise keep the baseline."})
    print(json.dumps({"thresholds": thresholds, "development": metrics(predictions)}, indent=2), flush=True)


def verify_freeze():
    freeze = load("freeze")
    for name, digest in freeze["checksums"].items():
        if sha(ROOT / name) != digest:
            raise ValueError(f"Frozen file changed: {name}")


def evaluate():
    verify_freeze()
    heldout = load("reserved")
    check_separation(load("train"), load("development"), heldout)
    step = StepDiagnosticModel()
    predictions = score(heldout, step)
    degraded = [row for row in predictions if row["expected"] != "no_injected_fault" and row["assessment_delta"] <= -.05]
    composition = {"metrics": metrics(predictions), "degraded_5pp": metrics(degraded) if degraded else None,
                   "counts_by_category": dict(Counter(row["expected"] for row in predictions)),
                   "predictions": predictions}
    composition["reserved_sha256"] = sha(OUTPUT / "reserved.json")
    composition["freeze_sha256"] = sha(OUTPUT / "freeze.json")
    save(OUTPUT / "reserved_scores.json", composition)
    print(json.dumps({key: value for key, value in composition.items() if key != "predictions"}, indent=2), flush=True)


def evaluate_llama():
    from research.experiments.fit_paired_evidence_head import check_readout, readout_paths

    verify_freeze()
    candidate = "llama_paired_evidence_v1"
    policy_path, _ = readout_paths(candidate)
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    frozen_llama = ROOT / "research/results/paired_evidence_v1/freeze.json"
    llama_freeze = json.loads(frozen_llama.read_text(encoding="utf-8"))
    cutoffs = llama_freeze["readout_category_thresholds"]
    heldout, step = load("reserved"), StepDiagnosticModel()
    result = check_readout(candidate, heldout, 0)
    predictions = []
    for row, llama in zip(heldout, result["predictions"], strict=True):
        if row["example_id"] != llama["example_id"]:
            raise ValueError("Llama predictions do not match the reserved runs.")
        label = llama["predicted_diagnosis"]
        baseline = label if llama["confidence"] >= cutoffs.get(label, float("inf")) else None
        extra = paired_predict(step, row)
        predictions.append({"expected": row["diagnosis"], "example_id": row["example_id"],
                            "baseline": baseline, "step_probe": extra, "combined": extra or baseline})
    save(OUTPUT / "llama_comparison.json", {"adapter": candidate, "adapter_sha256": policy["adapter_sha256"],
         "head_sha256": policy["artifact_sha256"], "thresholds": cutoffs, "metrics": metrics(predictions),
         "freeze_sha256": sha(OUTPUT / "freeze.json"), "predictions": predictions})
    print(json.dumps(metrics(predictions), indent=2), flush=True)


def evaluate_incident():
    import torch
    from research.experiments.replay_missing_backward_incident import SEEDS, SOURCE, trajectory

    verify_freeze()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    step, baseline = StepDiagnosticModel(), CpuTelemetryModel()
    cases = []
    for seed in SEEDS:
        original = trajectory(seed, False, measure_steps=True)
        repaired = trajectory(seed, True, measure_steps=True)
        if (original["epochs_with_updates"] != 0 or repaired["epochs_with_updates"] < 100
                or repaired["last_validation_mse"] >= .05 * original["last_validation_mse"]):
            raise ValueError(f"The original failure did not reproduce at seed {seed}.")
        previous = baseline.predict(original["observed"], repaired["observed"])
        next_label = step.predict(original["probe"], repaired["probe"])
        cases.append({"seed": seed, "baseline": previous, "step_probe": next_label,
                      "original": {key: value for key, value in original.items() if key != "observed"},
                      "repaired": {key: value for key, value in repaired.items() if key != "observed"}})
        print(f"Seed {seed}. Previous {previous}, step diagnosis {next_label}.", flush=True)
    save(OUTPUT / "incident_scores.json", {"source": SOURCE, "cases": cases,
         "freeze_sha256": sha(OUTPUT / "freeze.json"),
         "scope": "Three measured reproductions of the same reported incident on a polynomial regression problem."})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    phases = {"fit": fit, "reserved": evaluate, "llama": evaluate_llama, "incident": evaluate_incident}
    parser.add_argument("phase", choices=phases)
    phases[parser.parse_args().phase]()
