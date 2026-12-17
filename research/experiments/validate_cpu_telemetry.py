"""Fit, freeze and test the portable telemetry head on fresh programs."""

import argparse
import csv
import json
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

from src.modeldoctor.inference.cpu_telemetry import CpuTelemetryModel, LABELS, MODEL, STATE, measurements
from research.experiments.evaluate_paired_evidence import metrics, save, selective, unique_records
from research.experiments.fit_paired_evidence_head import assess, evidence_projection, features, training_examples
from research.experiments.paired_evidence_benchmark import ROOT, partitions, sha, trajectory, treatments
from research.experiments.paired_replay_inputs import PAIR_INPUT_VERSION
from src.modeldoctor.telemetry.fault_data import CURVES, DYNAMIC_FEATURES, input_hash, log_to_input
from src.modeldoctor.inference.paired_inference import load_paired_model, predict_paired


OUTPUT = ROOT / "research/results/cpu_telemetry_v1"
DATA = ROOT / "data/cpu_telemetry_holdout_v1"
SEEDS = (19, 62, 107)


def fit():
    from src.modeldoctor.inference.paired_inference import _load_local_dependencies
    _load_local_dependencies()
    from research.experiments.validate_hybrid import fit_head

    if MODEL.exists() or (OUTPUT / "freeze.json").exists():
        raise FileExistsError("Preserve the frozen telemetry model.")
    training = training_examples(unique_records("train"))
    development = unique_records("development")

    def inputs(rows):
        return torch.empty(len(rows), 0), torch.tensor(np.asarray([measurements(row) for row in rows]),
                                                      dtype=torch.float32)

    embedding, observed = inputs(training)
    projection = evidence_projection(embedding, observed)
    labels = torch.tensor([LABELS.index(row["diagnosis"]) for row in training])
    head = {**fit_head(features(embedding, observed, projection), labels), **projection}
    result = assess(development, *inputs(development), head, None, calibrate=True)
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    save(MODEL, {"input_version": PAIR_INPUT_VERSION, "labels": LABELS, "threshold": result["selective"]["threshold"],
                 "state": {key: head[key].tolist() for key in STATE}})
    portable = CpuTelemetryModel()
    for row, prediction in zip(development, result["predictions"], strict=True):
        np.testing.assert_allclose(portable.probabilities(row), prediction["scores"], atol=2e-6)
    development_path = OUTPUT / "development.json"
    save(development_path, result)
    frozen = [MODEL, development_path, DATA / "rice.zip", DATA / "landsat.zip", Path(__file__),
              ROOT / "src/modeldoctor/inference/cpu_telemetry.py", ROOT / "research/experiments/paired_replay_inputs.py",
              ROOT / "research/experiments/paired_evidence_benchmark.py", ROOT / "research/results/paired_evidence_v1/train.json",
              ROOT / "research/results/paired_evidence_v1/development.json"]
    save(OUTPUT / "freeze.json", {"checksums": {p.relative_to(ROOT).as_posix(): sha(p) for p in frozen},
         "selection": "Threshold selected on Seeds and Glass only. Fresh datasets opened after this freeze.",
         "evaluation_gate": "At least 80% suggestion precision and 25% coverage on the fresh controlled benchmark."})
    print("Development", result["metrics"]["accuracy"], result["selective"], flush=True)


def source(name):
    with ZipFile(DATA / f"{name}.zip") as archive:
        if name == "landsat":
            records = [line.split() for file in ("sat.trn", "sat.tst")
                       for line in archive.read(file).decode("ascii").splitlines() if line.strip()]
        else:
            (member,) = [p for p in archive.namelist() if p.lower().endswith(".arff")]
            raw = archive.read(member).decode("utf-8-sig").splitlines()
            start = next(i for i, line in enumerate(raw) if line.strip().lower() == "@data")
            records = [line.strip().split(",") for line in raw[start + 1:] if line.strip() and not line.startswith("%")]
    classes = sorted({row[-1] for row in records})
    x = np.asarray([row[:-1] for row in records], dtype=np.float32)
    y = np.asarray([classes.index(row[-1]) for row in records], dtype=np.int64)
    expected = {"landsat": (6435, 36, 6), "rice": (3810, 7, 2)}
    if (*x.shape, len(classes)) != expected[name] or not np.isfinite(x).all():
        raise ValueError(f"Unexpected {name} dataset shape or class count.")
    return x, y


def measure(data, config, seed):
    # Keep the original measured rows so the demo uses the same upload path as user logs.
    with patch("experiments.paired_evidence_benchmark.log_to_input", side_effect=lambda log, arch: (log, arch)):
        (raw, architecture), score = trajectory(data, config, seed)
    return raw, log_to_input(raw, architecture), score


def write_log(path, log):
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=("epoch", *CURVES, *DYNAMIC_FEATURES))
        writer.writeheader()
        writer.writerows(log)


def evaluate():
    report_path = OUTPUT / "heldout.json"
    if report_path.exists():
        raise FileExistsError("Preserve the locked result.")
    freeze_path = OUTPUT / "freeze.json"
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if any(sha(ROOT / path) != checksum for path, checksum in freeze["checksums"].items()):
        raise ValueError("Frozen files changed before evaluating the reserved data.")
    model = CpuTelemetryModel()
    legacy = load_paired_model()
    rows, prior = [], []
    demo = None
    for name in ("landsat", "rice"):
        x, y = source(name)
        for kind in ("residual", "convolution"):
            for seed in SEEDS:
                data = partitions(x, y, seed)
                config = {"kind": kind, "width": 20 + seed % 11, "epochs": 10 + seed % 4,
                          "learning_rate": .016 + .004 * (seed % 4), "batch_size": 24 + seed % 3 * 8,
                          "hidden_activation": "relu", "loss": "cross_entropy", "update_interval": 1,
                          "initialization": "default", "dropout": .08 + .04 * (seed % 3)}
                base_log, reference, base_score = measure(data, config, seed)
                for change, (label, override) in treatments(seed).items():
                    log, target, score = measure(data, {**config, **override}, seed if override else seed + 1000)
                    example_id = f"{name}_{kind}_{seed}_{change}"
                    if input_hash(target) == input_hash(reference):
                        raise ValueError("A reserved pairing contains identical observations.")
                    probability = model.probabilities({**target, "trusted_reference": reference})
                    guess = LABELS[int(probability.argmax())]
                    suggestion = model.predict(target, reference)
                    row = {"example_id": example_id, "source_group": f"{name}/{kind}", "expected_diagnosis": label,
                           "predicted_diagnosis": guess, "confidence": float(probability.max()), "suggestion": suggestion,
                           "reference_assessment": base_score, "target_assessment": score}
                    rows.append(row)
                    prior.append(predict_paired(*legacy, target, reference)["category"])
                    if demo is None and name == "rice" and kind == "residual" and label == suggestion == "loss_fault":
                        demo = (example_id, base_log, log)
            print(f"Scored {name}/{kind}", flush=True)
    accepted = selective(rows, model.threshold)
    if any((row["suggestion"] is not None) != (row["predicted_diagnosis"] != "no_injected_fault"
                                               and row["confidence"] >= model.threshold) for row in rows):
        raise ValueError("Reserved measurements did not meet the application input policy.")
    old_suggestions = sum(label is not None for label in prior)
    old_correct = sum(label == row["expected_diagnosis"] for row, label in zip(rows, prior, strict=True))
    passed = accepted["coverage"] >= .25 and (accepted["precision"] or 0.) >= .8
    if passed and demo:
        fixtures = DATA / "demo"
        fixtures.mkdir(exist_ok=True)
        write_log(fixtures / "reference.csv", demo[1])
        write_log(fixtures / "loss.csv", demo[2])
    save(report_path, {"freeze_sha256": sha(freeze_path), "metrics": metrics(rows), "selective": accepted,
         "prior_model": {"suggestions": old_suggestions, "correct": old_correct}, "gate_passed": passed,
         "demo_id": demo[0] if demo else None, "predictions": rows})
    print("Reserved", accepted, "prior CPU", old_correct, old_suggestions, "gate", passed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "evaluate"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    (fit if args.phase == "fit" else evaluate)()
