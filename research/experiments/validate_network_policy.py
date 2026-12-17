"""Calibrate on the earlier trials and evaluate once on fresh UCI programs."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from research.experiments.fit_network_diagnostics import (
    args_for, compare, confirm_disjoint, llama_predictions, load as earlier, metrics, save, verify_freeze,
)
from research.experiments.network_benchmark import KINDS, ROOT, interventions, partitions, sha, trajectory
from src.modeldoctor.telemetry.fault_data import input_hash
from src.modeldoctor.diagnostics.network_diagnostics import LABELS, MODEL_PATH
from src.modeldoctor.diagnostics.network_policy import POLICY_PATH, ValidatedNetworkModel, validation_gap
from src.modeldoctor.diagnostics.step_diagnostics import StepDiagnosticModel


OUTPUT = ROOT / "research/results/network_v2"
ARCHIVES = ROOT / "data/network_holdout_v2"
DATASETS = ("beans", "chess")
SEEDS = (29, 79, 131, 173)
GAPS = (.05, .075, .10, .125, .15, .175, .20, .25)


def load(name):
    return json.loads((OUTPUT / f"{name}.json").read_text(encoding="utf-8"))


def reserved_data(name):
    path = ARCHIVES / f"{name}.zip"
    with ZipFile(path) as archive:
        if name == "beans":
            raw = archive.read("DryBeanDataset/Dry_Bean_Dataset.arff").decode("ascii")
            lines = raw.partition("@DATA")[2].splitlines()
        else:
            lines = archive.read("kr-vs-kp.data").decode("ascii").splitlines()
    rows = [row for row in csv.reader(line for line in lines if line.strip() and not line.startswith("%")) if row]
    labels = sorted({row[-1] for row in rows})
    y = np.asarray([labels.index(row[-1]) for row in rows], dtype=np.int64)
    if name == "chess":
        columns = np.asarray(rows)[:, :-1]
        x = np.concatenate([(column[:, None] == np.unique(column)) for column in columns.T], axis=1).astype(np.float32)
    else:
        x = np.asarray([row[:-1] for row in rows], dtype=np.float32)
    if (len(rows), len(labels)) != {"beans": (13611, 7), "chess": (3196, 2)}[name] or not np.isfinite(x).all():
        raise ValueError(f"Unexpected data dimensions for {name}.")
    return x, y, sha(path)


def freeze():
    verify_freeze()
    if (OUTPUT / "reserved.json").exists():
        raise FileExistsError("Use a new reserve for any additional policy selection.")
    calibration = {}
    for split in ("development", "reserved"):
        observed = earlier(split)
        predictions = compare(observed)["predictions"]
        calibration[split] = [(score, validation_gap(row, row["trusted_reference"]))
                              for score, row in zip(predictions, observed, strict=True)]
    thresholds, supports = {}, {}
    for label in LABELS:
        thresholds[label] = None
        for gap in GAPS:
            counts = {}
            for split, cases in calibration.items():
                warnings = [row for row, observed in cases if row["network"] == label and observed >= gap]
                correct = [row for row in warnings if row["expected"] == label]
                counts[split] = {"correct": len(correct), "warnings": len(warnings),
                                 "groups": len({row["source_group"] for row in correct})}
            if all(row["correct"] >= 6 and row["groups"] >= 2 and row["correct"] / row["warnings"] >= .85
                   for row in counts.values()):
                thresholds[label] = gap
                supports[label] = counts
                break
    save(POLICY_PATH, {"version": 1, "model_sha256": sha(MODEL_PATH), "minimum_validation_gap": thresholds})
    paths = (POLICY_PATH, ROOT / "src/modeldoctor/diagnostics/network_policy.py", Path(__file__), ROOT / "research/results/network_v1/freeze.json",
             ROOT / "research/results/network_v1/reserved.json", *(ARCHIVES / f"{name}.zip" for name in DATASETS))
    save(OUTPUT / "freeze.json", {"checksums": {path.relative_to(ROOT).as_posix(): sha(path) for path in paths},
                                 "calibration": supports,
                                 "rule": "Require >=85% precision, six correct suggestions and two groups in both prior development and the exploratory reserve."})
    print({"thresholds": thresholds, "calibration": supports}, flush=True)


def verify_policy():
    verify_freeze()
    for name, digest in load("freeze")["checksums"].items():
        if sha(ROOT / name) != digest:
            raise ValueError(f"Frozen file changed: {name}")


def collect():
    verify_policy()
    if (OUTPUT / "reserved.json").exists():
        raise FileExistsError("Preserve the frozen reserved measurements.")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    rows = []
    for dataset in DATASETS:
        x, y, digest = reserved_data(dataset)
        for kind in ("residual", "convolution"):
            for seed in SEEDS:
                data = partitions(x, y, seed)
                config = {"kind": kind, "width": 19 + seed % 9, "depth": 3, "epochs": 9 + seed % 3,
                          "batch_size": 24 + seed % 3 * 8, "learning_rate": .014, "dropout": .1,
                          "weight_decay": .004, "zero_init": False, "step": True, "loss": "cross_entropy"}
                reference, ref_probe, context, ref_score = trajectory(data, config, seed)
                for change, category, override in interventions(config, seed):
                    target, probe, target_context, score = trajectory(data, {**config, **override}, seed if override else seed + 1000)
                    gap = ref_score - score
                    label = "no_injected_fault" if category in LABELS and gap < .05 else category
                    rows.append({**target, "trusted_reference": reference, "probe": probe, "reference_probe": ref_probe,
                                 "model_context": target_context, "reference_context": context,
                                 "source_group": f"{dataset}/{kind}", "source_sha256": digest, "diagnosis": label,
                                 "intervention_category": category, "intervention": change,
                                 "example_id": f"{dataset}_{KINDS[kind]}_{seed}_{change}", "reference_assessment": ref_score,
                                 "target_assessment": score, "input_sha256": input_hash(target),
                                 "reference_sha256": input_hash(reference)})
            print(f"Measured {dataset}/{kind}", flush=True)
    confirm_disjoint(earlier("train"), earlier("development"), earlier("reserved"), rows)
    path = OUTPUT / "reserved.json"
    with path.open("x", encoding="utf-8") as file:
        json.dump(rows, file, allow_nan=False, separators=(",", ":"))
        file.write("\n")
    print(dict(Counter(row["diagnosis"] for row in rows)), flush=True)


def evaluate(use_llama=False):
    verify_policy()
    rows = load("reserved")
    confirm_disjoint(earlier("train"), earlier("development"), earlier("reserved"), rows)
    original = compare(rows, llama_predictions(rows) if use_llama else None)["predictions"]
    model, step = ValidatedNetworkModel(), StepDiagnosticModel()
    predictions = []
    for row, score in zip(rows, original, strict=True):
        suggestion = model.predict(*args_for(row))
        category = suggestion[0] if suggestion else None
        update = step.predict(row["probe"], row["reference_probe"])
        baseline = score["baseline"]
        predictions.append({**score, "exploratory": score["combined"], "network": category,
                            "combined": update or category or baseline})
    result = {"metrics": metrics(predictions, ("baseline", "exploratory", "network", "combined")),
              "predictions": predictions, "freeze_sha256": sha(OUTPUT / "freeze.json"),
              "reserved_sha256": sha(OUTPUT / "reserved.json")}
    save(OUTPUT / ("hybrid_scores.json" if use_llama else "reserved_scores.json"), result)
    print(json.dumps(result["metrics"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "collect", "reserved", "hybrid"))
    phase = parser.parse_args().phase
    if phase == "freeze":
        freeze()
    elif phase == "collect":
        collect()
    else:
        evaluate(use_llama=phase == "hybrid")
