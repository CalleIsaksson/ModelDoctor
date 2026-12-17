"""Measure model-capacity and regularization changes with new severity levels."""

import argparse
import csv
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from research.experiments.audit_incidents import digest, save
from research.experiments.collect_diagnosis_v2 import new_program
from research.experiments.network_benchmark import trajectory
from research.experiments.reversal_data import partitions, source_data
from src.modeldoctor.telemetry.fault_data import input_hash


WORK = Path("runs/diagnosis_v3")
PROGRAMS = {
    "train": ("banknote", "ionosphere", "spambase", "htru", "raisin", "steel"),
    "development": ("seeds", "glass", "balance", "wifi", "wine_red"),
    "heldout": ("transfusion", "climate", "occupancy"),
}
KINDS = {"train": ("residual", "recurrent"), "development": ("dense", "convolution"),
         "heldout": ("residual", "convolution")}
SEEDS = {"train": (89, 226, 309), "development": (67, 194, 258), "heldout": (38, 73, 132, 245, 318)}
ARCHIVES = {
    "transfusion": (176, "blood+transfusion+service+center", "transfusion.data", (748, 4)),
    "climate": (252, "climate+model+simulation+crashes", "pop_failures.dat", (540, 18)),
    "occupancy": (357, "occupancy+detection", "datatraining.txt", (8143, 5)),
}


def original_data(name, archives):
    if name in ("htru", "raisin", "steel"):
        return new_program(name, archives)
    if name not in ARCHIVES:
        return source_data(name)
    _, _, member, shape = ARCHIVES[name]
    path = archives / f"diagnosis_v3_{name}.zip"
    with ZipFile(path) as archive:
        contents = archive.read(member).decode("utf-8-sig")
    if name == "climate":
        rows = [line.split()[2:] for line in contents.splitlines()[1:] if line.strip()]
    else:
        reader = csv.reader(io.StringIO(contents))
        next(reader)
        # Occupancy includes an index and timestamp before the five measured features.
        rows = [row[-(shape[1] + 1):] for row in reader if row]
    values = np.asarray(rows, dtype=np.float32)
    x, y = values[:, :-1], values[:, -1]
    if x.shape != shape or set(y) != {0, 1} or not np.isfinite(x).all():
        raise ValueError(f"Unexpected {name} data dimensions or labels: {x.shape}")
    return x, y.astype(np.int64), digest(path)


def reference_config(kind, seed):
    return {"kind": kind, "width": 15 + seed % 15, "depth": 2 + seed % 2, "epochs": 9 + seed % 4,
            "batch_size": 24 + 8 * (seed % 3), "learning_rate": .012 + .004 * (seed % 3),
            "dropout": .06 + .05 * (seed % 3), "weight_decay": .002 + .002 * (seed % 3),
            "zero_init": False, "step": True, "loss": "cross_entropy"}


def changes(config):
    return (
        ("repeat", "no_injected_fault", {}),
        ("bottleneck", "layer_fault", {"width": 1}),
        ("quarter_width", "layer_fault", {"width": config["width"] // 4}),
        ("double_width", "layer_fault", {"width": config["width"] * 2}),
        ("one_layer", "layer_fault", {"depth": 0}),
        ("many_layers", "layer_fault", {"depth": 7}),
        ("no_dropout", "regularization_fault", {"dropout": 0.}),
        ("more_dropout", "regularization_fault", {"dropout": .48}),
        ("extreme_dropout", "regularization_fault", {"dropout": .93}),
        ("more_decay", "regularization_fault", {"weight_decay": .35}),
        ("extreme_decay", "regularization_fault", {"weight_decay": 8.}),
        ("wrong_loss", "loss_fault", {"loss": "l1_logits"}),
        ("skip_update", "optimization_fault", {"step": False}),
        ("zero_weights", "weight_fault", {"zero_init": True}),
    )


def collect(phase, out, archives):
    path = out / f"{phase}.json"
    if path.exists():
        raise FileExistsError(path)
    if phase == "heldout" and not (out / "freeze.json").is_file():
        raise ValueError("Freeze the models before creating the final test.")
    rows = []
    for name in PROGRAMS[phase]:
        x, y, sha = original_data(name, archives)
        for kind in KINDS[phase]:
            for seed in SEEDS[phase]:
                config = reference_config(kind, seed)
                data = partitions(x, y, seed)
                reference, ref_probe, context, ref_score = trajectory(data, config, seed)
                for change, category, override in changes(config):
                    target, probe, target_context, score = trajectory(data, {**config, **override},
                                                                      seed if override else seed + 1000)
                    label = ("no_injected_fault" if category in ("layer_fault", "regularization_fault")
                             and ref_score - score < .05 else category)
                    rows.append({**target, "trusted_reference": reference, "probe": probe, "reference_probe": ref_probe,
                                 "model_context": target_context, "reference_context": context,
                                 "source_group": f"{name}/{kind}", "source_sha256": sha,
                                 "diagnosis": label, "intervention_category": category, "intervention": change,
                                 "example_id": f"{name}_{kind}_{seed}_{change}", "reference_assessment": ref_score,
                                 "target_assessment": score, "input_sha256": input_hash(target),
                                 "reference_sha256": input_hash(reference)})
            print(f"Measured {phase} {name}/{kind}", flush=True)
    save(path, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phases", nargs="+", choices=PROGRAMS)
    parser.add_argument("--out", type=Path, default=WORK)
    parser.add_argument("--archives", type=Path, default=Path("runs"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    for phase in args.phases:
        collect(phase, args.out, args.archives)
