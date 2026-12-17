"""Collect a fresh program-grouped benchmark for the paired diagnosis model."""

import argparse
import csv
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from research.experiments.audit_incidents import digest, save
from research.experiments.network_benchmark import KINDS, interventions, trajectory
from research.experiments.reversal_data import partitions, source_data
from src.modeldoctor.telemetry.fault_data import input_hash


WORK = Path("runs/diagnosis_v2")
PROGRAMS = {
    "development": ("seeds", "glass", "balance", "wifi", "wine_red"),
    "heldout": ("htru", "raisin", "steel"),
}
KINDS_BY_PHASE = {"development": ("dense", "recurrent"), "heldout": ("residual", "convolution")}
SEEDS = {"development": (43, 82, 147), "heldout": (51, 96, 153, 217)}
ARCHIVES = {
    "htru": ("https://archive.ics.uci.edu/static/public/372/htru2.zip", (17898, 8, 2)),
    "raisin": ("https://archive.ics.uci.edu/static/public/850/raisin.zip", (900, 7, 2)),
    "steel": ("https://archive.ics.uci.edu/static/public/198/steel+plates+faults.zip", (1941, 27, 7)),
}


def new_program(name, archive_dir):
    path = archive_dir / f"diagnosis_v2_{name}.zip"
    with ZipFile(path) as archive:
        if name == "steel":
            contents = archive.read("Faults.NNA").decode("ascii").splitlines()
            values = np.asarray([line.split() for line in contents if line.strip()], dtype=np.float32)
            x, flags = values[:, :-7], values[:, -7:]
            if not np.all(flags.sum(1) == 1) or not np.isin(flags, (0, 1)).all():
                raise ValueError("Invalid Steel Plates labels.")
            y = flags.argmax(1)
        else:
            if name == "raisin":
                with ZipFile(io.BytesIO(archive.read("Raisin_Dataset.zip"))) as inner:
                    contents = inner.read("Raisin_Dataset/Raisin_Dataset.arff").decode("utf-8-sig")
                contents = contents.partition("@data")[2]
            else:
                contents = archive.read("HTRU_2.csv").decode("ascii")
            rows = list(csv.reader(line for line in contents.splitlines() if line.strip()))
            labels = sorted({row[-1].strip() for row in rows})
            x = np.asarray([row[:-1] for row in rows], dtype=np.float32)
            y = np.asarray([labels.index(row[-1].strip()) for row in rows], dtype=np.int64)
    if (*x.shape, len(set(y))) != ARCHIVES[name][1] or not np.isfinite(x).all():
        raise ValueError(f"Unexpected data for {name}.")
    return x, y, digest(path)


def collect(phase, work, archive_dir):
    path = work / f"{phase}.json"
    if path.exists():
        raise FileExistsError(path)
    if phase == "heldout" and not (work / "freeze.json").is_file():
        raise ValueError("Fit and freeze all candidate models before collecting the final benchmark.")
    rows = []
    for name in PROGRAMS[phase]:
        x, y, source_digest = new_program(name, archive_dir) if phase == "heldout" else source_data(name)
        for kind in KINDS_BY_PHASE[phase]:
            for seed in SEEDS[phase]:
                data = partitions(x, y, seed)
                config = {"kind": kind, "width": 18 + seed % 13, "depth": 2, "epochs": 9 + seed % 3,
                          "batch_size": 24 + seed % 3 * 8, "learning_rate": .016, "dropout": .08,
                          "weight_decay": .004, "zero_init": False, "step": True, "loss": "cross_entropy"}
                reference, ref_probe, context, ref_score = trajectory(data, config, seed)
                for change, category, override in interventions(config, seed):
                    target, probe, target_context, score = trajectory(data, {**config, **override},
                                                                      seed if override else seed + 1000)
                    gap = ref_score - score
                    label = ("no_injected_fault" if category in ("layer_fault", "regularization_fault") and gap < .05
                             else category)
                    rows.append({**target, "trusted_reference": reference, "probe": probe, "reference_probe": ref_probe,
                                 "model_context": target_context, "reference_context": context,
                                 "source_group": f"{name}/{kind}", "source_sha256": source_digest,
                                 "diagnosis": label, "intervention_category": category, "intervention": change,
                                 "example_id": f"{name}_{kind}_{seed}_{change}", "reference_assessment": ref_score,
                                 "target_assessment": score, "input_sha256": input_hash(target),
                                 "reference_sha256": input_hash(reference)})
            print(f"Measured {phase} {name}/{kind}", flush=True)
    save(path, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PROGRAMS)
    parser.add_argument("--out", type=Path, default=WORK)
    parser.add_argument("--archives", type=Path, default=Path("runs"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    collect(args.phase, args.out, args.archives)
