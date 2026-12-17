"""Collect matched, measured runs for the paired Llama experiment."""

import argparse
import hashlib
import json
from collections import Counter
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn

from research.experiments.reversal_data import ROOT, partitions, source_data
from src.modeldoctor.telemetry.fault_data import input_hash, log_to_input
from research.experiments.generate_aligned_telemetry_50 import SmallNet, measured, objective, probe_gradients


OUTPUT = ROOT / "research/results/paired_evidence_v1"
ARCHIVES = ROOT / "data/reversal_paired_telemetry_v1"
FAMILIES = {"train": ("banknote", "ionosphere", "spambase"), "development": ("seeds", "glass"),
            "reserved": ("vehicles", "segmentation")}
SEEDS = {"train": (24, 49, 88, 123, 177), "development": (31, 64, 101, 154),
         "reserved": (27, 73, 112, 169)}
KINDS = {"dense": "FNN", "recurrent": "RNN", "residual": "FNN", "convolution": "CNN"}


class ReservedNet(nn.Module):
    def __init__(self, features, classes, config):
        super().__init__()
        width = config["width"]
        self.convolution = config["kind"] == "convolution"
        if self.convolution:
            self.input = nn.Conv1d(1, width, kernel_size=3, padding=1)
            self.hidden = nn.Conv1d(width, width, kernel_size=3, padding=1)
        else:
            self.input = nn.Linear(features, width)
            self.hidden = nn.Linear(width, width)
        self.dropout = nn.Dropout(config["dropout"])
        self.output = nn.Linear(width, classes)
        if config["initialization"] == "zeros":
            with torch.no_grad():
                for param in self.parameters():
                    param.zero_()

    def forward(self, inputs):
        projected = self.input(inputs.unsqueeze(1) if self.convolution else inputs).relu()
        hidden = (self.hidden(projected) + projected).relu()
        pooled = hidden.mean(2) if self.convolution else hidden
        logits = self.output(self.dropout(pooled))
        self.observed = [("relu", hidden.detach()), ("linear", logits.detach())]
        return logits


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reserved_data(name):
    archive = ARCHIVES / (name + ".zip")
    with ZipFile(archive) as source:
        members = ["segment.dat"] if name == "segmentation" else [f"xa{letter}.dat" for letter in "abcdefghi"]
        records = [line.split() for file in members for line in source.read(file).decode("ascii").splitlines()
                   if line.strip()]
    label_column = -1
    if name == "segmentation":
        class_ids = set(map(str, range(1, 8)))
        (label_column,) = [index for index in (0, -1) if {row[index] for row in records} == class_ids]
    features = np.asarray([row[1:] if label_column == 0 else row[:-1] for row in records], dtype=np.float32)
    labels = sorted({row[label_column] for row in records})
    classes = np.asarray([labels.index(row[label_column]) for row in records], dtype=np.int64)
    expected_shape = {"segmentation": (2310, 19, 7), "vehicles": (846, 18, 4)}
    if (*features.shape, len(labels)) != expected_shape[name] or not np.isfinite(features).all():
        raise ValueError(f"Unexpected source data shape for {name}: {features.shape}, {len(labels)} classes.")
    return features, classes, sha(archive)


def treatments(seed):
    return {
        "repeat": ("no_injected_fault", {}),
        "narrower": ("layer_fault", {"width": 2 + seed % 4}),
        "wider": ("layer_fault", {"width": 38 + seed % 15}),
        "loss_l1": ("loss_fault", {"loss": "l1_logits"}),
        "skip_updates": ("optimization_fault", {"update_interval": 0}),
        "intermittent_updates": ("optimization_fault", {"update_interval": 3 + seed % 3}),
        "initialize_zero": ("weight_fault", {"initialization": "zeros"}),
        "greater_dropout": ("regularization_fault", {"dropout": .48 + (seed % 5) * .06}),
        "high_dropout": ("regularization_fault", {"dropout": .88}),
    }


def trajectory(data, config, seed):
    torch.manual_seed(seed)
    (tx, ty), (vx, vy), (ax, ay) = data
    constructor = SmallNet if config["kind"] in ("dense", "recurrent") else ReservedNet
    model = constructor(tx.shape[1], int(ty.max()) + 1, config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    history = []
    previous = None
    interval = config["update_interval"]
    for epoch in range(config["epochs"]):
        model.train()
        order = torch.randperm(len(tx), generator=torch.Generator().manual_seed(seed * 1000 + epoch))
        loss_sum, correct = 0., 0
        for batch, ids in enumerate(order.split(config["batch_size"]), 1):
            optimizer.zero_grad(set_to_none=True)
            logits = model(tx[ids])
            loss = objective(logits, ty[ids], config)
            loss.backward()
            if interval and batch % interval == 0:
                optimizer.step()
            loss_sum += float(loss.detach()) * len(ids)
            correct += int((logits.argmax(dim=1) == ty[ids]).sum())
        model.eval()
        with torch.no_grad():
            output = model(vx)
            metrics = {"train_loss": loss_sum / len(tx), "train_acc": correct / len(tx),
                       "val_loss": float(objective(output, vy, config)),
                       "val_acc": float((output.argmax(dim=1) == vy).float().mean())}
        grads = probe_gradients(model, tx, ty, config, seed * 1000 + epoch)
        signals, previous = measured(model, optimizer, tx, ty, config, metrics, previous, [grads])
        history.append({"epoch": epoch, **metrics, **signals})
    with torch.no_grad():
        hits = model(ax).argmax(dim=1) == ay
        balanced = float(torch.stack([hits[ay == group].float().mean() for group in ay.unique()]).mean())
    return log_to_input(history, KINDS[config["kind"]]), balanced


def collect(split):
    output = OUTPUT / f"{split}.json"
    if output.exists():
        raise FileExistsError(output)
    if split == "reserved":
        freeze = json.loads((OUTPUT / "freeze.json").read_text(encoding="utf-8"))
        if any(sha(ROOT / path) != checksum for path, checksum in freeze["checksums"].items()):
            raise ValueError("The frozen experiment changed before reserved collection.")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    records = []
    for name in FAMILIES[split]:
        x, y, source_sha = reserved_data(name) if split == "reserved" else source_data(name)
        kinds = ("residual", "convolution") if split == "reserved" else ("dense", "recurrent")
        for kind in kinds:
            for seed in SEEDS[split]:
                data = partitions(x, y, seed)
                config = {"kind": kind, "width": 14 + seed % 18, "epochs": 9 + seed % 5,
                          "learning_rate": .012 + .004 * (seed % 4), "batch_size": 16 + (seed % 3) * 8,
                          "hidden_activation": "relu", "loss": "cross_entropy", "update_interval": 1,
                          "initialization": "default", "dropout": .05 + .05 * (seed % 4)}
                reference, reference_score = trajectory(data, config, seed)
                for change, (label, override) in treatments(seed).items():
                    target, score = trajectory(data, {**config, **override}, seed if override else seed + 1000)
                    if input_hash(target) == input_hash(reference):
                        raise ValueError("Target and reference have identical observations.")
                    records.append({**target, "trusted_reference": reference, "diagnosis": label,
                                    "source_group": f"{name}/{kind}", "source_sha256": source_sha,
                                    "input_sha256": input_hash(target), "reference_sha256": input_hash(reference),
                                    "example_id": f"{name}_{kind}_{seed}_{change}", "split": split,
                                    "reference_assessment": reference_score, "target_assessment": score})
            print(f"Collected {split} {name}/{kind}", flush=True)
    OUTPUT.mkdir(exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        json.dump(records, file, separators=(",", ":"), allow_nan=False)
    print(f"{split}: {len(records)} runs, {dict(Counter(row['diagnosis'] for row in records))}", flush=True)


def load_records(split):
    records = json.loads((OUTPUT / f"{split}.json").read_text(encoding="utf-8"))
    ids = {row["example_id"] for row in records}
    families = {row["source_group"].split("/", 1)[0] for row in records}
    if len(ids) != len(records) or families != set(FAMILIES[split]):
        raise ValueError(f"Invalid measured programs in {split}.")
    for row in records:
        reference = row["trusted_reference"]
        if (row["split"] != split or input_hash(row) != row["input_sha256"]
                or input_hash(reference) != row["reference_sha256"]
                or reference["architecture"] != row["architecture"]
                or row["reference_sha256"] == row["input_sha256"]):
            raise ValueError(f"Invalid observed pair {row['example_id']}.")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=FAMILIES)
    collect(parser.parse_args().split)
