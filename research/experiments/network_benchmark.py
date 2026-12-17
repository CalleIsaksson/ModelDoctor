"""Measure model-capacity and regularization changes with matched controls."""

import argparse
import csv
import json
from collections import Counter
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn

from research.experiments.paired_evidence_benchmark import ROOT, partitions, sha, source_data
from src.modeldoctor.telemetry.fault_data import input_hash, log_to_input
from research.experiments.generate_aligned_telemetry_50 import measured, objective, probe_gradients
from sdk.modeldoctor_client.model_context import model_context
from sdk.modeldoctor_client.step_probe import StepProbe
from src.modeldoctor.diagnostics.step_diagnostics import summarize_probe


OUTPUT = ROOT / "research/results/network_v1"
ARCHIVES = ROOT / "data/network_holdout_v1"
FAMILIES = {"train": ("banknote", "ionosphere", "spambase"), "development": ("seeds", "glass", "balance"),
            "reserved": ("car", "pendigits")}
SEEDS = {"train": (31, 57, 91, 157), "development": (28, 74, 103), "reserved": (37, 89, 107, 151)}
KINDS = {"dense": "FNN", "recurrent": "RNN", "residual": "FNN", "convolution": "CNN"}


def reserved_data(name):
    path = ARCHIVES / f"{name}.zip"
    member = "car.data" if name == "car" else "pendigits.tra"
    with ZipFile(path) as archive:
        rows = [[value.strip() for value in row] for row in csv.reader(archive.read(member).decode("ascii").splitlines()) if row]
    labels = sorted({row[-1] for row in rows})
    y = np.asarray([labels.index(row[-1]) for row in rows], dtype=np.int64)
    if name == "car":
        columns = np.asarray(rows)[:, :-1]
        x = np.concatenate([(column[:, None] == np.unique(column)) for column in columns.T], axis=1).astype(np.float32)
    else:
        x = np.asarray([row[:-1] for row in rows], dtype=np.float32)
    if (*x.shape, len(labels)) != {"car": (1728, 21, 4), "pendigits": (7494, 16, 10)}[name]:
        raise ValueError(f"Unexpected data dimensions for {name}.")
    return x, y, sha(path)


class BenchNet(nn.Module):
    def __init__(self, features, classes, config):
        super().__init__()
        self.kind = config["kind"]
        width = config["width"]
        if self.kind == "convolution":
            self.input = nn.Conv1d(1, width, 3, padding=1)
            self.hidden = nn.ModuleList(nn.Conv1d(width, width, 3, padding=1) for _ in range(config["depth"]))
            outputs = width * features
        else:
            self.input = (nn.GRU(1, width, batch_first=True) if self.kind == "recurrent"
                          else nn.Linear(features, width))
            self.hidden = nn.ModuleList(nn.Linear(width, width) for _ in range(config["depth"]))
            outputs = width
        self.dropout = nn.Dropout(config["dropout"])
        self.output = nn.Linear(outputs, classes)
        if config["zero_init"]:
            with torch.no_grad():
                for param in self.parameters():
                    param.zero_()

    def forward(self, x):
        if self.kind == "convolution":
            hidden = self.input(x.unsqueeze(1)).relu()
        elif self.kind == "recurrent":
            sequence, _ = self.input(x.unsqueeze(-1))
            hidden = sequence[:, -1]
        else:
            hidden = self.input(x).relu()
        for layer in self.hidden:
            projection = layer(hidden)
            hidden = (projection + hidden if self.kind == "residual" else projection).relu()
        logits = self.output(self.dropout(hidden.flatten(1)))
        self.observed = [("relu", hidden.detach()), ("linear", logits.detach())]
        return logits


def trajectory(data, config, seed):
    torch.manual_seed(seed)
    (tx, ty), (vx, vy), (ax, ay) = data
    model = BenchNet(tx.shape[1], int(ty.max()) + 1, config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    context = model_context(model, optimizer)
    step_probe = StepProbe(model)
    log, previous = [], None
    for epoch in range(config["epochs"]):
        model.train()
        order = torch.randperm(len(tx), generator=torch.Generator().manual_seed(seed * 1000 + epoch))
        total_loss, correct = 0., 0
        for ids in order.split(config["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            logits = model(tx[ids])
            loss = objective(logits, ty[ids], config)
            loss.backward()
            with step_probe.measure():
                if config["step"]:
                    optimizer.step()
            total_loss += float(loss.detach()) * len(ids)
            correct += int((logits.argmax(dim=1) == ty[ids]).sum())
        model.eval()
        with torch.no_grad():
            outputs = model(vx)
            scores = {"train_loss": total_loss / len(tx), "train_acc": correct / len(tx),
                      "val_loss": float(objective(outputs, vy, config)),
                      "val_acc": float((outputs.argmax(dim=1) == vy).float().mean())}
        gradients = probe_gradients(model, tx, ty, config, seed * 1000 + epoch)
        telemetry, previous = measured(model, optimizer, tx, ty, config, scores, previous, [gradients])
        log.append({"epoch": epoch, **scores, **telemetry, **step_probe.end_epoch()})
    with torch.no_grad():
        hits = model(ax).argmax(dim=1) == ay
        assessment = float(torch.stack([hits[ay == group].float().mean() for group in ay.unique()]).mean())
    return log_to_input(log, KINDS[config["kind"]]), summarize_probe(log), context, assessment


def interventions(config, seed):
    return (
        ("repeat", "no_injected_fault", {}),
        ("narrow", "layer_fault", {"width": 2 + seed % 3}),
        ("wider", "layer_fault", {"width": config["width"] + 8}),
        ("shallower", "layer_fault", {"depth": 0}),
        ("deep", "layer_fault", {"depth": 6}),
        ("moderate_dropout", "regularization_fault", {"dropout": .24}),
        ("strong_dropout", "regularization_fault", {"dropout": .84}),
        ("moderate_decay", "regularization_fault", {"weight_decay": .075}),
        ("strong_decay", "regularization_fault", {"weight_decay": 5.}),
        ("wrong_loss", "loss_fault", {"loss": "l1_logits"}),
        ("skip_update", "optimization_fault", {"step": False}),
        ("zero_weights", "weight_fault", {"zero_init": True}),
    )


def collect(split):
    out = OUTPUT / f"{split}.json"
    if out.exists():
        raise FileExistsError(out)
    if split == "reserved":
        from research.experiments.fit_network_diagnostics import verify_freeze

        verify_freeze()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    rows = []
    kinds = ("residual", "convolution") if split == "reserved" else ("dense", "recurrent")
    for name in FAMILIES[split]:
        x, y, digest = reserved_data(name) if split == "reserved" else source_data(name)
        for kind in kinds:
            for seed in SEEDS[split]:
                data = partitions(x, y, seed)
                config = {"kind": kind, "width": 18 + seed % 13, "depth": 2, "epochs": 9 + seed % 3,
                          "batch_size": 24 + seed % 3 * 8, "learning_rate": .016, "dropout": .08,
                          "weight_decay": .004, "zero_init": False, "step": True, "loss": "cross_entropy"}
                reference, ref_probe, context, ref_score = trajectory(data, config, seed)
                for change, category, override in interventions(config, seed):
                    target, probe, target_context, score = trajectory(data, {**config, **override}, seed if override else seed + 1000)
                    gap = ref_score - score
                    label = "no_injected_fault" if category in ("layer_fault", "regularization_fault") and gap < .05 else category
                    rows.append({**target, "trusted_reference": reference, "probe": probe, "reference_probe": ref_probe,
                                 "model_context": target_context, "reference_context": context,
                                 "source_group": f"{name}/{kind}", "source_sha256": digest, "diagnosis": label,
                                 "intervention_category": category, "intervention": change,
                                 "example_id": f"{name}_{kind}_{seed}_{change}", "reference_assessment": ref_score,
                                 "target_assessment": score, "input_sha256": input_hash(target),
                                 "reference_sha256": input_hash(reference)})
            print(f"Measured {split} {name}/{kind}", flush=True)
    OUTPUT.mkdir(exist_ok=True)
    with out.open("x", encoding="utf-8") as file:
        json.dump(rows, file, allow_nan=False, separators=(",", ":"))
        file.write("\n")
    print(split, len(rows), dict(Counter(row["diagnosis"] for row in rows)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=FAMILIES)
    collect(parser.parse_args().split)
