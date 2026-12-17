"""Collect matched interventions and restoration reruns on reserved programs."""

from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from src.modeldoctor.telemetry.fault_data import CURVES, DYNAMIC_FEATURES, input_hash, log_to_input
from research.experiments.generate_aligned_telemetry_50 import SmallNet, measured, objective, probe_gradients


ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    "banknote": ("banknote.csv", None), "ionosphere": ("ionosphere.csv", None),
    "spambase": ("spambase.csv", None), "seeds": ("seeds.txt", None),
    "glass": ("glass.zip", "glass.data"), "balance": ("balance.zip", "balance-scale.data"),
    "wifi": ("wifi.zip", "wifi_localization.txt"), "wine_red": ("wine_red.zip", "winequality-red.csv"),
}
SPLITS = {"train": ("banknote", "ionosphere", "spambase"), "development": ("seeds",),
          "test": ("glass", "balance"), "test_v2": ("wifi", "wine_red")}
TREATMENTS = {
    "unchanged": ("no_injected_fault", {}),
    "slow_learning": ("hyperparameter_fault", {"learning_rate": .0001}),
    "fast_learning": ("hyperparameter_fault", {"learning_rate": .3}),
    "modest_learning_change": ("hyperparameter_fault", {"learning_rate": .015}),
    "small_batch": ("hyperparameter_fault", {"batch_size": 8}),
    "large_batch": ("hyperparameter_fault", {"batch_size": 128}),
    "few_epochs": ("hyperparameter_fault", {"epochs": 4}),
    "wide_layer": ("layer_fault", {"width": 72}),
    "narrow_layer": ("layer_fault", {"width": 2}),
    "loss_change": ("loss_fault", {"loss": "l1_logits"}),
    "no_updates": ("optimization_fault", {"optimizer_step": False}),
    "zero_weights": ("weight_fault", {"initialization": "zeros"}),
    "high_dropout": ("regularization_fault", {"dropout": .85}),
}
SEEDS = (37, 73, 151)


def source_data(name):
    filename, member = SOURCES[name]
    path = ROOT / "data" / ("reversal_inputs_v1" if member else "uci_expanded_inputs_v1") / filename
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if member:
        with ZipFile(path) as archive:
            text = archive.read(member).decode("ascii")
    else:
        text = path.read_text(encoding="utf-8")
    if name in {"seeds", "wifi"}:
        rows = [line.split() for line in text.splitlines() if line.strip()]
    elif name == "wine_red":
        reader = csv.reader(io.StringIO(text), delimiter=";")
        next(reader)
        rows = list(reader)
    else:
        rows = list(csv.reader(io.StringIO(text)))
    rows = [row for row in rows if row]
    if name == "glass":
        rows = [row[1:] for row in rows]  # Drop sample ID.
    if name == "balance":
        rows = [row[1:] + row[:1] for row in rows]  # Class is first in the source.
    names = sorted({row[-1] for row in rows})
    x = np.asarray([row[:-1] for row in rows], dtype=np.float32)
    y = np.asarray([names.index(row[-1]) for row in rows])
    if not np.isfinite(x).all() or min(Counter(y).values()) < 6:
        raise ValueError("Invalid source data or class counts")
    return x, y, digest


def partitions(x, y, seed):
    rng = np.random.default_rng(seed)
    fit, logged, assessment = [], [], []
    for label in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == label))
        count = min(64, max(2, round(.2 * len(idx))))
        fit.extend(idx[2 * count:2 * count + 96])
        logged.extend(idx[:count])
        assessment.extend(idx[count:2 * count])
    fit, logged, assessment = map(rng.permutation, (fit, logged, assessment))
    mean, spread = x[fit].mean(0), x[fit].std(0)
    spread = np.where(spread > 1e-6, spread, 1)
    return [(torch.from_numpy((x[idx] - mean) / spread), torch.from_numpy(y[idx])) for idx in (fit, logged, assessment)]


def run(data, config, seed):
    torch.manual_seed(seed)
    (tx, ty), (vx, vy), (ax, ay) = data
    model = SmallNet(tx.shape[1], int(ty.max()) + 1, config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    history = []
    previous = None
    for epoch in range(config["epochs"]):
        model.train()
        order = torch.randperm(len(tx), generator=torch.Generator().manual_seed(seed * 1000 + epoch))
        loss_sum, correct = 0., 0
        for idx in order.split(config["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            logits = model(tx[idx])
            loss = objective(logits, ty[idx], config)
            loss_sum += loss.item() * len(idx)
            correct += int((logits.argmax(1) == ty[idx]).sum())
            loss.backward()
            if config["optimizer_step"]:
                optimizer.step()
        model.eval()
        with torch.no_grad():
            prediction = model(vx)
            metrics = {"train_loss": loss_sum / len(tx), "train_acc": correct / len(tx),
                       "val_loss": objective(prediction, vy, config).item(),
                       "val_acc": (prediction.argmax(1) == vy).float().mean().item()}
        grads = probe_gradients(model, tx, ty, config, seed * 1000 + epoch)
        signals, previous = measured(model, optimizer, tx, ty, config, metrics, previous, [grads])
        history.append({"epoch": epoch, **metrics, **signals})
    with torch.no_grad():
        hits = model(ax).argmax(1) == ay
        balanced = float(torch.stack([hits[ay == k].float().mean() for k in ay.unique()]).mean())
    return history, balanced


def collection(split, output):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    raw = output / "logs" / split
    raw.mkdir(parents=True)
    records = []
    for dataset in SPLITS[split]:
        x, y, source_hash = source_data(dataset)
        for kind, architecture in (("dense", "FNN"), ("recurrent", "RNN")):
            config = {"architecture": architecture, "kind": kind, "width": 24, "epochs": 12,
                      "learning_rate": .03, "batch_size": 32, "dropout": .1,
                      "hidden_activation": "relu", "loss": "cross_entropy",
                      "initialization": "default", "optimizer_step": True}
            for seed in SEEDS:
                data = partitions(x, y, seed)
                group = f"{dataset}/{kind}"
                ref_log, ref_score = run(data, config, seed)
                restored_log, restored_score = run(data, config, seed)
                if ref_log != restored_log or ref_score != restored_score:
                    raise ValueError("Restored configuration did not reproduce the matched baseline")
                reference = log_to_input(ref_log, architecture)
                for treatment, (category, edit) in TREATMENTS.items():
                    current = {**config, **edit}
                    # Use a distinct repeat as a negative; mutations and the
                    # restoration run use matched random seeds.
                    log, score = run(data, current, seed if edit else seed + 1)
                    observed = log_to_input(log, architecture)
                    key = f"{dataset}_{kind}_{seed}_{treatment}"
                    with (raw / f"{key}.csv").open("w", encoding="utf-8", newline="") as stream:
                        writer = csv.DictWriter(stream, fieldnames=("epoch", *CURVES, *DYNAMIC_FEATURES))
                        writer.writeheader()
                        writer.writerows(log)
                    harmful = (category == "hyperparameter_fault" and ref_score - score >= .05
                               and restored_score - score >= .05)
                    records.append({"id": key, "group": group, "dataset_sha256": source_hash, "seed": seed,
                                    "treatment": treatment, "category": category, "harmful_hyperparameter": harmful,
                                    "reference_assessment": ref_score, "target_assessment": score,
                                    "restored_assessment": restored_score, "reference_config": config,
                                    "target_config": current, "reference": reference,
                                    "target": {**observed, "input_sha256": input_hash(observed)}})
        print(f"Collected {split} runs for {dataset}", flush=True)
    (output / f"{split}_pairs.json").write_text(json.dumps(records, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    return records
