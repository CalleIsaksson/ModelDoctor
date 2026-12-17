"""Collect matched update telemetry on separate model and dataset families."""

import argparse
import json
from collections import Counter
from zipfile import ZipFile

import numpy as np
import torch

from research.experiments.paired_evidence_benchmark import ROOT, KINDS, ReservedNet, partitions, sha, source_data
from src.modeldoctor.telemetry.fault_data import input_hash, log_to_input
from research.experiments.generate_aligned_telemetry_50 import SmallNet, measured, objective, probe_gradients
from sdk.modeldoctor_client.step_probe import StepProbe
from src.modeldoctor.diagnostics.step_diagnostics import summarize_probe


OUTPUT = ROOT / "research/results/step_probe_v1"
ARCHIVES = ROOT / "data/step_probe_holdout_v1"
FAMILIES = {"train": ("banknote", "ionosphere", "spambase"),
            "development": ("seeds", "glass"), "reserved": ("letters", "gamma")}
SEEDS = {"train": (15, 58, 102), "development": (29, 68, 109), "reserved": (33, 75, 141)}


def open_reserved(name):
    path = ARCHIVES / f"{name}.zip"
    member = {"letters": "letter-recognition.data", "gamma": "magic04.data"}[name]
    with ZipFile(path) as archive:
        rows = [line.split(",") for line in archive.read(member).decode("ascii").splitlines() if line.strip()]
    position = 0 if name == "letters" else -1
    labels = sorted({row[position] for row in rows})
    x = np.asarray([row[1:] if position == 0 else row[:-1] for row in rows], dtype=np.float32)
    y = np.asarray([labels.index(row[position]) for row in rows], dtype=np.int64)
    expected = {"letters": (20000, 16, 26), "gamma": (19020, 10, 2)}
    if (*x.shape, len(labels)) != expected[name] or not np.isfinite(x).all():
        raise ValueError(f"Unexpected source data for {name}.")
    return x, y, sha(path)


def treatments(seed):
    return {
        "repeat": ("no_injected_fault", {}),
        "planned_accumulation": ("no_injected_fault", {"accumulate": 3}),
        "narrower": ("layer_fault", {"width": 2 + seed % 4}),
        "loss_l1": ("loss_fault", {"loss": "l1_logits"}),
        "missing_backward": ("optimization_fault", {"backward": False}),
        "missing_step": ("optimization_fault", {"step_interval": 0}),
        "occasional_step": ("optimization_fault", {"step_interval": 3}),
        "zero_init": ("weight_fault", {"initialization": "zeros"}),
        "constant_init": ("weight_fault", {"initialization": "constant"}),
        "dropout": ("regularization_fault", {"dropout": .85}),
    }


def trajectory(data, config, seed):
    torch.manual_seed(seed)
    (tx, ty), (vx, vy), (ax, ay) = data
    constructor = SmallNet if config["kind"] in ("dense", "recurrent") else ReservedNet
    model = constructor(tx.shape[1], int(ty.max()) + 1, config)
    if config["initialization"] == "constant":
        with torch.no_grad():
            for param in model.parameters():
                param.fill_(.015 + .001 * (seed % 5))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    probe = StepProbe(model)
    log = []
    previous = None
    expected_steps = 0
    for epoch in range(config["epochs"]):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        batches = torch.randperm(len(tx), generator=torch.Generator().manual_seed(seed * 1000 + epoch)).split(config["batch_size"])
        total_loss, correct = 0., 0
        for index, ids in enumerate(batches, 1):
            logits = model(tx[ids])
            loss = objective(logits, ty[ids], config)
            if config["backward"]:
                (loss / config["accumulate"]).backward()
            if index % config["accumulate"] == 0 or index == len(batches):
                expected_steps += 1
                with probe.measure():
                    if config["step_interval"] and expected_steps % config["step_interval"] == 0:
                        optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            total_loss += float(loss.detach()) * len(ids)
            correct += int((logits.argmax(dim=1) == ty[ids]).sum())
        model.eval()
        with torch.no_grad():
            validation = model(vx)
            scores = {"train_loss": total_loss / len(tx), "train_acc": correct / len(tx),
                      "val_loss": float(objective(validation, vy, config)),
                      "val_acc": float((validation.argmax(dim=1) == vy).float().mean())}
        gradients = probe_gradients(model, tx, ty, config, seed * 1000 + epoch)
        signals, previous = measured(model, optimizer, tx, ty, config, scores, previous, [gradients])
        log.append({"epoch": epoch, **scores, **signals, **probe.end_epoch()})
    with torch.no_grad():
        correct = model(ax).argmax(dim=1) == ay
        assessment = float(torch.stack([correct[ay == group].float().mean() for group in ay.unique()]).mean())
    return log_to_input(log, KINDS[config["kind"]]), summarize_probe(log), assessment


def collect(split):
    out = OUTPUT / f"{split}.json"
    if out.exists():
        raise FileExistsError(out)
    if split == "reserved":
        frozen = json.loads((OUTPUT / "freeze.json").read_text(encoding="utf-8"))
        if any(sha(ROOT / path) != digest for path, digest in frozen["checksums"].items()):
            raise ValueError("The experiment changed before opening the reserved data.")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    rows = []
    for name in FAMILIES[split]:
        x, y, source_sha = open_reserved(name) if split == "reserved" else source_data(name)
        kinds = ("residual", "convolution") if split == "reserved" else ("dense", "recurrent")
        for kind in kinds:
            for seed in SEEDS[split]:
                data = partitions(x, y, seed)
                config = {"kind": kind, "width": 15 + seed % 15, "epochs": 8 + seed % 4,
                          "learning_rate": .012 + .004 * (seed % 4), "batch_size": 24 + seed % 3 * 8,
                          "hidden_activation": "relu", "loss": "cross_entropy", "initialization": "default",
                          "dropout": .08 + .04 * (seed % 3), "accumulate": 1, "backward": True, "step_interval": 1}
                reference, ref_probe, ref_score = trajectory(data, config, seed)
                for change, (label, override) in treatments(seed).items():
                    target, probe, score = trajectory(data, {**config, **override}, seed if override else seed + 1000)
                    target_hash = input_hash(target)
                    if probe is None or ref_probe is None:
                        raise ValueError("A measured run lost its update telemetry.")
                    rows.append({**target, "trusted_reference": reference, "probe": probe, "reference_probe": ref_probe,
                                 "source_group": f"{name}/{kind}", "source_sha256": source_sha, "diagnosis": label,
                                 "example_id": f"{name}_{kind}_{seed}_{change}", "intervention": change,
                                 "reference_assessment": ref_score, "target_assessment": score,
                                 "input_sha256": target_hash, "reference_sha256": input_hash(reference)})
            print(f"Measured {split} {name}/{kind}", flush=True)
    OUTPUT.mkdir(exist_ok=True)
    with out.open("x", encoding="utf-8") as file:
        json.dump(rows, file, allow_nan=False, separators=(",", ":"))
    print(split, len(rows), dict(Counter(row["diagnosis"] for row in rows)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=FAMILIES)
    collect(parser.parse_args().split)
