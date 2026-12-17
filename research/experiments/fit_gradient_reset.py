"""Fit on measured training programs and score frozen, separate program families."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch.nn.functional import cross_entropy

from src.modeldoctor.telemetry.analysis_features import enable_local_analysis_dependencies
from research.experiments.audit_incidents import digest, save
from research.experiments.paired_evidence_benchmark import KINDS, ReservedNet, partitions, source_data
from research.experiments.replay_mnist_zero_grad import DATA_HASH, SEEDS, SOURCE, load_mnist, replay
from research.experiments.step_probe_benchmark import open_reserved
from research.experiments.generate_aligned_telemetry_50 import SmallNet
from src.modeldoctor.diagnostics.gradient_reset_diagnostics import GradientResetModel, reset_features
from src.modeldoctor.storage.run_store import RunStore
from sdk.modeldoctor_client import COLUMNS, csv_text
from sdk.modeldoctor_client.gradient_reset_probe import GradientResetProbe, RESET_COLUMNS
from sdk.modeldoctor_client.step_probe import PROBE_COLUMNS, StepProbe
from src.modeldoctor.api.web_service import ModelDoctorService


PROGRAMS = {
    "train": (("banknote", "dense"), ("ionosphere", "recurrent"), ("spambase", "dense")),
    "development": (("seeds", "recurrent"), ("glass", "dense")),
    "heldout": (("letters", "residual"), ("gamma", "convolution")),
}
SPLIT_SEEDS = {"train": (11, 48, 101), "development": (23, 57, 91), "heldout": (17, 74, 135)}
CASES = (
    ("reset_to_none", 1, 1, True),
    ("reset_in_place", 1, 1, False),
    ("planned_accumulation", 3, 1, False),
    ("missing_reset", 1, 0, True),
    ("intermittent_reset", 1, 3, True),
    ("missing_reset_with_accumulation", 3, 0, True),
)


def train_trace(data, kind, seed, accumulate, reset_every, to_none):
    (tx, ty), (vx, vy), _ = data
    classes = int(ty.max()) + 1
    tx, ty = tx[:432], ty[:432]
    vx, vy = vx[:432], vy[:432]
    torch.manual_seed(seed)
    config = {"kind": kind, "width": 24, "initialization": "default",
              "hidden_activation": "relu", "dropout": .1}
    constructor = SmallNet if kind in ("dense", "recurrent") else ReservedNet
    model = constructor(tx.shape[1], classes, config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.015)
    updates, resets = StepProbe(model), GradientResetProbe(model)
    log = []
    window = 0
    for epoch in range(5):
        model.train()
        batches = torch.randperm(len(tx)).split(24)
        accumulated_loss = 0.
        hits = 0
        for index, ids in enumerate(batches):
            if index % accumulate == 0:
                if reset_every and window % reset_every == 0:
                    optimizer.zero_grad(set_to_none=to_none)
                resets.observe_start()
                window += 1
            scores = model(tx[ids])
            loss = cross_entropy(scores, ty[ids])
            (loss / accumulate).backward()
            if (index + 1) % accumulate == 0 or index + 1 == len(batches):
                with updates.measure():
                    optimizer.step()
            accumulated_loss += loss.item() * len(ids)
            hits += int((scores.argmax(1) == ty[ids]).sum())
        model.eval()
        with torch.no_grad():
            val = model(vx)
            log.append({"epoch": epoch, "train_loss": accumulated_loss / len(tx), "train_acc": hits / len(tx),
                        "val_loss": cross_entropy(val, vy).item(), "val_acc": (val.argmax(1) == vy).float().mean().item(),
                        "adjusted_lr": .015, **updates.end_epoch(), **resets.end_epoch()})
    return log


def collect_programs(split):
    cases = []
    for name, kind in PROGRAMS[split]:
        dataset = open_reserved if split == "heldout" else source_data
        x, y, source_sha = dataset(name)
        for seed in SPLIT_SEEDS[split]:
            data = partitions(x, y, seed)
            references = {n: train_trace(data, kind, seed, n, 1, True) for n in (1, 3)}
            for label, accumulation, reset_every, to_none in CASES:
                original_seed = seed if reset_every != 1 else seed + 1000
                target = train_trace(data, kind, original_seed, accumulation, reset_every, to_none)
                cases.append({"program": name, "architecture": KINDS[kind], "data_sha256": source_sha,
                              "seed": seed, "case": label, "expected": reset_every != 1,
                              "target": target, "reference": references[accumulation]})
        print(f"Measured {split} {name}/{kind}", flush=True)
    return cases


def fit(destination, model_path):
    enable_local_analysis_dependencies()
    from sklearn.linear_model import LogisticRegression

    train, development = (collect_programs(split) for split in ("train", "development"))
    if {case["data_sha256"] for case in train} & {case["data_sha256"] for case in development}:
        raise ValueError("Calibration data overlap")
    train_rates = [reset_features(case["target"], case["reference"]) for case in train]
    development_rates = [reset_features(case["target"], case["reference"]) for case in development]
    if any(reference != 0 for _, reference in train_rates + development_rates):
        raise ValueError("A known-good reference had gradient carry-over.")
    learner = LogisticRegression(random_state=129, max_iter=500).fit(
        [[target] for target, _ in train_rates], [case["expected"] for case in train]
    )
    probabilities = learner.predict_proba([[target] for target, _ in development_rates])[:, 1]
    eligible = [
        cutoff for cutoff in (.50, .55, .60, .65, .70, .75, .80, .85, .90, .95)
        if all(bool(prob >= cutoff) == case["expected"]
               for prob, case in zip(probabilities, development, strict=True))
    ]
    if not eligible:
        raise ValueError("The classifier did not separate the development controls.")
    save(model_path, {"version": 1, "weight": float(learner.coef_[0, 0]),
                      "bias": float(learner.intercept_[0]), "threshold": max(eligible)})
    save(destination / "training.json", {
        "torch": torch.__version__, "training_cases": len(train), "development_cases": len(development),
        "programs": PROGRAMS, "seeds": SPLIT_SEEDS,
        "training_data_sha256": sorted({row["data_sha256"] for row in train}),
        "development_data_sha256": sorted({row["data_sha256"] for row in development}),
        "threshold": max(eligible), "model_sha256": digest(model_path),
        "recipe_sha256": digest(Path(__file__)),
    })


def capture_mnist(mnist_path, destination):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_mnist(mnist_path, device)
    cases = []
    for seed in SEEDS:
        repaired = replay(data, seed, True, include_log=True, measure_resets=True)
        original = replay(data, seed, False, include_log=True, measure_resets=True)
        cases.append({"seed": seed, "original": original, "repaired": repaired})
        print(f"Replayed MNIST seed {seed} on {device}", flush=True)
    save(destination / "mnist.json", cases)


def mnist_pairs(destination):
    rows = json.loads((destination / "mnist.json").read_text(encoding="utf-8"))
    for index, row in enumerate(rows):
        original, repaired = row["original"], row["repaired"]
        if repaired["assessment_accuracy"] - original["assessment_accuracy"] < .05:
            raise ValueError("MNIST repair did not reproduce.")
        control = rows[(index + 1) % len(rows)]["repaired"]
        for name, target in (("reported_missing_reset", original), ("repaired_control", control)):
            yield {"program": "mnist", "architecture": "CNN", "data_sha256": DATA_HASH, "seed": row["seed"],
                   "case": name, "expected": target is original, "target": target["log"], "reference": repaired["log"],
                   "assessment_delta": repaired["assessment_accuracy"] - target["assessment_accuracy"]}


def score_service(service, case, index):
    columns = (*COLUMNS, *PROBE_COLUMNS, *RESET_COLUMNS)
    for role in ("target", "reference"):
        log = case[role]
        text = csv_text([{key: row.get(key, "") for key in columns} for row in log], columns)
        service.ingest({"csv": text, "run_id": f"{role}-{index}", "project": "gradient-reset",
                        "dataset": case["program"], "architecture": case["architecture"], "status": "completed",
                        "metric_name": "accuracy"})
    ref, target = f"reference-{index}", f"target-{index}"
    with patch.object(service, "_diagnose_gradient_reset", return_value=None):
        before = service.analyze_paired(ref, target, True)
    after = service.analyze_paired(ref, target, True)
    return before["category"], after["category"], after.get("source")


def evaluate(destination, model_path):
    trained = json.loads((destination / "training.json").read_text(encoding="utf-8"))
    if digest(model_path) != trained["model_sha256"] or digest(Path(__file__)) != trained["recipe_sha256"]:
        raise ValueError("Frozen experiment changed before evaluation.")
    heldout = collect_programs("heldout")
    if {row["data_sha256"] for row in heldout} & set(trained["training_data_sha256"] + trained["development_data_sha256"]):
        raise ValueError("Evaluation data overlap")
    model = GradientResetModel(model_path)
    results = {}
    with TemporaryDirectory() as work:
        service = ModelDoctorService(cpu_telemetry=True, run_store=RunStore(Path(work) / "runs.db"))
        with patch("src.modeldoctor.diagnostics.gradient_reset_diagnostics.MODEL_PATH", model_path):
            for group, cases in (("heldout", heldout), ("mnist", list(mnist_pairs(destination)))):
                rows = []
                for case in cases:
                    a, b = reset_features(case["target"], case["reference"])
                    before, after, source = score_service(service, case, sum(len(v) for v in results.values()) + len(rows))
                    rows.append({**{k: v for k, v in case.items() if k not in ("target", "reference")},
                                 "target_fraction": a, "reference_fraction": b, "baseline": before, "candidate": after,
                                 "source": source, "specialist": bool(model.predict(a, b)), "simple_rule": b == 0 and a >= .5})
                results[group] = rows
                print(group, [(key, sum(row[key] for row in rows if row["expected"]),
                               sum(row[key] for row in rows if not row["expected"]))
                              for key in ("specialist", "simple_rule")], flush=True)
    save(destination / "evaluation.json", {"training_sha256": digest(destination / "training.json"),
                                           "incident_source": SOURCE, "results": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "capture-mnist", "evaluate"))
    parser.add_argument("--out", type=Path, default=Path("runs/gradient_reset_v1"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--mnist", type=Path, default=Path("data/real_training_inputs_v1/mnist.npz"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if args.phase == "capture-mnist":
        capture_mnist(args.mnist, args.out)
    else:
        {"fit": fit, "evaluate": evaluate}[args.phase](args.out, args.model)
