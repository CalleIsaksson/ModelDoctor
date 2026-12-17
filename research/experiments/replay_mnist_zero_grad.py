"""Reproduce the reported MNIST training loop with and without clearing gradients."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.modeldoctor.inference.cpu_telemetry import CpuTelemetryModel
from src.modeldoctor.telemetry.fault_data import DYNAMIC_FEATURES, input_hash, log_to_input
from sdk.modeldoctor_client.gradient_reset_probe import GradientResetProbe
from sdk.modeldoctor_client.step_probe import StepProbe
from src.modeldoctor.diagnostics.step_diagnostics import StepDiagnosticModel, summarize_probe


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "research/results/real_training_v1/mnist_replay.json"
SOURCE = "https://stackoverflow.com/questions/60335387/pytorch-mnist-example-not-converge"
DATA_HASH = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
SEEDS = (7, 42, 113)


def load_mnist(path, device):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DATA_HASH:
        raise ValueError("Unexpected MNIST archive.")
    with np.load(path, allow_pickle=False) as data:
        x_train, y_train, x_test, y_test = (data[key] for key in ("x_train", "y_train", "x_test", "y_test"))
    if x_train.shape != (60000, 28, 28) or x_test.shape != (10000, 28, 28):
        raise ValueError("Unexpected MNIST image shape.")
    split = np.random.default_rng(202012).permutation(len(y_train))[:3600]
    train_ids, validation_ids = split[:3000], split[3000:]

    def tensors(x, y):
        images = torch.from_numpy(x).to(device=device, dtype=torch.float32).unsqueeze(1)
        return (images / 255 - .1307) / .3081, torch.from_numpy(y).to(device=device, dtype=torch.long)

    return (tensors(x_train[train_ids], y_train[train_ids]), tensors(x_train[validation_ids], y_train[validation_ids]),
            tensors(x_test[:2000], y_test[:2000]))


def replay(data, seed, clear_gradients, *, include_log=False, measure_resets=False):
    torch.manual_seed(seed)
    (tx, ty), (vx, vy), (ax, ay) = data
    model = nn.Sequential(nn.Conv2d(1, 32, 3), nn.ReLU(), nn.Conv2d(32, 64, 3), nn.MaxPool2d(2),
                          nn.Flatten(), nn.Linear(9216, 128), nn.ReLU(), nn.Linear(128, 10), nn.LogSoftmax(dim=1)).to(tx.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.01)
    step_probe = StepProbe(model)
    reset_probe = GradientResetProbe(model) if measure_resets else None
    history, previous = [], None
    for epoch in range(5):
        model.train()
        train_loss, train_hits = 0., 0
        for inputs, expected in zip(tx.split(30), ty.split(30), strict=True):
            if clear_gradients:
                optimizer.zero_grad(set_to_none=True)
            if reset_probe:
                reset_probe.observe_start()
            predicted = model(inputs)
            loss = F.cross_entropy(predicted, expected)
            loss.backward()
            with step_probe.measure():
                optimizer.step()
            train_hits += int((predicted.argmax(dim=1) == expected).sum())
            train_loss += float(loss.detach()) * len(expected)
        gradients = torch.cat([p.grad.detach().flatten() for p in model.parameters() if p.grad is not None])
        weights = torch.cat([p.detach().flatten() for p in model.parameters()])
        moments = (float(weights.mean()), float(weights.std(unbiased=False)))
        model.eval()
        with torch.inference_mode():
            outputs = torch.cat([model(x) for x in vx.split(128)])
            row = {**dict.fromkeys(DYNAMIC_FEATURES, ""), "epoch": epoch, "train_loss": train_loss / len(tx),
                   "train_acc": train_hits / len(tx), "val_loss": float(F.cross_entropy(outputs, vy)),
                   "val_acc": float((outputs.argmax(dim=1) == vy).float().mean()),
                   "adjusted_lr": .01, "mean_grad": float(gradients.mean()), "std_grad": float(gradients.std(unbiased=False)),
                   "nan_gradients_count": int(torch.isnan(gradients).sum()),
                   "gradient_vanish": int(float(gradients.abs().mean()) < 1e-4),
                   "cons_mean_weight_count": int(previous is None or moments[0] == previous[0]),
                   "cons_std_weight_count": int(previous is None or moments[1] == previous[1])}
        history.append({**row, **step_probe.end_epoch(), **(reset_probe.end_epoch() if reset_probe else {})})
        previous = moments
    with torch.inference_mode():
        hits = torch.cat([model(inputs).argmax(dim=1) for inputs in ax.split(128)]) == ay
    observed = log_to_input(history, "CNN")
    result = {"observed": observed, "step": summarize_probe(history),
              "logged_accuracy": history[-1]["val_acc"], "assessment_accuracy": float(hits.float().mean()),
              "input_sha256": input_hash(observed)}
    if include_log:
        result["log"] = history
    return result


def main(path, out):
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_mnist(path, device)
    step_model, cpu_model = StepDiagnosticModel(), CpuTelemetryModel()
    cases = []
    for seed in SEEDS:
        original, fixed = replay(data, seed, False), replay(data, seed, True)
        degraded = fixed["assessment_accuracy"] - original["assessment_accuracy"] >= .05
        cpu = cpu_model.predict(original["observed"], fixed["observed"])
        step = step_model.predict(original["step"], fixed["step"])
        cases.append({"seed": seed, "original": original, "fixed": fixed, "repair_improved_5pp": degraded,
                      "baseline_cpu": cpu, "step_probe": step, "combined_cpu": step or cpu})
        print(f"Seed {seed}. Assessment accuracy {original['assessment_accuracy']:.1%} to "
              f"{fixed['assessment_accuracy']:.1%}; CPU {step or cpu}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as file:
        json.dump({"source": SOURCE, "expected": "optimization_fault", "data_sha256": DATA_HASH,
                   "torch": torch.__version__, "device": device, "cases": cases,
                   "scope": "New telemetry from an isolated replay on actual MNIST images. Compared clearing gradients before each batch against leaving them accumulated."},
                  file, indent=2, allow_nan=False)
        file.write("\n")


def score_llama(replay_path, out):
    from research.experiments.fit_paired_evidence_head import check_readout

    replay_bytes = replay_path.read_bytes()
    report = json.loads(replay_bytes)
    if report["source"] != SOURCE or report["data_sha256"] != DATA_HASH:
        raise ValueError("This report belongs to a different replay.")
    rows = [{**case["original"]["observed"], "trusted_reference": case["fixed"]["observed"],
             "diagnosis": report["expected"], "example_id": str(case["seed"]), "source_group": "stackoverflow_60335387",
             "reference_assessment": case["fixed"]["assessment_accuracy"],
             "target_assessment": case["original"]["assessment_accuracy"]} for case in report["cases"]]
    freeze_path = ROOT / "research/results/paired_evidence_v1/freeze.json"
    policy = json.loads(freeze_path.read_text(encoding="utf-8"))
    result = check_readout(policy["candidate"], rows, policy["readout_category_thresholds"])
    with out.open("x", encoding="utf-8") as file:
        json.dump({"replay_sha256": hashlib.sha256(replay_bytes).hexdigest(),
                   "policy_sha256": hashlib.sha256(freeze_path.read_bytes()).hexdigest(),
                   "scope": "Offline Llama telemetry fallback on the available measured signals.",
                   "selective": result["selective"], "predictions": result["predictions"]}, file, indent=2, allow_nan=False)
        file.write("\n")
    print(result["selective"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mnist", type=Path)
    mode.add_argument("--llama", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    destination = args.out or (OUTPUT.with_name("mnist_llama.json") if args.llama else OUTPUT)
    if destination.exists():
        raise FileExistsError(destination)
    if args.llama:
        score_llama(OUTPUT, destination)
    else:
        main(args.mnist, destination)
