"""Replay the missing backward call reported on the PyTorch Forums."""

import argparse
import json

import torch
from torch import nn
from torch.nn import functional as F

from research.experiments.evaluate_paired_evidence import BASELINE, predict
from research.experiments.paired_evidence_benchmark import ROOT, sha
from research.experiments.paired_replay_inputs import evidence_messages
from src.modeldoctor.inference.fault_classifier import load_saved_classifier
from src.modeldoctor.telemetry.fault_data import DYNAMIC_FEATURES, input_hash, log_to_input


OUTPUT = ROOT / "research/results/real_missing_backward_v1"
SOURCE = "https://discuss.pytorch.org/t/parametres-not-updating-after-optimizer-step/152630"
SEEDS = (7, 42, 113)


def design(x):
    features = x ** torch.arange(4)
    coefficients = torch.tensor([.9, .6, -.2, .3])
    return features, features @ coefficients


def regression_metrics(prediction, target):
    return {"loss": float(F.mse_loss(prediction, target)),
            "acc": float(1 - ((prediction - target).abs() / target.abs()).mean())}


def trajectory(seed, repaired, *, measure_steps=False):
    torch.manual_seed(seed)
    train_x, train_y = design(torch.rand(120, 1) * 2)
    val_x, val_y = design(torch.linspace(.01, 1.99, 60).reshape(-1, 1))
    model = nn.Linear(4, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=.1)
    probe = None
    if measure_steps:
        from sdk.modeldoctor_client.step_probe import StepProbe

        probe = StepProbe(model)
    earlier = None
    updated = 0
    trace = []
    for epoch in range(800):
        train = model(train_x).flatten()
        loss = F.mse_loss(train, train_y)
        if repaired:
            loss.backward()
        before = torch.cat([p.detach().flatten() for p in model.parameters()])
        gradients = [p.grad.detach() for p in model.parameters() if p.grad is not None]
        if probe is None:
            optimizer.step()
        else:
            with probe.measure():
                optimizer.step()
        optimizer.zero_grad()
        after = torch.cat([p.detach().flatten() for p in model.parameters()])
        updated += int(not torch.equal(before, after))
        summary = (float(after.mean()), float(after.std(unbiased=False)))
        observed = {**dict.fromkeys(DYNAMIC_FEATURES, ""), "epoch": epoch, "adjusted_lr": .1,
                    "cons_mean_weight_count": int(earlier is None or summary[0] == earlier[0]),
                    "cons_std_weight_count": int(earlier is None or summary[1] == earlier[1]),
                    "nan_weight_count": int(torch.isnan(after).sum()), "large_weight_count": int((after.abs() > 10).sum())}
        if gradients:
            vector = torch.cat([grad.flatten() for grad in gradients])
            observed.update(mean_gradient=float(torch.stack([grad.norm() for grad in gradients]).mean()),
                            mean_grad=float(vector.mean()), std_grad=float(vector.std(unbiased=False)),
                            nan_gradients_count=int(torch.isnan(vector).sum()),
                            gradient_vanish=int(float(vector.abs().mean()) < 1e-4))
        with torch.no_grad():
            for name, x, y in (("train", train_x, train_y), ("val", val_x, val_y)):
                observed.update({f"{name}_{key}": value for key, value in regression_metrics(model(x).flatten(), y).items()})
        if probe is not None:
            observed.update(probe.end_epoch())
        trace.append(observed)
        earlier = summary
    result = {"observed": log_to_input(trace, "FNN"), "last_validation_mse": trace[-1]["val_loss"],
              "epochs_with_updates": updated}
    if probe is not None:
        from src.modeldoctor.diagnostics.step_diagnostics import summarize_probe

        result["probe"] = summarize_probe(trace)
    return result


def save(path, report):
    with path.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)


def collect():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    OUTPUT.mkdir(exist_ok=True)
    cases = []
    for seed in SEEDS:
        original, repaired = trajectory(seed, False), trajectory(seed, True)
        if (original["epochs_with_updates"] != 0 or repaired["epochs_with_updates"] < 100
                or repaired["last_validation_mse"] >= .05 * original["last_validation_mse"]):
            raise ValueError(f"The reported failure was not reproduced at seed {seed}.")
        cases.append({"seed": seed, "original": original, "repaired": repaired})
        print(f"Seed {seed}. Validation MSE {original['last_validation_mse']:.6g} to "
              f"{repaired['last_validation_mse']:.6g}", flush=True)
    save(OUTPUT / "replay.json", {"source": SOURCE, "category": "optimization_fault", "cases": cases,
         "scope": "Independent replays of one reported missing backward call. Same polynomial task, inputs, linear layer, optimizer, loss and epoch count as the report. Added a validation grid, regression 1-MAPE, weight updates and gradient logging."})


def score(candidate, use_readout=False):
    replay = OUTPUT / "replay.json"
    data = json.loads(replay.read_text(encoding="utf-8"))
    rows = [{**case["original"]["observed"], "trusted_reference": case["repaired"]["observed"],
             "example_id": str(case["seed"]), "source_group": "pytorch_forum_polyfit",
             "diagnosis": data["category"]} for case in data["cases"]]
    if any(input_hash(row) == input_hash(row["trusted_reference"]) for row in rows):
        raise ValueError("A repaired run shares its observations with the failure.")
    results = {}
    for name in (BASELINE, candidate):
        path = ROOT / "models" / name
        model, tokenizer, settings = load_saved_classifier(path)
        answers = predict(model, tokenizer, settings, rows, evidence_messages)
        results[name] = {"sha256": sha(path / "adapter_model.safetensors"), "predictions": answers}
        print(name, [row["predicted_diagnosis"] for row in answers], flush=True)
        del model, tokenizer
        torch.cuda.empty_cache()
    if use_readout:
        from research.experiments.fit_paired_evidence_head import check_readout, readout_paths
        report, _ = readout_paths(candidate)
        selection = json.loads(report.read_text(encoding="utf-8"))
        threshold = selection["variants"][selection["selected"]]["selective"]["threshold"]
        measured = check_readout(candidate, rows, threshold)
        results["continued_readout"] = measured
        print("continued_readout", [row["predicted_diagnosis"] for row in measured["predictions"]], flush=True)
    save(OUTPUT / f"{candidate}_predictions.json", {"replay_sha256": sha(replay), "models": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate")
    parser.add_argument("--readout", action="store_true", help="Also score the selected experimental classification head.")
    args = parser.parse_args()
    if args.candidate is None:
        collect()
    elif args.candidate.isascii() and args.candidate.replace("_", "").isalnum():
        score(args.candidate, args.readout)
    else:
        parser.error("Use a model directory name with letters, digits or underscores.")
