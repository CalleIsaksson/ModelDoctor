"""Replay the accepted learning rate fix for Stack Overflow question 51181393."""

import csv
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from src.modeldoctor.telemetry.fault_data import CURVES, DYNAMIC_FEATURES, log_to_input
from src.modeldoctor.inference.hybrid_inference import intervention_features, load_intervention_model


ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models/modeldoctor_hybrid_v2"
OUTPUT = ROOT / "research/results/real_learning_rate_v1"
FAULTY = {"learning_rate": .001, "epochs": 200, "batch_size": 32}
REPAIR = {**FAULTY, "learning_rate": .1}
SEEDS = (7, 42, 113)


def replay(config, seed):
    torch.manual_seed(seed)
    train = torch.linspace(1., 2., 100).view(-1, 1)
    # Evaluate on intermediate points in the original problem's range.
    validation = (train[:-1] + train[1:]) / 2
    model = nn.Linear(1, 1)
    nn.init.xavier_uniform_(model.weight)
    nn.init.zeros_(model.bias)
    optimizer = torch.optim.RMSprop(model.parameters(), lr=config["learning_rate"],
                                    alpha=.9, eps=1e-7)
    order = torch.Generator().manual_seed(seed + 100)
    log = []
    for epoch in range(config["epochs"]):
        for idx in torch.randperm(len(train), generator=order).split(config["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            F.mse_loss(model(train[idx]), 5 * train[idx]).backward()
            optimizer.step()
        with torch.inference_mode():
            row = {"epoch": epoch, **dict.fromkeys(DYNAMIC_FEATURES, "")}
            for name, x in (("train", train), ("val", validation)):
                y = 5 * x
                p = model(x)
                row[f"{name}_loss"] = float(F.mse_loss(p, y))
                row[f"{name}_acc"] = float(1 - ((p - y).abs() / y).mean())
        log.append(row)
    return log


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    policy_path = MODEL / "policy.json"
    policy = json.loads(policy_path.read_text())
    model = load_intervention_model(MODEL, policy)
    threshold = policy["intervention"]["min_score"]
    OUTPUT.mkdir(exist_ok=False)
    rows = []
    for seed in SEEDS:
        raw = {}
        for name, config in (("reported", FAULTY), ("accepted_fix", REPAIR)):
            raw[name] = replay(config, seed)
            with (OUTPUT / f"{name}_{seed}.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=("epoch", *CURVES, *DYNAMIC_FEATURES))
                writer.writeheader()
                writer.writerows(raw[name])
        target = log_to_input(raw["reported"], "FNN")
        reference = log_to_input(raw["accepted_fix"], "FNN")
        features = intervention_features(target, reference, FAULTY, REPAIR)
        if features is None:
            raise ValueError("The published configuration change is missing.")
        score = float(model.predict_proba([features], thread_count=1)[0, 1])
        rows.append({"seed": seed, "reported_final_val_mse": raw["reported"][-1]["val_loss"],
                     "repaired_final_val_mse": raw["accepted_fix"][-1]["val_loss"],
                     "score": score, "suggested_hyperparameter_fault": score >= threshold})
    result = {"source": "https://stackoverflow.com/questions/51181393",
              "independent_review": "https://doi.org/10.1007/s10664-025-10657-7",
              "policy_sha256": hashlib.sha256(policy_path.read_bytes()).hexdigest(),
              "catboost_sha256": policy["intervention"]["sha256"], "threshold": threshold,
              "target_config": FAULTY, "reference_config": REPAIR, "cases": rows,
              "scope": "Reimplementation of original reported program and accepted learning rate fix. Original synthetic regression data, new intermediate validation points, and PyTorch RMSprop. Uses 1-MAPE for both metric columns. Direct CatBoost route; no historical logs, predictor changes, or full app score."}
    (OUTPUT / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == "__main__":
    main()
