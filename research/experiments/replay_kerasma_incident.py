"""Reproduce the architecture change from the original Kerasma revisions."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.modeldoctor.telemetry.fault_data import CURVES, DYNAMIC_FEATURES, log_to_input


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data/external_candidates/kerasma/files"
OUTPUT = ROOT / "research/results/real_kerasma_v1"
BEFORE = "2a2a46f46559a03855c22f55971ca1d3ed51430c"
AFTER = "9b3e2c7110a6060c5bfdcde55474044b5e003911"
WIDTHS = {"before": (12, 8, 16, 24, 8), "after": (12, 24, 120, 36, 12)}
SEEDS = (7, 42, 113)
DATA_HASH = "06f5b7c2cd7bca686fda4f92eab5f61e7ff6426a9acefa2e3dda04fc54293cf5"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split(records, seed):
    rng = np.random.default_rng(seed)
    training, validation = [], []
    for label in (0, 1):
        ids = rng.permutation(np.flatnonzero(records[:, -1] == label))
        end = round(.2 * len(ids))
        validation.extend(ids[:end])
        training.extend(ids[end:])
    tx, vx = (torch.from_numpy(records[ids]) for ids in (training, validation))
    return (tx[:, :-1], tx[:, -1]), (vx[:, :-1], vx[:, -1])


def train(data, widths, seed):
    torch.manual_seed(seed)
    (tx, ty), (vx, vy) = data
    layers = []
    for size_in, size_out in zip((8, *widths), (*widths, 1)):
        layer = nn.Linear(size_in, size_out)
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
        layers.extend((layer, nn.ReLU()))
    model = nn.Sequential(*layers[:-1])
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    order = torch.Generator().manual_seed(seed + 1)
    trace = []
    for epoch in range(150):
        for batch in torch.randperm(len(tx), generator=order).split(10):
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(tx[batch]).flatten(), ty[batch])
            loss.backward()
            optimizer.step()
        with torch.inference_mode():
            row = {"epoch": epoch}
            for phase, x, y in (("train", tx, ty), ("val", vx, vy)):
                logits = model(x).flatten()
                row[f"{phase}_loss"] = float(F.binary_cross_entropy_with_logits(logits, y))
                row[f"{phase}_acc"] = float(((logits >= 0) == y.bool()).float().mean())
        trace.append({**row, **dict.fromkeys(DYNAMIC_FEATURES, "")})
    return trace


def collect():
    before, after = (INPUT / f"original_{side}_pima.data" for side in ("before", "after"))
    if any(digest(path) != DATA_HASH for path in (before, after)):
        raise ValueError("Public dataset bytes differ between versions.")
    records = np.loadtxt(before, delimiter=",", dtype=np.float32)
    if records.shape != (768, 9) or not np.isfinite(records).all():
        raise ValueError("Unexpected dataset.")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    OUTPUT.mkdir(exist_ok=False)
    results = []
    for seed in SEEDS:
        data = split(records, seed)
        pairs = {}
        for side, widths in WIDTHS.items():
            curve = train(data, widths, seed)
            file = OUTPUT / f"{side}_{seed}.csv"
            with file.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=("epoch", *CURVES, *DYNAMIC_FEATURES))
                writer.writeheader()
                writer.writerows(curve)
            pairs[side] = {"path": file.name, "sha256": digest(file),
                           "last_10_val_accuracy": sum(r["val_acc"] for r in curve[-10:]) / 10}
        results.append({"seed": seed, **pairs})
        print(seed, {side: data["last_10_val_accuracy"] for side, data in pairs.items()}, flush=True)
    report = {"before": BEFORE, "after": AFTER, "data_sha256": DATA_HASH,
              "specification_sha256": {side: digest(INPUT / f"original_{side}.py") for side in WIDTHS},
              "cases": results,
              "scope": "Independent PyTorch reimplementation of original architecture revisions. Preserves layers, optimizer, loss, epochs and batch size. Adds a stratified validation split and uses PyTorch numerics. No historical logs or diagnostic labels used as features."}
    (OUTPUT / "replay.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def score(run_name, baseline_name=None, reference_curves=False, observed_differences=False, use_readout=False):
    from research.experiments.resume_llama import SOURCE
    from research.experiments.paired_replay_inputs import evidence_messages, messages
    from src.modeldoctor.inference.fault_classifier import load_saved_classifier, predict_classifier_rows
    from src.modeldoctor.telemetry.fault_data import FAULT_LABELS, read_log
    from src.modeldoctor.inference.hybrid_inference import LLAMA_LABELS
    run = ROOT / "models" / run_name
    if run.parent != ROOT / "models" or not (ROOT / "research/results" / run_name / "comparison.json").is_file():
        raise ValueError("Use a completed continuation run.")
    baseline = ROOT / "models" / baseline_name if baseline_name else SOURCE
    if baseline.parent != ROOT / "models":
        raise ValueError("Use a saved baseline model name.")
    report = json.loads((OUTPUT / "replay.json").read_text())
    traces, ids = [], []
    for case in report["cases"]:
        pair = {}
        for side in WIDTHS:
            file = OUTPUT / case[side]["path"]
            if digest(file) != case[side]["sha256"]:
                raise ValueError("Replay log was changed.")
            with file.open(encoding="utf-8", newline="") as stream:
                pair[side] = log_to_input(read_log(stream), "FNN")
        if reference_curves:
            traces.append({**pair["before"], "trusted_reference": pair["after"]})
            ids.append((case["seed"], "before"))
        else:
            traces.extend(pair.values())
            ids.extend((case["seed"], side) for side in pair)
    suffix = "evidence_predictions" if observed_differences else "paired_predictions" if reference_curves else "predictions"
    if use_readout:
        suffix = "evidence_readout_predictions"
    output = OUTPUT / f"{run_name}_{suffix}.json"
    context = ("Before and after curves from the same restart. The later revision is supplied as a reference, "
               "although its score only improved on one of the three seeds. No code change is shown."
               if reference_curves else "Single logs with no configuration, repair or internal telemetry supplied.")
    result = {"inputs": context, "observed_differences": observed_differences,
              "models": {}}
    for adapter in (baseline, run):
        model, tokenizer, settings = load_saved_classifier(adapter)
        predictions = predict_classifier_rows(model, tokenizer, traces, settings["max_length"], batch_size=3,
                                              message_builder=evidence_messages if observed_differences else messages)
        answers = [{"seed": seed, "side": side,
                    "top_6_guess": max(LLAMA_LABELS, key=lambda label: row["probabilities"][FAULT_LABELS.index(label)])}
                   for (seed, side), row in zip(ids, predictions, strict=True)]
        result["models"][adapter.name] = {"sha256": digest(adapter / "adapter_model.safetensors"), "answers": answers}
        del model, tokenizer
        torch.cuda.empty_cache()
    if use_readout:
        from research.experiments.fit_paired_evidence_head import check_readout, readout_paths
        report_path, _ = readout_paths(run_name)
        policy = json.loads(report_path.read_text(encoding="utf-8"))
        threshold = policy["variants"][policy["selected"]]["selective"]["threshold"]
        rows = [{**trace, "example_id": str(seed), "source_group": "kerasma", "diagnosis": "layer_fault"}
                for trace, (seed, _) in zip(traces, ids, strict=True)]
        result["models"]["continued_readout"] = check_readout(run_name, rows, threshold)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", help="Score an existing replay using the original and named continuation adapters.")
    parser.add_argument("--baseline", help="Use this saved adapter as the baseline for scoring.")
    parser.add_argument("--reference-curves", action="store_true", help="Compare before curves with later revision curves.")
    parser.add_argument("--observed-differences", action="store_true", help="Use the paired numerical input representation.")
    parser.add_argument("--readout", action="store_true", help="Also score the selected experimental classification head.")
    args = parser.parse_args()
    if args.observed_differences and not args.reference_curves:
        parser.error("Numerical differences require --reference-curves.")
    if args.readout and not args.observed_differences:
        parser.error("The classification head uses --observed-differences.")
    if args.score:
        score(args.score, args.baseline, args.reference_curves, args.observed_differences, args.readout)
    else:
        collect()
