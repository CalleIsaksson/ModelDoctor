"""Fit the comparison models, freeze them, and score reserved programs once."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

import numpy as np

from research.experiments.train_hybrid import MODEL, REPORT, ROOT, binary_counts, fit, llama_scores, make_pairs, checked_data, sha
from src.modeldoctor.inference.hybrid_inference import (HybridModel, LLAMA_LABELS, comparison_text, head_probabilities,
                              intervention_features, llama_embeddings, decide)
from src.modeldoctor.telemetry.fault_data import FAULT_LABELS


INPUTS = ROOT / "research/results/hybrid_reversal_v1"
BASE_ADAPTER = ROOT / "models/modeldoctor_overnight_v5"
CONFIDENCE = (.5, .6, .7, .8, .9, .95)


def read(part):
    return json.loads((INPUTS / f"{part}_pairs.json").read_text(encoding="utf-8"))


def context(row):
    return row["target"], row["reference"], row["target_config"], row["reference_config"]


def dataset(row):
    return row["group"].split("/")[0]


def write(filename, value):
    filename.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fit_head(embeddings, labels):
    import torch
    from torch.nn import functional as F
    mean = embeddings.mean(0)
    scale = embeddings.std(0).clamp_min(.1)
    x = (embeddings - mean) / scale
    layer = torch.nn.Linear(x.size(1), len(LLAMA_LABELS))
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.zero_()
    optimizer = torch.optim.LBFGS(layer.parameters(), max_iter=80, line_search_fn="strong_wolfe")
    class_weight = labels.bincount(minlength=len(LLAMA_LABELS)).float().reciprocal()

    def step():
        optimizer.zero_grad()
        loss = F.cross_entropy(layer(x), labels, weight=class_weight) + .3 * layer.weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(step)
    return {"mean": mean, "scale": scale, "weights": layer.weight.detach(), "bias": layer.bias.detach()}


def select_threshold(scores, correct, candidates, min_correct=5):
    for value in candidates:
        accepted = scores >= value
        hits = (accepted & correct).sum()
        if hits >= min_correct and hits / accepted.sum() >= .8:
            return value
    return None


def fit_and_freeze(version=1):
    import torch
    from src.modeldoctor.inference.fault_classifier import load_saved_classifier
    from safetensors.torch import save_file
    policy_path = MODEL / "policy.json"
    if (REPORT / "freeze.json").exists():
        raise FileExistsError("Preserve the frozen experiment")
    torch.set_num_threads(2)
    train, development = read("train"), read("development")
    if {dataset(row) for row in train} & {dataset(row) for row in development}:
        raise ValueError("Dataset crossing development boundary")
    policy = json.loads(policy_path.read_text())
    # The telemetry-only model did not transfer to development.
    policy["hyper_min_score"] = None
    hyper_train = [row for row in train if intervention_features(*context(row)) is not None]
    hyper_dev = [row for row in development if intervention_features(*context(row)) is not None]
    x = np.asarray([intervention_features(*context(row)) for row in hyper_train])
    y = np.asarray([row["harmful_hyperparameter"] for row in hyper_train])
    groups = np.asarray([dataset(row) for row in hyper_train])
    fold_scores = np.empty(len(y))
    for name in np.unique(groups):
        held = groups == name
        fold_scores[held] = fit(x[~held], y[~held], 3).predict_proba(x[held])[:, 1]
    cat = fit(x, y, 3)
    dev_x = np.asarray([intervention_features(*context(row)) for row in hyper_dev])
    dev_y = np.asarray([row["harmful_hyperparameter"] for row in hyper_dev])
    cat_scores = cat.predict_proba(dev_x)[:, 1]
    hyper_limit = select_threshold(fold_scores, y, CONFIDENCE, min_correct=10)
    details = {}
    if hyper_limit is not None:
        details = binary_counts(cat_scores, dev_y, np.asarray([row["group"] for row in hyper_dev]), hyper_limit)
        path = MODEL / "intervention.cbm"
        cat.save_model(str(path))
        policy["intervention"] = {"sha256": sha(path), "min_score": hyper_limit}
    llama_train = [row for row in train if row["category"] in LLAMA_LABELS]
    llama_dev = [row for row in development if row["category"] in LLAMA_LABELS]
    model, tokenizer, _ = load_saved_classifier(BASE_ADAPTER)
    train_embeddings = llama_embeddings(model, tokenizer, [comparison_text(*context(row), version=version) for row in llama_train])
    head = fit_head(train_embeddings, torch.tensor([LLAMA_LABELS.index(r["category"]) for r in llama_train]))
    dev_embeddings = llama_embeddings(model, tokenizer, [comparison_text(*context(row), version=version) for row in llama_dev])
    scores, choices = head_probabilities(dev_embeddings, head).max(1)
    correct = np.asarray([LLAMA_LABELS[int(i)] == row["category"] for i, row in zip(choices, llama_dev)])
    llama_limit = select_threshold(scores.numpy(), correct, CONFIDENCE)
    if llama_limit is not None:
        path = MODEL / "comparison_head.safetensors"
        save_file({key: value.contiguous() for key, value in head.items()}, str(path))
        policy["comparison_head"] = {"sha256": sha(path), "min_score": llama_limit, "input_version": version}
    write(policy_path, policy)
    validation, _ = make_pairs(checked_data("validation"))
    groups = [row["source_group"] for row in validation]
    probs = llama_scores(validation)
    selective = []
    for row, prediction in zip(validation, probs):
        label, _ = decide(0., prediction, policy)
        selective.append({"expected": row["diagnosis"], "prediction": label, "group": row["source_group"]})
    files = [p for p in MODEL.iterdir() if p.is_file()]
    files += [Path(__file__), ROOT / "research/experiments/reversal_data.py", ROOT / "src/modeldoctor/inference/hybrid_inference.py",
              INPUTS / "train_pairs.json", INPUTS / "development_pairs.json",
              BASE_ADAPTER / "adapter_model.safetensors", BASE_ADAPTER / "tokenizer.json"]
    write(REPORT / "freeze.json", {"checksums": {p.relative_to(ROOT).as_posix(): sha(p) for p in files},
          "reserved_datasets": ["glass", "balance"] if version == 1 else ["wifi", "wine_red"],
          "catboost_seeds_development": details,
          "llama_seeds_development": {"correct": int(correct.sum()), "examples": len(correct), "threshold": llama_limit},
          "telemetry_only_policy_development": summarize(selective)})
    print("Frozen policy:", policy, "Seeds CatBoost:", details, "Seeds Llama:", int(correct.sum()), len(correct), flush=True)


def summarize(rows):
    answers = [row for row in rows if row["prediction"] is not None]
    correct = sum(row["expected"] == row["prediction"] for row in answers)
    return {"examples": len(rows), "suggestions": len(answers), "correct": correct,
            "precision": correct / len(answers) if answers else None,
            "coverage": len(answers) / len(rows) if rows else None,
            "per_expected": {str(label): {"examples": count,
                                           "correct": sum(row["expected"] == label and row["prediction"] == label
                                                          for row in answers)}
                             for label, count in Counter(row["expected"] for row in rows).items()}}


def evaluate(version=1):
    from research.experiments.reversal_data import collection
    from src.modeldoctor.inference.fault_classifier import predict_classifier_rows
    import torch
    torch.set_num_threads(2)
    freeze = json.loads((REPORT / "freeze.json").read_text())
    if any(sha(ROOT / name) != digest for name, digest in freeze["checksums"].items()):
        raise ValueError("Frozen experiment has changed")
    part = "test" if version == 1 else "test_v2"
    if (REPORT / "reserved_programs.json").exists() or (INPUTS / "logs" / part).exists():
        raise FileExistsError("Reserved evaluation already opened")
    model = HybridModel(MODEL, BASE_ADAPTER)
    rows = collection(part, INPUTS)
    predictions = []
    original = predict_classifier_rows(model.model, model.tokenizer, [row["target"] for row in rows],
                                       model.settings["max_length"], batch_size=4)
    for row, previous in zip(rows, original, strict=True):
        expected = row["category"]
        if expected == "hyperparameter_fault" and not row["harmful_hyperparameter"]:
            expected = None
        label, source = model.predict(*context(row))
        baseline_scores = dict(zip(FAULT_LABELS, previous["probabilities"], strict=True))
        baseline_label = max(LLAMA_LABELS, key=baseline_scores.__getitem__)
        predictions.append({"id": row["id"], "group": row["group"], "expected": expected, "prediction": label,
                            "original_llama": baseline_label, "source": source, "treatment": row["treatment"],
                            "reference_assessment": row["reference_assessment"], "target_assessment": row["target_assessment"],
                            "restored_assessment": row["restored_assessment"]})
    others = [row for row in predictions if row["expected"] in LLAMA_LABELS]
    report = {"scope": "Controlled interventions with matched references and recorded settings. Independent dataset families for this experiment, shared generator. No claim about real-world incidents.",
              "hybrid": summarize(predictions), "llama_categories": summarize(others),
              "original_llama_categories": summarize([{**row, "prediction": row["original_llama"]} for row in others]),
              "hyperparameter": summarize([row for row in predictions if row["treatment"] in {
                  "slow_learning", "fast_learning", "modest_learning_change", "small_batch", "large_batch", "few_epochs"}]),
              "by_program": {name: summarize([r for r in predictions if r["group"] == name])
                             for name in sorted({r["group"] for r in predictions})},
              "predictions": predictions}
    write(REPORT / "reserved_programs.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "predictions"}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "test"))
    parser.add_argument("--revision", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if args.revision == 2:
        previous = MODEL
        MODEL = previous.with_name("modeldoctor_hybrid_v2")
        REPORT = REPORT.with_name("hybrid_v2")
        if args.stage == "freeze":
            MODEL.mkdir(exist_ok=False)
            REPORT.mkdir(exist_ok=False)
            shutil.copyfile(previous / "hyperparameter.cbm", MODEL / "hyperparameter.cbm")
            policy = json.loads((previous / "policy.json").read_text())
            policy.pop("intervention", None)
            policy.pop("comparison_head", None)
            write(MODEL / "policy.json", policy)
    (fit_and_freeze if args.stage == "freeze" else evaluate)(args.revision)
