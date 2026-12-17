"""Evaluate paired Llama checkpoints, then open a separately frozen benchmark."""

import argparse
import gc
import json

import torch

from research.experiments.paired_evidence_benchmark import ARCHIVES, FAMILIES, OUTPUT, ROOT, load_records, sha
from research.experiments.paired_replay_inputs import evidence_messages, messages
from research.experiments.resume_llama import ACTIVE, curves_only
from src.modeldoctor.inference.fault_classifier import load_saved_classifier, predict_classifier_rows
from src.modeldoctor.telemetry.fault_data import FAULT_LABELS
from src.modeldoctor.inference.fault_metrics import classification_metrics


BASELINE = "llama_replay_matched_v1"
EARLIER_BASELINE = "llama_replay_v2"
THRESHOLDS = (.35, .45, .55, .65, .75, .85, .90, .95, .975)


def metrics(predictions):
    result = classification_metrics(predictions)
    result["by_program"] = {}
    for group in sorted({row["source_group"] for row in predictions}):
        summary = classification_metrics([row for row in predictions if row["source_group"] == group])
        result["by_program"][group] = {key: summary[key] for key in ("examples", "accuracy", "macro_f1")}
    return result


def selective(predictions, threshold):
    accepted = []
    for row in predictions:
        label = row["predicted_diagnosis"]
        limit = threshold.get(label) if isinstance(threshold, dict) else threshold
        if label != "no_injected_fault" and limit is not None and row["confidence"] >= limit:
            accepted.append(row)
    correct = [row for row in accepted if row["expected_diagnosis"] == row["predicted_diagnosis"]]
    return {"threshold": threshold, "suggestions": len(accepted), "correct": len(correct),
            "precision": len(correct) / len(accepted) if accepted else None,
            "coverage": len(accepted) / len(predictions),
            "correct_programs": len({row["source_group"] for row in correct})}


def cutoff(predictions):
    for threshold in THRESHOLDS:
        result = selective(predictions, threshold)
        if result["correct"] >= 12 and result["correct_programs"] >= 3 and result["precision"] >= .8:
            return threshold
    return None


def category_cutoffs(predictions):
    limits = {}
    for label in ACTIVE:
        if label == "no_injected_fault":
            continue
        category = [row for row in predictions if row["predicted_diagnosis"] == label]
        if not category:
            continue
        for threshold in THRESHOLDS:
            result = selective(category, threshold)
            if result["correct"] >= 6 and result["correct_programs"] >= 3 and result["precision"] >= .8:
                limits[label] = threshold
                break
    return limits


def predict(model, tokenizer, settings, rows, builder):
    predictions = predict_classifier_rows(model, tokenizer, rows, settings["max_length"], batch_size=4,
                                          message_builder=builder)
    for row in predictions:
        scores = {label: row["probabilities"][FAULT_LABELS.index(label)] for label in ACTIVE}
        label = max(scores, key=scores.get)
        row.update(predicted_diagnosis=label, confidence=scores[label] / sum(scores.values()))
        row.pop("answer")
    return predictions


def unique_records(split):
    unique = {}
    for row in load_records(split):
        key = (row["diagnosis"], row["input_sha256"], row["reference_sha256"])
        unique.setdefault(key, row)
    return list(unique.values())


def evaluate(split, candidate, cutoffs=None):
    rows = unique_records(split)
    degradation = {row["example_id"] for row in rows if row["diagnosis"] != "no_injected_fault"
                   and row["reference_assessment"] - row["target_assessment"] >= .05}
    sparse = [curves_only({**row, "trusted_reference": curves_only(row["trusted_reference"])}) for row in rows]
    results = {}
    for name, views in (
            (EARLIER_BASELINE, (("earlier_curves", sparse, messages),)),
            (BASELINE, (("prior_curves", sparse, messages), ("prior_same_evidence", rows, evidence_messages))),
            (candidate, (("continued", rows, evidence_messages), ("continued_curves", sparse, evidence_messages)))):
        model, tokenizer, spec = load_saved_classifier(ROOT / "models" / name)
        for key, inputs, builder in views:
            predictions = predict(model, tokenizer, spec, inputs, builder)
            threshold = cutoff(predictions) if cutoffs is None else cutoffs[key]
            result = metrics(predictions)
            degraded = [row for row in predictions if row["example_id"] in degradation]
            result["degraded_5pp"] = classification_metrics(degraded) if degraded else None
            accepted = selective(predictions, threshold)
            results[key] = {"adapter": name, "metrics": result, "selective": accepted, "predictions": predictions}
            print(f"{split} {key}: {result['examples']} cases, accuracy={result['accuracy']:.2%}, "
                  f"macro F1={result['macro_f1']:.3f}. Conditional {accepted['correct']}/{accepted['suggestions']}", flush=True)
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
    return results


def save(path, result):
    with path.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)


def verify_candidate(candidate):
    root = ROOT / "models" / candidate
    report = ROOT / "research/results" / candidate / "comparison.json"
    data = json.loads(report.read_text(encoding="utf-8"))
    if (data["adapter_sha256"] != sha(root / "adapter_model.safetensors")
            or data["paired_training_sha256"] != sha(OUTPUT / "train.json")):
        raise ValueError("Candidate report does not match the saved adapter and measured training pairs.")


def freeze(candidate, development, use_readout):
    if (OUTPUT / "reserved.json").exists():
        raise ValueError("Reserved measurements must remain unopened during selection.")
    result = json.loads(development.read_text(encoding="utf-8"))
    paths = [development, OUTPUT / "train.json", OUTPUT / "development.json",
             *(ARCHIVES / f"{name}.zip" for name in FAMILIES["reserved"]),
             *(ROOT / source for source in ("src/modeldoctor/telemetry/analysis_features.py", "src/modeldoctor/inference/classifier_inputs.py", "src/modeldoctor/inference/fault_classifier.py",
                 "src/modeldoctor/telemetry/fault_data.py", "src/modeldoctor/inference/fault_metrics.py", "research/experiments/generate_aligned_telemetry_50.py",
                 "research/experiments/paired_replay_inputs.py", "research/experiments/reversal_data.py", "research/experiments/resume_llama.py",
                 "research/experiments/paired_evidence_benchmark.py", "research/experiments/evaluate_paired_evidence.py"))]
    for name in (EARLIER_BASELINE, BASELINE, candidate):
        paths.extend(path for path in (ROOT / "models" / name).iterdir() if path.is_file())
    readout_threshold = None
    readout_category_thresholds = {}
    if use_readout:
        from research.experiments.fit_paired_evidence_head import readout_paths
        report, artifact = readout_paths(candidate)
        selection = json.loads(report.read_text(encoding="utf-8"))
        if selection["artifact_sha256"] != sha(artifact):
            raise ValueError("The selected classification head has changed.")
        selected = selection["variants"][selection["selected"]]
        readout_threshold = selected["selective"]["threshold"]
        readout_category_thresholds = category_cutoffs(selected["predictions"])
        paths.extend((report, artifact, ROOT / "research/experiments/fit_paired_evidence_head.py",
                      ROOT / "research/experiments/validate_hybrid.py"))
    save(OUTPUT / "freeze.json", {"candidate": candidate, "baselines": [EARLIER_BASELINE, BASELINE],
         "use_readout": use_readout, "readout_threshold": readout_threshold,
         "readout_category_thresholds": readout_category_thresholds,
         "checksums": {path.relative_to(ROOT).as_posix(): sha(path) for path in paths},
         "thresholds": {key: data["selective"]["threshold"] for key, data in result.items()},
         "threshold_selection": "Lowest development threshold with at least 80% precision and 12 correct suggestions across three programs. Per-category thresholds require six correct suggestions at the same precision and program count. No-change predictions cannot be suggestions.",
         "evaluation": "Six-way metrics on all reserved controlled cases and on injected changes with a balanced-accuracy drop of at least five points. Coverage and precision use development thresholds."})


def main(opts):
    torch.set_num_threads(2)
    verify_candidate(opts.candidate)
    development = ROOT / "research/results" / opts.candidate / "paired_evidence_development.json"
    if opts.phase == "development":
        if development.exists():
            raise FileExistsError(development)
        save(development, evaluate("development", opts.candidate))
    elif opts.phase == "freeze":
        freeze(opts.candidate, development, opts.readout)
    else:
        output = OUTPUT / "reserved_evaluation.json"
        if output.exists():
            raise FileExistsError(output)
        frozen = json.loads((OUTPUT / "freeze.json").read_text(encoding="utf-8"))
        if (frozen["candidate"] != opts.candidate or frozen["baselines"] != [EARLIER_BASELINE, BASELINE]
                or any(sha(ROOT / path) != checksum for path, checksum in frozen["checksums"].items())):
            raise ValueError("The experiment changed since freezing.")
        reserved = load_records("reserved")
        seen = load_records("train") + load_records("development")
        for key in ("source_sha256", "source_group", "input_sha256", "example_id"):
            if {row[key] for row in reserved} & {row[key] for row in seen}:
                raise ValueError(f"Reserved split overlaps earlier data by {key}.")
        result = evaluate("reserved", opts.candidate, frozen["thresholds"])
        if frozen["use_readout"]:
            from research.experiments.fit_paired_evidence_head import check_readout
            readout = check_readout(opts.candidate, unique_records("reserved"), frozen["readout_threshold"])
            readout["category_selective"] = selective(readout["predictions"], frozen["readout_category_thresholds"])
            result["continued_readout"] = readout
        save(output, {"freeze_sha256": sha(OUTPUT / "freeze.json"), "data_sha256": sha(OUTPUT / "reserved.json"),
                      "results": result})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("development", "freeze", "reserved"))
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--readout", action="store_true", help="Include the selected classification head in the freeze.")
    args = parser.parse_args()
    if not args.candidate.isascii() or not args.candidate.replace("_", "").isalnum():
        parser.error("Use a model directory name with letters, digits or underscores.")
    main(args)
