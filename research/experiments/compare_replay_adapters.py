"""Check two saved Llama adapters beyond the 120-row training dashboard."""

import argparse
import gc
import json
from collections import Counter
from types import SimpleNamespace

from research.experiments.paired_replay_inputs import controlled_rows, messages, with_references
from research.experiments.resume_llama import ACTIVE, ROOT, curves_only, digest, rows, validation_sample
from src.modeldoctor.inference.fault_classifier import build_classifier_loader, encode_rows, load_saved_classifier, score_loader
from src.modeldoctor.telemetry.fault_data import FAULT_LABELS
from src.modeldoctor.inference.fault_metrics import classification_metrics


def scoring_sets(excluded, include_reference=False, include_controlled_development=False):
    source = rows("validation")
    if include_reference:
        source = with_references(source)
    remaining = [row for row in source if row["example_id"] not in excluded]
    additional = validation_sample(remaining, 20261201, per_label=32)
    if excluded & {row["example_id"] for row in additional}:
        raise ValueError("The additional sample overlaps the dashboard.")
    result = {"additional_development": additional}
    if include_controlled_development:
        result["controlled_development"] = controlled_rows("development", ACTIVE, include_reference)
    result["reserved_controlled"] = controlled_rows("test_v2", ACTIVE, include_reference)
    return result


def score(model, tokenizer, records, max_length):
    inputs = [curves_only(row) for row in records]
    args = SimpleNamespace(max_length=max_length, batch_size=6, eval_batch_size=6, seed=42)
    encoded = encode_rows(inputs, tokenizer, max_length, message_builder=messages)
    _, predictions = score_loader(model, build_classifier_loader(inputs, tokenizer, args, encoded=encoded))
    for row in predictions:
        row["predicted_diagnosis"] = max(ACTIVE, key=lambda label: row["probabilities"][FAULT_LABELS.index(label)])
    result = classification_metrics(predictions)
    return {**result, "programs": dict(Counter(row["source_group"] for row in records)),
            "predictions": [{key: value for key, value in row.items() if key != "answer"}
                            for row in predictions]}


def main(opts):
    import torch
    torch.set_num_threads(2)
    candidate_report = ROOT / "research/results" / opts.candidate / "comparison.json"
    output = candidate_report.with_name("reference_evaluation.json" if opts.reference_curves else "additional_evaluation.json")
    if output.exists():
        raise FileExistsError("Preserve the previous evaluation.")
    report = json.loads(candidate_report.read_text(encoding="utf-8"))
    sets = scoring_sets(set(report["validation_ids"]), opts.reference_curves, report.get("matched_references", False))
    result = {"scope": {
        "additional_development": "Reused validation programs, excluding the fixed 120 rows used to track the continuation.",
        "reserved_controlled": "Previously opened controlled dataset families, with all configuration and internal signals hidden. Not an original incident test.",
        "comparison": "Both adapters received identical observed curves and were scored over the same six output categories.",
    }, "reference_curves": opts.reference_curves, "models": {}}
    if "controlled_development" in sets:
        result["scope"]["controlled_development"] = "Controlled runs from Seeds, a dataset outside matched training."
    for name in (opts.baseline, opts.candidate):
        adapter = ROOT / "models" / name
        sha = digest(adapter / "adapter_model.safetensors")
        if name == opts.candidate and sha != report["adapter_sha256"]:
            raise ValueError("The candidate adapter changed since its continuation report.")
        model, tokenizer, settings = load_saved_classifier(adapter)
        metrics = {}
        for key, records in sets.items():
            metrics[key] = score(model, tokenizer, records, settings["max_length"])
            measured = metrics[key]
            print(f"{name} {key}: {measured['examples']} cases, {measured['accuracy']:.2%} accuracy, "
                  f"{measured['macro_f1']:.3f} macro F1", flush=True)
        result["models"][name] = {"adapter_sha256": sha, "metrics": metrics}
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
    with output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--reference-curves", action="store_true")
    args = parser.parse_args()
    if any(not name.isascii() or not name.replace("_", "").isalnum() for name in (args.baseline, args.candidate)):
        parser.error("Use model directory names with letters, digits or underscores.")
    main(args)
