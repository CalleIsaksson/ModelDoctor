"""Fit Llama on two observed logs with no configuration or mutation names."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from src.modeldoctor.telemetry.paired_evidence import PAIR_INPUT_VERSION, PAIR_SIGNAL_KEYS, PAIR_SYSTEM, evidence_messages, evidence_values
from src.modeldoctor.inference.classifier_inputs import classification_messages, number
from src.modeldoctor.telemetry.fault_data import CURVES, input_hash


def controlled_rows(split, labels, include_reference):
    from research.experiments.reversal_data import SPLITS

    root = Path(__file__).resolve().parents[2]
    path = f"results/hybrid_reversal_v1/{split}_pairs.json"
    content = (root / "research" / path).read_bytes()
    if split in {"train", "development"}:
        checksums = json.loads((root / "research/results/hybrid_v2/freeze.json").read_text(encoding="utf-8"))["checksums"]
        if hashlib.sha256(content).hexdigest() != checksums[path]:
            raise ValueError(f"Controlled {split} snapshot changed.")
    records = []
    for pair in json.loads(content):
        if pair["group"].split("/", 1)[0] not in SPLITS[split]:
            raise ValueError(f"Unexpected program in controlled {split} split.")
        if pair["category"] not in labels:
            continue
        target = pair["target"]
        if input_hash(target) != target["input_sha256"]:
            raise ValueError("A controlled log changed.")
        observed = {**target, "example_id": pair["id"], "source_group": pair["group"], "diagnosis": pair["category"]}
        if include_reference:
            reference = pair["reference"]
            if (reference["architecture"] != target["architecture"]
                    or all(reference[key] == target[key] for key in CURVES)):
                raise ValueError("Use a separate, comparable reference log.")
            observed["trusted_reference"] = reference
        records.append(observed)
    return records


def with_references(rows):
    baselines = defaultdict(list)
    for row in rows:
        if row["diagnosis"] == "no_injected_fault":
            baselines[row["source_group"]].append(row)
    for group in baselines:
        baselines[group].sort(key=lambda row: row["example_id"])
    pairs = []
    for row in rows:
        choices = [ref for ref in baselines[row["source_group"]]
                   if ref["example_id"] != row["example_id"] and ref["architecture"] == row["architecture"]
                   and any(ref[key] != row[key] for key in CURVES)]
        if choices:
            reference = min(choices, key=lambda ref: abs(int(ref["num_epochs"]) - int(row["num_epochs"])))
            pairs.append({**row, "trusted_reference": reference})
    return pairs


def messages(row):
    result = classification_messages(row)
    reference = row.get("trusted_reference")
    if reference is None:
        return result
    content = result[1]["content"].removesuffix("\nDetermine the category from these observations.")
    summary = [f"epochs={int(reference['num_epochs'])}"]
    for name in CURVES:
        curve = json.loads(reference[name])
        indices = sorted({0, len(curve) // 4, len(curve) // 2, 3 * len(curve) // 4, len(curve) - 1})
        summary.append(f"{name}=[" + ",".join(number(curve[i]) for i in indices) + "]")
    result[1]["content"] = ("Run under investigation:\n" + content + "\nTrusted reference from the same program:\n"
                            + "\n".join(summary) + "\nDetermine the category for the run under investigation.")
    return result
