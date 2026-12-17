"""Rerun selected development examples with the saved Llama adapter."""
import csv
import json
from pathlib import Path

from src.modeldoctor.inference.fault_classifier import load_saved_classifier, predict_classifier_rows
from src.modeldoctor.telemetry.fault_data import input_hash

ROOT = Path(__file__).resolve().parents[2]
IDS = (
    "deep4ge_12332", "deep4ge_13367", "deep4ge_00487", "deep4ge_09088",
    "deep4ge_09136", "deep4ge_04442", "deep4ge_09337", "deep4ge_04569",
    "deep4ge_03272", "deep4ge_00577", "deep4ge_03259", "deep4ge_04736",
    "deep4ge_07371",
)


def main():
    with (ROOT / "data/deep4ge/modeldoctor_validation.csv").open(encoding="utf-8", newline="") as f:
        data = {r["example_id"]: r for r in csv.DictReader(f) if r["example_id"] in IDS}
    with (ROOT / "research/results/overnight_v5/fresh_validation_predictions.csv").open(encoding="utf-8", newline="") as f:
        previous = {r["example_id"]: r for r in csv.DictReader(f) if r["example_id"] in IDS}
    if set(data) != set(IDS) or set(previous) != set(IDS):
        raise ValueError("Missing example")
    rows = [data[i] for i in IDS]
    if any(r["input_sha256"] != input_hash(r) for r in rows):
        raise ValueError("Input checksum mismatch")
    model, tokenizer, settings = load_saved_classifier(ROOT / "models/modeldoctor_overnight_v5")
    predictions = predict_classifier_rows(model, tokenizer, rows, settings["max_length"], batch_size=1)
    for row in predictions:
        old = previous[row["example_id"]]["predicted_diagnosis"]
        print(json.dumps({"example": row["example_id"], "expected": row["expected_diagnosis"],
                          "prediction": row["predicted_diagnosis"], "saved_prediction": old}), flush=True)


if __name__ == "__main__":
    main()
