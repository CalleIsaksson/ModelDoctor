"""Observed features shared by CPU inference and optional Llama readout."""
import math

from src.modeldoctor.telemetry.analysis_features import observed_features
from src.modeldoctor.inference.classifier_inputs import classification_messages
from src.modeldoctor.telemetry.fault_data import CURVES


PAIR_INPUT_VERSION = "paired_observed_differences_v1"
PAIR_SYSTEM = (
    "Diagnose the training run by comparing its measured signals to a trusted run. "
    "Choose one category: no injected change, layer, loss, optimization, weight initialization, or regularization. "
    "The compact values are ordered as target, reference, relative difference. "
    "Relative difference is (target - reference) / (abs(target) + abs(reference) + 1e-8). "
    "Null means the measurement is missing. Loss magnitudes may differ when the objective changes."
)
PAIR_SIGNAL_KEYS = (
    "cons_mean_weight_count_mean", "cons_std_weight_count_mean", "gradient_vanish_mean",
    "mean_gradient_first", "mean_gradient_last", "gradient_std_mean", "gradient_max_mean",
    "mean_grad_mean", "std_grad_mean", "mean_activation_mean", "std_activation_mean",
    "loss_oscillation_mean", "acc_gap_too_big_mean", "final_metric_gap",
)


def evidence_values(row):
    target, reference = (observed_features(value) for value in (row, row["trusted_reference"]))
    keys = ["num_epochs"]
    keys.extend(f"{curve}_{stat}" for curve in CURVES for stat in ("first", "last", "change", "min", "max"))
    keys.extend(PAIR_SIGNAL_KEYS)
    for key in keys:
        a, b = target[key], reference[key]
        yield key, (a, b, (a - b) / (abs(a) + abs(b) + 1e-8))


def evidence_messages(row):
    if "trusted_reference" not in row:
        return classification_messages(row)
    evidence = []
    for key, raw in evidence_values(row):
        values = (f"{v:.3g}" if math.isfinite(v) else "null" for v in raw)
        evidence.append(f"{key}=[" + ",".join(values) + "]")
    return [{"role": "system", "content": PAIR_SYSTEM},
            {"role": "user", "content": "architecture=" + row["architecture"] + "\n" + "\n".join(evidence)}]
