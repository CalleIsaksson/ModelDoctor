"""Diagnose harmful capacity and regularization changes from paired run measurements."""

import json
import math
from pathlib import Path


MODEL_PATH = Path(__file__).resolve().parents[3] / "models/modeldoctor_network_v1/model.json"
LABELS = ("layer_fault", "regularization_fault")
KEYS = ("parameters", "parameterized_modules", "dropout_max", "weight_decay_max")
DISPLAY = ("Antal parametrar", "Moduler med parametrar", "Högsta dropout", "Högsta weight decay")


def context_category(target, reference):
    if not all(isinstance(value, dict) and set(value) == set(KEYS) for value in (target, reference)):
        return None
    for context in (target, reference):
        parameters, modules, dropout, decay = (context[key] for key in KEYS)
        if (type(parameters) is not int or type(modules) is not int or not 1 <= modules <= parameters <= 10**13
                or type(dropout) not in (int, float) or not 0 <= dropout <= 1
                or type(decay) not in (int, float) or not 0 <= decay <= 1e4):
            return None
    capacity = any(target[key] != reference[key] for key in KEYS[:2])
    regularization = any(target[key] != reference[key] for key in KEYS[2:])
    if capacity == regularization:
        return None
    return LABELS[0] if capacity else LABELS[1]


def observations(target, reference, target_context, reference_context):
    if target["num_epochs"] != reference["num_epochs"]:
        return None
    category = context_category(target_context, reference_context)
    if category is None:
        return None
    curve_parts = []
    for run in (target, reference):
        curves = [json.loads(run[key]) for key in ("train_acc", "val_acc", "val_loss")]
        if not all(len(curve) >= 3 and all(value is not None and math.isfinite(value) for value in curve)
                   for curve in curves):
            return None
        if any(not 0 <= value <= 1 for curve in curves[:2] for value in curve):
            return None
        curve_parts.append([(sum(curve[-3:]) / 3, curve[-1] - curve[0]) for curve in curves])
    (target_acc, target_val, target_loss), (ref_acc, ref_val, ref_loss) = curve_parts
    gap = ref_val[0] - target_val[0]
    loss_delta = (target_loss[0] - ref_loss[0]) / (abs(target_loss[0]) + abs(ref_loss[0]) + 1e-8)
    features = [gap, ref_acc[0] - target_acc[0], ref_val[1] - target_val[1],
                ref_acc[1] - target_acc[1], loss_delta, abs(ref_val[0] - ref_acc[0]) - abs(target_val[0] - target_acc[0]),
                ref_val[0]]
    explanation = {
        "network_signals": [
            {"name": name, "reference": reference_context[key], "target": target_context[key], "fraction": key == "dropout_max"}
            for key, name in zip(KEYS, DISPLAY, strict=True) if target_context[key] != reference_context[key]
        ] + [{"name": "Valideringsmått, sista tre mätpunkterna", "reference": ref_val[0],
              "target": target_val[0], "fraction": True}],
    }
    return category, features, explanation


class NetworkDiagnosticModel:
    def __init__(self, path=MODEL_PATH):
        model = json.loads(Path(path).read_text(encoding="utf-8"))
        if model["version"] != 1 or set(model["categories"]) != set(LABELS):
            raise ValueError("Invalid network diagnostic model.")
        self.categories = model["categories"]
        for state in self.categories.values():
            nodes, cutoff = state["tree"], state["cutoff"]
            if not 1 <= len(nodes) <= 7 or (cutoff is not None and not 0 < cutoff <= 1):
                raise ValueError("Invalid network model policy.")
            for index, (feature, threshold, left, right, score) in enumerate(nodes):
                if (not 0 <= score <= 1 or (feature != -2 and (
                        not 0 <= feature < 7 or not math.isfinite(threshold) or not index < left < right < len(nodes)))):
                    raise ValueError("Invalid network model tree.")

    def predict(self, target, reference, target_context, reference_context):
        measured = observations(target, reference, target_context, reference_context)
        if measured is None:
            return None
        category, features, explanation = measured
        tree, cutoff = (self.categories[category][key] for key in ("tree", "cutoff"))
        if cutoff is None:
            return None
        feature, threshold, left, right, score = tree[0]
        while feature != -2:
            feature, threshold, left, right, score = tree[left if features[feature] <= threshold else right]
        return (category, explanation) if score >= cutoff else None
