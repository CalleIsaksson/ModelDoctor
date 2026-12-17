"""Score the impact of a single measured capacity or regularization change."""

import json
import math
from pathlib import Path

from src.modeldoctor.diagnostics.network_diagnostics import KEYS, LABELS, observations


MODEL_PATH = Path(__file__).resolve().parents[3] / "models/modeldoctor_model_change_v1.json"
FEATURE_COUNT = 15


def change_measurements(target, reference, target_context, reference_context):
    observed = observations(target, reference, target_context, reference_context)
    if observed is None:
        return None
    category, features, evidence = observed
    a, b = [json.loads(run["val_acc"]) for run in (target, reference)]
    if len(a) != len(b):
        return None
    gaps = [right - left for left, right in zip(a, b, strict=True)]
    model_deltas = [math.log1p(scale * target_context[key]) - math.log1p(scale * reference_context[key])
                    for key, scale in zip(KEYS, (1., 1., 5., 100.), strict=True)]
    inputs = [*features, *model_deltas, gaps[-1], sum(gaps) / len(gaps),
              max(b) - max(a), sum(gap >= .05 for gap in gaps) / len(gaps)]
    return (category, inputs, evidence) if all(map(math.isfinite, inputs)) else None


class ModelChangeDiagnostic:
    def __init__(self, path=MODEL_PATH):
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        self.categories = state["categories"]
        if state["version"] != 1 or set(self.categories) != set(LABELS):
            raise ValueError("Invalid measured change model.")
        for rule in self.categories.values():
            weights, bias, cutoff = (rule[key] for key in ("weights", "bias", "cutoff"))
            if (len(weights) != FEATURE_COUNT or not all(math.isfinite(value) for value in [*weights, bias])
                    or (cutoff is not None and not 0 < cutoff <= 1)):
                raise ValueError("Invalid measured change model policy.")

    def predict(self, target, reference, target_context, reference_context):
        measured = change_measurements(target, reference, target_context, reference_context)
        if measured is None:
            return None
        category, features, evidence = measured
        state = self.categories[category]
        cutoff = state["cutoff"]
        if cutoff is None:
            return None
        logit = state["bias"] + math.fsum(value * weight for value, weight in zip(features, state["weights"], strict=True))
        confidence = 1. / (1. + math.exp(-max(-700., min(700., logit))))
        return (category, evidence) if confidence >= cutoff else None
