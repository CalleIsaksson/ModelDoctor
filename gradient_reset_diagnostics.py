"""Classify repeated gradient carry-over across intended update windows."""

import json
import math
from pathlib import Path

from sdk.modeldoctor_client.gradient_reset_probe import RESET_COLUMNS


MODEL_PATH = Path(__file__).resolve().parent / "models/modeldoctor_gradient_reset_v1.json"


def reset_observations(log):
    observed = []
    for row in log:
        try:
            windows, dirty = (float(row[key]) for key in RESET_COLUMNS)
        except (KeyError, TypeError, ValueError):
            return None
        if not (1 <= windows < 2**53 and 0 <= dirty <= windows
                and windows.is_integer() and dirty.is_integer()):
            return None
        observed.append((int(windows), int(dirty)))
    return observed if len(observed) >= 2 else None


def reset_features(target, reference):
    """Return measurements only when the observed schedules match."""
    target_rows, reference_rows = reset_observations(target), reset_observations(reference)
    if target_rows is None or reference_rows is None:
        return None
    counts = [count for count, _ in target_rows]
    if counts != [count for count, _ in reference_rows] or sum(counts) < 8:
        return None
    windows = sum(counts)
    target_rate = sum(dirty for _, dirty in target_rows) / windows
    reference_rate = sum(dirty for _, dirty in reference_rows) / windows
    return target_rate, reference_rate


class GradientResetModel:
    def __init__(self, path=MODEL_PATH):
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        self.weight, self.bias, self.threshold = state["weight"], state["bias"], state["threshold"]
        if (state["version"] != 1 or not all(math.isfinite(x) for x in (self.weight, self.bias, self.threshold))
                or self.weight <= 0
                or not 0 < self.threshold < 1):
            raise ValueError("Invalid gradient reset model.")

    def predict(self, target_rate, reference_rate):
        if reference_rate != 0 or target_rate <= 0:
            return False
        logit = self.bias + target_rate * self.weight
        return logit >= math.log(self.threshold / (1 - self.threshold))


def explain_gradient_reset(target_rate, reference_rate):
    return {
        "step_signals": [
            {"name": "Uppdateringsfönster med kvarvarande gradienter",
             "target": target_rate, "reference": reference_rate, "fraction": True}
        ],
        "step_follow_up": "gradients_carried_between_updates",
    }
