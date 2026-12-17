"""Classify repeated gradient carry-over across intended update windows."""

from dataclasses import dataclass
import json
import math
from pathlib import Path

from sdk.modeldoctor_client.gradient_reset_probe import RESET_COLUMNS


MODEL_PATH = Path(__file__).resolve().parents[3] / "models/modeldoctor_gradient_reset_v1.json"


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


@dataclass(frozen=True)
class ResetMeasurement:
    windows: int
    target_with_gradients: int
    reference_with_gradients: int
    first_target_index: int | None

    @property
    def rates(self):
        return self.target_with_gradients / self.windows, self.reference_with_gradients / self.windows


def compare_reset_measurements(target, reference):
    """Return measurements only when the observed schedules match."""
    target_rows, reference_rows = reset_observations(target), reset_observations(reference)
    if target_rows is None or reference_rows is None:
        return None
    counts = [count for count, _ in target_rows]
    windows = sum(counts)
    if counts != [count for count, _ in reference_rows] or windows < 8:
        return None
    return ResetMeasurement(
        windows=windows,
        target_with_gradients=sum(dirty for _, dirty in target_rows),
        reference_with_gradients=sum(dirty for _, dirty in reference_rows),
        first_target_index=next((index for index, (_, dirty) in enumerate(target_rows) if dirty), None),
    )


def reset_features(target, reference):
    observed = compare_reset_measurements(target, reference)
    return observed.rates if observed is not None else None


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


def explain_gradient_reset(observed, target_log):
    target_rate, reference_rate = observed.rates
    first_epoch = (int(float(target_log[observed.first_target_index]["epoch"]))
                   if observed.first_target_index is not None else None)
    return {
        "step_signals": [
            {"name": "Uppdateringsfönster med kvarvarande gradienter",
             "target": target_rate, "reference": reference_rate, "fraction": True}
        ],
        "step_follow_up": "gradients_carried_between_updates",
        "gradient_reset": {
            "measured_windows_per_run": observed.windows,
            "reference_windows_with_gradients": observed.reference_with_gradients,
            "target_windows_with_gradients": observed.target_with_gradients,
            "first_target_epoch": first_epoch,
        },
    }
