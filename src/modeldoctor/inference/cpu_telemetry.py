"""Portable six-category comparison head for measured training logs."""

import json
import math
from pathlib import Path

from src.modeldoctor.telemetry.paired_evidence import PAIR_INPUT_VERSION, evidence_values
from src.modeldoctor.telemetry.fault_data import CURVES, FAULT_LABELS


ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / "models/modeldoctor_cpu_telemetry_v1/model.json"
LABELS = tuple(label for label in FAULT_LABELS if label not in {"activation_fault", "hyperparameter_fault"})
STATE = ("observed_center", "observed_scale", "mean", "scale", "weights", "bias")


def measurements(row):
    import numpy as np

    values = np.asarray([value for _, triple in evidence_values(row) for value in triple], dtype=np.float64)
    return np.sign(values) * np.log1p(np.abs(values))


class CpuTelemetryModel:
    def __init__(self, path=MODEL):
        import numpy as np

        model = json.loads(Path(path).read_text(encoding="utf-8"))
        if model["input_version"] != PAIR_INPUT_VERSION or model["labels"] != list(LABELS):
            raise ValueError("Unsupported CPU telemetry model.")
        threshold = model["threshold"]
        if not isinstance(threshold, (float, int)) or not math.isfinite(threshold) or not 0 < threshold <= 1:
            raise ValueError("Invalid CPU telemetry threshold.")
        state = {key: np.asarray(model["state"][key], dtype=np.float64) for key in STATE}
        n = len(state["observed_center"])
        shapes = ((n,), (n,), (3*n,), (3*n,), (len(LABELS), 3*n), (len(LABELS),))
        if any(state[key].shape != shape or not np.isfinite(state[key]).all()
               for key, shape in zip(STATE, shapes, strict=True)):
            raise ValueError("Invalid CPU telemetry model weights.")
        if min(state["scale"]) <= 0 or min(state["observed_scale"]) <= 0:
            raise ValueError("Invalid CPU telemetry model scale.")
        self.state = state
        self.threshold = threshold

    def probabilities(self, row):
        import numpy as np

        state = self.state
        observed = measurements(row)
        if observed.shape != state["observed_center"].shape:
            raise ValueError("CPU telemetry feature count does not match the model.")
        available = np.isfinite(observed)
        centered = np.where(available, observed - state["observed_center"], 0.)
        numeric = np.clip(centered / state["observed_scale"], -8, 8)
        features = np.concatenate((numeric, np.abs(numeric), ~available))
        standardized = (features - state["mean"]) / state["scale"]
        logits = state["weights"] @ standardized + state["bias"]
        probabilities = np.exp(logits - logits.max())
        return probabilities / probabilities.sum()

    def predict(self, target, reference):
        if target["num_epochs"] != reference["num_epochs"]:
            return None
        for row in (target, reference):
            if any(sum(value is not None for value in json.loads(row[key])) < 2 for key in CURVES):
                return None
        probabilities = self.probabilities({**target, "trusted_reference": reference})
        winner = int(probabilities.argmax())
        label = LABELS[winner]
        if label == "no_injected_fault" or probabilities[winner] < self.threshold:
            return None
        return label
