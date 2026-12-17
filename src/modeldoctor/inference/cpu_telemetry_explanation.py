"""Explain a frozen CPU suggestion relative to running the reference twice."""

import math

from src.modeldoctor.inference.cpu_telemetry import LABELS, measurements
from src.modeldoctor.telemetry.paired_evidence import evidence_values


def _standardized(row, state):
    import numpy as np

    # Match the trained head's feature ordering while preserving its frozen scorer.
    observed = measurements(row)
    available = np.isfinite(observed)
    centered = np.where(available, observed - state["observed_center"], 0.)
    numeric = np.clip(centered / state["observed_scale"], -8, 8)
    features = np.concatenate((numeric, np.abs(numeric), ~available))
    return (features - state["mean"]) / state["scale"]


def explain_suggestion(model, target, reference, category):
    import numpy as np

    row = {**target, "trusted_reference": reference}
    state = model.state
    observed = _standardized(row, state)
    unchanged = _standardized({**reference, "trusted_reference": reference}, state)
    winner = LABELS.index(category)
    alternatives = state["weights"] @ observed + state["bias"]
    alternatives[winner] = -np.inf
    runner_up = int(alternatives.argmax())
    differences = state["weights"][winner] - state["weights"][runner_up]
    # Each signal contributes target, reference and relative-difference values
    # in each of the signed, absolute and missingness feature blocks.
    contributions = (differences * (observed - unchanged)).reshape(3, -1, 3).sum(axis=(0, 2))
    measured = [
        (float(contribution), {"signal": key, "reference": ref_value, "target": value})
        for (key, (value, ref_value, _)), contribution in zip(evidence_values(row), contributions, strict=True)
        if math.isfinite(value) and math.isfinite(ref_value) and value != ref_value and contribution > 0
    ]
    if not measured:
        return None
    measured.sort(key=lambda item: item[0], reverse=True)
    return {"alternative_category": LABELS[runner_up], "signals": [entry for _, entry in measured[:3]]}
