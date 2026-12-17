"""Summarize optional observations at the expected optimizer boundary."""

import math
import json
from pathlib import Path

from sdk.modeldoctor_client.step_probe import PROBE_COLUMNS


PROBE_SIGNALS = PROBE_COLUMNS[1:]
MODEL_PATH = Path(__file__).resolve().parents[3] / "models/modeldoctor_step_probe_v1/model.json"
LABELS = ("optimization_fault", "weight_fault", "other")
SIGNAL_NAMES = ("Parametertensorer med gradient", "Viktvärden som ändrades",
                "Viktvärden som var noll vid start", "Standardavvikelse i startvikterna")


def _valid_samples(log):
    samples = []
    for index, row in enumerate(log):
        try:
            steps, gradients, updates, zeros, spread = (float(row[key]) for key in PROBE_COLUMNS)
        except (KeyError, TypeError, ValueError):
            continue
        if (all(map(math.isfinite, (steps, gradients, updates, zeros, spread)))
                and 1 <= steps < 2**53 and steps.is_integer() and 0 <= spread <= 3.403e38
                and all(0 <= value <= 1 for value in (gradients, updates, zeros))):
            samples.append((index, (steps, gradients, updates, zeros, spread)))
    return dict(samples)


def summarize_probe(log):
    return _summary(list(_valid_samples(log).values()), len(log))


def paired_probes(target, reference):
    """Align before aggregating. A blank/invalid row on either side excludes both."""
    sides = {"reference": _valid_samples(reference), "target": _valid_samples(target)}
    missing = [side for side, log in (("reference", reference), ("target", target))
               if _summary(list(sides[side].values()), len(log)) is None]
    if missing:
        return None, None, {"status": "missing_measurements", "insufficient_runs": missing}
    if [float(r["epoch"]) for r in target] != [float(r["epoch"]) for r in reference]:
        return None, None, {"status": "epoch_mismatch"}
    common = sorted(sides["reference"].keys() & sides["target"].keys())
    required = max(2, (len(target) + 1) // 2)
    if len(common) < required:
        return None, None, {"status": "insufficient_overlap", "shared_epochs": len(common),
                            "required_epochs": required}
    return (_summary([sides["target"][i] for i in common], len(target)),
            _summary([sides["reference"][i] for i in common], len(reference)), None)


def _summary(samples, total):
    if len(samples) < 2 or len(samples) * 2 < total:
        return None
    initial = samples[0][3:]
    if any(row[3:] != initial for row in samples):
        return None
    count = sum(row[0] for row in samples)
    return dict(zip(PROBE_SIGNALS, (
        sum(steps * gradients for steps, gradients, *_ in samples) / count,
        sum(steps * updates for steps, _, updates, *_ in samples) / count,
        *initial,
    ), strict=True))


def probe_features(target, reference):
    """Keep the original levels and compare them against the matching run."""
    target_values = [target[key] for key in PROBE_SIGNALS]
    reference_values = [reference[key] for key in PROBE_SIGNALS]
    # Compare spreads on a ratio scale, including exactly constant initial values.
    target_values[-1] = math.log1p(100 * target_values[-1])
    reference_values[-1] = math.log1p(100 * reference_values[-1])
    differences = [b - a for b, a in zip(target_values, reference_values, strict=True)]
    return target_values + reference_values + differences


def reference_issues(reference):
    return [key for key in ("probe_grad_fraction", "probe_update_fraction") if reference[key] <= 0]


class StepDiagnosticModel:
    def __init__(self, path=MODEL_PATH):
        import numpy as np

        model = json.loads(Path(path).read_text(encoding="utf-8"))
        if model["version"] != 1 or model["labels"] != list(LABELS) or model["signals"] != list(PROBE_SIGNALS):
            raise ValueError("Unsupported optimizer step diagnostic model.")
        n = len(PROBE_SIGNALS) * 3
        self.center, self.scale, self.weights, self.bias = (
            np.asarray(model[key], dtype=float) for key in ("center", "scale", "weights", "bias")
        )
        shapes = (n,), (n,), (len(LABELS), n), (len(LABELS),)
        if any(array.shape != shape or not np.isfinite(array).all()
               for array, shape in zip((self.center, self.scale, self.weights, self.bias), shapes, strict=True)):
            raise ValueError("Invalid optimizer step model coefficients.")
        self.thresholds = model["thresholds"]
        if (min(self.scale) <= 0 or set(self.thresholds) != set(LABELS[:-1])
                or any(cutoff is not None and not 0 < cutoff <= 1 for cutoff in self.thresholds.values())):
            raise ValueError("Invalid optimizer step model policy.")

    def probabilities(self, target, reference):
        import numpy as np

        features = (np.asarray(probe_features(target, reference)) - self.center) / self.scale
        logits = self.weights @ features + self.bias
        values = np.exp(logits - logits.max())
        return values / values.sum()

    def predict(self, target, reference):
        if (target is None or reference is None or target == reference
                or reference_issues(reference)):
            return None
        scores = self.probabilities(target, reference)
        index = int(scores.argmax())
        label = LABELS[index]
        cutoff = self.thresholds.get(label)
        return label if cutoff is not None and scores[index] >= cutoff else None


def explain_steps(target, reference):
    return {"step_signals": [
        {"name": name, "reference": reference[key], "target": target[key], "fraction": key.endswith("fraction")}
        for key, name in zip(PROBE_SIGNALS, SIGNAL_NAMES, strict=True)
    ]}
