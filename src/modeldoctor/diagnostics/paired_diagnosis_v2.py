"""Portable paired classifier trained on observed curves, steps and model summaries."""

import math
from pathlib import Path

import numpy as np

from src.modeldoctor.inference.cpu_telemetry import LABELS, measurements
from src.modeldoctor.diagnostics.step_diagnostics import probe_features


MODEL_PATH = Path(__file__).resolve().parents[3] / "models/modeldoctor_paired_diagnosis_v2.npz"
NO_FAULT = "no_injected_fault"
CONTEXT_FIELDS = ("parameters", "parameterized_modules", "dropout_max", "weight_decay_max")
UNMEASURED = -64.


def _measured_context(target, reference):
    features = []
    for key in CONTEXT_FIELDS:
        a = target.get(key) if isinstance(target, dict) else None
        b = reference.get(key) if isinstance(reference, dict) else None
        if not all(isinstance(value, (int, float)) and math.isfinite(value) and value >= 0 for value in (a, b)):
            features.extend((UNMEASURED,) * 3)
            continue
        a, b = math.log1p(a), math.log1p(b)
        features.extend((a, b, a - b))
    return features


def paired_features(row):
    curves = measurements(row)
    probe, reference_probe = row.get("probe"), row.get("reference_probe")
    step = probe_features(probe, reference_probe) if probe is not None and reference_probe is not None else [UNMEASURED] * 12
    context = _measured_context(row.get("model_context"), row.get("reference_context"))
    return np.asarray(np.r_[np.nan_to_num(curves, nan=UNMEASURED), step, context], dtype=np.float32)


class PairedDiagnosisModel:
    def __init__(self, path=MODEL_PATH):
        with np.load(path, allow_pickle=False) as data:
            if data["version"].item() != 1 or tuple(data["labels"]) != LABELS:
                raise ValueError("Unsupported paired diagnosis model.")
            self.roots = data["roots"]
            self.feature, self.split = data["feature"], data["split"]
            self.left, self.right = data["left"], data["right"]
            self.values, self.cutoffs = data["values"], data["cutoffs"]
            self.width = int(data["width"].item())
        n = len(self.feature)
        if (self.roots.ndim != 1 or not self.roots.size or self.width < 1
                or any(column.shape != (n,) for column in (self.feature, self.split, self.left, self.right))
                or self.values.shape != (n, len(LABELS)) or self.cutoffs.shape != (len(LABELS),)
                or not all(np.isfinite(column).all() for column in (self.split, self.values, self.cutoffs))
                or np.any((self.roots < 0) | (self.roots >= n))
                or np.any((self.feature < -2) | (self.feature >= self.width))
                or np.any((self.cutoffs < 0) | (self.cutoffs > 2))):
            raise ValueError("Invalid paired diagnosis model.")
        branch = self.feature >= 0
        positions = np.arange(n)[branch]
        for children in (self.left[branch], self.right[branch]):
            if np.any((children <= positions) | (children >= n)):
                raise ValueError("Invalid paired diagnosis tree.")

    def probabilities(self, row):
        features = paired_features(row)
        if features.shape != (self.width,):
            raise ValueError("Paired diagnosis feature count does not match the model.")
        nodes = self.roots.copy()
        active = self.feature[nodes] >= 0
        while active.any():
            branches = nodes[active]
            use_left = features[self.feature[branches]] <= self.split[branches]
            nodes[active] = np.where(use_left, self.left[branches], self.right[branches])
            active = self.feature[nodes] >= 0
        return self.values[nodes].mean(axis=0)

    def predict(self, row):
        scores = self.probabilities(row)
        winner = int(scores.argmax())
        label = LABELS[winner]
        return label if label != NO_FAULT and scores[winner] >= self.cutoffs[winner] else None
