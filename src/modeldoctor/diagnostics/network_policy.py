"""Require a measured validation drop before applying the network diagnosis."""

import hashlib
import json

from src.modeldoctor.diagnostics.network_diagnostics import LABELS, MODEL_PATH, NetworkDiagnosticModel


POLICY_PATH = MODEL_PATH.with_name("policy.json")


def validation_gap(target, reference):
    a = json.loads(reference["val_acc"])[-3:]
    b = json.loads(target["val_acc"])[-3:]
    return (sum(a) - sum(b)) / 3


class ValidatedNetworkModel:
    def __init__(self, path=POLICY_PATH):
        state = json.loads(path.read_text(encoding="utf-8"))
        if state["version"] != 1 or state["model_sha256"] != hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest():
            raise ValueError("The validation policy requires its original network model.")
        gaps = state["minimum_validation_gap"]
        if set(gaps) != set(LABELS) or any(threshold is not None and not 0 < threshold <= 1 for threshold in gaps.values()):
            raise ValueError("Invalid network validation thresholds.")
        self.gaps = gaps
        self.model = NetworkDiagnosticModel()

    def predict(self, target, reference, target_context, reference_context):
        suggestion = self.model.predict(target, reference, target_context, reference_context)
        if suggestion is None:
            return None
        threshold = self.gaps[suggestion[0]]
        if threshold is not None and validation_gap(target, reference) >= threshold:
            return suggestion
        return None
