"""Opt-in paired diagnostics with the frozen Llama classification head."""

import hashlib
import json
import math
from pathlib import Path

from src.modeldoctor.inference.hybrid_inference import LLAMA_LABELS as LABELS


ROOT = Path(__file__).resolve().parents[3]


class PairedTelemetryModel:
    def __init__(self, freeze_path, cpu=False, quantize=True):
        import torch
        from safetensors.torch import load_file
        from src.modeldoctor.inference.fault_classifier import load_saved_classifier

        freeze = json.loads(Path(freeze_path).read_text(encoding="utf-8"))
        candidate = freeze["candidate"]
        if not freeze["use_readout"] or not candidate.isascii() or not candidate.replace("_", "").isalnum():
            raise ValueError("Invalid paired telemetry model.")
        thresholds = freeze["readout_category_thresholds"]
        if (not thresholds or set(thresholds) - (set(LABELS) - {"no_injected_fault"})
                or any(not math.isfinite(value) or not 0 <= value <= 1 for value in thresholds.values())):
            raise ValueError("Invalid paired telemetry thresholds.")
        adapter = ROOT / "models" / candidate
        for name in ("adapter_model.safetensors", "adapter_config.json", "modeldoctor_config.json", "tokenizer.json",
                     "tokenizer_config.json", "chat_template.jinja", "paired_readout.safetensors"):
            path = adapter / name
            expected = freeze["checksums"].get(path.relative_to(ROOT).as_posix())
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError("A paired telemetry model file does not match the frozen evaluation.")
        self.head = load_file(str(adapter / "paired_readout.safetensors"))
        if self.head["bias"].shape != (len(LABELS),):
            raise ValueError("Incorrect number of paired telemetry labels.")
        self.thresholds = thresholds
        self.model, self.tokenizer, self.settings = load_saved_classifier(
            adapter, cpu=cpu or not torch.cuda.is_available(), quantize=quantize)

    def predict(self, target, reference):
        from src.modeldoctor.inference.paired_readout import features, representations
        from src.modeldoctor.inference.hybrid_inference import head_probabilities

        if target["num_epochs"] != reference["num_epochs"]:
            return None
        row = {**target, "trusted_reference": reference}
        embedding, observations = representations(self.model, self.tokenizer, self.settings, [row])
        probabilities = head_probabilities(features(embedding, observations, self.head), self.head)[0]
        score, winner = probabilities.max(dim=0)
        label = LABELS[int(winner)]
        threshold = self.thresholds.get(label)
        return label if threshold is not None and float(score) >= threshold else None
