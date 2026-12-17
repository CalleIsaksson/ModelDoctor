"""Inference and shared feature construction for the Llama + CatBoost model."""

import hashlib
import json
import math
from pathlib import Path

from src.modeldoctor.telemetry.fault_data import FAULT_LABELS
from src.modeldoctor.telemetry.numeric_features import features_matrix


LLAMA_LABELS = tuple(label for label in FAULT_LABELS if label not in {"activation_fault", "hyperparameter_fault"})
SETTINGS = ("learning_rate", "batch_size", "epochs")
LLAMA_SETTINGS = ("width", "loss", "optimizer_step", "initialization", "dropout")


def hyper_features(targets, references, view):
    import numpy as np
    target, keys = features_matrix(targets)
    reference, _ = features_matrix(references, keys)
    delta = target - reference
    if view == "target_delta":
        return np.column_stack((target, delta))
    if view == "relative_delta":
        # Compare measurements to the scale of the reference and target.
        scaled = delta / (np.abs(target) + np.abs(reference) + 1e-8)
        return np.column_stack((delta, scaled))
    raise ValueError("Unsupported CatBoost feature set.")


def load_specialist(directory):
    from src.modeldoctor.inference.paired_inference import _load_local_dependencies
    _, classifier = _load_local_dependencies()
    directory = Path(directory)
    config = json.loads((directory / "policy.json").read_text(encoding="utf-8"))
    artifact = directory / "hyperparameter.cbm"
    if config["version"] != 1 or hashlib.sha256(artifact.read_bytes()).hexdigest() != config["catboost_sha256"]:
        raise ValueError("ModelDoctor model checksum or version mismatch.")
    if config["hyper_min_score"] is not None and not 0 <= config["hyper_min_score"] <= 1:
        raise ValueError("Invalid CatBoost threshold.")
    thresholds = config["llama_min_scores"]
    if set(thresholds) - set(LLAMA_LABELS) or any(not 0 <= score <= 1 for score in thresholds.values()):
        raise ValueError("Invalid Llama policy.")
    model = classifier()
    model.load_model(str(artifact))
    if list(model.classes_) != [0, 1]:
        raise ValueError("Unexpected hyperparameter model classes.")
    return model, config


def intervention_features(target, reference, target_config, reference_config):
    """Use complete recorded settings and same-scale logged measurements."""
    if not all(isinstance(config, dict) for config in (target_config, reference_config)):
        return None
    a = [reference_config.get(key) for key in SETTINGS]
    b = [target_config.get(key) for key in SETTINGS]
    if not all(type(value) in (int, float) and 0 < value <= 1e12 for value in (*a, *b)):
        return None
    if sum(x != y for x, y in zip(a, b)) != 1:
        return None
    other = (set(reference_config) | set(target_config)) - set(SETTINGS)
    if any(reference_config.get(key) != target_config.get(key) for key in other):
        return None
    values = [math.log(y) - math.log(x) for x, y in zip(a, b)]
    for key in ("train_loss", "val_loss", "train_acc", "val_acc"):
        target_curve, reference_curve = (json.loads(run[key]) for run in (target, reference))
        target_ends = (target_curve[0], target_curve[-1])
        reference_ends = (reference_curve[0], reference_curve[-1])
        if any(value is None for value in (*target_ends, *reference_ends)):
            return None
        for x, y in zip(reference_ends, target_ends):
            values.append((y - x) / (abs(x) + abs(y) + 1e-8) if key.endswith("_loss") else y - x)
    return values


def load_intervention_model(directory, policy):
    from src.modeldoctor.inference.paired_inference import _load_local_dependencies
    _, classifier = _load_local_dependencies()
    artifact = Path(directory) / "intervention.cbm"
    threshold = policy["intervention"]["min_score"]
    if not 0 <= threshold <= 1 or hashlib.sha256(artifact.read_bytes()).hexdigest() != policy["intervention"]["sha256"]:
        raise ValueError("Invalid intervention model or threshold.")
    model = classifier()
    model.load_model(str(artifact))
    if list(model.classes_) != [0, 1]:
        raise ValueError("Unexpected hyperparameter model classes.")
    return model


def comparison_text(target, reference, target_config, reference_config, version=1):
    if not all(isinstance(config, dict) for config in (target_config, reference_config)):
        return None
    fields = (*LLAMA_SETTINGS, *SETTINGS)
    for config in (target_config, reference_config):
        for key in fields:
            value = config.get(key)
            if type(value) not in (str, int, float, bool) or len(str(value)) > 64:
                return None
            if type(value) is float and not math.isfinite(value):
                return None
    if version == 2:
        other_fields = (set(target_config) | set(reference_config)) - set(fields)
        if any(target_config.get(key) != reference_config.get(key) for key in other_fields):
            return None
        # Expose measured differences without learning dataset-specific default values.
        evidence = [f"{field} {'changed' if reference_config[field] != target_config[field] else 'unchanged'}"
                    for field in fields]
        return "Observed configuration comparison:\n" + "\n".join(evidence)
    evidence = [f"{field}: {json.dumps(reference_config[field])} -> {json.dumps(target_config[field])}"
                for field in fields]
    for curve in ("train_loss", "val_loss", "train_acc", "val_acc"):
        a, b = (json.loads(row[curve]) for row in (reference, target))
        evidence.append(f"{curve}: reference endpoints {a[0]}, {a[-1]}; target endpoints {b[0]}, {b[-1]}")
    return "Compare these neural network training runs.\n" + "\n".join(evidence)


def llama_embeddings(model, tokenizer, texts, batch_size=16):
    import torch
    # The frozen backbone includes the previously trained ModelDoctor LoRA.
    # Use the final token representation, as in the original classifier.
    backbone = model.get_base_model().model
    batches = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            tokens = tokenizer(texts[start:start + batch_size], return_tensors="pt", padding=True).to(model.device)
            hidden = backbone(**tokens, use_cache=False).last_hidden_state
            end = tokens.attention_mask.sum(dim=1) - 1
            batches.append(hidden[torch.arange(len(end), device=model.device), end].float().cpu())
    return torch.cat(batches)


def head_probabilities(embeddings, head):
    import torch
    features = (embeddings - head["mean"]) / head["scale"]
    return torch.softmax(features @ head["weights"].T + head["bias"], dim=1)


def decide(hyper_score, llama_probabilities, policy):
    """Scores are model outputs. Only the policy's supported answers are shown."""
    if not math.isfinite(hyper_score) or not 0 <= hyper_score <= 1:
        raise ValueError("Invalid CatBoost score.")
    if policy["hyper_min_score"] is not None and hyper_score >= policy["hyper_min_score"]:
        return "hyperparameter_fault", "catboost"
    if llama_probabilities is None:
        return None, None
    scores = dict(zip(FAULT_LABELS, llama_probabilities, strict=True))
    if any(not math.isfinite(score) or not 0 <= score <= 1 for score in scores.values()):
        raise ValueError("Invalid Llama scores.")
    # Keep the original score scale so excluded classes still affect uncertainty.
    # The specialist has exclusive authority to return a hyperparameter result.
    label = max(scores, key=scores.get)
    threshold = policy["llama_min_scores"].get(label)
    if threshold is not None and scores[label] >= threshold:
        return label, "llama"
    return None, None


class HybridModel:
    def __init__(self, directory, adapter_dir, cpu=False, quantize=True, *, enable_llama=True):
        self.specialist, self.policy = load_specialist(directory)
        self.intervention = (load_intervention_model(directory, self.policy)
                             if "intervention" in self.policy else None)
        self.enable_llama = enable_llama
        if not enable_llama:
            return
        import torch
        from src.modeldoctor.inference.fault_classifier import load_saved_classifier
        weights = Path(adapter_dir) / "adapter_model.safetensors"
        if hashlib.sha256(weights.read_bytes()).hexdigest() != self.policy["adapter_sha256"]:
            raise ValueError("The Llama adapter does not match the hybrid policy.")
        self.model, self.tokenizer, self.settings = load_saved_classifier(
            adapter_dir, cpu=cpu or not torch.cuda.is_available(), quantize=quantize)
        self.head = None
        if "comparison_head" in self.policy:
            artifact = Path(directory) / "comparison_head.safetensors"
            if hashlib.sha256(artifact.read_bytes()).hexdigest() != self.policy["comparison_head"]["sha256"]:
                raise ValueError("Comparison head checksum mismatch.")
            from safetensors.torch import load_file
            self.head = load_file(str(artifact))
            self.head_version = self.policy["comparison_head"].get("input_version", 1)
            if self.head_version not in (1, 2):
                raise ValueError("Unknown comparison head input version.")

    def score_hyper(self, target, reference, target_config, reference_config):
        features = intervention_features(target, reference, target_config, reference_config)
        if features is not None and self.intervention is not None:
            score = float(self.intervention.predict_proba([features], thread_count=2)[0, 1])
            return score, {**self.policy, "hyper_min_score": self.policy["intervention"]["min_score"]}
        if self.policy["hyper_min_score"] is None:
            return 0., self.policy
        features = hyper_features([target], [reference], self.policy["hyper_view"])
        return float(self.specialist.predict_proba(features, thread_count=2)[0, 1]), self.policy

    def predict(self, target, reference, target_config, reference_config, *, intervention_only=False):
        target_config = target_config if isinstance(target_config, dict) else {}
        reference_config = reference_config if isinstance(reference_config, dict) else {}
        known = set((*LLAMA_SETTINGS, *SETTINGS)) & target_config.keys() & reference_config.keys()
        if sum(target_config[key] != reference_config[key] for key in known) > 1:
            return None, None
        score, policy = self.score_hyper(target, reference, target_config, reference_config)
        if intervention_only and policy is self.policy:
            return None, None
        label, source = decide(score, None, policy)
        if label is not None:
            return label, source
        if policy is not self.policy or not self.enable_llama:
            return None, None
        text = (comparison_text(target, reference, target_config, reference_config, self.head_version)
                if self.head is not None else None)
        if text is not None:
            probs = head_probabilities(llama_embeddings(self.model, self.tokenizer, [text]), self.head)[0]
            score, winner = probs.max(dim=0)
            if float(score) >= self.policy["comparison_head"]["min_score"]:
                return LLAMA_LABELS[int(winner)], "llama"
            return None, None
        try:
            from src.modeldoctor.inference.fault_classifier import predict_classifier_rows
            answer = predict_classifier_rows(self.model, self.tokenizer, [target],
                                             self.settings["max_length"], batch_size=1)[0]
        except ValueError as error:
            # An over-budget input is unsupported rather than a truncated run.
            if "no input was truncated." in str(error):
                return None, None
            raise
        return decide(score, answer["probabilities"], policy)
