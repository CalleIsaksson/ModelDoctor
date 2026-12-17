"""Experimental CatBoost triage given an explicitly trusted reference run."""

import hashlib
from importlib.util import find_spec
import json
import math
from pathlib import Path
import sys

from src.modeldoctor.telemetry.fault_data import FAULT_LABELS


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_DIR = ROOT / "models/modeldoctor_paired_v2"


def _load_local_dependencies():
    # An installed runtime takes precedence over historical experiment packages.
    if find_spec("catboost") is None:
        for path in (ROOT / ".analysis-deps", ROOT / ".fast-deps"):
            if path.exists() and str(path) not in sys.path:
                sys.path.insert(0, str(path))
    try:
        import numpy as np
        from catboost import CatBoostClassifier
    except (ImportError, OSError) as error:
        raise RuntimeError("Installera modellens beroenden med python -m pip install -r requirements-app.txt.") from error
    return np, CatBoostClassifier


def paired_files(model_dir=DEFAULT_MODEL_DIR):
    model_dir = Path(model_dir)
    return [model_dir / name for name in ("modeldoctor_config.json", "triage_policy.json", "model.cbm")]


def load_paired_model(model_dir=DEFAULT_MODEL_DIR):
    config_path, policy_path, model_path = paired_files(model_dir)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    if (config.get("format") != "modeldoctor_paired_catboost_v2" or
            config.get("feature_version") != "numeric_curves_v1" or
            config.get("pair_version") != "paired_signed_log_differences_v1" or
            config.get("label_order") != list(FAULT_LABELS) or
            config.get("requires_user_supplied_trusted_reference_from_same_program") is not True or
            policy.get("version") != "paired_triage_policy_v1" or policy.get("no_injected_fault_never_accepted") is not True):
        raise ValueError("Referensmodellens format eller etiketter stöds inte.")
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if config["model_sha256"] != digest or policy["model_sha256"] != digest:
        raise ValueError("Referensmodellens kontrollsumma stämmer inte.")
    if not set(policy["categories"]).issubset(set(FAULT_LABELS) - {"no_injected_fault"}):
        raise ValueError("Referensmodellens svarspolicy är ogiltig.")
    if any(not isinstance(item.get("threshold"), (int, float)) or
           not math.isfinite(item["threshold"]) or not 0 <= item["threshold"] <= 1
           for item in policy["categories"].values()):
        raise ValueError("Referensmodellens svarströsklar är ogiltiga.")
    np, model_class = _load_local_dependencies()
    model = model_class()
    model.load_model(str(model_path))
    if [str(label) for label in model.classes_] != config["class_order"]:
        raise ValueError("Referensmodellens klassordning stämmer inte.")
    return model, config, policy


def predict_paired(model, config, policy, target, reference):
    """Return one supported suggestion or an explicit uncertain result."""
    np, _ = _load_local_dependencies()
    from src.modeldoctor.telemetry.numeric_features import features_matrix
    target_x, keys = features_matrix([target], config["feature_names"])
    reference_x, _ = features_matrix([reference], keys)
    delta = target_x - reference_x
    if config["feature_set"] == "target_delta":
        features = np.concatenate((target_x, delta), axis=1)
    elif config["feature_set"] == "full":
        features = np.concatenate((target_x, reference_x, delta), axis=1)
    else:
        raise ValueError("Referensmodellens indataformat stöds inte.")
    probabilities = model.predict_proba(features, thread_count=2)[0]
    if len(probabilities) != len(config["class_order"]) or not np.isfinite(probabilities).all():
        raise ValueError("Referensmodellen gav ett ogiltigt resultat.")
    index = int(np.argmax(probabilities))
    category = config["class_order"][index]
    rule = policy["categories"].get(category)
    if rule is None or float(probabilities[index]) < rule["threshold"]:
        return {"status": "uncertain", "category": None}
    return {"status": "suggestion", "category": category}
