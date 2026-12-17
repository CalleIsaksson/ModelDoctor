"""Test whether scaling telemetry changes by the reference run's range improves classification.

Run from the project root with python -m experiments.reference_range in the
CatBoost GPU training environment (NumPy, CatBoost and scikit-learn).
The comparison uses the published three training-program folds and control.
On those folds the candidate reached 56.40% accuracy and 0.4357 macro F1.
The saved control reached 57.29% and 0.4384. The candidate stopped at this gate.
"""

import json

from research.experiments.paired_improvement_experiments import (
    ROOT, GroupKFold, aligned_probabilities, checked_rows, model_for, np,
    pair_matrix, procedural_reference_pairs, records, select_references, view,
)
from src.modeldoctor.telemetry.fault_data import DYNAMIC_FEATURES, FAULT_LABELS
from src.modeldoctor.inference.fault_metrics import classification_metrics


def range_features(paired, keys):
    target_delta = view(paired, len(keys), "target_delta")
    reference = paired[:, len(keys):2 * len(keys)]
    extra = []
    for signal in DYNAMIC_FEATURES:
        # All coordinates already use the training pipeline's signed log.
        spread = reference[:, keys.index(f"{signal}_max")] - reference[:, keys.index(f"{signal}_min")]
        for stat in ("mean", "last"):
            difference = paired[:, 2 * len(keys) + keys.index(f"{signal}_{stat}")]
            # Flat reference traces still convey the sign of a measured change.
            extra.append(difference / (np.abs(difference) + spread + 1e-8))
    return np.column_stack([target_delta, *extra])


def main():
    historical = json.loads((ROOT / "research/results/short_approach/paired_improvements/report.json").read_text())
    selected = historical["selected"]
    if selected != "target_delta_synthetic_balanced_400":
        raise ValueError("The saved control uses different training settings")
    control = historical["candidates"][selected]["oof"]
    base, _ = checked_rows(ROOT / "data/deep4ge", "train")
    augmented, _ = checked_rows(ROOT / "data/deep4ge_reference_v1", "train")
    if [r["input_sha256"] for r in augmented[:len(base)]] != [r["input_sha256"] for r in base]:
        raise ValueError("Original training rows differ between snapshots")
    manifest = json.loads((ROOT / "data/reference_faults_v1/collection_manifest.json").read_text())
    extra, extra_refs = procedural_reference_pairs(augmented[len(base):], manifest)
    rows, refs, _ = select_references(base)
    paired, keys = pair_matrix(rows, refs)
    x = range_features(paired, keys)
    aux = range_features(pair_matrix(extra, extra_refs, keys)[0], keys)
    y = np.array([r["diagnosis"] for r in rows])
    aux_y = np.array([r["diagnosis"] for r in extra])
    groups = [r["source_group"] for r in rows]
    guesses = np.empty(len(y), dtype=object)
    for fold, (fit, held) in enumerate(GroupKFold(3).split(x, y, groups), 1):
        model = model_for("balanced", 400)
        model.fit(np.concatenate([x[fit], aux]), np.concatenate([y[fit], aux_y]))
        p = aligned_probabilities(model, x[held], 400)
        guesses[held] = np.array(FAULT_LABELS)[p.argmax(axis=1)]
        print(f"Finished training-program fold {fold}/3", flush=True)
    candidate = classification_metrics(records(rows, guesses))
    for name, result in (("saved control", control), ("reference range", candidate)):
        print(name, f"accuracy {result['accuracy']:.4f}, macro F1 {result['macro_f1']:.4f},",
              f"hyperparameter recall {result['per_label']['hyperparameter_fault']['recall']:.4f}")
    # Only advance a candidate that improves both overall correctness and
    # average class F1 on the grouped development comparison.
    if not all(candidate[k] > control[k] for k in ("accuracy", "macro_f1")):
        return
    validation, _ = checked_rows(ROOT / "data/deep4ge", "validation")
    if set(groups) & {r["source_group"] for r in validation}:
        raise ValueError("Program overlap with development validation")
    val, val_refs, skipped = select_references(validation)
    if skipped:
        raise ValueError("Missing validation references")
    model = model_for("balanced", 400)
    model.fit(np.concatenate([x, aux]), np.concatenate([y, aux_y]))
    val_x = range_features(pair_matrix(val, val_refs, keys)[0], keys)
    metrics = classification_metrics(records(val, model.predict(val_x).ravel()))
    print(f"Reused development accuracy {metrics['accuracy']:.4f}, macro F1 {metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
