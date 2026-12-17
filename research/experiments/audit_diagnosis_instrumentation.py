"""Replay held-out predictions with optional training measurements omitted."""

import argparse
from pathlib import Path

from src.modeldoctor.telemetry.analysis_features import enable_local_analysis_dependencies
from src.modeldoctor.inference.cpu_telemetry import MODEL as CPU_MODEL_PATH, CpuTelemetryModel
from research.experiments.audit_incidents import ROOT, digest, save
from research.experiments.train_diagnosis_v2 import ARTIFACT, WORK, load, metrics
from src.modeldoctor.diagnostics.paired_diagnosis_v2 import MODEL_PATH, NO_FAULT, PairedDiagnosisModel
from src.modeldoctor.diagnostics.step_diagnostics import MODEL_PATH as STEP_MODEL_PATH, StepDiagnosticModel


PUBLISHED = ROOT / "research/results/diagnosis_v2"
CONTEXT_KEYS = ("model_context", "reference_context")
OMIT = {
    "without_capacity": ("parameters", "parameterized_modules"),
    "without_regularization": ("dropout_max", "weight_decay_max"),
    "without_summary": None,
}


def omit_context(row, fields):
    if fields is None:
        return {**row, **dict.fromkeys(CONTEXT_KEYS)}
    return {**row, **{key: {name: value for name, value in row[key].items() if name not in fields}
                     for key in CONTEXT_KEYS}}


def audit(heldout):
    freeze_path = PUBLISHED / "freeze.json"
    scores_path = PUBLISHED / "heldout_scores.json"
    published, frozen = load(scores_path), load(freeze_path)
    heldout_sha = digest(heldout)
    checked = {
        "heldout": (heldout_sha, published["benchmark_sha256"]),
        "freeze": (digest(freeze_path), published["freeze_sha256"]),
        "classifier": (digest(MODEL_PATH), frozen["checksums"][(WORK / ARTIFACT).as_posix()]),
        "step_model": (digest(STEP_MODEL_PATH), frozen["checksums"][STEP_MODEL_PATH.relative_to(ROOT).as_posix()]),
        "cpu_fallback": (digest(CPU_MODEL_PATH), frozen["checksums"][CPU_MODEL_PATH.relative_to(ROOT).as_posix()]),
    }
    for name, (actual, expected) in checked.items():
        if actual != expected:
            raise ValueError(f"{name} does not match the published benchmark.")

    rows = load(heldout)
    steps = StepDiagnosticModel()
    model = PairedDiagnosisModel()
    fallback = CpuTelemetryModel()
    variants = {"complete_summary": [], **{name: [] for name in OMIT}, "without_optimizer_steps_cpu": []}
    for row, expected in zip(rows, published["predictions"], strict=True):
        if (row["example_id"] != expected["example_id"] or row["diagnosis"] != expected["diagnosis"]
                or not all(row[key] for key in (*CONTEXT_KEYS, "probe", "reference_probe"))):
            raise ValueError("Expected the original aligned pairs with complete instrumentation.")
        step = steps.predict(row["probe"], row["reference_probe"])
        baseline = step or model.predict(row)
        if baseline != expected["instrumented_after"]:
            raise ValueError(f"Original diagnosis changed for {row['example_id']}.")
        variants["complete_summary"].append(baseline)
        for variant, fields in OMIT.items():
            variants[variant].append(step or model.predict(omit_context(row, fields)))
        # With missing probes, the CPU service uses the previously shipped curve classifier.
        variants["without_optimizer_steps_cpu"].append(fallback.predict(row, row["trusted_reference"]))

    baseline = variants["complete_summary"]
    stats = {}
    for name, decisions in variants.items():
        changes = [(row, before, after) for row, before, after in zip(rows, baseline, decisions, strict=True)
                   if before != after]
        stats[name] = {**metrics(rows, decisions), "changed_decisions": len(changes),
                       "newly_correct": sum(row["diagnosis"] == (after or NO_FAULT) for row, _, after in changes),
                       "newly_wrong": sum(row["diagnosis"] == (before or NO_FAULT) for row, before, _ in changes)}
    return {"pairs": len(rows), "removed_from_both_runs": OMIT, "benchmark_sha256": heldout_sha,
            "published_scores_sha256": digest(scores_path), "model_sha256": checked["classifier"][0],
            "variants": stats}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heldout", type=Path, default=WORK / "heldout.json")
    parser.add_argument("--out", type=Path, default=WORK / "instrumentation_audit.json")
    args = parser.parse_args()
    enable_local_analysis_dependencies()
    result = audit(args.heldout)
    save(args.out, result)
    for name, stats in result["variants"].items():
        print(f"{name}: accuracy {stats['accuracy']:.1%}, macro-F1 {stats['macro_f1']:.3f}, "
              f"{stats['false_alerts_on_controls']} false alerts, {stats['changed_decisions']} changed decisions")
