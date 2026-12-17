"""Verify the frozen step policy alongside both routes of the saved hybrid."""

import json

from research.experiments.fit_step_diagnostics import OUTPUT, load, metrics, save, verify_freeze
from research.experiments.paired_evidence_benchmark import ROOT, sha
from src.modeldoctor.inference.fault_classifier import predict_classifier_rows
from src.modeldoctor.inference.hybrid_inference import HybridModel, decide


HYBRID = ROOT / "models/modeldoctor_hybrid_v2"
ADAPTER = ROOT / "models/modeldoctor_overnight_v5"


def main():
    verify_freeze()
    rows = load("reserved")
    telemetry = load("llama_comparison")["predictions"]
    model = HybridModel(HYBRID, ADAPTER)
    if model.policy["hyper_min_score"] is not None or any(
        model.score_hyper(row, row["trusted_reference"], {}, {})[0] != 0 for row in rows
    ):
        raise ValueError("This unconfigured-log benchmark requires the configured hyperparameter route.")
    direct = predict_classifier_rows(model.model, model.tokenizer, rows, model.settings["max_length"], batch_size=4)
    predictions = []
    for row, score, fallback in zip(rows, direct, telemetry, strict=True):
        if row["example_id"] != score["example_id"] or row["example_id"] != fallback["example_id"]:
            raise ValueError("Mismatched test example.")
        initial, _ = decide(0, score["probabilities"], model.policy)
        old = initial or fallback["baseline"]
        predictions.append({**fallback, "baseline": old, "combined": fallback["step_probe"] or old,
                            "primary_llama": initial})

    known_pairs = ROOT / "research/results/hybrid_reversal_v1/test_v2_pairs.json"
    checks = []
    for pair in json.loads(known_pairs.read_text(encoding="utf-8")):
        if pair["category"] != "hyperparameter_fault":
            continue
        hyper, source = model.predict(pair["target"], pair["reference"], pair["target_config"],
                                      pair["reference_config"], intervention_only=True)
        if (hyper, source) not in ((None, None), ("hyperparameter_fault", "catboost")):
            raise ValueError("The hyperparameter route returned an unsupported result.")
        checks.append({"example_id": pair["id"], "harmful": pair["harmful_hyperparameter"],
                       "category": hyper, "source": source})
    totals = metrics(predictions)
    save(OUTPUT / "complete_hybrid.json", {"metrics": totals, "predictions": predictions,
         "scope": "The original Llama decision precedes the frozen Llama telemetry fallback on unconfigured runs. A measured step suggestion takes precedence when enabled.",
         "reference_adapter_sha256": sha(ADAPTER / "adapter_model.safetensors"),
         "hybrid_policy_sha256": sha(HYBRID / "policy.json"), "telemetry_result_sha256": sha(OUTPUT / "llama_comparison.json"),
         "catboost_checks": checks})
    print(json.dumps(totals, indent=2), flush=True)


if __name__ == "__main__":
    main()
