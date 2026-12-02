"""Fit and compare small diagnostic heads on the continued Llama adapter."""

import argparse
import json
import random
from types import SimpleNamespace

import torch
from safetensors.torch import load_file, save_file

from experiments.evaluate_paired_evidence import cutoff, metrics, save, selective, unique_records, verify_candidate
from experiments.paired_evidence_benchmark import ROOT, sha
from experiments.paired_replay_inputs import evidence_messages, evidence_values
from experiments.resume_llama import ACTIVE, curves_only
from fault_classifier import build_classifier_loader, encode_rows, load_saved_classifier
from paired_inference import _load_local_dependencies


def readout_paths(name):
    return (ROOT / "results" / name / "readout_development.json",
            ROOT / "models" / name / "paired_readout.safetensors")


def representations(model, tokenizer, settings, rows):
    args = SimpleNamespace(max_length=settings["max_length"], batch_size=8, eval_batch_size=8, seed=42)
    encoded = encode_rows(rows, tokenizer, args.max_length, message_builder=evidence_messages)
    loader = build_classifier_loader(rows, tokenizer, args, encoded=encoded)
    backbone = model.get_base_model().model
    batches = []
    with torch.inference_mode():
        for batch in loader:
            inputs = {key: batch[key].to(model.device) for key in ("input_ids", "attention_mask")}
            hidden = backbone(**inputs, use_cache=False).last_hidden_state
            ends = inputs["attention_mask"].sum(dim=1) - 1
            batches.append(hidden[torch.arange(len(ends), device=model.device), ends].float().cpu())
    observed = torch.tensor([[v for _, values in evidence_values(row) for v in values] for row in rows])
    return torch.cat(batches), observed.sign() * observed.abs().log1p()


def evidence_projection(embedding, observations):
    center = embedding.mean(0)
    _, _, vectors = torch.linalg.svd(embedding - center, full_matrices=False)
    means = observations.nanmean(dim=0).nan_to_num()
    filled = torch.where(observations.isfinite(), observations, means)
    return {"embedding_center": center, "embedding_basis": vectors[:64].T.contiguous(),
            "observed_center": means, "observed_scale": filled.std(dim=0).clamp_min(1e-6)}


def features(embedding, observations, head):
    if "embedding_basis" not in head:
        return embedding
    projected = (embedding - head["embedding_center"]) @ head["embedding_basis"]
    available = observations.isfinite()
    numeric = (torch.where(available, observations, head["observed_center"]) - head["observed_center"])
    numeric = (numeric / head["observed_scale"]).clamp(-8, 8)
    return torch.cat((projected, numeric, numeric.abs(), (~available).float()), dim=1)


def assess(rows, embedding, observations, head, threshold, *, calibrate=False):
    from hybrid_inference import head_probabilities

    probabilities = head_probabilities(features(embedding, observations, head), head)
    scores, guesses = probabilities.max(dim=1)
    predictions = [{"example_id": row["example_id"], "source_group": row["source_group"],
                    "expected_diagnosis": row["diagnosis"], "predicted_diagnosis": ACTIVE[int(guess)],
                    "confidence": float(score), "scores": values.tolist()}
                   for row, score, guess, values in zip(rows, scores, guesses, probabilities, strict=True)]
    if calibrate:
        threshold = cutoff(predictions)
    result = metrics(predictions)
    degraded = [score for row, score in zip(rows, predictions, strict=True)
                if row["diagnosis"] != "no_injected_fault"
                and "reference_assessment" in row and "target_assessment" in row
                and row["reference_assessment"] - row["target_assessment"] >= .05]
    result["degraded_5pp"] = metrics(degraded) if degraded else None
    return {"metrics": result, "selective": selective(predictions, threshold), "predictions": predictions}


def training_examples(rows):
    rng = random.Random(42)
    sparse = []
    for label in ACTIVE:
        examples = [row for row in rows if row["diagnosis"] == label]
        for row in rng.sample(examples, len(examples) // 4):
            sparse.append(curves_only({**row, "trusted_reference": curves_only(row["trusted_reference"])}))
    return rows + sparse


def fit(candidate):
    _load_local_dependencies()
    from experiments.validate_hybrid import fit_head

    verify_candidate(candidate)
    report, artifact = readout_paths(candidate)
    if report.exists() or artifact.exists():
        raise FileExistsError("Use a fresh development readout.")
    train, development = training_examples(unique_records("train")), unique_records("development")
    if {r["source_group"] for r in train} & {r["source_group"] for r in development}:
        raise ValueError("Training and development programs overlap.")
    model, tokenizer, settings = load_saved_classifier(ROOT / "models" / candidate)
    train_embed, train_obs = representations(model, tokenizer, settings, train)
    print(f"Encoded {len(train)} training pairs with Llama", flush=True)
    dev_embed, dev_obs = representations(model, tokenizer, settings, development)
    labels = torch.tensor([ACTIVE.index(row["diagnosis"]) for row in train])
    variants, heads = {}, {}
    for name, projection in (("llama_only", {}), ("llama_with_measurements", evidence_projection(train_embed, train_obs))):
        head = {**fit_head(features(train_embed, train_obs, projection), labels), **projection}
        result = assess(development, dev_embed, dev_obs, head, None, calibrate=True)
        variants[name], heads[name] = result, head
        print(f"{name}: {result['metrics']['accuracy']:.2%} accuracy, {result['metrics']['macro_f1']:.3f} macro F1, "
              f"selective {result['selective']['correct']}/{result['selective']['suggestions']}", flush=True)
    selected = max(variants, key=lambda name: variants[name]["metrics"]["macro_f1"])
    save_file({key: value.contiguous() for key, value in heads[selected].items()}, str(artifact))
    save(report, {"selected": selected, "active_labels": ACTIVE, "candidate": candidate, "training_pairs": len(train),
                  "adapter_sha256": sha(ROOT / "models" / candidate / "adapter_model.safetensors"),
                  "artifact_sha256": sha(artifact), "variants": variants})


def check_readout(candidate, rows, threshold):
    report, artifact = readout_paths(candidate)
    policy = json.loads(report.read_text(encoding="utf-8"))
    path = ROOT / "models" / candidate
    if (sha(path / "adapter_model.safetensors") != policy["adapter_sha256"] or sha(artifact) != policy["artifact_sha256"]
            or list(ACTIVE) != policy["active_labels"]):
        raise ValueError("The saved head does not match the candidate adapter.")
    model, tokenizer, settings = load_saved_classifier(path)
    embedding, observed = representations(model, tokenizer, settings, rows)
    return {"adapter": candidate, "head": policy["selected"],
            **assess(rows, embedding, observed, load_file(str(artifact)), threshold)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True)
    args = parser.parse_args()
    if not args.candidate.isascii() or not args.candidate.replace("_", "").isalnum():
        parser.error("Use a model directory name with letters, digits or underscores.")
    torch.set_num_threads(2)
    fit(args.candidate)
