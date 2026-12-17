"""Compare a six-way head with and without embeddings from the continued Llama."""

import json

import torch
from safetensors.torch import load_file, save_file

from research.experiments.continue_step_probe_llama import CANDIDATE, configure
from research.experiments.evaluate_paired_evidence import category_cutoffs, selective
from research.experiments.fit_paired_evidence_head import assess, evidence_projection, features, representations
from research.experiments.fit_step_diagnostics import OUTPUT, check_separation, load, save, verify_freeze
from research.experiments.paired_evidence_benchmark import sha
from research.experiments.resume_llama import ACTIVE
from src.modeldoctor.inference.fault_classifier import load_saved_classifier
from src.modeldoctor.inference.paired_inference import _load_local_dependencies
from src.modeldoctor.diagnostics.step_diagnostics import probe_features


VARIANTS = ("measurements", "measurements_and_llama")


def collect(rows, model, tokenizer, settings):
    embedding, observed = representations(model, tokenizer, settings, rows)
    step_values = [probe_features(row["probe"], row["reference_probe"]) for row in rows]
    return embedding, torch.cat((observed, torch.tensor(step_values)), dim=1)


def fit():
    _load_local_dependencies()
    from research.experiments.validate_hybrid import fit_head

    verify_freeze()
    configure()
    report_path = OUTPUT / "llama_head_trials.json"
    if report_path.exists() or any((CANDIDATE / f"{name}.safetensors").exists() for name in VARIANTS):
        raise FileExistsError("Use a fresh staging directory for the head experiment.")
    train, dev = load("train"), load("development")
    check_separation(train, dev)
    model, tokenizer, settings = load_saved_classifier(CANDIDATE)
    train_embedding, train_observed = collect(train, model, tokenizer, settings)
    dev_embedding, dev_observed = collect(dev, model, tokenizer, settings)
    labels = torch.tensor([ACTIVE.index(row["diagnosis"]) for row in train])
    frozen, development = {}, {}
    for name in VARIANTS:
        train_repr = train_embedding if name == "measurements_and_llama" else train_embedding[:, :0]
        dev_repr = dev_embedding if name == "measurements_and_llama" else dev_embedding[:, :0]
        projection = evidence_projection(train_repr, train_observed)
        fitted = fit_head(features(train_repr, train_observed, projection), labels)
        head = {**projection, **fitted}
        result = assess(dev, dev_repr, dev_observed, head, 0)
        cutoffs = category_cutoffs(result["predictions"])
        development[name] = {"metrics": result["metrics"], "selective": selective(result["predictions"], cutoffs)}
        artifact = CANDIDATE / f"{name}.safetensors"
        save_file({key: value.contiguous() for key, value in head.items()}, str(artifact))
        frozen[name] = {"thresholds": cutoffs, "head_sha256": sha(artifact)}
    manifest = CANDIDATE / "readout_trial.json"
    save(manifest, {"variants": frozen, "adapter_sha256": sha(CANDIDATE / "adapter_model.safetensors"),
                    "data_freeze_sha256": sha(OUTPUT / "freeze.json")})

    heldout = load("reserved")
    check_separation(train, dev, heldout)
    embedding, observed = collect(heldout, model, tokenizer, settings)
    locked = json.loads(manifest.read_text(encoding="utf-8"))
    evaluation = {}
    for name in VARIANTS:
        reprs = embedding if name == "measurements_and_llama" else embedding[:, :0]
        artifact = CANDIDATE / f"{name}.safetensors"
        cutoff = locked["variants"][name]
        if sha(artifact) != cutoff["head_sha256"]:
            raise ValueError(f"Frozen readout changed: {name}")
        result = assess(heldout, reprs, observed, load_file(str(artifact)), cutoff["thresholds"])
        evaluation[name] = result
        chosen = result["selective"]
        print(f"{name}: accuracy {result['metrics']['accuracy']:.1%}, "
              f"suggestions {chosen['correct']}/{chosen['suggestions']}", flush=True)
    save(report_path, {"freeze": locked, "development": development, "held_out": evaluation,
                       "reserved_sha256": sha(OUTPUT / "reserved.json"),
                       "scope": "Exploratory comparison on the same reserve as the locked optimizer-step benchmark."})


if __name__ == "__main__":
    fit()
