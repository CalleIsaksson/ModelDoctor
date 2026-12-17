"""Continue the existing Llama adapter on the six categories assigned to it.

This short, fixed-budget experiment saves a separate artifact. Development
validation is used only for comparison after training; it has been reused in
previous experiments and cannot establish independent generalization.
"""
import csv
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from peft import PeftModel, prepare_model_for_kbit_training
from transformers import AutoTokenizer

from src.modeldoctor.inference.fault_classifier import build_classifier_loader, load_classification_base
from src.modeldoctor.telemetry.fault_data import FAULT_LABELS, input_hash
from src.modeldoctor.inference.fault_metrics import classification_metrics
from research.experiments.train_fault_classifier import reproducibility


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "models/modeldoctor_overnight_v5"
OUTPUT = ROOT / "models/modeldoctor_six_category_trial_v1"
RESULTS = ROOT / "research/results/six_category_trial_v1"
DATA = ROOT / "data/deep4ge_overnight_v1"
ACTIVE = tuple(label for label in FAULT_LABELS if label not in {"activation_fault", "hyperparameter_fault"})
STEPS = 100


def rows(split):
    path = DATA / f"modeldoctor_{split}.csv"
    report = json.loads((DATA / "preparation_report.json").read_text(encoding="utf-8"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != report["csv_sha256"][path.name]:
        raise ValueError("Data snapshot checksum changed")
    with path.open(encoding="utf-8", newline="") as stream:
        data = list(csv.DictReader(stream))
    if any(r["split"] != split or r["input_sha256"] != input_hash(r) for r in data):
        raise ValueError("Invalid split or input checksum")
    return [r for r in data if r["diagnosis"] in ACTIVE]


def main():
    if OUTPUT.exists() or RESULTS.exists():
        raise FileExistsError("Trial already exists")
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    reproducibility(42)
    torch.set_num_threads(2)
    settings = json.loads((SOURCE / "modeldoctor_config.json").read_text(encoding="utf-8"))
    training, validation = rows("train"), rows("validation")
    if {r["source_group"] for r in training} & {r["source_group"] for r in validation}:
        raise ValueError("Program overlap")
    tokenizer = AutoTokenizer.from_pretrained(SOURCE, local_files_only=True, padding_side="right")
    base = load_classification_base(settings["base_model"], tokenizer, revision=settings["base_model_revision"])
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True,
                                          gradient_checkpointing_kwargs={"use_reentrant": False})
    model = PeftModel.from_pretrained(base, SOURCE, is_trainable=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    args = SimpleNamespace(max_length=settings["max_length"], batch_size=4, eval_batch_size=4,
                           seed=42, class_balance_power=.5, group_balance_power=.5)
    train = build_classifier_loader(training, tokenizer, args, training=True)
    active_indices = torch.tensor([FAULT_LABELS.index(label) for label in ACTIVE], device=model.device)
    labels_map = torch.full((len(FAULT_LABELS),), -1, device=model.device, dtype=torch.long)
    labels_map[active_indices] = torch.arange(len(ACTIVE), device=model.device)
    head = [p for n, p in model.named_parameters() if p.requires_grad and ".score." in n]
    if not head:
        raise ValueError("Classification head is not trainable")
    head_ids = {id(p) for p in head}
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids], "lr": 1e-5},
        {"params": head, "lr": 5e-5},
    ], weight_decay=.05)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for step, batch in enumerate(train, 1):
        targets = labels_map[batch.pop("class_labels").to(model.device)]
        logits = model(**{key: value.to(model.device) for key, value in batch.items()}, use_cache=False).logits
        loss = F.cross_entropy(logits.float().index_select(1, active_indices), targets)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if step % 20 == 0:
            print(f"Training {step}/{STEPS}, loss {loss.item():.4f}", flush=True)
        if step == STEPS:
            break
    if step != STEPS:
        raise ValueError("Training did not reach requested steps")
    OUTPUT.mkdir(parents=True)
    RESULTS.mkdir(parents=True)
    model.save_pretrained(OUTPUT)
    tokenizer.save_pretrained(OUTPUT)
    settings.update(active_labels=list(ACTIVE), continuation_steps=STEPS,
                    continuation_source=str(SOURCE.relative_to(ROOT)),
                    note="Experimental scoped six-class continuation; output masking required.")
    (OUTPUT / "modeldoctor_config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    model.eval()
    val = build_classifier_loader(validation, tokenizer, args)
    predicted = []
    with torch.inference_mode():
        for batch in val:
            batch.pop("class_labels")
            logits = model(**{key: value.to(model.device) for key, value in batch.items()}, use_cache=False).logits
            predicted.extend(logits.float().index_select(1, active_indices).argmax(-1).cpu().tolist())
    records = [{"example_id": r["example_id"], "source_group": r["source_group"],
                "expected_diagnosis": r["diagnosis"], "predicted_diagnosis": ACTIVE[i]}
               for r, i in zip(validation, predicted)]
    result = {"steps": STEPS, "training_examples": len(training), "validation_examples": len(validation),
              "metrics": classification_metrics(records),
              "note": "Previously reused validation. Six assigned categories only; hyperparameter and activation excluded. Model saved before scoring."}
    (RESULTS / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (RESULTS / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps({"accuracy": result["metrics"]["accuracy"], "macro_f1": result["metrics"]["macro_f1"]}), flush=True)


if __name__ == "__main__":
    main()
