"""Compare Llama before and after a measured gradient-reset continuation."""

import argparse
import gc
import json
from pathlib import Path
import random
from types import SimpleNamespace

import torch
from peft import PeftModel, prepare_model_for_kbit_training
from torch.nn.functional import cross_entropy
from transformers import AutoTokenizer

from research.experiments.audit_incidents import digest, save
from research.experiments.evaluate_paired_evidence import predict
from research.experiments.fit_gradient_reset import collect_programs, mnist_pairs
from research.experiments.paired_evidence_benchmark import ROOT, load_records
from research.experiments.paired_replay_inputs import evidence_messages
from research.experiments.resume_llama import ACTIVE, evidence_replay, rows
from src.modeldoctor.inference.fault_classifier import build_classifier_loader, encode_rows, load_classification_base, load_saved_classifier
from src.modeldoctor.telemetry.fault_data import DYNAMIC_FEATURES, FAULT_LABELS, log_to_input
from src.modeldoctor.diagnostics.gradient_reset_diagnostics import reset_features
from research.experiments.train_fault_classifier import reproducibility


PARENT = ROOT / "models/llama_paired_evidence_v1"
SEED = 941


def paired_rows(cases):
    observations = []
    for case in cases:
        target, reference = (log_to_input([{**dict.fromkeys(DYNAMIC_FEATURES, ""), **row}
                                          for row in case[key]], case["architecture"])
                             for key in ("target", "reference"))
        rates = reset_features(case["target"], case["reference"])
        if rates is None:
            raise ValueError("Missing or incompatible window measurements")
        observations.append({**target, "trusted_reference": reference, "reset_rates": rates,
                             "example_id": f"{case['program']}_{case['seed']}_{case['case']}",
                             "source_group": case["program"],
                             "diagnosis": "optimization_fault" if case["expected"] else "no_injected_fault"})
    return observations


def reset_messages(row):
    messages = evidence_messages(row)
    if "reset_rates" in row:
        a, b = row["reset_rates"]
        messages[1]["content"] += (
            "\nFraction of intended optimizer update windows with nonzero gradients "
            f"before the first backward call (target, reference): [{a:.4f},{b:.4f}]"
        )
    return messages


def train(candidate):
    if candidate.exists():
        raise FileExistsError(candidate)
    settings = json.loads((PARENT / "modeldoctor_config.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(PARENT, local_files_only=True, padding_side="right")
    examples = paired_rows(collect_programs("train"))
    examples += evidence_replay(rows("train"), load_records("train"), 9, SEED)
    random.Random(SEED).shuffle(examples)
    args = SimpleNamespace(max_length=settings["max_length"], batch_size=3, eval_batch_size=3, seed=SEED)
    batches = build_classifier_loader(examples, tokenizer, args,
                                     encoded=encode_rows(examples, tokenizer, args.max_length, message_builder=reset_messages))
    base = load_classification_base(settings["base_model"], tokenizer, revision=settings["base_model_revision"])
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True,
                                          gradient_checkpointing_kwargs={"use_reentrant": False})
    model = PeftModel.from_pretrained(base, PARENT, is_trainable=True)
    active = torch.tensor([FAULT_LABELS.index(label) for label in ACTIVE], device=model.device)
    label_map = torch.full((len(FAULT_LABELS),), -1, device=model.device, dtype=torch.long)
    label_map[active] = torch.arange(len(ACTIVE), device=model.device)
    lora, head = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            (head if ".score." in name else lora).append(param)
    if not lora or not head or len(batches) % 2:
        raise ValueError("Expected trainable adapter and head with complete gradient accumulation.")
    optimizer = torch.optim.AdamW([{"params": lora, "lr": 9e-6}, {"params": head, "lr": 3e-5}], weight_decay=.02)
    model.train()
    losses = []
    for step, batch in enumerate(batches, 1):
        labels = label_map[batch.pop("class_labels").to(model.device)]
        logits = model(**{name: value.to(model.device) for name, value in batch.items()}, use_cache=False).logits
        loss = cross_entropy(logits.float().index_select(1, active), labels, label_smoothing=.03)
        losses.append(float(loss.detach()))
        (loss / 2).backward()
        if step % 2 == 0:
            torch.nn.utils.clip_grad_norm_(lora + head, 1., error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if step % 12 == 0:
            print(f"LoRA step {step // 2}/{len(batches) // 2}", flush=True)
    model.save_pretrained(candidate)
    tokenizer.save_pretrained(candidate)
    settings.update(continuation_source=PARENT.name, replay_total_steps=settings["replay_total_steps"] + len(batches) // 2,
                    step_input_version="gradient_reset_observations_v1")
    save(candidate / "modeldoctor_config.json", settings)
    return {"steps": len(batches) // 2, "examples": len(examples),
            "examples_with_reset_telemetry": sum("reset_rates" in row for row in examples),
            "first_six_step_mean_loss": sum(losses[:12]) / 12,
            "last_six_step_mean_loss": sum(losses[-12:]) / 12,
            "parent_sha256": digest(PARENT / "adapter_model.safetensors"),
            "candidate_sha256": digest(candidate / "adapter_model.safetensors")}


def score(candidate, work):
    groups = {"heldout": paired_rows(collect_programs("heldout")), "mnist": paired_rows(mnist_pairs(work))}
    result = {}
    for label, path in (("parent", PARENT), ("continued", candidate)):
        model, tokenizer, settings = load_saved_classifier(path)
        result[label] = {}
        for group, examples in groups.items():
            values = predict(model, tokenizer, settings, examples, reset_messages)
            correct = sum(row["expected_diagnosis"] == row["predicted_diagnosis"] for row in values)
            result[label][group] = {"correct": correct, "total": len(values),
                                    "predictions": [{k: row[k] for k in ("example_id", "expected_diagnosis",
                                                                        "predicted_diagnosis", "confidence")} for row in values]}
            print(f"{label} {group}: {correct}/{len(values)}", flush=True)
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Contains the captured MNIST replay")
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    reproducibility(SEED)
    training = train(args.candidate)
    gc.collect()
    torch.cuda.empty_cache()
    save(args.out / "llama_training.json", training)
    save(args.out / "llama_evaluation.json", {"training_sha256": digest(args.out / "llama_training.json"),
                                             "results": score(args.candidate, args.out)})
