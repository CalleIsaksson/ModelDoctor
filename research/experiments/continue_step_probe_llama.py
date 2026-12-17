"""Continue the existing LoRA with measured steps, then evaluate its frozen policy."""

import argparse
import gc
import json
from types import SimpleNamespace

import torch
from peft import PeftModel, prepare_model_for_kbit_training
from torch.nn.functional import cross_entropy
from transformers import AutoTokenizer

from research.experiments.evaluate_paired_evidence import category_cutoffs, metrics, predict, selective
from research.experiments.fit_step_diagnostics import OUTPUT, check_separation, load, save, verify_freeze
from research.experiments.paired_evidence_benchmark import ROOT, load_records, sha
from research.experiments.paired_replay_inputs import evidence_messages
from research.experiments.resume_llama import ACTIVE, evidence_replay, rows
from src.modeldoctor.inference.fault_classifier import build_classifier_loader, encode_rows, load_classification_base, load_saved_classifier
from src.modeldoctor.telemetry.fault_data import FAULT_LABELS
from src.modeldoctor.diagnostics.step_diagnostics import PROBE_SIGNALS
from research.experiments.train_fault_classifier import reproducibility


PARENT = ROOT / "models/llama_paired_evidence_v1"
CANDIDATE = ROOT / "models/llama_step_probe_v1"
STEPS = 36


def step_messages(row):
    messages = evidence_messages(row)
    if "probe" in row:
        lines = ["Optimizer boundary observations below are ordered as target, reference."]
        for key in PROBE_SIGNALS:
            lines.append(f"{key}=[{row['probe'][key]:.4g},{row['reference_probe'][key]:.4g}]")
        messages[1]["content"] += "\n" + "\n".join(lines)
    return messages


def configure():
    torch.set_num_threads(2)
    reproducibility(592)


def fit():
    verify_freeze()
    if CANDIDATE.exists() or (OUTPUT / "llama_training.json").exists():
        raise FileExistsError("Use a new candidate directory before training again.")
    configure()
    train, development = load("train"), load("development")
    check_separation(train, development)
    existing = load_records("train")
    examples = evidence_replay(rows("train"), train * 3 + existing, STEPS, 592)
    examples = [{key: value for key, value in row.items() if key not in {"probe", "reference_probe"}}
                if index % 5 == 0 else row for index, row in enumerate(examples)]
    with_steps = sum("probe" in row for row in examples)
    settings = json.loads((PARENT / "modeldoctor_config.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(PARENT, local_files_only=True, padding_side="right")
    base = load_classification_base(settings["base_model"], tokenizer, revision=settings["base_model_revision"])
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True,
                                          gradient_checkpointing_kwargs={"use_reentrant": False})
    model = PeftModel.from_pretrained(base, PARENT, is_trainable=True)
    args = SimpleNamespace(max_length=settings["max_length"], batch_size=3, eval_batch_size=3, seed=592)
    batches = build_classifier_loader(examples, tokenizer, args,
                                     encoded=encode_rows(examples, tokenizer, args.max_length, message_builder=step_messages))
    active = torch.tensor([FAULT_LABELS.index(label) for label in ACTIVE], device=model.device)
    label_map = torch.full((len(FAULT_LABELS),), -1, device=model.device, dtype=torch.long)
    label_map[active] = torch.arange(len(ACTIVE), device=model.device)
    lora, head = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (head if ".score." in name else lora).append(parameter)
    if not lora or not head:
        raise ValueError("Both LoRA and the classification head must be trainable.")
    optimizer = torch.optim.AdamW([{"params": lora, "lr": 9e-6}, {"params": head, "lr": 3e-5}], weight_decay=.02)
    model.train()
    total_loss = 0.
    for number, batch in enumerate(batches, 1):
        labels = label_map[batch.pop("class_labels").to(model.device)]
        logits = model(**{name: value.to(model.device) for name, value in batch.items()}, use_cache=False).logits
        loss = cross_entropy(logits.float().index_select(1, active), labels, label_smoothing=.03)
        total_loss += float(loss.detach())
        (loss / 2).backward()
        if number % 2 == 0:
            torch.nn.utils.clip_grad_norm_(lora + head, 1., error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if number % 24 == 0:
            print(f"LoRA step {number // 2}/{STEPS}; last-loss mean {total_loss / 24:.4f}", flush=True)
            total_loss = 0.
    model.save_pretrained(CANDIDATE)
    tokenizer.save_pretrained(CANDIDATE)
    settings.update(continuation_source=PARENT.name, replay_total_steps=settings["replay_total_steps"] + STEPS,
                    step_input_version="optimizer_boundary_observations_v1")
    save(CANDIDATE / "modeldoctor_config.json", settings)
    del optimizer, model, base, lora, head
    gc.collect()
    torch.cuda.empty_cache()
    collected = {name: score(directory, development, builder) for name, directory, builder in modes()}
    thresholds = {name: category_cutoffs(predictions) for name, predictions in collected.items()}
    training = {"steps": STEPS, "examples": len(examples), "with_step_measurements": with_steps,
                "freeze_sha256": sha(OUTPUT / "freeze.json"), "candidate_sha256": sha(CANDIDATE / "adapter_model.safetensors"),
                "parent_sha256": sha(PARENT / "adapter_model.safetensors"), "thresholds": thresholds,
                "development": evaluate(collected, thresholds)}
    save(OUTPUT / "llama_training.json", training)


def modes():
    return (("parent", PARENT, evidence_messages),
            ("continued_with_steps", CANDIDATE, step_messages),
            ("continued_without_steps", CANDIDATE, evidence_messages))


def score(directory, data, builder):
    model, tokenizer, settings = load_saved_classifier(directory)
    results = predict(model, tokenizer, settings, data, builder)
    return results


def evaluate(scored, thresholds):
    report = {}
    for name, predictions in scored.items():
        accuracy = metrics(predictions)
        chosen = selective(predictions, thresholds[name])
        report[name] = {"metrics": accuracy, "selective": chosen}
        print(f"{name}: accuracy {accuracy['accuracy']:.1%}, macro F1 {accuracy['macro_f1']:.3f}, "
              f"suggestions {chosen['correct']}/{chosen['suggestions']}", flush=True)
    return report


def held_out():
    verify_freeze()
    trained = load("llama_training")
    if (trained["candidate_sha256"] != sha(CANDIDATE / "adapter_model.safetensors")
            or trained["parent_sha256"] != sha(PARENT / "adapter_model.safetensors")
            or trained["freeze_sha256"] != sha(OUTPUT / "freeze.json")):
        raise ValueError("The evaluation inputs changed after development.")
    data = load("reserved")
    check_separation(load("train"), load("development"), data)
    scored = {name: score(directory, data, builder) for name, directory, builder in modes()}
    save(OUTPUT / "llama_heldout.json", {"training_sha256": sha(OUTPUT / "llama_training.json"),
         "results": evaluate(scored, trained["thresholds"]), "predictions": scored})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "reserved"))
    {"fit": fit, "reserved": held_out}[parser.parse_args().phase]()
