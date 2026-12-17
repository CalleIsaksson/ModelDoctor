"""Continue ModelDoctor's LoRA on balanced program replay, including sparse logs.

Each run saves a separate adapter and optimizer state. Real incident evidence
never enters this training path.
"""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace

from research.experiments.finetune_six_categories import ACTIVE, ROOT, SOURCE, rows
from src.modeldoctor.inference.fault_classifier import build_classifier_loader, encode_rows, load_classification_base, load_saved_classifier, score_loader
from src.modeldoctor.telemetry.fault_data import DYNAMIC_FEATURES, FAULT_LABELS
from src.modeldoctor.inference.fault_metrics import classification_metrics
from research.experiments.train_fault_classifier import reproducibility

import torch
from torch.nn import functional as F
from peft import PeftModel, prepare_model_for_kbit_training
from transformers import AutoTokenizer


def curves_only(row):
    missing = dict.fromkeys(("first", "last", "min", "max", "mean"), None)
    missing["missing"] = int(row["num_epochs"])
    return {**row, "dynamic_features": json.dumps({name: missing for name in DYNAMIC_FEATURES})}


def class_programs(records):
    grouped = {label: defaultdict(list) for label in ACTIVE}
    for row in records:
        grouped[row["diagnosis"]][row["source_group"]].append(row)
    return grouped


def replay(records, steps, seed, focus=(), matched_records=()):
    grouped = class_programs(records)
    matched = class_programs(matched_records) if matched_records else None
    matched_rng = random.Random(seed)
    rng = random.Random(seed)
    selected = []
    for step in range(steps):
        labels = list(ACTIVE)
        rng.shuffle(labels)
        for i, label in enumerate(labels):
            groups = grouped[label]
            row = rng.choice(groups[rng.choice(sorted(groups))])
            mask_signals = (step + i) % 2 == 0 or (label in focus and step % 3 != 2)
            if mask_signals:
                if matched is not None:
                    pairs = matched[label]
                    row = matched_rng.choice(pairs[matched_rng.choice(sorted(pairs))])
                selected.append(curves_only(row))
            else:
                selected.append({key: value for key, value in row.items() if key != "trusted_reference"})
    return selected


def evidence_replay(single_rows, measured_pairs, steps, seed):
    single, pairs = class_programs(single_rows), class_programs(measured_pairs)
    if any(not groups for groups in pairs.values()):
        raise ValueError("Every active class needs measured training pairs.")
    rng = random.Random(seed)
    selected = []
    for step in range(steps):
        labels = list(ACTIVE)
        rng.shuffle(labels)
        for i, label in enumerate(labels):
            slot = (step + i) % len(ACTIVE)
            source = pairs if slot < 4 else single
            programs = source[label]
            row = rng.choice(programs[rng.choice(sorted(programs))])
            if slot == 0:
                row = curves_only({**row, "trusted_reference": curves_only(row["trusted_reference"])})
            if slot == 4:
                row = curves_only(row)
            selected.append(row)
    return selected


def validation_sample(records, seed, per_label=20):
    rng = random.Random(seed)
    selected = []
    for groups in class_programs(records).values():
        pools = list(groups.values())
        for pool in pools:
            rng.shuffle(pool)
        rng.shuffle(pools)
        selected.extend([pool[i] for i in range(max(map(len, pools))) for pool in pools if i < len(pool)][:per_label])
    return selected


def evaluate(model, tokenizer, records, args):
    result = {}
    for name, inputs in (("full_telemetry", records), ("curves_only", [curves_only(row) for row in records])):
        _, scores = score_loader(model, build_classifier_loader(inputs, tokenizer, args))
        for row in scores:
            row["predicted_diagnosis"] = max(ACTIVE, key=lambda label: row["probabilities"][FAULT_LABELS.index(label)])
        metrics = classification_metrics(scores)
        result[name] = {key: metrics[key] for key in ("examples", "accuracy", "macro_f1", "per_label")}
    return result


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--resume", help="Prior run name and its saved optimizer state")
    parser.add_argument("--focus", nargs="+", choices=ACTIVE, default=[],
                        help="Give these classes more practice with curves alone.")
    parser.add_argument("--reference-curves", action="store_true",
                        help="Include a measured reference curve on masked training examples.")
    parser.add_argument("--matched-references", action="store_true",
                        help="Use controlled same-task interventions for the masked examples.")
    parser.add_argument("--paired-evidence", action="store_true",
                        help="Continue on measured matched pairs and their numeric differences.")
    parser.add_argument("--learning-rate-scale", type=float, default=1.0)
    opts = parser.parse_args()
    if opts.steps < 1 or any(value and (not value.isascii() or not value.replace("_", "").isalnum())
                            for value in (opts.run, opts.resume)):
        parser.error("Specify a positive step count and run names with letters, digits or underscores.")
    if opts.matched_references and not opts.reference_curves:
        parser.error("Matched references require --reference-curves.")
    if opts.paired_evidence and (opts.reference_curves or opts.focus):
        parser.error("Select one paired-input or targeted replay method.")
    if not math.isfinite(opts.learning_rate_scale) or opts.learning_rate_scale <= 0:
        parser.error("The learning rate scale must be finite and positive.")
    output = ROOT / "models" / opts.run
    report = ROOT / "research/results" / opts.run
    state_dir = ROOT / "runs" / opts.run
    if any(path.exists() for path in (output, report, state_dir)):
        raise FileExistsError("Use a new run name.")
    prior_steps = 0
    source = ROOT / "models" / opts.resume if opts.resume else SOURCE
    settings = json.loads((source / "modeldoctor_config.json").read_text())
    if opts.resume:
        prior_steps = settings["replay_total_steps"]
    reproducibility(42 + prior_steps)
    torch.set_num_threads(2)
    args = SimpleNamespace(max_length=settings["max_length"], batch_size=3, eval_batch_size=6, seed=42)
    training, validation = rows("train"), rows("validation")
    if {r["source_group"] for r in training} & {r["source_group"] for r in validation}:
        raise ValueError("Program leak.")
    valid = validation_sample(validation, 2026)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True, padding_side="right")
    base = load_classification_base(settings["base_model"], tokenizer, revision=settings["base_model_revision"])
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True,
                                          gradient_checkpointing_kwargs={"use_reentrant": False})
    model = PeftModel.from_pretrained(base, source, is_trainable=True)
    if opts.resume:
        parent_report = json.loads((ROOT / "research/results" / opts.resume / "comparison.json").read_text())
        if (parent_report["adapter_sha256"] != digest(source / "adapter_model.safetensors")
                or parent_report["validation_ids"] != [r["example_id"] for r in valid]):
            raise ValueError("Prior results do not match this adapter and validation sample.")
        baseline = parent_report["candidate"]
    else:
        baseline = evaluate(model, tokenizer, valid, args)
    print("Before continuation", {k: (v["accuracy"], v["macro_f1"]) for k, v in baseline.items()}, flush=True)
    matched = []
    if opts.reference_curves:
        from research.experiments.paired_replay_inputs import controlled_rows, messages, with_references
        training = with_references(training)
        if opts.matched_references:
            matched = controlled_rows("train", ACTIVE, include_reference=True)
    paired_training_sha = None
    if opts.paired_evidence:
        from research.experiments.paired_evidence_benchmark import OUTPUT, load_records
        from research.experiments.paired_replay_inputs import evidence_messages
        examples = evidence_replay(training, load_records("train"), opts.steps, 42 + prior_steps)
        paired_training_sha = digest(OUTPUT / "train.json")
        encoded = encode_rows(examples, tokenizer, args.max_length, message_builder=evidence_messages)
    else:
        examples = replay(training, opts.steps, 42 + prior_steps, opts.focus, matched_records=matched)
        encoded = (encode_rows(examples, tokenizer, args.max_length, message_builder=messages)
                   if opts.reference_curves else None)
    train = build_classifier_loader(examples, tokenizer, args, encoded=encoded)
    idx = torch.tensor([FAULT_LABELS.index(label) for label in ACTIVE], device=model.device)
    label_map = torch.full((len(FAULT_LABELS),), -1, device=model.device, dtype=torch.long)
    label_map[idx] = torch.arange(len(ACTIVE), device=model.device)
    parameters = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": [p for name, p in parameters if ".score." not in name], "lr": 3e-6},
        {"params": [p for name, p in parameters if ".score." in name], "lr": 1e-5},
    ], weight_decay=.02)
    learning_rates = [group["lr"] * opts.learning_rate_scale for group in optimizer.param_groups]
    if opts.resume:
        state = torch.load(ROOT / "runs" / opts.resume / "optimizer.pt", weights_only=True, map_location="cpu")
        if state["steps"] != prior_steps or state["adapter_sha256"] != digest(source / "adapter_model.safetensors"):
            raise ValueError("Optimizer state belongs to a different adapter.")
        optimizer.load_state_dict(state["optimizer"])
    if opts.learning_rate_scale != 1.0:
        for group, rate in zip(optimizer.param_groups, learning_rates):
            group["lr"] = rate
    print("Learning rates", [group["lr"] for group in optimizer.param_groups], flush=True)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for batch_number, batch in enumerate(train, 1):
        target = label_map[batch.pop("class_labels").to(model.device)]
        batch = {key: value.to(model.device) for key, value in batch.items()}
        logits = model(**batch, use_cache=False).logits.float().index_select(1, idx)
        loss = F.cross_entropy(logits, target, label_smoothing=.03)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss.")
        (loss / 2).backward()
        if batch_number % 2 == 0:
            torch.nn.utils.clip_grad_norm_([p for _, p in parameters], 1., error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if batch_number % 24 == 0 or batch_number == 2 * opts.steps:
                print(f"Optimizer step {batch_number // 2}/{opts.steps}. Loss {loss.item():.3f}", flush=True)
    output.mkdir()
    state_dir.mkdir()
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    settings.update(replay_total_steps=prior_steps + opts.steps, replay_focus=opts.focus,
                    replay_reference_curves=opts.reference_curves, replay_matched_references=opts.matched_references,
                    replay_paired_training_sha256=paired_training_sha,
                    replay_learning_rates=[group["lr"] for group in optimizer.param_groups],
                    active_labels=list(ACTIVE),
                    continuation_source=source.name,
                    note="Experimental log-based continuation, evaluated over six masked output classes.")
    (output / "modeldoctor_config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    sha = digest(output / "adapter_model.safetensors")
    torch.save({"steps": settings["replay_total_steps"], "adapter_sha256": sha,
                "optimizer": optimizer.state_dict()}, state_dir / "optimizer.pt")
    del optimizer, model, base
    torch.cuda.empty_cache()
    resumed, tokenizer, _ = load_saved_classifier(output)
    candidate = evaluate(resumed, tokenizer, valid, args)
    report.mkdir()
    result = {"adapter_sha256": sha, "steps": opts.steps, "focus": opts.focus,
              "reference_curves": opts.reference_curves, "matched_references": opts.matched_references,
              "paired_training_sha256": paired_training_sha, "learning_rates": settings["replay_learning_rates"],
              "baseline": baseline, "candidate": candidate,
              "validation": "Fixed 20 rows per assigned category from reused, program-disjoint development. Same rows before and after a fresh adapter reload. No real incident used for fitting or selection.",
              "validation_ids": [r["example_id"] for r in valid]}
    (report / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print("After reload", {k: (v["accuracy"], v["macro_f1"]) for k, v in candidate.items()}, flush=True)


if __name__ == "__main__":
    main()
