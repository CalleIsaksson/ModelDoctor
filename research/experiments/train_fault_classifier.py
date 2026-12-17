"""Train a direct, eight-class QLoRA classifier, selecting by validation macro F1."""

import argparse
import csv
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time
from types import SimpleNamespace

from src.modeldoctor.inference.classifier_inputs import INPUT_VERSION, classification_messages
from src.modeldoctor.inference.fault_classifier import (TASK, add_classification_adapter, build_classifier_loader,
    classification_loss, classifier_validation, encode_rows, load_classification_base,
    load_saved_classifier, predict_classifier_rows, score_loader)
from src.modeldoctor.telemetry.fault_data import FAULT_LABELS, INPUT_COLUMNS, input_hash
from src.modeldoctor.inference.fault_metrics import classification_metrics
from research.experiments.train import DEFAULT_MODEL, data_provenance, representative_subset, train_adapters, training_controls


ROOT = Path(__file__).resolve().parents[2]
SOURCES = ("research/experiments/train_fault_classifier.py", "src/modeldoctor/inference/fault_classifier.py", "src/modeldoctor/inference/classifier_inputs.py", "research/experiments/train.py",
           "src/modeldoctor/telemetry/fault_data.py", "src/modeldoctor/inference/fault_metrics.py", "research/experiments/training_checkpoints.py", "research/experiments/training_validation.py")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/deep4ge")
    parser.add_argument("--adapter-dir", type=Path, default=ROOT / "models/modeldoctor_deep4ge_v4_classifier")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "research/results/deep4ge_v4_classifier")
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--head-learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-steps", type=int, default=150)
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="cosine")
    parser.add_argument("--class-balance-power", type=float, default=0.5)
    parser.add_argument("--group-balance-power", type=float, default=0.5)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.1)
    parser.add_argument("--validation-every", type=int, default=250)
    parser.add_argument("--early-stopping-patience", type=int, default=4)
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.002)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--stop-after-steps", type=int)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--allow-nondeterministic", action="store_true")
    args = parser.parse_args()
    args.selection_metric = "macro_f1"
    args.checkpoint_dir = args.checkpoint_dir or args.adapter_dir.with_name(args.adapter_dir.name + "_checkpoints")
    if min(args.epochs, args.batch_size, args.eval_batch_size, args.gradient_accumulation,
           args.max_length, args.validation_every, args.checkpoint_every, args.rank) < 1:
        parser.error("Epochs, batch sizes, lengths, rank and intervals must be positive.")
    if any(not math.isfinite(value) or value <= 0 for value in (args.learning_rate, args.head_learning_rate)):
        parser.error("Learning rates must be finite and positive.")
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in
           (args.class_balance_power, args.group_balance_power, args.lora_dropout)):
        parser.error("Sampling powers and dropout must be between zero and one.")
    if args.weight_decay < 0 or args.warmup_steps < 0 or args.early_stopping_patience < 0 or args.early_stopping_min_delta < 0:
        parser.error("Decay, warmup, patience and minimum delta cannot be negative.")
    if args.resume_from and args.preflight:
        parser.error("A preflight must not resume a production checkpoint.")
    return args


def development_data(directory):
    report = data_provenance(directory)  # Test bytes are hashed, never scored or parsed here.
    result, ids, groups, inputs = {}, set(), set(), set()
    for split in ("train", "validation"):
        with (directory / f"modeldoctor_{split}.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if not rows or {row["diagnosis"] for row in rows} != set(FAULT_LABELS):
            raise ValueError(f"All eight targets are required in {split}.")
        new_ids, new_groups = {row["example_id"] for row in rows}, {row["source_group"] for row in rows}
        new_inputs = {input_hash(row) for row in rows}
        if len(new_ids) != len(rows) or ids & new_ids or groups & new_groups or inputs & new_inputs:
            raise ValueError("Development data leaks examples, source programs or identical inputs.")
        if any(row["split"] != split or row["input_sha256"] != input_hash(row) for row in rows):
            raise ValueError("Invalid input hash or split metadata.")
        ids.update(new_ids)
        groups.update(new_groups)
        inputs.update(new_inputs)
        result[split] = rows
    return result, report


def reproducibility(seed, allow_nondeterministic=False):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(not allow_nondeterministic)
    return {"torch_version": str(torch.__version__), "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cudnn_benchmark": False, "cudnn_deterministic": True, "matmul_tf32": False,
            "CUBLAS_WORKSPACE_CONFIG": os.environ["CUBLAS_WORKSPACE_CONFIG"]}


def model_and_tokenizer(args):
    import torch
    from transformers import AutoTokenizer
    if not args.cpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing to silently train on CPU.")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, local_files_only=True, padding_side="right")
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    base = load_classification_base(args.model_id, tokenizer, cpu=args.cpu)
    revision = getattr(base.config, "_commit_hash", None)
    model = add_classification_adapter(base, args.rank, args.lora_dropout, args.cpu)
    model.print_trainable_parameters()
    return model, tokenizer, revision


def preflight(args, data, metadata, model, tokenizer, encoded_train):
    import torch
    longest = sorted(range(len(encoded_train)), key=lambda index: len(encoded_train[index]["input_ids"]), reverse=True)[:4]
    rows = [data["train"][index] for index in longest] + representative_subset(data["train"], 32, args.seed)
    probe_args = SimpleNamespace(**vars(args))
    probe_args.eval_batch_size = min(args.eval_batch_size, 2)
    loader = build_classifier_loader(rows, tokenizer, probe_args, True)
    head = [p for name, p in model.named_parameters() if p.requires_grad and ".score." in name]
    head_ids = {id(p) for p in head}
    adapter = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    optimizer = torch.optim.AdamW([{"params": adapter, "lr": args.learning_rate},
                                   {"params": head, "lr": args.head_learning_rate}], weight_decay=args.weight_decay)
    before = [p.detach().clone() for p in head]
    torch.cuda.reset_peak_memory_stats() if not args.cpu else None
    model.train()
    losses, examples = [], 0
    started = time.perf_counter()
    for index, batch in enumerate(loader):
        loss, _ = classification_loss(model, batch)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite preflight classification loss.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(loss.item())
        examples += len(batch["class_labels"])
        if index == 3:
            break
    if all(torch.equal(old, new) for old, new in zip(before, head)):
        raise ValueError("The classification head did not update.")
    if not any(p.detach().abs().max() > 0 for name, p in model.named_parameters() if "lora_B" in name):
        raise ValueError("The LoRA adapter did not update.")
    model.eval()
    elapsed = time.perf_counter() - started
    reload_rows = rows[:args.eval_batch_size]
    expected = predict_classifier_rows(model, tokenizer, reload_rows, args.max_length, batch_size=args.eval_batch_size)
    peak = {"allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "reserved_mib": torch.cuda.max_memory_reserved() / 2**20} if not args.cpu else {}
    probe_dir = args.results_dir / "preflight"
    probe_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="classifier_reload_", dir=probe_dir) as temporary:
        path = Path(temporary)
        model.save_pretrained(path)
        tokenizer.save_pretrained(path)
        save(path / "modeldoctor_config.json", metadata)
        del optimizer, before, adapter, head
        gc.collect()
        from safetensors.torch import load_file
        saved = load_file(str(path / "adapter_model.safetensors"))
        if not any("score" in name for name in saved) or not any("lora_B" in name for name in saved):
            raise ValueError("Serialized classifier omitted its score head or LoRA weights.")
        saved_keys = sorted(saved)
        model.load_adapter(path, adapter_name="reload_probe", is_trainable=False)
        model.set_adapter("reload_probe")
        model.eval()
        reloaded = predict_classifier_rows(model, tokenizer, reload_rows, args.max_length, batch_size=args.eval_batch_size)
        if not torch.allclose(torch.tensor([row["probabilities"] for row in expected]),
                              torch.tensor([row["probabilities"] for row in reloaded]), atol=1e-5, rtol=1e-5):
            raise ValueError("Saved classifier head/adapter did not reproduce the same probabilities.")
    result = {"status": "passed", "task": TASK, "input_version": INPUT_VERSION,
              "classification_head_updated": True, "lora_updated": True,
              "finite_eight_class_loss": losses, "saved_head_and_adapter": True,
              "saved_parameter_keys": saved_keys, "probe_predictions": len(expected),
              "adapter_reload_probabilities_match": True,
              "peak_memory": peak, "training_batch_size": args.batch_size,
              "eval_batch_size": args.eval_batch_size, "training_probe_examples": examples,
              "training_probe_seconds": elapsed, "input_lengths": metadata["input_lengths"],
              "source_sha256": metadata["source_sha256"], "dataset_csv_sha256": metadata["dataset_csv_sha256"],
              "note": "Small training-only probe; not a quality benchmark or the production run. Adapter/head reloaded on the same quantized GPU base; separate CPU integration tests reload a fresh base."}
    save(probe_dir / "gpu_probe.json", result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    args = parse_args()
    os.environ["PYTHONUTF8"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    runtime = reproducibility(args.seed, args.allow_nondeterministic)
    if not args.preflight and args.adapter_dir.exists() and not args.resume_from:
        raise FileExistsError("Choose a fresh adapter directory or resume its own checkpoint.")
    data, report = development_data(args.data_dir)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer, revision = model_and_tokenizer(args)
    encoded = {split: encode_rows(rows, tokenizer, args.max_length) for split, rows in data.items()}
    lengths = {split: {"examples": len(values), "maximum": max(len(row["input_ids"]) for row in values),
                      "mean": sum(len(row["input_ids"]) for row in values) / len(values)} for split, values in encoded.items()}
    metadata = {"task": TASK, "base_model": args.model_id, "base_model_revision": revision,
        "labels": list(FAULT_LABELS), "input_version": INPUT_VERSION, "input_columns": list(INPUT_COLUMNS),
        "curve_points": report["curve_points"], "max_length": args.max_length,
        "source_revision": report["revision"], "dataset_csv_sha256": report["csv_sha256"],
        "training_examples": len(data["train"]), "validation_examples": len(data["validation"]),
        "evaluation_examples": len(data["validation"]), "evaluation_split": "validation", "test_evaluated": False,
        "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size, "gradient_accumulation": args.gradient_accumulation,
        "learning_rate": args.learning_rate, "head_learning_rate": args.head_learning_rate,
        "weight_decay": args.weight_decay, "warmup_steps": args.warmup_steps, "lr_schedule": args.lr_schedule,
        "lora": {"r": args.rank, "alpha": 2 * args.rank, "dropout": args.lora_dropout},
        "training_controls": training_controls(args), "group_balance_power": args.group_balance_power,
        "runtime": runtime, "device": str(model.device), "quantized_4bit": bool(getattr(model, "is_loaded_in_4bit", False)),
        "source_sha256": {name: sha256(ROOT / name) for name in SOURCES},
        "tokenizer_sha256": hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
        "input_lengths": lengths, "objective": "Eight-class cross entropy with 0.03 label smoothing, no language-generation target.",
        "selection_metric": "macro_f1", "preflight": args.preflight}
    signature = {key: value for key, value in metadata.items() if key not in ("input_lengths", "preflight")}
    if args.preflight:
        return preflight(args, data, metadata, model, tokenizer, encoded["train"])
    save(args.results_dir / "run_config.json", metadata)
    train_loader = build_classifier_loader(data["train"], tokenizer, args, True, encoded["train"])
    val_loader = build_classifier_loader(data["validation"], tokenizer, args, False, encoded["validation"])
    training = train_adapters(model, train_loader, val_loader, args, signature,
                              loss_function=classification_loss, validation_function=classifier_validation)
    metadata.update(training)
    if not training["stopped"]:
        args.adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(args.adapter_dir)
        tokenizer.save_pretrained(args.adapter_dir)
        loss, predictions = score_loader(model, val_loader)
        metrics = classification_metrics(predictions)
        metadata.update(finetuned=metrics, selected_validation_class_loss=loss)
        fields = list(predictions[0])
        with (args.results_dir / "finetuned_validation_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows({**row, "probabilities": json.dumps(row["probabilities"])} for row in predictions)
        save(args.results_dir / "finetuned_validation_metrics.json", metrics)
        save(args.adapter_dir / "modeldoctor_config.json", metadata)
        print(f"Direct classifier: accuracy={metrics['accuracy']:.2%}; macro F1={metrics['macro_f1']:.4f}", flush=True)
    save(args.results_dir / "training_report.json", metadata)


if __name__ == "__main__":
    main()
