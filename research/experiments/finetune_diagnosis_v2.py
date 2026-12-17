"""Continue the paired Llama adapter on measured, program-balanced trajectories."""

import random
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from peft import PeftModel, prepare_model_for_kbit_training
from transformers import AutoTokenizer

from src.modeldoctor.telemetry.analysis_features import enable_local_analysis_dependencies
from research.experiments.audit_incidents import digest, save
from research.experiments.paired_replay_inputs import evidence_messages
from research.experiments.train_diagnosis_v2 import LABELS, LLAMA_PARENT, WORK, check_disjoint, load, metrics, sources, training_rows
from src.modeldoctor.inference.fault_classifier import build_classifier_loader, encode_rows, load_classification_base, load_saved_classifier
from src.modeldoctor.telemetry.fault_data import FAULT_LABELS


STEPS = 48
SEED = 110


def balanced_replay(rows):
    rng = random.Random(SEED)
    groups = {label: {} for label in LABELS}
    for row in rows:
        groups[row["diagnosis"]].setdefault(row["source_group"], []).append(row)
    selected = []
    for _ in range(STEPS):
        labels = list(LABELS)
        rng.shuffle(labels)
        for label in labels:
            pools = groups[label]
            selected.append(rng.choice(pools[rng.choice(sorted(pools))]))
    return selected


def loader(rows, tokenizer, settings, batch_size):
    args = SimpleNamespace(max_length=settings["max_length"], batch_size=batch_size, eval_batch_size=batch_size, seed=SEED)
    encoded = encode_rows(rows, tokenizer, args.max_length, message_builder=evidence_messages)
    return build_classifier_loader(rows, tokenizer, args, encoded=encoded)


def class_indexes(device):
    return torch.tensor([FAULT_LABELS.index(label) for label in LABELS], device=device)


def predictions(model, batches):
    idx = class_indexes(model.device)
    model.eval()
    result = []
    with torch.inference_mode():
        for batch in batches:
            inputs = {key: value.to(model.device) for key, value in batch.items() if key != "class_labels"}
            scores = model(**inputs, use_cache=False).logits.float().index_select(1, idx)
            result.extend(LABELS[winner] for winner in scores.argmax(dim=1).tolist())
    return result


def fit(work=WORK):
    if any((work / name).exists() for name in ("llama_adapter", "llama_training.json", "heldout.json", "freeze.json")):
        raise FileExistsError("Use a new experiment directory to continue Llama.")
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    train, development = training_rows(), load(work / "development.json")
    check_disjoint(sources(train), sources(development))
    examples = balanced_replay(train)
    settings = load(LLAMA_PARENT / "modeldoctor_config.json")
    tokenizer = AutoTokenizer.from_pretrained(LLAMA_PARENT, local_files_only=True, padding_side="right")
    base = load_classification_base(settings["base_model"], tokenizer, revision=settings["base_model_revision"])
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True,
                                          gradient_checkpointing_kwargs={"use_reentrant": False})
    model = PeftModel.from_pretrained(base, LLAMA_PARENT, is_trainable=True)
    device = model.device
    dev_batches = loader(development, tokenizer, settings, 8)
    before = metrics(development, predictions(model, dev_batches))
    print(f"Parent development accuracy={before['accuracy']:.4f}, macro-F1={before['macro_f1']:.4f}", flush=True)
    idx = class_indexes(device)
    label_map = torch.full((len(FAULT_LABELS),), -1, device=device, dtype=torch.long)
    label_map[idx] = torch.arange(len(LABELS), device=device)
    parameters = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": [p for name, p in parameters if ".score." not in name], "lr": 1.2e-5},
        {"params": [p for name, p in parameters if ".score." in name], "lr": 4e-5},
    ], weight_decay=.02)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses = []
    for batch_number, batch in enumerate(loader(examples, tokenizer, settings, 3), 1):
        target = label_map[batch.pop("class_labels").to(device)]
        inputs = {key: value.to(device) for key, value in batch.items()}
        logits = model(**inputs, use_cache=False).logits.float().index_select(1, idx)
        loss = F.cross_entropy(logits, target, label_smoothing=.03)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss.")
        (loss / 2).backward()
        losses.append(float(loss.detach()))
        if batch_number % 2 == 0:
            torch.nn.utils.clip_grad_norm_([p for _, p in parameters], 1., error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if batch_number % 24 == 0:
            print(f"Llama optimizer step {batch_number // 2}/{STEPS}. Mean loss {sum(losses[-24:]) / 24:.3f}",
                  flush=True)
    artifact = work / "llama_adapter"
    model.save_pretrained(artifact)
    tokenizer.save_pretrained(artifact)
    config = {**settings, "active_labels": LABELS, "continuation_source": LLAMA_PARENT.name,
              "diagnosis_v2_steps": STEPS}
    save(artifact / "modeldoctor_config.json", config)
    old_sha = digest(LLAMA_PARENT / "adapter_model.safetensors")
    new_sha = digest(artifact / "adapter_model.safetensors")
    if old_sha == new_sha:
        raise ValueError("Continuation did not change the Llama artifact.")
    after = metrics(development, predictions(model, dev_batches))
    save(work / "llama_training.json", {"steps": STEPS, "training_examples": len(examples),
         "unique_examples": len({row["example_id"] for row in examples}), "seed": SEED,
         "parameters_trained": sum(p.numel() for _, p in parameters),
         "learning_rates": [group["lr"] for group in optimizer.param_groups], "batch_losses": losses,
         "parent_sha256": old_sha, "candidate_sha256": new_sha, "development_before": before,
         "development_after": after})
    print(f"Candidate development accuracy={after['accuracy']:.4f}, macro-F1={after['macro_f1']:.4f}", flush=True)


def evaluate_llama(work, rows, report):
    for name, path in (("llama_before_forced", LLAMA_PARENT), ("llama_after_forced", work / "llama_adapter")):
        model, tokenizer, settings = load_saved_classifier(path)
        guesses = predictions(model, loader(rows, tokenizer, settings, 8))
        report["metrics"][name] = metrics(rows, guesses)
        for row, label in zip(report["predictions"], guesses, strict=True):
            row[name] = label
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    enable_local_analysis_dependencies()
    fit()
