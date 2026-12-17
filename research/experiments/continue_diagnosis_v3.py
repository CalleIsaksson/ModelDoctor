"""Continue the previous paired Llama adapter with replay focused on weak classes."""

import random

import torch
from torch.nn import functional as F
from peft import PeftModel, prepare_model_for_kbit_training
from transformers import AutoTokenizer

from src.modeldoctor.telemetry.analysis_features import enable_local_analysis_dependencies
from src.modeldoctor.inference.cpu_telemetry import LABELS
from research.experiments.audit_incidents import digest, save
from research.experiments.finetune_diagnosis_v2 import class_indexes, loader, predictions
from research.experiments.train_diagnosis_v2 import check_disjoint, load, metrics, sources, training_rows
from research.experiments.train_diagnosis_v3 import PARENT_LLAMA, WORK
from src.modeldoctor.inference.fault_classifier import load_classification_base, load_saved_classifier
from src.modeldoctor.telemetry.fault_data import FAULT_LABELS


FOCUS = ("layer_fault", "regularization_fault")
STEPS = 36
SEED = 335


def replay(rows):
    rng = random.Random(SEED)
    pools = {label: {} for label in LABELS}
    for row in rows:
        pools[row["diagnosis"]].setdefault(row["source_group"], []).append(row)
    others = [label for label in LABELS if label not in FOCUS]
    selection = []
    for index in range(STEPS):
        labels = list(LABELS) if index % 3 == 0 else [*FOCUS, *FOCUS, *rng.sample(others, 2)]
        rng.shuffle(labels)
        for label in labels:
            groups = pools[label]
            selection.append(rng.choice(groups[rng.choice(sorted(groups))]))
    return selection


def fit(work=WORK):
    if any((work / name).exists() for name in ("llama_adapter", "llama_training.json", "heldout.json", "freeze.json")):
        raise FileExistsError("Use a new experiment directory to continue Llama.")
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    train = training_rows() + load(work / "train.json")
    development = load(work / "development.json")
    check_disjoint(sources(train), sources(development))
    examples = replay(train)
    settings = load(PARENT_LLAMA / "modeldoctor_config.json")
    tokenizer = AutoTokenizer.from_pretrained(PARENT_LLAMA, local_files_only=True, padding_side="right")
    base = load_classification_base(settings["base_model"], tokenizer, revision=settings["base_model_revision"])
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True,
                                          gradient_checkpointing_kwargs={"use_reentrant": False})
    model = PeftModel.from_pretrained(base, PARENT_LLAMA, is_trainable=True)
    device = model.device
    dev_batches = loader(development, tokenizer, settings, 8)
    before = metrics(development, predictions(model, dev_batches))
    print(f"Parent development accuracy={before['accuracy']:.4f}, macro-F1={before['macro_f1']:.4f}", flush=True)
    mapping = torch.full((len(FAULT_LABELS),), -1, device=device, dtype=torch.long)
    idx = class_indexes(device)
    mapping[idx] = torch.arange(len(LABELS), device=device)
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-5, weight_decay=.02)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses = []
    for i, batch in enumerate(loader(examples, tokenizer, settings, 3), 1):
        labels = mapping[batch.pop("class_labels").to(device)]
        inputs = {key: value.to(device) for key, value in batch.items()}
        outputs = model(**inputs, use_cache=False).logits.float().index_select(1, idx)
        loss = F.cross_entropy(outputs, labels, label_smoothing=.03)
        (loss / 2).backward()
        losses.append(float(loss.detach()))
        if i % 2 == 0:
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if i % 24 == 0:
            print(f"Llama step {i // 2}/{STEPS}, mean loss {sum(losses[-24:]) / 24:.3f}", flush=True)
    artifact = work / "llama_adapter"
    model.save_pretrained(artifact)
    tokenizer.save_pretrained(artifact)
    fields = ("base_model", "base_model_revision", "labels", "input_version", "max_length", "task")
    save(artifact / "modeldoctor_config.json", {key: settings[key] for key in fields} | {"active_labels": LABELS})
    parent_sha, new_sha = (digest(path / "adapter_model.safetensors") for path in (PARENT_LLAMA, artifact))
    if parent_sha == new_sha:
        raise ValueError("The continuation did not update the Llama artifact.")
    after = metrics(development, predictions(model, dev_batches))
    save(work / "llama_training.json", {"steps": STEPS, "training_examples": len(examples), "focused_categories": FOCUS,
         "parent_sha256": parent_sha, "candidate_sha256": new_sha, "batch_losses": losses,
         "development_before": before, "development_after": after})
    print(f"Candidate development accuracy={after['accuracy']:.4f}, macro-F1={after['macro_f1']:.4f}", flush=True)


def evaluate_llama(work, rows, report):
    for name, path in (("llama_before_forced", PARENT_LLAMA), ("llama_after_forced", work / "llama_adapter")):
        model, tokenizer, settings = load_saved_classifier(path)
        decisions = predictions(model, loader(rows, tokenizer, settings, 8))
        report["metrics"][name] = metrics(rows, decisions)
        for row, label in zip(report["predictions"], decisions, strict=True):
            row[name] = label
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    enable_local_analysis_dependencies()
    fit()
