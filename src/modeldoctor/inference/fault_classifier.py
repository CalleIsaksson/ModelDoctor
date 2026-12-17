"""Direct eight-class Llama classifier with versioned observed inputs."""

from collections import Counter
import json
from pathlib import Path

from src.modeldoctor.inference.classifier_inputs import INPUT_VERSION, classification_messages, group_class_weights
from src.modeldoctor.telemetry.fault_data import FAULT_LABELS
from src.modeldoctor.inference.fault_metrics import classification_metrics


TASK = "deep4ge_direct_classification_v1"
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def encode_rows(rows, tokenizer, max_length, *, message_builder=classification_messages):
    from tqdm import tqdm
    result = []
    for row in tqdm(rows, desc="Tokenizing classifier"):
        tokens = tokenizer.apply_chat_template(message_builder(row), tokenize=True,
                                               add_generation_prompt=True, return_dict=False)
        if not tokens or len(tokens) > max_length:
            raise ValueError(f"Input {row.get('example_id', 'new_log')} needs {len(tokens)} tokens, budget {max_length}; no input was truncated.")
        target = FAULT_LABELS.index(row["diagnosis"]) if "diagnosis" in row else -1
        result.append({"input_ids": tokens, "class_label": target})
    return result


def build_classifier_loader(rows, tokenizer, args, training=False, encoded=None):
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler
    encoded = encoded if encoded is not None else encode_rows(rows, tokenizer, args.max_length)
    def collate(examples):
        width = max(len(row["input_ids"]) for row in examples)
        return {"input_ids": torch.tensor([row["input_ids"] + [tokenizer.pad_token_id] * (width - len(row["input_ids"])) for row in examples]),
                "attention_mask": torch.tensor([[1] * len(row["input_ids"]) + [0] * (width - len(row["input_ids"])) for row in examples]),
                "class_labels": torch.tensor([row["class_label"] for row in examples])}
    sampler = None
    if training:
        weights = group_class_weights(rows, args.class_balance_power, args.group_balance_power)
        sampler = WeightedRandomSampler(weights, len(rows), replacement=True,
                                         generator=torch.Generator().manual_seed(args.seed))
    loader = DataLoader(encoded, batch_size=args.batch_size if training else args.eval_batch_size,
                        sampler=sampler, collate_fn=collate,
                        generator=torch.Generator().manual_seed(args.seed + (1 if training else 2)))
    loader.classifier_rows = rows
    return loader


def classification_loss(model, batch):
    import torch.nn.functional as F
    labels = batch["class_labels"].to(model.device)
    inputs = {name: value.to(model.device) for name, value in batch.items() if name != "class_labels"}
    logits = model(**inputs, use_cache=False).logits
    if logits.shape != (len(labels), len(FAULT_LABELS)):
        raise ValueError("The classifier must output exactly eight logits per input.")
    return F.cross_entropy(logits.float(), labels, label_smoothing=0.03), len(labels)


def score_loader(model, loader):
    import torch
    from torch.nn import functional as F
    from tqdm import tqdm
    model.eval()
    predictions, probabilities, total, count = [], [], 0.0, 0
    with torch.no_grad():
        for batch in tqdm(loader, desc="Eight-class validation", mininterval=2):
            targets = batch["class_labels"].to(model.device)
            inputs = {name: value.to(model.device) for name, value in batch.items() if name != "class_labels"}
            logits = model(**inputs, use_cache=False).logits.float()
            if logits.shape != (len(targets), len(FAULT_LABELS)) or not torch.isfinite(logits).all():
                raise ValueError("Invalid classifier logits.")
            if (targets >= 0).all():
                total += F.cross_entropy(logits, targets, reduction="sum").item()
                count += len(targets)
            predictions.extend(logits.argmax(-1).cpu().tolist())
            probabilities.extend(logits.softmax(-1).cpu().tolist())
    rows = loader.classifier_rows
    if len(predictions) != len(rows):
        raise ValueError("Classifier predictions must cover every example.")
    records = [{"example_id": row.get("example_id", "new_log"), "source_group": row.get("source_group", ""),
                "expected_diagnosis": row.get("diagnosis", ""), "predicted_diagnosis": FAULT_LABELS[index],
                "answer": "Diagnosis: " + FAULT_LABELS[index], "probabilities": probability}
               for row, index, probability in zip(rows, predictions, probabilities)]
    return total / count if count else None, records


def classifier_validation(model, loader):
    loss, records = score_loader(model, loader)
    if loss is None:
        raise ValueError("Validation requires class targets.")
    return loss, classification_metrics(records)


def configure_labels(config, pad_token_id):
    config.num_labels = len(FAULT_LABELS)
    config.id2label = {index: label for index, label in enumerate(FAULT_LABELS)}
    config.label2id = {label: index for index, label in enumerate(FAULT_LABELS)}
    config.pad_token_id = pad_token_id
    config.problem_type = "single_label_classification"
    config.use_cache = False


def load_classification_base(model_id, tokenizer, cpu=False, quantize=True, revision=None):
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification, BitsAndBytesConfig
    config = AutoConfig.from_pretrained(model_id, local_files_only=True, revision=revision)
    configure_labels(config, tokenizer.pad_token_id)
    dtype = torch.float32 if cpu else (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    kwargs = {"config": config, "local_files_only": True, "revision": revision,
              "dtype": dtype, "device_map": {"": "cpu" if cpu else "cuda"}}
    if not cpu and quantize:
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype, llm_int8_skip_modules=["score"])
    return AutoModelForSequenceClassification.from_pretrained(model_id, **kwargs)


def add_classification_adapter(base, rank=16, dropout=0.1, cpu=False):
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    if not cpu and getattr(base, "is_loaded_in_4bit", False):
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True,
                                              gradient_checkpointing_kwargs={"use_reentrant": False})
    elif not cpu:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
    model = get_peft_model(base, LoraConfig(task_type=TaskType.SEQ_CLS, r=rank, lora_alpha=rank * 2,
        lora_dropout=dropout, target_modules=TARGET_MODULES, modules_to_save=["score"], bias="none"))
    head = [(name, parameter) for name, parameter in model.named_parameters()
            if ".score." in name and parameter.requires_grad]
    if not head or any(not parameter.is_floating_point() for _, parameter in head):
        raise ValueError("The eight-class score head must remain trainable floating-point parameters.")
    model.config.use_cache = False
    return model


def load_saved_classifier(adapter_dir, cpu=False, quantize=True):
    import torch
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoTokenizer
    adapter_dir = Path(adapter_dir)
    settings = json.loads((adapter_dir / "modeldoctor_config.json").read_text(encoding="utf-8"))
    if settings["task"] != TASK or settings["labels"] != list(FAULT_LABELS) or settings["input_version"] != INPUT_VERSION:
        raise ValueError("Unsupported direct-classifier task, label order or input representation.")
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, local_files_only=True, padding_side="right")
    base = load_classification_base(settings["base_model"], tokenizer, cpu, quantize,
                                    settings.get("base_model_revision"))
    # Training prepares the quantized base before attaching the classifier.
    # Reproduce that order at inference: otherwise the floating-point score
    # head is created in bfloat16 and saved float32 weights are silently rounded.
    if getattr(base, "is_loaded_in_4bit", False):
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()
    return model, tokenizer, settings


def predict_classifier_rows(model, tokenizer, rows, max_length, batch_size=4, *, message_builder=classification_messages):
    from types import SimpleNamespace
    args = SimpleNamespace(max_length=max_length, batch_size=batch_size, eval_batch_size=batch_size,
                           seed=42, class_balance_power=0.5, group_balance_power=0.5)
    encoded = encode_rows(rows, tokenizer, max_length, message_builder=message_builder)
    loader = build_classifier_loader(rows, tokenizer, args, encoded=encoded)
    return score_loader(model, loader)[1]


def tiny_classification_model(rows):
    """A real, tiny CPU model for gradient, padding and serialization checks."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForSequenceClassification, PreTrainedTokenizerFast
    splitter = pre_tokenizers.Whitespace()
    words = {token for row in rows for message in classification_messages(row)
             for token, _ in splitter.pre_tokenize_str(message["content"])}
    words.update(("system", "user", "assistant"))
    vocab = {word: index for index, word in enumerate(["[PAD]", "[EOS]", "[UNK]", *sorted(words)])}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = splitter
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]", eos_token="[EOS]",
                                        unk_token="[UNK]", padding_side="right")
    tokenizer.chat_template = "{% for message in messages %}{{ message['role'] + ': ' + message['content'] + '\\n' }}{% endfor %}{% if add_generation_prompt %}{{ 'assistant:' }}{% endif %}"
    config = LlamaConfig(vocab_size=len(vocab), hidden_size=32, intermediate_size=64,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        max_position_embeddings=4096)
    configure_labels(config, tokenizer.pad_token_id)
    return LlamaForSequenceClassification(config), tokenizer
