"""Optional single-run adapter inference."""
import json

from src.modeldoctor.telemetry.fault_data import FAULT_LABELS
from src.modeldoctor.inference.fault_prompts import create_input_messages


def load_base_model(model_id, cpu=False, quantize=True):
    import torch
    from transformers import AutoModelForCausalLM

    device = "cpu" if cpu else "cuda"
    dtype = torch.float32 if cpu else (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    kwargs = {"device_map": {"": device}, "dtype": dtype}
    if not cpu and quantize:
        from transformers import BitsAndBytesConfig
        try:
            import bitsandbytes  # noqa: F401
        except ImportError as error:
            raise RuntimeError("QLoRA requires bitsandbytes. Install requirements-gpu.txt, or use --no-quantization.") from error
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    return AutoModelForCausalLM.from_pretrained(model_id, **kwargs)


def load_saved_adapter(adapter_dir, cpu=False, quantize=True):
    from peft import PeftModel
    from transformers import AutoTokenizer

    settings = json.loads((adapter_dir / "modeldoctor_config.json").read_text(encoding="utf-8"))
    if settings["task"] != "deep4ge_fault_category" or settings["labels"] != list(FAULT_LABELS):
        raise ValueError("This adapter is not a Deep4ge ModelDoctor classifier.")
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, padding_side="left")
    base = load_base_model(settings["base_model"], cpu, quantize)
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()
    return model, tokenizer, settings


def predict_rows(model, tokenizer, rows, max_length, batch_size=1):
    import torch
    from tqdm import tqdm

    model.eval()
    model.config.use_cache = True
    answers = []
    for start in tqdm(range(0, len(rows), batch_size), desc="Classifying logs"):
        messages = [create_input_messages(row) for row in rows[start:start + batch_size]]
        inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                              padding=True, return_tensors="pt", return_dict=True)
        if inputs["input_ids"].shape[1] + 24 > max_length:
            raise ValueError("Evaluation prompt exceeds context budget; increase --max-length.")
        inputs = inputs.to(model.device)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=24, do_sample=False,
                                     pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        answers.extend(tokenizer.batch_decode(outputs[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
    model.config.use_cache = False
    return answers
