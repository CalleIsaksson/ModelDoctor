"""Embedding and projection used by the frozen paired readout."""
from types import SimpleNamespace

import torch

from src.modeldoctor.telemetry.paired_evidence import evidence_messages, evidence_values
from src.modeldoctor.inference.fault_classifier import build_classifier_loader, encode_rows


def representations(model, tokenizer, settings, rows):
    args = SimpleNamespace(max_length=settings["max_length"], batch_size=8, eval_batch_size=8, seed=42)
    encoded = encode_rows(rows, tokenizer, args.max_length, message_builder=evidence_messages)
    loader = build_classifier_loader(rows, tokenizer, args, encoded=encoded)
    backbone = model.get_base_model().model
    batches = []
    with torch.inference_mode():
        for batch in loader:
            inputs = {key: batch[key].to(model.device) for key in ("input_ids", "attention_mask")}
            hidden = backbone(**inputs, use_cache=False).last_hidden_state
            ends = inputs["attention_mask"].sum(dim=1) - 1
            batches.append(hidden[torch.arange(len(ends), device=model.device), ends].float().cpu())
    observed = torch.tensor([[v for _, values in evidence_values(row) for v in values] for row in rows])
    return torch.cat(batches), observed.sign() * observed.abs().log1p()


def features(embedding, observations, head):
    if "embedding_basis" not in head:
        return embedding
    projected = (embedding - head["embedding_center"]) @ head["embedding_basis"]
    available = observations.isfinite()
    numeric = (torch.where(available, observations, head["observed_center"]) - head["observed_center"])
    numeric = (numeric / head["observed_scale"]).clamp(-8, 8)
    return torch.cat((projected, numeric, numeric.abs(), (~available).float()), dim=1)
