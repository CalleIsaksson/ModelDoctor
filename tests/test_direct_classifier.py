from collections import defaultdict
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.modeldoctor.inference.classifier_inputs import INPUT_VERSION, classification_messages, compact_input, group_class_weights
from research.experiments.paired_replay_inputs import evidence_messages, messages as paired_messages, with_references
from src.modeldoctor.inference.fault_classifier import (TASK, add_classification_adapter, build_classifier_loader,
    classification_loss, classifier_validation, encode_rows, load_saved_classifier,
    predict_classifier_rows, score_loader, tiny_classification_model)
from src.modeldoctor.telemetry.fault_data import FAULT_LABELS
from test_fault_pipeline import example
from research.experiments.train import train_adapters
from research.experiments.train_fault_classifier import development_data, reproducibility
from research.experiments.training_checkpoints import adapter_state


class DirectClassifierInputTests(unittest.TestCase):
    def test_paired_prompt_only_uses_measured_reference_curves(self):
        target = dict(example(1, 3), example_id="target")
        reference = dict(target, example_id="reference", diagnosis="no_injected_fault", train_loss="[2,1.5]")
        unrelated = dict(reference, example_id="unrelated", source_group="another_program")
        (paired,) = with_references([target, reference, unrelated])
        self.assertEqual(paired["trusted_reference"]["example_id"], "reference")
        observed = paired_messages(paired)
        changed = dict(paired, diagnosis="layer_fault", trusted_reference=dict(reference, diagnosis="loss_fault",
                                                               example_id="private_reference", source_group="private"))
        self.assertEqual(observed, paired_messages(changed))
        self.assertIn("train_loss=[2,1.5]", observed[1]["content"])

    def test_paired_evidence_uses_signed_differences_and_preserves_missing_values(self):
        target = dict(example(1, 3), train_loss="[1,null]", diagnosis="layer_fault", example_id="secret")
        reference = dict(target, train_loss="[2,1.5]", example_id="reference")
        paired = dict(target, trusted_reference=reference)
        observed = evidence_messages(paired)
        content = observed[1]["content"]
        self.assertIn("train_loss_first=[1,2,-0.333]", content)
        self.assertIn("train_loss_last=[null,1.5,null]", content)
        self.assertEqual(observed, evidence_messages(dict(paired, diagnosis="optimization_fault", example_id="other")))
        self.assertEqual(evidence_messages(target), classification_messages(target))

    def test_runtime_version_metadata_can_be_loaded_with_weights_only(self):
        import torch
        runtime = reproducibility(42)
        self.assertIs(type(runtime["torch_version"]), str)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "metadata.pt"
            torch.save({"runtime": runtime}, path)
            self.assertEqual(torch.load(path, weights_only=True)["runtime"], runtime)

    def test_input_and_features_are_independent_of_target_and_source_identity(self):
        row = example(1, 3)
        changed = dict(row, diagnosis="activation_fault", source_group="private", source_file="activation.csv",
                       example_id="secret", split="test")
        self.assertEqual(classification_messages(row), classification_messages(changed))
        missing = dict(row)
        features = json.loads(row["dynamic_features"])
        features["mean_gradient"].update(first=None, last=None, min=None, max=None, mean=None, missing=2)
        missing["dynamic_features"] = json.dumps(features)
        self.assertNotEqual(compact_input(row), compact_input(missing))
        self.assertIn("mean_gradient=[null,null,null,null,null,2]", compact_input(missing))

    def test_group_balance_preserves_class_mass_and_reduces_dominant_program(self):
        rows = [dict(example(i), source_group="many") for i in range(9)] + [example(10)]
        rows += [example(20, 1), example(21, 1)]
        old = group_class_weights(rows, 0.5, 0)
        new = group_class_weights(rows, 0.5, 0.5)
        self.assertAlmostEqual(sum(old[:10]), sum(new[:10]))
        self.assertAlmostEqual(sum(old[10:]), sum(new[10:]))
        self.assertLess(sum(new[:9]) / new[9], sum(old[:9]) / old[9])
        self.assertAlmostEqual(sum(new[:10]) / sum(new[10:]), (10 / 2) ** 0.5)

    def test_development_loader_does_not_parse_test_labels(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            hashes = {}
            for split, group in (("train", 1), ("validation", 2)):
                rows = [dict(example(group, label), split=split) for label in range(8)]
                path = directory / f"modeldoctor_{split}.csv"
                with path.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            test_path = directory / "modeldoctor_test.csv"
            test_path.write_bytes(b"Not a usable CSV: the development loader must never parse this file.")
            hashes[test_path.name] = hashlib.sha256(test_path.read_bytes()).hexdigest()
            (directory / "preparation_report.json").write_text(json.dumps({"csv_sha256": hashes}), encoding="utf-8")
            splits, _ = development_data(directory)
            self.assertEqual(set(splits), {"train", "validation"})


class DirectClassifierTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(2)

    def setup_model(self):
        import torch
        random.seed(42)
        torch.manual_seed(42)
        rows = [example(1, label) for label in range(8)]
        base, tokenizer = tiny_classification_model(rows)
        return rows, base, tokenizer

    def arguments(self, directory, stop=None, resume=None):
        return SimpleNamespace(seed=42, max_length=4096, batch_size=3, eval_batch_size=4,
            class_balance_power=0.5, group_balance_power=0.5, gradient_accumulation=2,
            learning_rate=2e-4, head_learning_rate=1e-3, weight_decay=0.05,
            warmup_steps=2, lr_schedule="cosine", epochs=2, checkpoint_every=1,
            checkpoint_dir=directory, resume_from=resume, stop_after_steps=stop,
            validation_every=1, early_stopping_patience=0, early_stopping_min_delta=0,
            selection_metric="macro_f1")

    def test_targets_are_not_input_tokens_and_padding_does_not_change_logits(self):
        import torch
        rows, base, tokenizer = self.setup_model()
        row = rows[0]
        changed = dict(row, diagnosis="activation_fault")
        encoded = encode_rows([row, changed], tokenizer, 4096)
        self.assertEqual(encoded[0]["input_ids"], encoded[1]["input_ids"])
        self.assertNotEqual(encoded[0]["class_label"], encoded[1]["class_label"])
        longer = dict(rows[1], train_loss=json.dumps(list(range(24))))
        model = add_classification_adapter(base, rank=2, dropout=0.1, cpu=True)
        model.eval()
        singles = predict_classifier_rows(model, tokenizer, [row, longer], 4096, batch_size=1)
        batched = predict_classifier_rows(model, tokenizer, [row, longer], 4096, batch_size=2)
        self.assertTrue(torch.allclose(torch.tensor([r["probabilities"] for r in singles]),
                                       torch.tensor([r["probabilities"] for r in batched]), atol=1e-6, rtol=1e-5))

    def test_head_and_lora_update_and_fresh_base_reload_preserves_predictions(self):
        import torch
        rows, base, tokenizer = self.setup_model()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base.save_pretrained(root / "base")
            model = add_classification_adapter(base, rank=2, dropout=0.1, cpu=True)
            args = self.arguments(root / "checkpoints")
            loader = build_classifier_loader(rows, tokenizer, args, True)
            head = [p for n, p in model.named_parameters() if ".score." in n and p.requires_grad]
            before = [p.detach().clone() for p in head]
            optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.001)
            model.train()
            loss, count = classification_loss(model, next(iter(loader)))
            self.assertEqual(count, 3)
            loss.backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in head))
            optimizer.step()
            self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before, head)))
            self.assertTrue(any(p.abs().max() > 0 for name, p in model.named_parameters() if "lora_B" in name))
            expected = predict_classifier_rows(model, tokenizer, rows, 4096)
            path = root / "adapter"
            model.save_pretrained(path)
            tokenizer.save_pretrained(path)
            metadata = {"task": TASK, "labels": list(FAULT_LABELS), "input_version": INPUT_VERSION,
                        "base_model": str(root / "base"), "base_model_revision": None}
            (path / "modeldoctor_config.json").write_text(json.dumps(metadata), encoding="utf-8")
            reloaded, reloaded_tokenizer, _ = load_saved_classifier(path, cpu=True)
            actual = predict_classifier_rows(reloaded, reloaded_tokenizer, rows, 4096)
            self.assertTrue(torch.equal(torch.tensor([r["probabilities"] for r in expected]),
                                        torch.tensor([r["probabilities"] for r in actual])))

    def test_quantized_reload_prepares_fp32_head_before_loading_adapter(self):
        import torch
        from torch import nn
        class FakeQuantized(nn.Module):
            def __init__(self):
                super().__init__()
                self.score = nn.Linear(4, 8, bias=False, dtype=torch.bfloat16)
                self.is_loaded_in_4bit = True
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            metadata = {"task": TASK, "labels": list(FAULT_LABELS), "input_version": INPUT_VERSION,
                        "base_model": "fixture", "base_model_revision": None}
            (path / "modeldoctor_config.json").write_text(json.dumps(metadata), encoding="utf-8")
            base = FakeQuantized()
            def load_adapter(prepared, *unused, **kwargs):
                self.assertEqual(prepared.score.weight.dtype, torch.float32)
                return prepared
            with patch("transformers.AutoTokenizer.from_pretrained", return_value=object()), \
                 patch("src.modeldoctor.inference.fault_classifier.load_classification_base", return_value=base), \
                 patch("peft.PeftModel.from_pretrained", side_effect=load_adapter):
                loaded, _, _ = load_saved_classifier(path)
            self.assertEqual(loaded.score.weight.dtype, torch.float32)

    def run_training(self, directory, stop=None, resume=None):
        rows, base, tokenizer = self.setup_model()
        model = add_classification_adapter(base, rank=2, dropout=0.1, cpu=True)
        args = self.arguments(directory, stop, resume)
        train_loader = build_classifier_loader(rows, tokenizer, args, True)
        val_loader = build_classifier_loader(rows, tokenizer, args)
        result = train_adapters(model, train_loader, val_loader, args, {"test": "direct_classifier"},
            loss_function=classification_loss, validation_function=classifier_validation)
        return result, adapter_state(model)

    def test_resume_matches_uninterrupted_with_head_rate_warmup_and_cosine(self):
        import torch
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            expected, expected_state = self.run_training(directory / "full")
            stopped, _ = self.run_training(directory / "resume", stop=1)
            self.assertTrue(stopped["stopped"])
            resumed, actual_state = self.run_training(directory / "resume", resume=directory / "resume")
            self.assertEqual(expected["history"], resumed["history"])
            self.assertEqual(expected["validation_history"], resumed["validation_history"])
            self.assertEqual(expected["best_step"], resumed["best_step"])
            self.assertEqual(expected_state.keys(), actual_state.keys())
            for name, value in expected_state.items():
                self.assertTrue(torch.equal(value, actual_state[name]), name)


if __name__ == "__main__":
    unittest.main()
