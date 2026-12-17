"""Exercise real LoRA/AdamW/dropout recovery at optimizer and epoch boundaries."""

from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from test_fault_pipeline import example
from research.experiments.train import build_loader, tiny_model_and_tokenizer, train_adapters
from research.experiments.training_checkpoints import adapter_state, load_checkpoint


class TrainingResumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(2)

    def run_training(self, directory, name, stop=None, resume=None, epochs=2,
                     validation_every=0, patience=0, min_delta=0, validation_losses=None):
        import torch
        from peft import LoraConfig, get_peft_model
        random.seed(42)
        torch.manual_seed(42)
        rows = [example(1, label) for label in range(8)]
        model, tokenizer, _ = tiny_model_and_tokenizer(rows, directory / "base_model")
        model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                                               bias="none", task_type="CAUSAL_LM", target_modules="all-linear"))
        args = SimpleNamespace(seed=42, max_length=4096, batch_size=3, gradient_accumulation=2,
                               learning_rate=2e-4, epochs=epochs, checkpoint_every=1,
                               checkpoint_dir=directory / name, resume_from=resume, stop_after_steps=stop,
                               validation_every=validation_every, early_stopping_patience=patience,
                               early_stopping_min_delta=min_delta)
        loaders = build_loader(rows, tokenizer, args, True), build_loader(rows, tokenizer, args, False)
        if validation_losses is None:
            result = train_adapters(model, *loaders, args, {"test": "resume", "seed": 42})
        else:
            with patch("research.experiments.train.validation_loss", side_effect=validation_losses):
                result = train_adapters(model, *loaders, args, {"test": "resume", "seed": 42})
        return result, adapter_state(model)

    def assert_matches(self, expected_result, expected_state, actual_result, actual_state):
        import torch
        self.assertEqual(actual_result["history"], expected_result["history"])
        self.assertEqual(actual_result["best_epoch"], expected_result["best_epoch"])
        self.assertEqual(actual_result["global_step"], expected_result["global_step"])
        for name, value in expected_state.items():
            self.assertTrue(torch.equal(value, actual_state[name]), name)

    def test_resume_matches_uninterrupted_including_short_accumulation_window(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            expected, expected_state = self.run_training(directory, "uninterrupted")
            for step in (1, 2, 3):
                with self.subTest(stop_after_step=step):
                    name = f"interrupted_{step}"
                    stopped, _ = self.run_training(directory, name, stop=step)
                    self.assertTrue(stopped["stopped"])
                    resumed, resumed_state = self.run_training(directory, name, resume=directory / name)
                    self.assertFalse(resumed["stopped"])
                    self.assert_matches(expected, expected_state, resumed, resumed_state)

    def test_completed_epoch_can_resume_with_more_epochs_and_changed_signature_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            expected, expected_state = self.run_training(directory, "uninterrupted")
            self.run_training(directory, "extended", epochs=1)
            resumed, resumed_state = self.run_training(directory, "extended", resume=directory / "extended")
            self.assert_matches(expected, expected_state, resumed, resumed_state)
            with self.assertRaisesRegex(ValueError, "seed"):
                load_checkpoint(directory / "extended", {"test": "resume", "seed": 99})

    def test_step_validation_early_stopping_and_best_adapter_survive_interruption(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            settings = dict(epochs=4, validation_every=1, patience=2)
            losses = [1.0, 0.8, 0.81, 0.82]
            expected, expected_state = self.run_training(directory, "full", validation_losses=losses, **settings)
            self.assertTrue(expected["early_stopped"])
            self.assertFalse(expected["stopped"])
            self.assertEqual(expected["global_step"], 4)
            self.assertEqual(expected["best_step"], 2)
            self.assertEqual([item["step"] for item in expected["validation_history"]], [1, 2, 3, 4])
            stopped, _ = self.run_training(directory, "interrupted", stop=3,
                                            validation_losses=losses[:3], **settings)
            self.assertTrue(stopped["stopped"])
            resumed, resumed_state = self.run_training(directory, "interrupted", resume=directory / "interrupted",
                                                        validation_losses=losses[3:], **settings)
            self.assert_matches(expected, expected_state, resumed, resumed_state)
            self.assertEqual(resumed["validation_history"], expected["validation_history"])
            self.assertTrue(resumed["early_stopped"])
            state = load_checkpoint(directory / "interrupted", {"test": "resume", "seed": 42})
            self.assertEqual(state["progress"]["bad_validations"], 2)
            self.assertEqual(state["progress"]["best_step"], 2)
            # A completed early-stop checkpoint must not restart optimization.
            repeated, repeated_state = self.run_training(directory, "interrupted", resume=directory / "interrupted",
                                                          validation_losses=[], **settings)
            self.assert_matches(expected, expected_state, repeated, repeated_state)

    def test_min_delta_controls_patience_but_retains_the_actual_lowest_loss(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            result, _ = self.run_training(directory, "delta", epochs=4, validation_every=1,
                                          patience=2, min_delta=0.1, validation_losses=[1.0, 0.96, 0.95])
            self.assertTrue(result["early_stopped"])
            self.assertEqual(result["global_step"], 3)
            self.assertEqual(result["best_step"], 3)
            self.assertEqual(result["best_validation_loss"], 0.95)


if __name__ == "__main__":
    unittest.main()
