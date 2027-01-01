"""Optional end-to-end checks for framework-managed optimizer steps."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from modeldoctor_client.integrations import lightning_callback, trainer_callback


class Items(Dataset):
    def __len__(self):
        return 12

    def __getitem__(self, index):
        return {"features": torch.tensor([1., float(index) / 12]), "labels": torch.ones(1)}


class WrappedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(2, 1)

    def forward(self, features, labels):
        logits = nn.functional.linear(features, self.encoder.weight.detach(), self.encoder.bias)
        return {"logits": logits, "loss": nn.functional.mse_loss(logits, labels)}


class FrameworkTests(unittest.TestCase):
    def assert_interrupted_run(self, monitor, events):
        self.assertEqual(monitor.summary()["optimizer_steps"], 16)
        self.assertEqual(monitor.learned_layers, ("encoder",))
        self.assertEqual(events, [])
        with tempfile.TemporaryDirectory() as output:
            path = Path(output, "healthy.json")
            with self.assertRaises(ValueError):
                monitor.save_reference(path)
            self.assertFalse(path.exists())

    @unittest.skipUnless(importlib.util.find_spec("transformers") and importlib.util.find_spec("accelerate"),
                         "Transformers and Accelerate are optional")
    def test_trainer_exception_does_not_finish_pending_checks_or_save_reference(self):
        from transformers import Trainer, TrainingArguments

        events = []
        hook = trainer_callback(on_alert=events.append)

        class Model(WrappedModel):
            def forward(self, features, labels):
                logits = self.encoder(features)
                loss = nn.functional.mse_loss(logits, labels)
                hook.monitor.observe(loss, expect_step=True)
                if hook.monitor.summary()["optimizer_steps"] == 16:
                    raise RuntimeError("interrupted run")
                return {"logits": logits, "loss": loss}

        with tempfile.TemporaryDirectory() as output, self.assertRaisesRegex(RuntimeError, "interrupted run"), hook:
            trainer = Trainer(model=Model(), train_dataset=Items(), callbacks=[hook],
                              args=TrainingArguments(output_dir=output, report_to="none", use_cpu=True,
                                                     max_steps=17, per_device_train_batch_size=2,
                                                     save_strategy="no", disable_tqdm=True))
            trainer.train()
        self.assert_interrupted_run(hook.monitor, events)

    @unittest.skipUnless(importlib.util.find_spec("lightning"), "Lightning is optional")
    def test_lightning_exception_does_not_finish_pending_checks_or_save_reference(self):
        from lightning.pytorch import LightningModule, Trainer

        events = []
        hook = lightning_callback(on_alert=events.append)

        class Model(LightningModule):
            def __init__(self):
                super().__init__()
                self.encoder = nn.Linear(2, 1)

            def training_step(self, batch, batch_idx):
                loss = self.encoder(batch[0]).sum()
                hook.monitor.observe(loss, expect_step=True)
                if self.global_step == 16:
                    raise RuntimeError("interrupted run")
                return loss

            def configure_optimizers(self):
                return torch.optim.SGD(self.parameters(), lr=.01)

        trainer = Trainer(accelerator="cpu", devices=1, max_steps=17,
                          enable_progress_bar=False, enable_checkpointing=False,
                          logger=False, enable_model_summary=False, callbacks=[hook])
        loader = DataLoader(TensorDataset(torch.ones(17, 2)), batch_size=1)
        with self.assertRaisesRegex(RuntimeError, "interrupted run"):
            trainer.fit(Model(), train_dataloaders=loader)
        self.assert_interrupted_run(hook.monitor, events)

    @unittest.skipUnless(importlib.util.find_spec("transformers") and importlib.util.find_spec("accelerate"),
                         "Transformers and Accelerate are optional")
    def test_trainer_checks_real_steps_and_releases_hooks(self):
        from transformers import Trainer, TrainingArguments

        events = []
        hook = trainer_callback(expected_layers="encoder", on_alert=events.append)
        with tempfile.TemporaryDirectory() as output, hook:
            trainer = Trainer(model=WrappedModel(), train_dataset=Items(), callbacks=[hook],
                              args=TrainingArguments(output_dir=output, report_to="none", use_cpu=True,
                                                     max_steps=4, per_device_train_batch_size=2,
                                                     save_strategy="no", disable_tqdm=True))
            trainer.train()
        self.assertEqual(hook.monitor.summary()["optimizer_steps"], 4)
        self.assertTrue(hook.monitor._closed)
        self.assertEqual([(e["code"], e["parameter"]) for e in events],
                         [("partial_missing_gradients", "encoder.weight")])

    @unittest.skipUnless(importlib.util.find_spec("lightning"), "Lightning is optional")
    def test_lightning_checks_real_steps_and_releases_hooks(self):
        from lightning.pytorch import LightningModule, Trainer

        class Model(LightningModule):
            def __init__(self):
                super().__init__()
                self.net = WrappedModel()

            def training_step(self, batch, batch_idx):
                return self.net(*batch)["loss"]

            def configure_optimizers(self):
                return torch.optim.SGD(self.parameters(), lr=.1)

        events = []
        hook = lightning_callback(expected_layers="net.encoder", on_alert=events.append)
        trainer = Trainer(accelerator="cpu", devices=1, max_steps=4,
                          enable_progress_bar=False, enable_checkpointing=False,
                          logger=False, enable_model_summary=False, callbacks=[hook])
        loader = DataLoader(TensorDataset(torch.ones(8, 2), torch.ones(8, 1)), batch_size=2)
        trainer.fit(Model(), train_dataloaders=loader)
        self.assertEqual(hook.monitor.summary()["optimizer_steps"], 4)
        self.assertTrue(hook.monitor._closed)
        self.assertEqual([(e["code"], e["parameter"]) for e in events],
                         [("partial_missing_gradients", "net.encoder.weight")])

    @unittest.skipUnless(importlib.util.find_spec("lightning"), "Lightning is optional")
    def test_lightning_gradient_timing_matches_eager_pytorch(self):
        from lightning.pytorch import LightningModule, Trainer
        from lightning.pytorch.callbacks import Callback

        def loss_at(layer, inputs, step, start):
            weight = layer.weight.detach() if start <= step < start + 3 else layer.weight
            return nn.functional.linear(inputs, weight, layer.bias).float().sum() * .125

        class Model(LightningModule):
            def __init__(self, fault_start):
                super().__init__()
                self.encoder = nn.Linear(2, 1)
                self.fault_start = fault_start

            def training_step(self, batch, batch_idx):
                return loss_at(self.encoder, batch[0], self.global_step + 1, self.fault_start)

            def configure_optimizers(self):
                return torch.optim.SGD(self.parameters(), lr=.01)

        class GradientTrace(Callback):
            def __init__(self):
                self.rows = []

            def on_before_optimizer_step(self, trainer, model, optimizer):
                self.rows.append((trainer.global_step + 1, model.encoder.weight.grad is not None))

        settings = [("cpu", "32-true", 1, 1), ("cpu", "32-true", 1, 10), ("cpu", "32-true", 2, 10), ("cpu", "bf16-mixed", 2, 10)]
        if torch.cuda.is_available():
            settings.append(("cuda", "16-mixed", 2, 10))
        for device, precision, accumulation, fault_start in settings:
            with self.subTest(device=device, precision=precision, fault_start=fault_start):
                events, eager_events = [], []
                hook = lightning_callback(expected_layers="encoder", mode="debug", on_alert=events.append)
                trace = GradientTrace()
                trainer = Trainer(accelerator="gpu" if device == "cuda" else "cpu", devices=1,
                                  precision=precision, accumulate_grad_batches=accumulation,
                                  max_steps=14, enable_progress_bar=False, enable_checkpointing=False,
                                  logger=False, enable_model_summary=False, callbacks=[hook, trace])
                loader = DataLoader(TensorDataset(torch.ones(14 * accumulation, 2)), batch_size=1)
                trainer.fit(Model(fault_start), train_dataloaders=loader)
                expected = [(step, not fault_start <= step < fault_start + 3) for step in range(1, 15)]
                self.assertEqual(trace.rows, expected)

                from modeldoctor_client import watch
                eager = Model(fault_start).to(device)
                opt = eager.configure_optimizers()
                scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
                with watch(eager, opt, mode="debug", expected_layers="encoder", on_alert=eager_events.append):
                    for step in range(1, 15):
                        opt.zero_grad(set_to_none=True)
                        for _ in range(accumulation):
                            with torch.autocast(device, dtype=torch.float16 if device == "cuda" else torch.bfloat16,
                                                enabled=precision != "32-true"):
                                loss = loss_at(eager.encoder, torch.ones(1, 2, device=device), step, fault_start)
                            scaler.scale(loss / accumulation).backward()
                        scaler.step(opt)
                        scaler.update()
                findings = lambda rows: [(event["code"], event.get("parameter"), event["step"]) for event in rows]
                self.assertEqual(findings(events), findings(eager_events))
                self.assertEqual(findings(events), [("partial_missing_gradients", "encoder.weight", fault_start + 2)])
                self.assertEqual(hook.monitor.summary()["optimizer_steps"], 14)
