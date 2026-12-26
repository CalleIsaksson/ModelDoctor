"""Optional end-to-end checks for framework-managed optimizer steps."""
import importlib.util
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
