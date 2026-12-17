"""Measure SDK snapshot volume and the cost of instrumenting real CUDA training."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from src.modeldoctor.diagnostics.step_diagnostics import StepDiagnosticModel, summarize_probe
from sdk.modeldoctor_client import Run
from sdk.modeldoctor_client.step_probe import StepProbe


def snapshot_volume(outbox):
    bytes_written = 0

    def count_write(path, text, **kwargs):
        nonlocal bytes_written
        bytes_written += len(text.encode("utf-8"))
        return real_write(path, text, **kwargs)

    real_write = Path.write_text
    with patch("sdk.modeldoctor_client.post_snapshot"), patch.object(Path, "write_text", count_write):
        with Run("Snapshot benchmark", data_dir=outbox, step_probe=True) as run:
            signals = dict.fromkeys(run.signals, 0.123456789)
            signals.update(probe_steps=94, reset_windows=94, reset_windows_with_gradients=0)
            for epoch in range(1000):
                run.log(epoch, train_loss=0.123456789, val_loss=0.123456789,
                        train_acc=0.123456789, val_acc=0.123456789, signals=signals)
    return {"epochs": 1000, "bytes_written": bytes_written,
            "final_bytes": sum(file.stat().st_size for file in outbox.iterdir())}


def train(mode, inputs, labels, epochs, outbox, *, fault=None, seed=31):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                          nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                          nn.Flatten(), nn.Linear(32 * 7 * 7, 10)).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    objective = nn.CrossEntropyLoss()
    probe = StepProbe(model, every_n_steps=int(mode.split("_")[-1])) if mode.startswith("probe_") else None
    measurements = []
    torch.cuda.synchronize()
    started = perf_counter()
    session = (Run(mode, data_dir=outbox, step_probe=probe is not None)
               if mode != "plain" else nullcontext())
    with session as run:
        for epoch in range(epochs):
            batch_losses = []
            order = torch.randperm(len(labels), device="cuda")
            for step, batch in enumerate(order.split(128)):
                optimizer.zero_grad(set_to_none=True)
                loss = objective(model(inputs[batch]), labels[batch])
                loss.backward()
                with probe.measure() if probe is not None else nullcontext():
                    if fault != "all" and not (fault == "alternate" and step % 2):
                        optimizer.step()
                batch_losses.append(loss.detach())
            final_loss = torch.stack(batch_losses).mean().item()
            if run:
                signals = probe.end_epoch() if probe else None
                if signals:
                    measurements.append(signals)
                run.log(epoch, train_loss=final_loss, signals=signals)
    torch.cuda.synchronize()
    return {"seconds": perf_counter() - started, "final_train_loss": final_loss,
            "probe": summarize_probe(measurements), "steps": sum(row["probe_steps"] for row in measurements)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mnist", type=Path, help="Local MNIST NumPy archive with x_train and y_train")
    parser.add_argument("--samples", type=int, default=60000)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required for this benchmark.")
    if args.samples < 1 or args.epochs < 2:
        parser.error("Use positive --samples and at least two epochs.")
    torch.set_num_threads(1)
    with np.load(args.mnist) as data:
        inputs = torch.as_tensor(data["x_train"][:args.samples], device="cuda").float().unsqueeze(1) / 255
        labels = torch.as_tensor(data["y_train"][:args.samples], device="cuda", dtype=torch.long)
    modes = ("plain", "sdk", "probe_1", "probe_10", "probe_50", "probe_100")
    results = {mode: [] for mode in modes}
    with TemporaryDirectory() as directory:
        outbox = Path(directory)
        volume = snapshot_volume(outbox / "volume")
        # Isolate local logging and measurement from HTTP latency.
        with patch("sdk.modeldoctor_client.post_snapshot"):
            for mode in modes:
                train(mode, inputs[:4096], labels[:4096], 1, outbox)
            for offset in range(len(modes)):
                for mode in modes[offset:] + modes[:offset]:
                    results[mode].append(train(mode, inputs, labels, args.epochs, outbox))
            # Same training order for each interval. Use a fresh seed for the healthy control.
            classifier = StepDiagnosticModel()
            checks = {}
            for mode in modes[2:]:
                ref = results[mode][0]["probe"]
                control = train(mode, inputs, labels, args.epochs, outbox, seed=32)
                checks[mode] = {"healthy": classifier.predict(control["probe"], ref)}
                for fault in ("all", "alternate"):
                    trial = train(mode, inputs, labels, args.epochs, outbox, fault=fault)
                    checks[mode][fault] = {"prediction": classifier.predict(trial["probe"], ref),
                                           "update_fraction": trial["probe"]["probe_update_fraction"]}
    print(json.dumps({"checks": checks, "gpu": torch.cuda.get_device_name(), "pytorch": torch.__version__,
                      "samples": len(labels), "epochs": args.epochs, "batch_size": 128,
                      "snapshot_volume": volume, "trials": results,
                      "median_seconds": {mode: median(trial["seconds"] for trial in trials)
                                         for mode, trials in results.items()}}, indent=2))


if __name__ == "__main__":
    main()
