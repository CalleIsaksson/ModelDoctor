"""Compare the actual watch API with plain eager CUDA training on MNIST."""

import argparse
from contextlib import nullcontext
from inspect import signature
import json
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch import nn

from modeldoctor_client import watch


def train(x, y, mode, epochs, kind):
    torch.manual_seed(31)
    if kind == "mlp":
        model = nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10)).cuda()
    elif kind == "gru":
        class Recurrent(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = nn.GRU(28, 64, batch_first=True)
                self.head = nn.Linear(64, 10)

            def forward(self, batch):
                return self.head(self.encoder(batch[:, 0])[1][-1])

        model = Recurrent().cuda()
    else:
        model = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                          nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                          nn.Flatten(), nn.Linear(32 * 7 * 7, 10)).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    objective = nn.CrossEntropyLoss()
    layers = [name for name, layer in model.named_modules() if list(layer.parameters(recurse=False))]
    options = dict(expected_layers=layers if mode in ("declared", "debug", "batched") else (),
                   every_n_steps=1 if mode == "debug" else None,
                   loss_batch_size=16 if mode in ("buffered", "declared", "debug", "batched") else 1)
    if "gradient_batch_size" in signature(watch).parameters:
        options["gradient_batch_size"] = 8 if mode == "batched" else 1
    torch.cuda.synchronize()
    start = perf_counter()
    with (nullcontext() if mode == "plain" else watch(model, optimizer, **options)) as monitor:
        for epoch in range(epochs):
            for batch in torch.randperm(len(y), device="cuda").split(128):
                optimizer.zero_grad(set_to_none=True)
                loss = objective(model(x[batch]), y[batch])
                if mode in ("watch_loss", "buffered", "declared", "debug", "batched"):
                    monitor.observe(loss, epoch=epoch)
                loss.backward()
                optimizer.step()
    torch.cuda.synchronize()
    return dict(seconds=perf_counter() - start, final_batch_loss=loss.item(),
                summary=monitor.feedback() if monitor else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mnist")
    parser.add_argument("--model", choices=("cnn", "mlp", "gru"), default="cnn")
    parser.add_argument("--compare-layers", action="store_true", help="Compare buffered modes with all layers declared")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with np.load(args.mnist) as data:
        x = torch.as_tensor(data["x_train"], device="cuda").float().unsqueeze(1) / 255
        y = torch.as_tensor(data["y_train"], device="cuda", dtype=torch.long)
    modes = ["plain", "watch", "watch_loss", "buffered"]
    if args.compare_layers:
        modes = ["plain", "buffered", "declared", "debug"]
    trials = {mode: [] for mode in modes}
    for mode in modes:
        train(x[:4096], y[:4096], mode, 1, args.model)
    for i in range(8):
        order = modes[i % 4:] + modes[:i % 4]
        for mode in order if i < 4 else reversed(order):
            trials[mode].append(train(x, y, mode, 3, args.model))
    print(json.dumps(dict(model=args.model, gpu=torch.cuda.get_device_name(), pytorch=torch.__version__,
                          samples=len(y), epochs=3, trials=trials,
                          medians={k: median(row["seconds"] for row in rows)
                                   for k, rows in trials.items()}), indent=2))


if __name__ == "__main__":
    main()
