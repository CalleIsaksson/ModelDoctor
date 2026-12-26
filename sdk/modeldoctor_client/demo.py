"""Offline smoke test for the local PyTorch monitor."""

import argparse
from collections import OrderedDict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from . import watch


def reference_demo():
    """Detect a disconnected weight by reusing a saved healthy reference."""
    with TemporaryDirectory() as work:
        path = Path(work, "healthy.json")
        for baseline in (True, False):
            torch.manual_seed(7 if baseline else 8)
            model = torch.nn.Sequential(OrderedDict(
                encoder=torch.nn.Linear(2, 4), head=torch.nn.Linear(4, 1)))
            optimizer = torch.optim.SGD(model.parameters(), lr=.01)
            options = {"mode": "auto"} if baseline else {"reference": path}
            with watch(model, optimizer, **options) as monitor:
                for _ in range(16 if baseline else 4):
                    optimizer.zero_grad(set_to_none=True)
                    x = torch.randn(4, 2)
                    weight = model.encoder.weight
                    bias = model.encoder.bias
                    encoded = torch.nn.functional.linear(x, weight if baseline else weight.detach(), bias)
                    loss = model.head(encoded).square().mean()
                    monitor.observe(loss)
                    loss.backward()
                    head_before = model.head.weight.detach().clone()
                    bias_before = bias.detach().clone()
                    optimizer.step()
                    if torch.equal(head_before, model.head.weight) or torch.equal(bias_before, bias):
                        raise RuntimeError("The head and bias should still train")
            if baseline:
                monitor.save_reference(path)
                print("Run A saved the active parameters in a healthy reference.", flush=True)
                print("Run B disconnects encoder.weight. The encoder bias and head keep training.", flush=True)
            else:
                alert = monitor.summary()["last_alert"]
                if not alert or (alert["code"], alert.get("parameter"), alert["step"]) != (
                    "partial_missing_gradients", "encoder.weight", 3
                ):
                    raise RuntimeError("Missed the disconnected encoder weight")
    print("Reference check passed. Only parameter names and shapes were reused.")


def split_demo():
    """Reproduce and verify a single stalled weight while its bias still moves."""
    torch.manual_seed(7)
    model = torch.nn.Sequential(OrderedDict(encoder=torch.nn.Linear(2, 1)))
    layer = model.encoder
    optimizer = torch.optim.SGD([{"params": [layer.weight], "lr": 0.},
                                 {"params": [layer.bias]}], lr=.01)
    print("The encoder bias updates, but its weight group has lr=0.", flush=True)
    with watch(model, optimizer) as monitor:
        for index in range(6):
            if index == 3:
                alert = monitor.summary()["last_alert"]
                if not alert or alert["code"] != "partial_zero_lr" or alert["parameters"] != ["encoder.weight"]:
                    raise RuntimeError("The zero-rate weight was not localized")
                print("Restoring the weight group's learning rate to 0.01.", flush=True)
                optimizer.param_groups[0]["lr"] = .01
            optimizer.zero_grad(set_to_none=True)
            loss = (model(torch.ones(4, 2)) - 2.).square().mean()
            monitor.observe(loss)
            loss.backward()
            weight, bias = layer.weight.detach().clone(), layer.bias.detach().clone()
            optimizer.step()
            if torch.equal(layer.bias, bias) or torch.equal(layer.weight, weight) != (index < 3):
                raise RuntimeError("Unexpected parameter movement")
    if monitor.summary()["alerts"] != {"partial_zero_lr": 1}:
        raise RuntimeError("Unexpected alerts")
    print("Verified that both weight and bias changed on the next three steps.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--reference", action="store_true", help="Detect a disconnected layer using a healthy run")
    modes.add_argument("--split", action="store_true", help="Find and verify a zero-rate weight group")
    args = parser.parse_args()
    if args.split:
        return split_demo()
    if args.reference:
        return reference_demo()
    torch.manual_seed(7)
    model = torch.nn.Sequential(OrderedDict(
        encoder=torch.nn.Linear(2, 4), activation=torch.nn.Tanh(), head=torch.nn.Linear(4, 1)))
    optimizer = torch.optim.SGD([{"params": model.encoder.parameters()},
                                 {"params": model.head.parameters()}], lr=.05)
    x = torch.tensor([[1., 0.], [0., 1.]])
    y = torch.tensor([[1.], [-1.]])
    with watch(model, optimizer) as monitor:
        print("Only the encoder stops updating at step 4. The head keeps training.", flush=True)
        for epoch in range(1, 8):
            if epoch == 4:
                optimizer.param_groups[0]["lr"] = 0.
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(x), y)
            if epoch == 7:
                loss = loss * float("nan")
            monitor.observe(loss, epoch=epoch)
            if epoch == 7:
                break  # The training loop decides whether to stop.
            loss.backward()
            before = model.head.weight.detach().clone()
            optimizer.step()
            if torch.equal(model.head.weight, before):
                raise RuntimeError("The control layer stopped updating")
            if epoch == 6:
                alert = monitor.summary()["last_alert"]
                if not alert or alert["layer"] != "encoder" or alert["last_update_step"] != 3:
                    raise RuntimeError("Expected an isolated encoder stall")
    expected = {"unchanged_weights": 1, "non_finite_loss": 1}
    if monitor.summary()["alerts"] != expected:
        raise RuntimeError(f"Unexpected alerts: {monitor.summary()}")
    info = monitor.feedback()
    print(f"Checked {info['sampled_steps']}/{info['optimizer_steps']} optimizer steps "
          f"and {info['losses_checked']} losses.")
    print("Both checks passed. No data was uploaded.")


if __name__ == "__main__":
    main()
