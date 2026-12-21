"""Offline smoke test for the local PyTorch monitor."""

import argparse
from collections import OrderedDict

import torch

from . import watch


def reference_demo():
    """Compare two independent runs with the same intended trainable layers."""
    expected = ()
    for baseline in (True, False):
        torch.manual_seed(7 if baseline else 8)
        model = torch.nn.Sequential(OrderedDict(
            encoder=torch.nn.Linear(2, 4), head=torch.nn.Linear(4, 1)))
        optimizer = torch.optim.SGD(model.parameters(), lr=.01)
        with watch(model, optimizer, learn_steps=16 if baseline else 0,
                   expected_layers=expected) as monitor:
            for _ in range(16 if baseline else 4):
                optimizer.zero_grad(set_to_none=True)
                encoded = model.encoder(torch.randn(4, 2))
                # Simulate an accidental detach in run B, from its first step.
                output = model.head(encoded if baseline else encoded.detach())
                loss = output.square().mean()
                monitor.observe(loss)
                loss.backward()
                head_before = model.head.weight.detach().clone()
                optimizer.step()
                if torch.equal(head_before, model.head.weight):
                    raise RuntimeError("The head should still train")
        if baseline:
            expected = monitor.learned_layers
            if monitor.summary()["alerts"] or expected != ("encoder", "head"):
                raise RuntimeError("Unexpected baseline")
            print("Run A learned active layers:", ", ".join(expected), flush=True)
            print("Run B disconnects the encoder. The head keeps training.", flush=True)
        else:
            alert = monitor.summary()["last_alert"]
            if not alert or (alert["code"], alert["layer"], alert["step"]) != ("missing_gradients", "encoder", 3):
                raise RuntimeError("Missed the disconnected encoder")
    print("Reference check passed. Only layer names were reused.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true", help="Detect a disconnected layer using a healthy run")
    if parser.parse_args().reference:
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
