"""Offline smoke test for the local PyTorch monitor."""

import torch

from . import watch


def main():
    torch.manual_seed(7)
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=.05)
    x = torch.tensor([[1., 0.], [0., 1.]])
    y = torch.tensor([[1.], [-1.]])
    with watch(model, optimizer, every_n_steps=1) as monitor:
        print("Healthy steps, then a deliberate zero learning rate and a NaN.", flush=True)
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
            optimizer.step()
    expected = {"unchanged_weights": 1, "non_finite_loss": 1}
    if monitor.summary()["alerts"] != expected:
        raise RuntimeError(f"Unexpected alerts: {monitor.summary()}")
    print("Both checks passed. No data was uploaded.")


if __name__ == "__main__":
    main()
