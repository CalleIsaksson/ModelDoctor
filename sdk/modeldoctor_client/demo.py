"""Offline smoke test for the local PyTorch monitor."""

from collections import OrderedDict

import torch

from . import watch


def main():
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
