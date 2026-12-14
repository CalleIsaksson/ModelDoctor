"""Record two PyTorch runs and compare their measured optimizer steps."""

import argparse
import json
from urllib.request import Request, urlopen

import torch
from torch import nn

from modeldoctor_client import Run
from modeldoctor_client.step_probe import StepProbe


def train_run(name, *, endpoint, data_dir, skip_update=False):
    torch.manual_seed(7)
    inputs = torch.randn(96, 4)
    targets = (inputs[:, 0] + inputs[:, 1] > 0).long()
    model = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 2))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.15)
    loss_fn = nn.CrossEntropyLoss()
    probe = StepProbe(model)
    run = Run(name, project="PyTorch SDK example", dataset="synthetic split 64/32",
              architecture="FNN", metric_name="accuracy", endpoint=endpoint, data_dir=data_dir,
              timeout=5, step_probe=True, config={"loss": "cross_entropy", "seed": 7})
    with run:
        for epoch in range(4):
            for start in range(0, 64, 16):
                optimizer.zero_grad(set_to_none=True)
                end = start + 16
                loss_fn(model(inputs[start:end]), targets[start:end]).backward()
                with probe.measure():
                    if not skip_update:
                        optimizer.step()
            with torch.no_grad():
                train = model(inputs[:64])
                val = model(inputs[64:])
                run.log(epoch, train_loss=loss_fn(train, targets[:64]).item(),
                        val_loss=loss_fn(val, targets[64:]).item(),
                        train_acc=(train.argmax(1) == targets[:64]).float().mean().item(),
                        val_acc=(val.argmax(1) == targets[64:]).float().mean().item(),
                        signals={**probe.end_epoch(), "adjusted_lr": optimizer.param_groups[0]["lr"]})
    if not run.flush(timeout=5):
        raise RuntimeError(run.last_error or "The server did not receive the completed run.")
    return run.run_id


def diagnose(endpoint, reference, target):
    request = Request(endpoint.rstrip("/") + "/api/paired-analyze", method="POST",
                      headers={"Content-Type": "application/json"}, data=json.dumps({
                          "api_version": 1, "reference_run_id": reference, "target_run_id": target,
                          "trusted_reference": True,
                      }).encode())
    with urlopen(request, timeout=30) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000")
    parser.add_argument("--outbox", default="runs/sdk-example")
    args = parser.parse_args()
    torch.set_num_threads(1)
    options = {"endpoint": args.endpoint, "data_dir": args.outbox}
    reference = train_run("A - SGD reference", **options)
    target = train_run("B - missing optimizer step", skip_update=True, **options)
    result = diagnose(args.endpoint, reference, target)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if (result.get("source"), result.get("category")) != ("step_probe", "optimization_fault"):
        raise SystemExit("Expected measured optimizer-step diagnosis. Start the server in CPU telemetry mode.")


if __name__ == "__main__":
    main()
