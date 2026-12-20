"""Controlled silent faults and matched exceptions on real MNIST inputs."""
import argparse
from collections import Counter
import json
from statistics import median

import numpy as np
import torch
from torch import nn

from modeldoctor_client import watch


FAULTS = {"omitted": "missing_optimizer_params", "zero_lr": "unchanged_weights",
          "detached": "missing_gradients", "frozen": "frozen_layer",
          "zero_gradient": "vanishing_gradients"}
CONTROLS = ("normal", "warmup", "intentional_freeze", "other_optimizer", "accumulate")


class Network(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == "cnn":
            self.encoder = nn.Conv2d(1, 8, 3)
        elif kind == "gru":
            self.encoder = nn.GRU(28, 8, batch_first=True)
        else:
            self.encoder = nn.Linear(784, 8)
        self.head = nn.Linear(8, 10)

    def forward(self, x, case):
        if self.kind == "cnn":
            h = self.encoder(x[:, None]).mean((2, 3))
        elif self.kind == "gru":
            h = self.encoder(x)[1][-1]
        else:
            h = self.encoder(x.flatten(1))
        if case == "detached":
            h = h.detach()
        if case == "zero_gradient":
            h = h.detach() + h * 0
        return self.head(h.tanh())


def trial(x, y, kind, seed, case, interval, steps, onset, log=None):
    torch.manual_seed(seed)
    net = Network(kind)
    if case == 'intentional_freeze':
        net.encoder.requires_grad_(False)
    groups = [{"params": net.head.parameters()}]
    if case not in ("omitted", "other_optimizer"):
        groups.append({"params": net.encoder.parameters()})
    opt = torch.optim.SGD(groups, lr=.02)
    other = torch.optim.SGD(net.encoder.parameters(), lr=.02) if case == "other_optimizer" else None
    events = []
    # In all ordinary runs both layers are expected to train, including healthy controls.
    ignored = ["encoder"] if other else []
    expected = ["head"] if case in ("intentional_freeze", "other_optimizer") else ["head", "encoder"]
    with watch(net, opt, every_n_steps=interval, expected_layers=expected,
               ignore_layers=ignored, on_alert=events.append) as monitor:
        for index in range(steps):
            active_case = case if index >= onset else "normal"
            if active_case == "frozen":
                net.encoder.requires_grad_(False)
            net.zero_grad(set_to_none=True)
            if active_case in ("warmup", "zero_lr"):
                opt.param_groups[1]["lr"] = 0. if index - onset < 2 or case == "zero_lr" else .02
            batches = 2 if case == "accumulate" else 1
            for batch in range(batches):
                start = (seed * 101 + 32 * index + batch * 16) % (len(y) - 16)
                loss = nn.functional.cross_entropy(net(x[start:start+16], active_case), y[start:start+16]) / batches
                if log is not None:
                    log.append(f"step={index + 1} loss={loss.item():.8f}")
                monitor.observe(loss, epoch=1)
                loss.backward()
            opt.step()
            if other:
                other.step()
    if any(e["code"] == "monitor_error" for e in events):
        raise RuntimeError(events)
    first = events[0] if events else {}
    correct = (first.get("code") == FAULTS.get(case) and first.get("layer") == "encoder"
               and (case != "zero_lr" or first.get("zero_learning_rate") is True))
    return dict(model=kind, seed=seed, case=case, first=first.get("code"), layer=first.get("layer"),
                step=first.get("step"), correct=correct if case in FAULTS else not events,
                alerts=len(events))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mnist")
    parser.add_argument("--interval", type=int, default=None, help="Override automatic monitoring with a block size")
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--onset", type=int, default=0, help="Healthy steps before injection")
    args = parser.parse_args()
    if not 0 <= args.onset < args.steps:
        parser.error("Choose an onset before the last step")
    torch.set_num_threads(1)
    with np.load(args.mnist) as data:
        x = torch.as_tensor(data["x_train"]).float() / 255
        y = torch.as_tensor(data["y_train"], dtype=torch.long)
    rows = [trial(x, y, kind, seed, case, args.interval, args.steps, args.onset)
            for kind in ("mlp", "cnn", "gru") for seed in ((61, 71, 83, 97) if args.onset else (11, 23, 37, 53))
            for case in (*FAULTS, *CONTROLS)
            if not args.onset or case != "omitted"]
    faults = [row for row in rows if row["case"] in FAULTS]
    controls = [row for row in rows if row["case"] in CONTROLS]
    delays = [row["step"] for row in faults if row["correct"]]
    summary = dict(faults=len(faults), detected=sum(bool(r["alerts"]) for r in faults),
                   first_correct_and_localized=len(delays), median_step=median(delays) if delays else None,
                   controls=len(controls), false_alerts=sum(bool(r["alerts"]) for r in controls),
                   misses_by_case=Counter(r["case"] for r in rows if not r["correct"]))
    print(json.dumps(dict(torch=torch.__version__, interval=args.interval or "auto", steps=args.steps, onset=args.onset,
                          summary=summary, trials=rows), indent=2))


if __name__ == "__main__":
    main()
