"""Controlled silent faults and matched exceptions on real MNIST inputs."""
import argparse
from collections import Counter
from inspect import signature
import json
from pathlib import Path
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


def trial(x, y, kind, seed, case, interval, steps, onset, log=None, *, declare=True, learn_steps=0, reference=None, gradient_batch_size=1):
    torch.manual_seed(seed)
    net = Network(kind).to(x.device)
    if case == 'intentional_freeze':
        net.encoder.requires_grad_(False)
    groups = [{"params": net.head.parameters()}]
    if case not in ("omitted", "other_optimizer"):
        groups.append({"params": net.encoder.parameters()})
    opt = torch.optim.SGD(groups, lr=.02)
    other = torch.optim.SGD(net.encoder.parameters(), lr=.02) if case == "other_optimizer" else None
    events = []
    position = 0

    def record(event):
        events.append(dict(event, received=position))

    options = {"gradient_batch_size": gradient_batch_size} if "gradient_batch_size" in signature(watch).parameters else {}
    # In all ordinary runs both layers are expected to train, including healthy controls.
    ignored = ["encoder"] if other else []
    expected = ["head"] if case in ("intentional_freeze", "other_optimizer") else ["head", "encoder"]
    if not declare or learn_steps:
        expected = ()
    if reference is not None:
        # Match the planned training policy, never infer from the fault label.
        policy = case if case in ("intentional_freeze", "other_optimizer") else "normal"
        expected = reference[kind, policy]
    with watch(net, opt, every_n_steps=interval, expected_layers=expected,
               learn_steps=learn_steps,
               ignore_layers=ignored, on_alert=record, **options) as monitor:
        for index in range(steps):
            position = index + 1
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
    correct = ((first.get("step") or 0) > onset and first.get("code") == FAULTS.get(case) and first.get("layer") == "encoder"
               and (case != "zero_lr" or first.get("zero_learning_rate") is True))
    return dict(model=kind, seed=seed, case=case, first=first.get("code"), layer=first.get("layer"),
                step=first.get("step"), received=first.get("received"),
                correct=correct if case in FAULTS else not events,
                alerts=len(events), learned=monitor.learned_layers)


def healthy_reference(x, y, steps):
    layers = {}
    for kind in ("mlp", "cnn", "gru"):
        for policy in ("normal", "intentional_freeze", "other_optimizer"):
            row = trial(x, y, kind, 191, policy, None, steps, 0, learn_steps=steps)
            if row["alerts"] or not row["learned"]:
                raise RuntimeError(f"Check the reference run: {row}")
            layers[kind, policy] = row["learned"]
    return layers


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mnist")
    parser.add_argument("--interval", type=int, default=None, help="Override automatic monitoring with a block size")
    parser.add_argument("--gradient-batch-size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--onset", type=int, default=0, help="Healthy steps before injection")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--reference-steps", type=int, default=0, help="Reuse a separate healthy run per policy")
    modes.add_argument("--learn-steps", type=int, default=0)
    modes.add_argument("--no-expectations", action="store_true", help="Omit expected_layers from the monitor")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--output", type=Path, help="Save the full report and print the summary")
    args = parser.parse_args(argv)
    if not 0 <= args.onset < args.steps:
        parser.error("Choose an onset before the last step")
    torch.set_num_threads(1)
    with np.load(args.mnist) as data:
        x = torch.as_tensor(data["x_train"]).float() / 255
        y = torch.as_tensor(data["y_train"], dtype=torch.long)
    x, y = x.to(args.device), y.to(args.device)
    seeds = args.seeds or ((61, 71, 83, 97) if args.onset else (11, 23, 37, 53))
    reference = healthy_reference(x, y, args.reference_steps) if args.reference_steps else None
    rows = [trial(x, y, kind, seed, case, args.interval, args.steps, args.onset, declare=not args.no_expectations,
                  learn_steps=args.learn_steps, reference=reference, gradient_batch_size=args.gradient_batch_size)
            for kind in ("mlp", "cnn", "gru") for seed in seeds
            for case in (*FAULTS, *CONTROLS)
            if not args.onset or case != "omitted"]
    faults = [row for row in rows if row["case"] in FAULTS]
    controls = [row for row in rows if row["case"] in CONTROLS]
    delays = [row["step"] for row in faults if row["correct"]]
    latency = [row["received"] - args.onset for row in faults if row["correct"]]
    summary = dict(median_affected_steps=median(latency) if latency else None,
                   max_affected_steps=max(latency, default=None), faults=len(faults), detected=sum(bool(r["alerts"]) for r in faults),
                   first_correct_and_localized=len(delays), median_step=median(delays) if delays else None,
                   controls=len(controls), false_alerts=sum(bool(r["alerts"]) for r in controls),
                   misses_by_case=Counter(r["case"] for r in rows if not r["correct"]))
    result = dict(torch=torch.__version__, gradient_batch_size=args.gradient_batch_size, device=args.device, declared=not (args.no_expectations or args.learn_steps or reference),
                  reference_steps=args.reference_steps,
                  reference={f"{k}/{p}": v for (k, p), v in (reference or {}).items()},
                  learn_steps=args.learn_steps,
                  interval=args.interval or "auto", steps=args.steps, onset=args.onset, summary=summary, trials=rows)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps(summary))
    else:
        print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
