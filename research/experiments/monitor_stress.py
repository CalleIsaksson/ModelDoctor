"""Controlled internal training incidents with randomized targets and start steps."""
import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.nn import functional as F

from modeldoctor_client import watch


CASES = ("detach", "brief_detach", "brief_zero", "gradual", "simultaneous", "early_update", "scheduler",
         "forward_nan", "resume", "clipping", "amp", "intentional_freeze", "conditional", "healthy")
CONTROLS = {"intentional_freeze", "conditional", "healthy"}


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(8, 8)
        self.blocks = nn.ModuleList(nn.Linear(8, 8) for _ in range(4))
        self.branch = nn.Linear(8, 8)
        self.readout = nn.Linear(8, 1)

    def forward(self, x, disconnect=None, branch=False):
        x = self.stem(x).tanh()
        for i, block in enumerate(self.blocks):
            if i == disconnect:
                output = F.linear(x, block.weight.detach(), block.bias)
            else:
                output = block(x)
            x = x + output.tanh()
        if branch:
            x = x + self.branch(x)
        return self.readout(x)


def optimizer_for(model, other):
    named = dict(model.named_parameters())
    return torch.optim.SGD([{"params": [named[f"blocks.{other}.weight"]]},
                            {"params": [p for k, p in named.items()
                                        if p.requires_grad and k != f"blocks.{other}.weight"]}], lr=.005)


def trial(case, seed, profile, work):
    torch.manual_seed(seed)
    rng = Random(seed)
    target, other = rng.sample(range(4), 2)
    onset = rng.randint(19, 34)
    model = Network()
    if case == "intentional_freeze":
        model.blocks[target].requires_grad_(False)
    opt = optimizer_for(model, other)
    reference = None
    if case == "resume":
        reference = work / "healthy.json"
        checkpoint = work / "checkpoint.pt"
        with watch(model, opt, mode="auto") as healthy:
            for _ in range(16):
                opt.zero_grad(set_to_none=True)
                model(torch.randn(4, 8)).square().mean().backward()
                opt.step()
        healthy.save_reference(reference)
        torch.save((model.state_dict(), opt.state_dict()), checkpoint)
        model = Network()
        opt = optimizer_for(model, other)
        weights, state = torch.load(checkpoint, weights_only=True)
        model.load_state_dict(weights)
        opt.load_state_dict(state)

    current = 0

    def poison_output(module, inputs, output):
        return torch.full_like(output, float("nan")) if current == onset else output

    if case == "forward_nan":
        model.blocks[target].register_forward_hook(poison_output)

    cases = {
        "detach": {("partial_missing_gradients", f"blocks.{target}")},
        "brief_detach": {("partial_missing_gradients", f"blocks.{target}")},
        "brief_zero": {("partial_vanishing_gradients", f"blocks.{target}")},
        "gradual": {("partial_vanishing_gradients", f"blocks.{target}")},
        "simultaneous": {("partial_missing_gradients", f"blocks.{target}"),
                         ("partial_zero_lr", f"blocks.{other}")},
        "early_update": {("accumulation_mismatch", None)},
        "scheduler": {("partial_zero_lr", f"blocks.{other}")},
        "forward_nan": {("non_finite_activation", f"blocks.{target}")},
        "resume": {("partial_missing_gradients", f"blocks.{target}")},
        "clipping": {("partial_vanishing_gradients", f"blocks.{target}")},
        "amp": {("amp_skips", None)},
    }
    wanted = cases.get(case, set())
    activation_layers = [f"blocks.{target}"] if case == "forward_nan" else []
    mode = {"reference": reference} if reference else {
        "expected_layers": [f"blocks.{i}" for i in range(4)
                            if case != "intentional_freeze" or i != target],
    }
    events = []
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        opt, [lambda t: float(t < onset - 1), lambda _: 1.]) if case in ("scheduler", "simultaneous") else None
    scaler = torch.amp.GradScaler("cpu", init_scale=16.) if case == "amp" else None
    with watch(model, opt, profile=profile, activation_layers=activation_layers, **mode,
               on_alert=lambda e: events.append(dict(e, received=current))) as monitor:
        for current in range(1, 53):
            opt.zero_grad(set_to_none=True)
            after_onset = current >= onset
            disconnect = case in ("detach", "simultaneous", "resume") and after_onset
            disconnect |= case == "brief_detach" and onset <= current < onset + 3
            if case == "early_update":
                monitor.begin_window(expected_batches=2)
            for batch in range(2 if case == "early_update" else 1):
                loss = model(torch.randn(4, 8), disconnect=target if disconnect else None,
                             branch=case == "conditional" and current % 3 == 0).square().mean()
                if case == "forward_nan" and current == onset:
                    break  # Verify the internal warning while protecting later updates.
                monitor.observe(loss)
                if scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                if case == "early_update" and current == onset and batch == 0:
                    opt.step()
            if case == "forward_nan" and current == onset:
                continue
            if case == "brief_zero" and onset <= current < onset + 3:
                model.blocks[target].weight.grad.zero_()
            if after_onset and case == "gradual":
                model.blocks[target].weight.grad.mul_(10. ** -min(current - onset + 1, 12))
            if after_onset and case == "clipping":
                nn.utils.clip_grad_norm_([model.blocks[target].weight], 0.)
            if scaler:
                if onset <= current < onset + 3:
                    model.blocks[target].weight.grad.fill_(float("inf"))
                with monitor.amp_update(scaler):
                    scaler.step(opt)
                    scaler.update()
            elif case != "early_update" or current != onset:
                opt.step()
            if scheduler:
                scheduler.step()
    relevant = [e for e in events if e["received"] >= onset and (e["code"], e["layer"]) in wanted]
    matches = {(e["code"], e["layer"]) for e in relevant}
    unexpected = [e for e in events if e["received"] < onset or (e["code"], e["layer"]) not in wanted]
    return dict(case=case, seed=seed, profile=profile, onset=onset, parameter=f"blocks.{target}.weight",
                expected=len(wanted), matched=len(matches),
                last_correct_after=max((e["received"] - onset + 1 for e in relevant), default=None),
                unexpected=len(unexpected), events=events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = []
    with TemporaryDirectory() as work:
        for profile in ("light", "balanced", "deep"):
            for seed in (109, 251, 421):
                rows.extend(trial(case, seed, profile, Path(work)) for case in CASES)
    summary = {}
    for profile in ("light", "balanced", "deep"):
        trials = [r for r in rows if r["profile"] == profile]
        summary[profile] = dict(correct=sum(r["matched"] for r in trials), expected=sum(r["expected"] for r in trials),
                                healthy_alerts=sum(bool(r["events"]) for r in trials if r["case"] in CONTROLS),
                                misses=Counter({c: sum(r["expected"] - r["matched"] for r in trials if r["case"] == c)
                                                for c in CASES}),
                                unexpected=sum(r["unexpected"] for r in trials))
    args.output.write_text(json.dumps(dict(torch=torch.__version__, summary=summary, trials=rows),
                                      indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
