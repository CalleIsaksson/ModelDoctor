"""Compare same-input native and hand-written gradient checks on small eager loops."""
import argparse
from collections import Counter
import json
from pathlib import Path
import warnings

import torch

from modeldoctor_client import watch
from .monitor_stress import Network, optimizer_for


def trial(tool, case):
    torch.manual_seed(131)
    model = Network()
    opt = optimizer_for(model, other=2)
    parameter = model.blocks[2].weight
    events, pending = [], Counter()
    monitor = watch(model, opt, mode="debug", expected_layers="blocks.2", on_alert=events.append) if tool == "modeldoctor" else None
    observed = None
    try:
        for step in range(1, 21):
            opt.zero_grad(set_to_none=True)
            with torch.autograd.set_detect_anomaly(tool == "anomaly", check_nan=True):
                x = torch.randn(4, 8)
                loss = model(x, disconnect=2 if case == "detach" and step >= 10 else None).square().mean()
                if case == "nan_backward" and step == 10:
                    # At zero the signed square root contributes an infinite derivative.
                    # Multiplying that derivative by zero yields NaN in backward.
                    loss = loss + (loss * 0).sqrt()
                try:
                    loss.backward()
                except RuntimeError as error:
                    if tool != "anomaly" or "nan" not in str(error).lower():
                        raise
                    observed = dict(step=step, code="anomaly_nan", layer=None)
                    break
            if case == "zero_gradient" and step >= 10:
                parameter.grad.zero_()
            if case == "zero_rate" and step >= 10:
                opt.param_groups[0]["lr"] = 0.
            if tool == "manual":
                grad = parameter.grad
                flags = {
                    "partial_missing_gradients": grad is None,
                    "partial_vanishing_gradients": grad is not None and not grad.ne(0).any().item(),
                    "partial_zero_lr": grad is not None and opt.param_groups[0]["lr"] == 0.,
                    "non_finite_grad_norm": grad is not None and not grad.isfinite().all().item(),
                }
                for code, flag in flags.items():
                    pending[code] = pending[code] + 1 if flag else 0
                    if pending[code] == (1 if code == "non_finite_grad_norm" else 3) and observed is None:
                        observed = dict(step=step, code=code, layer="blocks.2")
            opt.step()
            if events:
                first = events[0]
                observed = {key: first[key] for key in ("step", "code", "layer")}
            if observed is not None:
                break
    finally:
        if monitor is not None:
            monitor.close()
    return dict(tool=tool, case=case, first=observed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Error detected in")
        results = [trial(tool, case) for case in ("healthy", "detach", "zero_gradient", "zero_rate", "nan_backward")
                   for tool in ("modeldoctor", "manual", "anomaly")]
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results))


if __name__ == "__main__":
    main()
