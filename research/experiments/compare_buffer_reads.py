"""Interleave timing and optional fault checks between local SDK revisions."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import torch

from modeldoctor_client import watch
from .monitor_workloads import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("baseline", type=Path, help="Local monitor.py from the revision to compare")
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default="bert", choices=("bert", "transformer", "resnet18"))
    parser.add_argument("--rounds", default=4, type=int)
    parser.add_argument("--steps", default=1024, type=int)
    parser.add_argument("--label", default="fused")
    parser.add_argument("--check-faults", action="store_true")
    args = parser.parse_args()
    if args.rounds < 1 or args.steps < 32 or args.label in {"original", "plain"}:
        parser.error("Use positive rounds, at least 32 steps and a distinct label")
    torch.set_num_threads(1)
    spec = spec_from_file_location("modeldoctor_client._baseline", args.baseline)
    original = module_from_spec(spec)
    spec.loader.exec_module(original)

    trials = {"original": [], args.label: [], "plain": []}
    faults = {}
    factories = {"original": original.watch, args.label: watch}
    with TemporaryDirectory() as work:
        path = Path(work) / "healthy.json"
        run(args.model, args.data, 11, 18, 32, {"mode": "auto"}, save=path)
        options = dict(reference=path, loss_batch_size=16, gradient_batch_size=8, profile="balanced")
        run(args.model, args.data, 11, 12, 32, options)
        for index, seed in enumerate(range(181, 181 + args.rounds)):
            modes = list(trials)
            modes = modes[index % 3:] + modes[:index % 3]
            if index % 2:
                modes.reverse()
            for mode in modes:
                row = run(args.model, args.data, seed, args.steps, 32, options if mode != "plain" else None,
                          monitor_factory=factories.get(mode, watch))
                trials[mode].append(row)
                print(seed, mode, row["seconds"], flush=True)
        if args.check_faults:
            for case in ("missing", "zero", "zero_lr"):
                results = {mode: run(args.model, args.data, 181, 72, 32, options, fault=case,
                                     monitor_factory=factory) for mode, factory in factories.items()}
                findings = []
                for row in results.values():
                    if not row["correct_first"]:
                        raise RuntimeError(f"Missed {case}: {row}")
                    event = row["first"]
                    findings.append(tuple(event.get(key) for key in ("code", "layer", "step", "parameter", "received")))
                if findings[0] != findings[1]:
                    raise RuntimeError(f"Changed diagnosis or delivery for {case}: {findings}")
                faults[case] = results
    medians = {mode: median(row["seconds"] for row in rows) for mode, rows in trials.items()}
    report = dict(steps=args.steps, model=args.model, faults=faults, order="Rotate and reverse order within each seed", medians=medians,
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__, trials=trials)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(medians, flush=True)


if __name__ == "__main__":
    main()
