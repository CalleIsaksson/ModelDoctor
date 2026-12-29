"""Interleave timing and optional fault checks between local SDK revisions."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from random import Random
from statistics import median
from tempfile import TemporaryDirectory

import torch

from modeldoctor_client import watch
from .monitor_workloads import run


def paired_overhead(trials):
    plain = {row["seed"]: row["seconds"] for row in trials["plain"]}
    rng = Random(31)
    result = {}
    for mode, rows in trials.items():
        if mode == "plain":
            continue
        ratios = {row["seed"]: 100 * (row["seconds"] / plain[row["seed"]] - 1) for row in rows}
        values = list(ratios.values())
        interval = None
        if len(values) >= 10:
            # Resample whole matched trials. Keep the same seed across both timings.
            estimate = sorted(median(rng.choices(values, k=len(values))) for _ in range(10_000))
            interval = [estimate[250], estimate[9749]]
        result[mode] = dict(by_seed_percent=ratios, median_percent=median(values),
                            range_percent=[min(values), max(values)], bootstrap_95_percent=interval)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("baseline", type=Path, help="Local monitor.py from the revision to compare")
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default="bert", choices=("bert", "transformer", "resnet18"))
    parser.add_argument("--rounds", default=4, type=int)
    parser.add_argument("--steps", default=1024, type=int)
    parser.add_argument("--seed-start", default=181, type=int)
    parser.add_argument("--label", default="fused")
    parser.add_argument("--check-faults", action="store_true")
    parser.add_argument("--skip-baseline", action="store_true", help="Only time the current SDK and plain PyTorch")
    args = parser.parse_args()
    if args.rounds < 1 or args.steps < 32 or args.label in {"original", "plain"}:
        parser.error("Use positive rounds, at least 32 steps and a distinct label")
    torch.set_num_threads(1)
    factories = {}
    if not args.skip_baseline:
        spec = spec_from_file_location("modeldoctor_client._baseline", args.baseline)
        original = module_from_spec(spec)
        spec.loader.exec_module(original)
        factories["original"] = original.watch
    factories[args.label] = watch
    trials = {mode: [] for mode in (*factories, "plain")}
    faults = {}
    with TemporaryDirectory() as work:
        path = Path(work) / "healthy.json"
        run(args.model, args.data, 11, 18, 32, {"mode": "auto"}, save=path)
        options = dict(reference=path, loss_batch_size=16, gradient_batch_size=8, profile="balanced")
        run(args.model, args.data, 11, 12, 32, options)
        for index in range(args.rounds):
            seed = args.seed_start + index
            modes = list(trials)
            shift = index % len(modes)
            modes = modes[shift:] + modes[:shift]
            if len(modes) == 3 and index % 2:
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
                if len(set(findings)) > 1:
                    raise RuntimeError(f"Changed diagnosis or delivery for {case}: {findings}")
                faults[case] = results
    medians = {mode: median(row["seconds"] for row in rows) for mode, rows in trials.items()}
    order = "Alternate plain and SDK by seed" if args.skip_baseline else "Rotate and reverse order within each seed"
    report = dict(steps=args.steps, model=args.model, faults=faults, order=order,
                  medians=medians, paired_overhead=paired_overhead(trials),
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__, trials=trials)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(medians, flush=True)


if __name__ == "__main__":
    main()
