"""Interleave BERT timing runs with the prior monitor and shared CUDA reads."""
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
    parser.add_argument("baseline", type=Path, help="Local monitor.py from commit 328ee29")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    spec = spec_from_file_location("modeldoctor_client._baseline", args.baseline)
    original = module_from_spec(spec)
    spec.loader.exec_module(original)

    steps = 1024
    trials = {"original": [], "fused": [], "plain": []}
    with TemporaryDirectory() as work:
        path = Path(work) / "healthy.json"
        run("bert", args.data, 11, 18, 32, {"mode": "auto"}, save=path)
        options = dict(reference=path, loss_batch_size=16, gradient_batch_size=8, profile="balanced")
        run("bert", args.data, 11, 12, 32, options)
        for index, seed in enumerate(range(181, 185)):
            modes = list(trials)
            modes = modes[index % 3:] + modes[:index % 3]
            if index % 2:
                modes.reverse()
            for mode in modes:
                row = run("bert", args.data, seed, steps, 32, options if mode != "plain" else None,
                          monitor_factory=original.watch if mode == "original" else watch)
                trials[mode].append(row)
                print(seed, mode, row["seconds"], flush=True)
    medians = {mode: median(row["seconds"] for row in rows) for mode, rows in trials.items()}
    report = dict(steps=steps, model="bert", order="Rotate and reverse order within each seed", medians=medians,
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__, trials=trials)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(medians, flush=True)


if __name__ == "__main__":
    main()
