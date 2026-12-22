"""Profile operator counts separately from uninstrumented wall-clock trials."""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch

import modeldoctor_client as md
from .benchmark_watch import train


def profile(x, y, kind, mode):
    from torch.profiler import ProfilerActivity, profile
    activities = [ProfilerActivity.CPU]
    if ProfilerActivity.CUDA in torch.profiler.supported_activities():
        activities.append(ProfilerActivity.CUDA)
    with profile(activities=activities) as trace:
        train(x[:8192], y[:8192], mode, 1, kind)
    keys = ("aten::linalg_vector_norm", "aten::_foreach_norm", "aten::stack",
            "cudaStreamSynchronize", "cudaMemcpyAsync", "aten::to", "aten::_to_copy",
            "aten::copy_", "aten::clone", "aten::detach", "cudaLaunchKernel")
    return {e.key: dict(count=e.count, cpu_self_us=round(e.self_cpu_time_total))
            for e in trace.key_averages() if e.key in keys}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mnist")
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default="cnn", choices=("cnn", "mlp", "gru"))
    parser.add_argument("--mode", choices=("declared", "batched"), default="declared")
    parser.add_argument("--rounds", default=8, type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with np.load(args.mnist) as data:
        x = torch.as_tensor(data["x_train"], device="cuda").float().unsqueeze(1) / 255
        y = torch.as_tensor(data["y_train"], device="cuda", dtype=torch.long)
    modes = ["plain", args.mode]
    for mode in modes:
        train(x[:4096], y[:4096], mode, 1, args.model)
    trials = {key: [] for key in modes}
    for i in range(args.rounds):
        for mode in modes if i % 2 == 0 else modes[::-1]:
            trials[mode].append(train(x, y, mode, 3, args.model))
    medians = {k: median(row["seconds"] for row in rows) for k, rows in trials.items()}
    result = dict(sdk=md.__version__, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  model=args.model, epochs=3, images=len(y), medians=medians,
                  overhead_pct=round(100 * (medians[args.mode] / medians["plain"] - 1), 2),
                  trials=trials)
    print(medians, result["overhead_pct"], flush=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    result["profile_64_steps"] = {m: profile(x, y, args.model, m) for m in modes}
    print(result["profile_64_steps"])
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
