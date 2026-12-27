"""Run isolated plain, monitored and late-fault PyTorch endurance trials."""
import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import psutil
import torch
from torch import nn

import modeldoctor_client as md


CHECKPOINTS = (1_000, 10_000, 50_000, 100_000)


def mib(value):
    return round(value / 2**20, 3)


def run(arm, device, steps):
    torch.set_num_threads(1)
    torch.manual_seed(131)
    torch.use_deterministic_algorithms(True)
    use_cuda = device == "cuda"
    model = nn.Sequential(nn.Linear(16, 24), nn.Tanh(), nn.Linear(24, 4)).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=.015)
    x = torch.randn(32, 8, 16, device=device)
    y = torch.randn(32, 8, 4, device=device)
    process = psutil.Process()
    records = []
    first = None
    onset = max(17, steps - 96) if arm == "fault" else None
    marks = {*CHECKPOINTS, steps}
    alert_count = 0

    def warn(event):
        nonlocal first, alert_count
        alert_count += 1
        if first is None:
            first = dict(event, delivered_at=step)

    def sync():
        if use_cuda:
            torch.cuda.synchronize()

    def training_step(step, monitor=None, inject=False):
        batch = step % len(x)
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(model(x[batch]), y[batch])
        if monitor is not None:
            monitor.observe(loss)
        loss.backward()
        if inject:
            model[0].weight.grad = None
        optimizer.step()
        return loss

    # Initialize optimizer and backend caches, then put every trial back at
    # the same initial weights. Warmup adds no monitor state to the experiment.
    initial = {key: value.detach().clone() for key, value in model.state_dict().items()}
    for step in range(100):
        training_step(step)
    model.load_state_dict(initial)
    del initial
    sync()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    def checkpoint(step, seconds, monitor):
        row = dict(step=step, elapsed_seconds=round(seconds, 6), rss_mib=mib(process.memory_info().rss),
                   optimizer_hooks=[len(optimizer._optimizer_step_pre_hooks), len(optimizer._optimizer_step_post_hooks)])
        if use_cuda:
            row.update(cuda_allocated_mib=mib(torch.cuda.memory_allocated()),
                       cuda_reserved_mib=mib(torch.cuda.memory_reserved()),
                       cuda_peak_mib=mib(torch.cuda.max_memory_allocated()))
        if monitor is not None:
            row.update(coverage=monitor.feedback(), monitor_state=dict(
                active_alerts=len(monitor._active),
                pending_verifications=len(monitor._verify_weights),
                sampled_block_histories=len(monitor._block_checks),
                exact_weight_histories=sum(len(state.exact_checks) for state in monitor._states.values()),
                partial_gradient_streaks=len(monitor._partial_gradient_streaks),
            ))
        return row

    before = checkpoint(0, 0, None)
    step = 0
    start = perf_counter()
    scope = (md.watch(model, optimizer, mode="auto", profile="balanced", loss_batch_size=16,
                      on_alert=warn) if arm != "plain" else nullcontext())
    with scope as monitor:
        for step in range(1, steps + 1):
            inject = onset is not None and onset <= step < onset + 6
            loss = training_step(step, monitor, inject)
            if step in marks:
                sync()
                records.append(checkpoint(step, perf_counter() - start, monitor))
    sync()
    after = checkpoint(steps, perf_counter() - start, monitor)
    # Verify identical learned weights across isolated healthy runs.
    digest = sha256()
    for parameter in model.parameters():
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return dict(arm=arm, device=device, torch=torch.__version__, sdk=md.__version__,
                gpu=torch.cuda.get_device_name() if use_cuda else None, before=before, checkpoints=records,
                after=after, final_loss=loss.item(), weights_sha256=digest.hexdigest(),
                fault_start=onset, first_alert=first, alerts=alert_count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--worker", choices=("plain", "monitor", "fault"))
    args = parser.parse_args()
    if args.steps < 1_000:
        parser.error("Use at least 1,000 steps")
    if args.worker:
        data = run(args.worker, args.device, args.steps)
        args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return

    result = {}
    with TemporaryDirectory() as work:
        for arm in ("plain", "monitor", "fault"):
            path = Path(work, arm + ".json")
            subprocess.run([sys.executable, "-m", "research.experiments.monitor_endurance", str(path),
                            "--steps", str(args.steps), "--device", args.device, "--worker", arm], check=True)
            data = result[arm] = json.loads(path.read_text(encoding="utf-8"))
            print(arm, data["after"]["elapsed_seconds"], data["alerts"], flush=True)
    plain, monitored, fault = (result[key] for key in ("plain", "monitor", "fault"))
    result["validation"] = {
        "healthy_run_without_alerts": monitored["alerts"] == 0,
        "monitored_step_count_matches": monitored["after"]["coverage"]["optimizer_steps"] == args.steps,
        "identical_healthy_weights": plain["weights_sha256"] == monitored["weights_sha256"],
        "identical_healthy_loss": plain["final_loss"] == monitored["final_loss"],
        "all_hooks_removed": all(r["after"]["optimizer_hooks"] == r["before"]["optimizer_hooks"]
                                 for r in (plain, monitored, fault)),
        "late_fault_localized": bool(fault["first_alert"] and
                                     fault["first_alert"]["code"] == "partial_missing_gradients" and
                                     fault["first_alert"]["parameter"] == "0.weight" and
                                     0 <= fault["first_alert"]["delivered_at"] - fault["fault_start"] <= 8),
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(result["validation"], flush=True)
    if not all(result["validation"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
