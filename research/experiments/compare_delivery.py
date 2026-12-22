"""Replay the same cases with immediate and buffered delivery. Requires CUDA."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import silent_layers


SCENARIOS = {
    "declared": "--onset 24 --steps 30",
    "undeclared": "--onset 24 --steps 30 --no-expectations",
    "learned": "--onset 24 --steps 30 --learn-steps 16",
    "startup": "--steps 30 --learn-steps 16",
    "reference": "--steps 30 --reference-steps 16",
    "gpu": "--onset 61 --steps 67 --learn-steps 16 --device cuda --seeds 103 127 149 163",
}


def summarize(name, batch, data):
    delays = [r["received"] - r["step"] for r in data["trials"] if r["first"]]
    if any(not 0 <= delay < batch for delay in delays):
        raise AssertionError(f"Delivery delay out of bounds in {name}")
    return dict(test=name, gradient_batch_size=batch, summary=data["summary"], max_delay=max(delays, default=None))


def compare(name, direct, buffered):
    fields = ("model", "seed", "case", "first", "layer", "step", "correct")
    for a, b in zip(direct["trials"], buffered["trials"], strict=True):
        if any(a[k] != b[k] for k in fields):
            raise AssertionError(f"Changed diagnosis in {name}: {a} versus {b}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mnist")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = []
    with TemporaryDirectory() as work:
        for name, options in SCENARIOS.items():
            runs = []
            for batch in (1, 8):
                data = silent_layers.main([args.mnist, *options.split(), "--gradient-batch-size",
                                           str(batch), "--output", str(Path(work) / "trial.json")])
                report.append(summarize(name, batch, data))
                runs.append(data)
            compare(name, *runs)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
