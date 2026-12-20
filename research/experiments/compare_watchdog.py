"""Replay the exact training losses in the published mldoct watchdog (optional)."""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from unittest.mock import Mock, patch

import numpy as np
import torch

from modeldoctor_client import watch
from research.experiments.silent_layers import CONTROLS, FAULTS, trial

WHEEL_SHA256 = "b77f676568b151029755c374c77577b3f48d22665d043fc4acad2c99ec80adb0"


def replay(watchdog, lines):
    process = Mock(stdout=io.StringIO("\n".join(lines) + "\n"), returncode=0)
    # Feed recorded stdout, disable the unrelated VRAM thread and intercept rendering.
    console = Mock()
    with patch.object(watchdog, "subprocess", Mock(Popen=Mock(return_value=process))), \
            patch.object(watchdog, "threading", Mock()), patch.object(watchdog, "console", console), \
            redirect_stdout(io.StringIO()):
        watchdog.run_watchdog("replay.py")
    panels = [str(c.args[0].title) for c in console.print.call_args_list
              if c.args and isinstance(c.args[0], watchdog.Panel)]
    if not panels or "WATCHDOG" not in panels[0]:
        raise RuntimeError("Unexpected watchdog output")
    return panels[1:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mnist")
    parser.add_argument("wheel", type=Path)
    args = parser.parse_args()
    if sha256(args.wheel.read_bytes()).hexdigest() != WHEEL_SHA256:
        parser.error("Use the published mldoct 1.0.0 wheel")
    # Load only the pinned watchdog, without invoking the CLI or static code fixer.
    sys.path.insert(0, str(args.wheel.resolve() / "mldoctor"))
    try:
        import watchdog
    finally:
        sys.path.pop(0)
    torch.set_num_threads(1)
    with np.load(args.mnist) as data:
        x = torch.as_tensor(data["x_train"]).float() / 255
        y = torch.as_tensor(data["y_train"], dtype=torch.long)
    rows = []
    for kind in ("mlp", "cnn", "gru"):
        for seed in (11, 23, 37, 53):
            for case in (*FAULTS, *CONTROLS):
                lines = []
                row = trial(x, y, kind, seed, case, 50, 10, 0, lines)
                row["watchdog"] = replay(watchdog, lines)
                rows.append(row)
    visible = {}
    for value in (float("nan"), float("inf"), 20000.):
        model = torch.nn.Linear(1, 1)
        events = []
        with watch(model, torch.optim.SGD(model.parameters(), lr=.1), on_alert=events.append) as m:
            m.observe(value)
        visible[str(value)] = {"watchdog": replay(watchdog, [f"loss={value}"]),
                               "monitor": [e["code"] for e in events]}
    if not visible["nan"]["watchdog"] or not visible["20000.0"]["watchdog"]:
        raise RuntimeError("Watchdog positive controls failed")
    print(json.dumps({"visible_scalar_checks": visible, "trials": rows}, indent=2))


if __name__ == "__main__":
    main()
