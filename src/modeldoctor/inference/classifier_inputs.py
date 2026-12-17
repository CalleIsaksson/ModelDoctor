"""Versioned compact observed inputs for direct eight-class classification."""

from collections import Counter
import json
import math

from src.modeldoctor.telemetry.fault_data import CURVES, DYNAMIC_FEATURES


INPUT_VERSION = "compact_observations_v1"
SYSTEM = """Classify an observed neural-network training run by its injected fault category.
The categories are baseline without an injected fault, hyperparameter, layer, loss,
activation, optimization, weight initialization, and regularization.
Curves and measured statistics are observations, not a guarantee of a unique cause.
Baseline does not guarantee healthy training. Accuracy can mean 1-MAPE/100 for regression.
null means unobserved, never an observed zero. Statistics use first,last,min,max,mean,missing.
A scalar statistic means all five observed summaries are equal and missing is zero.
Relative endpoint change is (last-first)/max(abs(first),abs(last),1e-8).
"""


def number(value):
    if value is None:
        return "null"
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Nonfinite observations must be represented as missing.")
    return f"{value:.5g}"


def compact_input(row):
    """No target, source identity, filename or mutation description is read."""
    if row["architecture"] not in {"FNN", "CNN", "RNN", "unknown"}:
        raise ValueError("Unsupported architecture.")
    lines = [f"architecture={row['architecture']}; epochs={int(row['num_epochs'])}",
             "sampled_epochs=" + row["sampled_epochs"]]
    for name in CURVES:
        values = json.loads(row[name])
        if not values:
            raise ValueError("Empty observed curve.")
        lines.append(name + "=[" + ",".join(number(value) for value in values) + "]")
        first, last = values[0], values[-1]
        change = None if first is None or last is None else (last - first) / max(abs(first), abs(last), 1e-8)
        lines.append(name + "_relative_change=" + number(change))
    dynamic = json.loads(row["dynamic_features"])
    for name in DYNAMIC_FEATURES:
        values = dynamic[name]
        summary = [values[key] for key in ("first", "last", "min", "max", "mean")]
        if summary[0] is not None and all(value == summary[0] for value in summary) and values["missing"] == 0:
            text = number(summary[0])
        else:
            text = "[" + ",".join(number(value) for value in (*summary, values["missing"])) + "]"
        lines.append(name + "=" + text)
    lines.append("Determine the category from these observations.")
    return "\n".join(lines)


def classification_messages(row):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": compact_input(row)}]


def group_class_weights(rows, class_power=0.5, group_power=0.5):
    """Preserve class mass while reducing domination by repeated source programs."""
    if not 0 <= class_power <= 1 or not 0 <= group_power <= 1:
        raise ValueError("Sampling powers must be between zero and one.")
    classes = Counter(row["diagnosis"] for row in rows)
    pairs = Counter((row["diagnosis"], row["source_group"]) for row in rows)
    normalizers = {label: sum(count ** (1 - group_power) for (target, _), count in pairs.items() if target == label)
                   for label in classes}
    return [classes[row["diagnosis"]] ** (1 - class_power) / normalizers[row["diagnosis"]]
            / pairs[row["diagnosis"], row["source_group"]] ** group_power for row in rows]
