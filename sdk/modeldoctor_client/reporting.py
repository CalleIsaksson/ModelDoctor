"""Formatting and local JSON reports for the training monitor."""

from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile


def write_json(path, data):
    destination = Path(path)
    temp = None
    try:
        with NamedTemporaryFile("w", dir=destination.parent, encoding="utf-8", delete=False) as file:
            temp = Path(file.name)
            json.dump(data, file, indent=2, sort_keys=True, allow_nan=False)
            file.write("\n")
        temp.replace(destination)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


class IncidentHistory:
    """Keep all open findings and a bounded history after checks clear."""

    def __init__(self, limit=32):
        self._limit = limit
        self._next_id = 0
        self._resolved = {}
        self._open = {}
        self._dropped = 0

    def add(self, key, event):
        layer = event["layer"]
        group_type = ("layer", layer) if layer is not None else ("global", event["code"])
        self._next_id += 1
        identifier = self._next_id
        group = next((record["group"] for record in self._open.values()
                      if record["group_type"] == group_type), identifier)
        record = {"id": identifier, "group": group, "group_type": group_type,
                  "event": event, "cleared_at": None}
        self._open[key] = record
        if "parameters" in event:
            record["parameter_status"] = {}
            self.update_parameters(key, event["parameters"], event["step"], event["observation"])

    def update_parameters(self, key, names, step, observation):
        record = self._open.get(key)
        if record is None:
            return
        states = record["parameter_status"]
        names_present = set(names)
        for name, state in states.items():
            if name not in names_present and state["cleared_at"] is None:
                state["cleared_at"] = {"step": step, "observation": observation}
        for name in names:
            if name not in states or states[name]["cleared_at"] is not None:
                states[name] = {"confirmed_at": {"step": step, "observation": observation}, "cleared_at": None}

    def clear(self, key, step, observation):
        record = self._open.get(key)
        if record is not None:
            if "parameter_status" in record:
                self.update_parameters(key, (), step, observation)
            record["cleared_at"] = {"step": step, "observation": observation}
            del self._open[key]
            self._resolved[record["id"]] = record
            if len(self._resolved) > self._limit:
                del self._resolved[next(iter(self._resolved))]
                self._dropped += 1

    def snapshot(self):
        groups = {}
        records = (*self._open.values(), *self._resolved.values())
        for record in sorted(records, key=lambda record: record["id"]):
            event = record["event"]
            group = groups.setdefault(record["group"], {"layer": event["layer"], "status": "cleared", "findings": []})
            finding = {"event": event, "cleared_at": record["cleared_at"]}
            if "parameter_status" in record:
                finding["parameter_status"] = record["parameter_status"]
            group["findings"].append(finding)
            if record["cleared_at"] is None:
                group["status"] = "open"
        return deepcopy({"dropped_findings": self._dropped, "incidents": list(groups.values())})


# Order checks by how directly the observed symptom supports them.
_INCIDENT_CHECKS = {
    "partial_missing_gradients": (
        "Check whether this parameter is detached or disabled with requires_grad.",
        "Check whether this branch runs under no_grad.",
        "Check whether the layer output contributes to the training loss.",
    ),
    "missing_gradients": (
        "Check whether backward ran before the optimizer update.",
        "Check for detach, no_grad or a branch that does not reach the loss.",
    ),
    "partial_vanishing_gradients": (
        "Check for gradient masks, saturation or an inactive path.",
        "Compare the gradient before and after clipping or unscaling.",
    ),
    "missing_optimizer_params": (
        "Check how optimizer parameter groups were built.",
        "Check whether the parameters intentionally belong to another optimizer.",
    ),
    "partial_zero_lr": (
        "Check the affected optimizer group's scheduler, warmup and configured rate.",
        "Confirm whether the zero rate is intentional.",
    ),
    "suspected_weight_stall": (
        "Check for sparse or localized updates outside the measured positions.",
        "Compare exact weights before and after an update to verify a stall.",
    ),
    "non_finite_grad_norm": (
        "Check where non-finite backward values first appear.",
        "Replay the affected batch in FP32 and compare loss scaling and clipping.",
    ),
    "accumulation_mismatch": (
        "Check optimizer.step() placement relative to microbatch backward calls.",
        "Confirm the declared length of the final accumulation window.",
    ),
}


def _terminal(event):
    where = f"step {event['step']}" if event["step"] is not None else f"loss observation {event['observation']}"
    if event["epoch"] is not None:
        where = f"epoch {event['epoch']}, {where}"
    if "next_step" in event:
        where = f"before optimizer step {event['next_step']}"
    if event.get("delivered_step", event["step"]) != event["step"]:
        where += f", delivered at step {event['delivered_step']}"
    if event.get("layer"):
        where += f", layer {event['layer']}"
    print(f"[ModelDoctor | {where}] {event['message']}\nNext: {event['check']}",
          file=sys.stderr, flush=True)


def render_report(info, last_alert, history):
    lines = ["ModelDoctor training report",
             f"Optimizer calls: {info['optimizer_steps']} | Weight checks: {info['sampled_steps']}",
             f"Profile: {info['profile']} | Expected layers: {info['expected_layers']} | "
             f"Gradient checks: {info['expected_gradient_checks']}",
             f"Fully compared tensors: {info['fully_checked_tensors']} | "
             f"Sampled-only tensors: {info['sampled_only_tensors']}",
             f"Loss checks: {info['losses_checked']} | Forward checks: {info['forward_checks']}",
             f"Reset checks: {info['reset_checks']} | AMP checks: {info['amp_checks']} | "
             f"CUDA allocation checks: {info['memory_checks']}"]
    if info["pending_losses"] or info["pending_gradient_steps"]:
        lines.append("Some measurements are buffered. Use flush() or close() to process them.")
    if info["unverified_weight_checks"]:
        lines.append(f"Weight samples without conclusive movement evidence: {info['unverified_weight_checks']}")
    if last_alert is None:
        lines.append("No warnings in the checks performed.")
    else:
        alert = last_alert
        where = alert.get("parameter") or alert["layer"]
        step = alert.get("step") or alert.get("next_step")
        position = f" at step {step}" if step is not None else f" at loss observation {alert['observation']}"
        lines.append("Warnings: " + ", ".join(f"{key} ({n})" for key, n in sorted(info["alerts"].items())))
        lines.append(f"Latest{position}" + (f" in {where}." if where else ".") + f" {alert['message']}")
        lines.append(f"Suggested check: {alert['check']}")
        if alert.get("ranked_checks"):
            lines.append("Checks in order of relevance:")
            lines.extend(f"  {n}. {check}" for n, check in enumerate(alert["ranked_checks"], 1))
    if history["incidents"]:
        lines.append(f"Retained incidents: {len(history['incidents'])} | Earlier cleared findings omitted: {history['dropped_findings']}")
        for incident in history["incidents"]:
            first = incident["findings"][0]["event"]
            location = incident["layer"] or "training"
            position = first.get("step") or first.get("next_step")
            position = f"step {position}" if position is not None else f"loss observation {first['observation']}"
            summary = ", ".join(sorted({entry["event"]["code"] for entry in incident["findings"]}))
            lines.append(f"  {position}, {location}, {incident['status']}: {summary}")
            for finding in incident["findings"]:
                current = [name for name, state in finding.get("parameter_status", {}).items()
                           if state["cleared_at"] is None]
                if current:
                    lines.append(f"    {finding['event']['code']} currently affects " + ", ".join(current))
    lines.append(info["guidance"])
    return "\n".join(lines)
