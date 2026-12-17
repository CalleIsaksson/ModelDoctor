"""Validation scheduling and checkpoint decisions, independent of model training."""

import math


VALIDATION_POLICY_VERSION = 2


def minimum_validation_gap(every):
    return max(1, every // 2)


def step_validation_due(step, batches_left, accumulation, every, last_validation_step=None):
    """Leave room for the mandatory epoch-end check on either side of a boundary."""
    if every <= 0 or step % every or batches_left <= 0:
        return False
    gap = minimum_validation_gap(every)
    remaining_steps = math.ceil(batches_left / accumulation)
    if remaining_steps < gap:
        return False
    return last_validation_step is None or step - last_validation_step >= gap


def update_validation_state(state, entry, controls, metrics=None):
    """Record an evaluation and return whether its adapter should be retained.

    Nearby epoch-boundary checks can still improve a checkpoint, but cannot
    consume multiple patience checks without enough optimizer progress.
    """
    metric = controls.get("selection_metric", "validation_loss")
    if metric not in {"validation_loss", "macro_f1"}:
        raise ValueError("Unsupported checkpoint selection metric.")
    if not math.isfinite(entry["validation_loss"]):
        raise ValueError("Validation loss is nonfinite.")
    if metric == "macro_f1":
        if metrics is None or not math.isfinite(metrics.get("macro_f1", float("nan"))):
            raise ValueError("Macro F1 selection requires classification metrics.")
        score = metrics["macro_f1"]
        if not 0 <= score <= 1:
            raise ValueError("Macro F1 must be between zero and one.")
    else:
        score = entry["validation_loss"]
    previous_loss = state.get("best_loss", float("inf"))
    state.setdefault("best_score", previous_loss if math.isfinite(previous_loss) and metric == "validation_loss" else None)
    state.setdefault("patience_best_score", state["best_score"])
    state.setdefault("last_patience_step", None)
    state.setdefault("validation_history", [])
    state.setdefault("bad_validations", 0)

    def improved(candidate, previous, delta=0):
        if previous is None:
            return True
        return candidate < previous - delta if metric == "validation_loss" else candidate > previous + delta

    best = state["best_score"]
    retain = improved(score, best) or (score == best and entry["validation_loss"] < previous_loss)
    if retain:
        state.update(best_score=score, best_loss=entry["validation_loss"],
                     best_epoch=entry["epoch"], best_step=entry["step"])
    state["lowest_validation_loss"] = min(state.get("lowest_validation_loss", previous_loss), entry["validation_loss"])
    enough_steps = (state["last_patience_step"] is None or
                    entry["step"] - state["last_patience_step"] >= minimum_validation_gap(controls.get("validation_every", 0)))
    significant = improved(score, state["patience_best_score"], controls.get("early_stopping_min_delta", 0))
    if significant:
        state.update(patience_best_score=score, last_patience_step=entry["step"], bad_validations=0)
    elif enough_steps:
        state["bad_validations"] += 1
        state["last_patience_step"] = entry["step"]
    patience = controls.get("early_stopping_patience", 0)
    state["early_stopped"] = bool(patience and state["bad_validations"] >= patience)
    record = {**entry, "selection_metric": metric, "selection_score": score,
              "counts_for_patience": bool(significant or enough_steps), "checkpoint_improved": retain}
    if metrics is not None:
        record["classification"] = metrics
    state["validation_history"].append(record)
    return retain, record
