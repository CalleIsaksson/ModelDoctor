"""Test scheduling and selection with recorded numbers, without training a model."""

import json
import math
import unittest

from research.experiments.training_validation import step_validation_due, update_validation_state


def entry(step, loss, epoch=1):
    return {"epoch": epoch, "step": step, "batch": step * 8,
            "train_loss": 0.2, "validation_loss": loss}


def controls(metric="validation_loss", every=250, patience=2, delta=0):
    return {"selection_metric": metric, "validation_every": every,
            "early_stopping_patience": patience, "early_stopping_min_delta": delta}


class ValidationControlTests(unittest.TestCase):
    def test_real_epoch_boundaries_do_not_cluster_evaluations(self):
        steps = []
        global_step = 0
        for epoch in range(2):
            for batch in range(8, 10015, 8):
                global_step += 1
                left = 10014 - batch
                if step_validation_due(global_step, left, 8, 250, steps[-1] if steps else None):
                    steps.append(global_step)
            global_step += 1  # Partial final accumulation window.
            steps.append(global_step)
        self.assertEqual(steps, [250, 500, 750, 1000, 1252, 1500, 1750, 2000, 2250, 2504])
        self.assertTrue(all(right - left >= 125 for left, right in zip(steps, steps[1:])))

    def test_check_just_after_an_epoch_is_skipped_and_short_epochs_still_work(self):
        self.assertFalse(step_validation_due(1500, 5000, 8, 250, last_validation_step=1499))
        self.assertTrue(step_validation_due(1, 1, 2, 1))
        self.assertFalse(step_validation_due(2, 0, 2, 1))
        self.assertFalse(step_validation_due(250, 1000, 8, 0))

    def test_v2_close_checks_cannot_consume_two_patience_rounds(self):
        state = {}
        for step, loss in [(1000, 0.2654), (1250, 0.3159), (1252, 0.3009)]:
            update_validation_state(state, entry(step, loss), controls())
        self.assertEqual(state["bad_validations"], 1)
        self.assertFalse(state["early_stopped"])
        self.assertFalse(state["validation_history"][-1]["counts_for_patience"])
        self.assertEqual(state["best_step"], 1000)
        update_validation_state(state, entry(1500, 0.31), controls())
        self.assertTrue(state["early_stopped"])

    def test_nearby_improvement_can_still_be_retained(self):
        state = {}
        for step, loss in [(1000, 0.3), (1250, 0.4), (1252, 0.29)]:
            retain, _ = update_validation_state(state, entry(step, loss), controls())
        self.assertTrue(retain)
        self.assertEqual(state["best_step"], 1252)
        self.assertEqual(state["bad_validations"], 0)

    def test_macro_f1_can_choose_a_different_checkpoint_than_answer_loss(self):
        state = {}
        update_validation_state(state, entry(250, 0.3), controls("macro_f1"), {"macro_f1": 0.25})
        retain, _ = update_validation_state(state, entry(500, 0.4), controls("macro_f1"), {"macro_f1": 0.35})
        self.assertTrue(retain)
        self.assertEqual(state["best_step"], 500)
        self.assertEqual(state["best_loss"], 0.4)
        self.assertEqual(state["lowest_validation_loss"], 0.3)
        retain, _ = update_validation_state(state, entry(750, 0.2), controls("macro_f1"), {"macro_f1": 0.3})
        self.assertFalse(retain)
        self.assertEqual(state["best_step"], 500)

    def test_resume_keeps_selection_and_patience_decisions(self):
        events = [(250, 0.4), (500, 0.3), (750, 0.31), (752, 0.32), (1000, 0.33)]
        expected = {}
        for step, loss in events:
            update_validation_state(expected, entry(step, loss), controls())
        partial = {}
        for step, loss in events[:3]:
            update_validation_state(partial, entry(step, loss), controls())
        restored = json.loads(json.dumps(partial))
        for step, loss in events[3:]:
            update_validation_state(restored, entry(step, loss), controls())
        self.assertEqual(expected, restored)
        self.assertTrue(restored["early_stopped"])

    def test_min_delta_does_not_discard_a_true_best_checkpoint(self):
        state = {}
        for step, loss in [(1, 1), (2, 0.96), (3, 0.95)]:
            update_validation_state(state, entry(step, loss), controls(every=1, delta=0.1))
        self.assertEqual(state["best_step"], 3)
        self.assertTrue(state["early_stopped"])

    def test_invalid_metrics_are_rejected_before_history_changes(self):
        for metrics in (None, {}, {"macro_f1": math.nan}, {"macro_f1": 2}):
            with self.assertRaises(ValueError):
                update_validation_state({}, entry(250, 0.3), controls("macro_f1"), metrics)
        state = {}
        with self.assertRaises(ValueError):
            update_validation_state(state, entry(250, math.nan), controls())
        self.assertEqual(state, {})


if __name__ == "__main__":
    unittest.main()
