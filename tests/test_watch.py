import contextlib
import io
import json
import unittest
from unittest.mock import patch

import torch

import modeldoctor_client as md


class WatchTests(unittest.TestCase):
    def setUp(self):
        self.model = torch.nn.Linear(2, 1, bias=False)
        self.opt = torch.optim.SGD(self.model.parameters(), lr=.1)
        self.events = []

    def monitor(self, interval=1):
        m = md.watch(self.model, self.opt, every_n_steps=interval, on_alert=self.events.append)
        self.addCleanup(m.close)
        return m

    def step(self, grad=1.):
        self.model.weight.grad = torch.full_like(self.model.weight, grad) if grad is not None else None
        self.opt.step()

    def codes(self):
        return [event["code"] for event in self.events]

    def test_loss_before_backward_local_only_and_deduplicated(self):
        with patch("modeldoctor_client.post_snapshot") as send, self.monitor() as m:
            m.observe(.4281, epoch=13)
            for _ in range(5):
                m.observe(torch.tensor(float("nan"), requires_grad=True), epoch=14)
            self.assertEqual(self.codes(), ["non_finite_loss"])
            self.assertEqual(self.events[0]["epoch"], 14)
            self.assertIn("0.4281", self.events[0]["message"])
            m.observe(1.)
            m.observe(float("-inf"))
            self.assertEqual(len(self.events), 2)
            json.dumps(m.summary(), allow_nan=False)
            send.assert_not_called()

    def test_rejected_loss_leaves_expectations_and_observation_count_intact(self):
        for batch_size in (1, 4):
            with self.subTest(batch_size=batch_size):
                self.events.clear()
                with md.watch(self.model, self.opt, loss_batch_size=batch_size,
                              on_alert=self.events.append) as monitor:
                    monitor.observe(torch.tensor(1.), epoch=4, expect_step=True)
                    for invalid in ("invalid", torch.tensor(1 + 1j), torch.ones(2)):
                        with self.assertRaises(ValueError):
                            monitor.observe(invalid, epoch=5)
                    self.assertEqual(monitor.summary()["loss_observations"], 1)
                    self.assertEqual(monitor.feedback()["pending_losses"], int(batch_size > 1))
                    self.assertFalse(self.events)
                    self.step()
                    monitor.observe(torch.tensor(float("nan")), epoch=6)
                    monitor.flush()
                event, = self.events
                self.assertEqual((event["code"], event["observation"], event["epoch"]),
                                 ("non_finite_loss", 2, 6))

    def test_steps_and_closing(self):
        m = self.monitor()
        for _ in range(5):
            self.step(None)
        self.assertEqual(self.codes(), ["missing_gradients"])
        self.assertEqual(m.close()["optimizer_steps"], 5)
        self.step(None)
        self.assertEqual(m.close()["optimizer_steps"], 5)
        with self.assertRaises(RuntimeError):
            m.observe(1.)

    def test_plateau_requires_nonzero_gradients_and_recovers(self):
        with self.monitor():
            self.opt.param_groups[0]["lr"] = 0
            for _ in range(3):
                self.step(0.)
            self.assertEqual(self.events, [])
            for _ in range(5):
                self.step()
            self.assertEqual(self.codes(), ["unchanged_weights"])
            self.opt.param_groups[0]["lr"] = .1
            self.step()
            self.opt.param_groups[0]["lr"] = 0
            for _ in range(3):
                self.step()
            self.assertEqual(self.codes(), ["unchanged_weights"] * 2)

    def test_gradients_and_weights(self):
        with self.monitor():
            self.step()
            self.step(1000.)
            self.step(float("inf"))
            self.assertEqual(self.codes(), ["gradient_spike", "non_finite_grad_norm"])
            self.step()
            self.assertEqual(self.codes()[-1], "non_finite_weights")

    def test_missing_step_requires_explicit_expectation(self):
        with self.monitor() as m:
            m.observe(1., epoch=1)
            m.observe(1., epoch=1)
            self.assertEqual(self.events, [])
            m.observe(1., epoch=2, expect_step=True)
            m.observe(1., epoch=3, expect_step=True)
            self.assertEqual(self.events[0]["epoch"], 2)
            self.step()
            m.observe(.5, epoch=4, expect_step=True)
        self.assertEqual(self.codes(), ["missing_step", "missing_step"])

    def test_missing_step_incident_clears_on_completed_unsampled_step(self):
        with self.monitor(50) as monitor:
            self.step()
            monitor.observe(1., expect_step=True)
            monitor.observe(1., expect_step=True)
            incident, = monitor.incident_history()["incidents"]
            self.assertEqual(incident["status"], "open")
            with patch("torch.optim.sgd.sgd", side_effect=RuntimeError("failed update")):
                with self.assertRaisesRegex(RuntimeError, "failed update"):
                    self.step()
            self.assertEqual(monitor.incident_history()["incidents"][0]["status"], "open")
            self.step()
            incident, = monitor.incident_history()["incidents"]
            finding, = incident["findings"]
            self.assertEqual(incident["status"], "cleared")
            self.assertEqual(finding["cleared_at"], {"step": 3, "observation": 2})
            self.assertEqual(monitor.summary()["sampled_steps"], 1)
        self.assertEqual(self.codes(), ["missing_step"])

    def test_terminal_and_callback_failure(self):
        out = io.StringIO()
        with contextlib.redirect_stderr(out), md.watch(self.model, self.opt, on_alert=lambda _: 1 / 0) as m:
            m.observe(float("inf"), epoch=14)
            self.assertIn("epoch 14", out.getvalue())
            self.assertIn("FP32", out.getvalue())
            self.assertEqual(m.summary()["alerts"]["notification_error"], 1)

    def test_sampling_matches_baseline_and_leaves_rng_unchanged(self):
        twin = torch.nn.Linear(2, 1, bias=False)
        twin.load_state_dict(self.model.state_dict())
        control = torch.optim.SGD(twin.parameters(), lr=.1)
        state = torch.random.get_rng_state()
        with self.monitor(50) as m:
            for _ in range(200):
                self.step()
                twin.weight.grad = torch.ones_like(twin.weight)
                control.step()
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(self.model.weight, twin.weight))
        self.assertEqual(m.summary()["sampled_steps"], 4)
        self.assertEqual(self.events, [])

    def test_error_in_hook_disables_checks_without_stopping_training(self):
        with self.monitor() as m, patch.object(m, "_snapshot", side_effect=ValueError("broken")):
            before = self.model.weight.detach().clone()
            self.step()
            self.step()
            self.assertFalse(torch.equal(before, self.model.weight))
            self.assertEqual(self.codes(), ["monitor_error"])
            self.assertEqual(m.feedback()["optimizer_coverage"], "disabled")

    def test_invalid_setup(self):
        for interval in (0, True, 1.5):
            with self.assertRaises(ValueError):
                self.monitor(interval)
        with self.assertRaises(ValueError):
            md.watch(torch.nn.Linear(2, 1), self.opt)

    def test_training_exception_passes_through_and_hooks_are_removed(self):
        with self.assertRaisesRegex(RuntimeError, "training failed"):
            with self.monitor() as m:
                m.observe(1., expect_step=True)
                raise RuntimeError("training failed")
        self.step()
        self.assertEqual(m.summary()["optimizer_steps"], 0)
        self.assertEqual(self.events, [])
