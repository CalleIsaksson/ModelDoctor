import json
import unittest
from collections import OrderedDict

import torch
from torch import nn
from modeldoctor_client import watch


class LayerTests(unittest.TestCase):
    def setUp(self):
        self.model = nn.Sequential(OrderedDict(encoder=nn.Linear(2, 2), head=nn.Linear(2, 1)))
        self.events = []
        self.opt = torch.optim.SGD([{"params": m.parameters()} for m in self.model], lr=.01)

    def start(self, **kw):
        monitor = watch(self.model, self.opt, every_n_steps=1, on_alert=self.events.append, **kw)
        self.addCleanup(monitor.close)
        return monitor

    def steps(self, count, value=1.):
        for _ in range(count):
            for name, p in self.model.named_parameters():
                if p.requires_grad:
                    v = value if name.startswith("encoder") else 1.
                    p.grad = None if v is None else torch.full_like(p, v)
            self.opt.step()

    def test_isolated_stall_with_recovery(self):
        m = self.start()
        self.steps(2)
        self.opt.param_groups[0]["lr"] = 0.
        self.steps(5)
        event, = self.events
        self.assertEqual((event["layer"], event["step"], event["last_update_step"]), ("encoder", 5, 2))
        self.assertTrue(event["zero_learning_rate"])
        self.assertEqual(event["update_fraction"], 0.)
        self.opt.param_groups[0]["lr"] = .01
        self.steps(1)
        self.opt.param_groups[0]["lr"] = 0.
        self.steps(3)
        self.assertEqual(m.summary()["last_alert"]["last_update_step"], 8)

    def test_partial_omission_in_moving_layer(self):
        self.opt = torch.optim.SGD([self.model.encoder.weight, *self.model.head.parameters()], lr=.1)
        self.start()
        self.steps(3)
        event, = self.events
        self.assertEqual(event["parameters"], ["encoder.bias"])
        self.assertEqual(event["code"], "missing_optimizer_params")
        self.assertGreater(event["update_fraction"], 0)

    def test_freezing_is_allowed_by_default(self):
        self.model.encoder.requires_grad_(False)
        with self.start():
            self.steps(4)
        self.assertEqual(self.events, [])
        with self.start(expected_layers="encoder"):
            self.steps(4)
        self.assertEqual(self.events[0]["code"], "frozen_layer")

    def test_expected_gradient_dropout_and_zero(self):
        self.start(expected_layers=["encoder"])
        self.steps(3, None)
        self.steps(3, 0.)
        self.assertEqual([e["code"] for e in self.events], ["missing_gradients", "vanishing_gradients"])

    def test_ignore_and_inactive_branch(self):
        self.opt = torch.optim.SGD(self.model.head.parameters(), lr=.1)
        with self.start(ignore_layers="encoder"):
            self.steps(4)
        with self.start():
            self.steps(4, None)
        self.assertEqual(self.events, [])

    def test_bad_gradient_is_localized_and_json_safe(self):
        self.start()
        self.steps(1, float("nan"))
        self.assertEqual(self.events[0]["layer"], "encoder")
        json.dumps(self.events, allow_nan=False)

    def test_reject_typo(self):
        with self.assertRaises(ValueError):
            self.start(expected_layers="encoderr")

    def test_batch_keeps_original_position_and_flushes_tail(self):
        with self.start(loss_batch_size=3) as m:
            for epoch, loss in enumerate((.5, float("nan"), .1, float("inf"))):
                tensor = torch.tensor(loss)
                m.observe(tensor, epoch=epoch)
                tensor.zero_()
            self.assertEqual(len(self.events), 1)
            self.assertEqual((self.events[0]["epoch"], self.events[0]["observation"]), (1, 2))
        self.assertEqual(self.events[-1]["epoch"], 3)
        self.assertIn("0.1", self.events[-1]["message"])

    def test_manual_flush(self):
        with self.start(loss_batch_size=16) as m:
            m.observe(torch.tensor(float("nan")))
            self.assertFalse(self.events)
            m.flush()
            self.assertEqual(len(self.events), 1)
        with self.assertRaises(ValueError):
            self.start(loss_batch_size=0)

    def test_nonfinite_forward_before_loss_and_removal(self):
        with self.start(activation_layers="encoder"):
            self.model(torch.full((2, 2), float("inf")))
        self.assertEqual(self.events[0]["code"], "non_finite_activation")
        self.assertEqual(self.events[0]["next_step"], 1)
        self.assertIsNone(self.events[0]["step"])
        self.assertFalse(self.model.encoder._forward_hooks)

    def test_inactive_relu(self):
        self.model.add_module("relu", nn.ReLU())
        with self.start(activation_layers=["relu"]):
            for _ in range(3):
                self.model.relu(torch.tensor([-1.]))
        self.assertEqual(self.events[0]["code"], "inactive_relu")

    def test_accumulation_windows(self):
        with self.start() as monitor:
            for i in range(6):
                if i < 3:
                    self.opt.zero_grad()
                monitor.begin_window()
                for _ in range(2):
                    self.model(torch.ones(1, 2)).sum().backward()
                self.opt.step()
        self.assertEqual([e["code"] for e in self.events], ["gradient_carryover"])

    def test_real_scaler_skips(self):
        scaler = torch.amp.GradScaler("cpu")
        with self.start() as monitor:
            for _ in range(4):
                self.opt.zero_grad()
                loss = self.model(torch.ones(1, 2)).sum() * float("inf")
                scaler.scale(loss).backward()
                before = scaler.get_scale()
                scaler.step(self.opt)
                scaler.update()
                monitor.observe_amp(before, scaler.get_scale())
        self.assertEqual([e["code"] for e in self.events], ["amp_skips"])

    def test_sparse_monitor_confirms_suspicions_immediately(self):
        self.opt.param_groups[0]["lr"] = 0.
        with watch(self.model, self.opt, every_n_steps=50, on_alert=self.events.append) as m:
            self.steps(10)
        self.assertEqual(self.events[0]["step"], 3)
        self.assertEqual(m.summary()["sampled_steps"], 3)

    def test_auto_checks_short_run_and_then_samples(self):
        with watch(self.model, self.opt, expected_layers="encoder", on_alert=self.events.append) as m:
            self.steps(4)
            self.steps(6, 0.)
            self.steps(15)
            self.assertEqual(m.summary()["last_sampled_step"], 16)
            self.assertEqual(m.summary()["sampled_steps"], 16)
            self.steps(175)
            self.assertEqual(m.summary()["sampled_steps"], 19)
        self.assertEqual([(e["code"], e["step"]) for e in self.events], [("vanishing_gradients", 7)])

    def test_auto_reacts_to_detach_recovery_and_freeze_between_samples(self):
        with watch(self.model, self.opt, expected_layers="encoder", on_alert=self.events.append):
            self.steps(24)
            self.steps(4, None)
            self.steps(1)
            self.steps(3, None)
            self.model.encoder.requires_grad_(False)
            self.steps(1)
        self.assertEqual([(e["code"], e["step"]) for e in self.events],
                         [("missing_gradients", 27), ("missing_gradients", 32), ("frozen_layer", 33)])

    def test_auto_zero_rate_between_samples_and_short_warmup(self):
        with watch(self.model, self.opt, on_alert=self.events.append) as m:
            self.steps(25)
            group = self.opt.param_groups[0]
            group["lr"] = 0.
            self.steps(2)
            group["lr"] = .01
            self.steps(3)
            group["lr"] = 0.
            self.steps(10)
            self.assertEqual(m.summary()["last_sampled_step"], 33)
        event, = self.events
        self.assertEqual((event["step"], event["layer"], event["zero_learning_rate"]), (33, "encoder", True))

    def test_feedback_excludes_layer_names_values_and_event_text(self):
        with watch(self.model, self.opt, expected_layers="encoder", on_alert=self.events.append,
                   loss_batch_size=16) as m:
            m.observe(torch.tensor(12345.), epoch=98765)
            self.assertEqual(m.feedback()["optimizer_coverage"], "no_steps")
            self.assertEqual(m.feedback()["pending_losses"], 1)
            self.steps(3, None)
            self.assertEqual(m.feedback()["optimizer_coverage"], "every_step")
            self.steps(27)
            self.assertEqual(m.feedback()["max_unchecked_steps"], 14)
            self.steps(22)
        report = m.feedback()
        self.assertEqual(report["optimizer_coverage"], "sampled")
        self.assertEqual(report["max_unchecked_steps"], 34)
        self.assertEqual(report["losses_checked"], 1)
        self.assertEqual(report["pending_losses"], 0)
        self.assertEqual(report["alerts"], {"missing_gradients": 1})
        encoded = json.dumps(report, allow_nan=False)
        for private in ("encoder", "head", "12345", "98765", "detach()"):
            self.assertNotIn(private, encoded)

    def test_auto_gradient_checks_between_samples_and_after_recovery(self):
        with watch(self.model, self.opt, expected_layers="encoder", on_alert=self.events.append) as m:
            self.steps(20)
            self.steps(2, 0.)
            self.steps(1)
            self.steps(6, 0.)
            self.steps(1)
            self.steps(3, 1.e-9)
        self.assertEqual([(e["code"], e["step"]) for e in self.events],
                         [("vanishing_gradients", 26), ("vanishing_gradients", 33)])
        self.assertEqual(m.feedback()["expected_gradient_checks"], 33)
        self.assertLess(m.feedback()["sampled_steps"], 33)

    def test_explicit_sampling_skips_between_step_reductions(self):
        with watch(self.model, self.opt, every_n_steps=50, expected_layers="encoder",
                   on_alert=self.events.append) as m:
            self.steps(20)
            self.steps(5, 0.)
        self.assertEqual(m.feedback()["expected_gradient_checks"], 1)
        self.assertEqual(self.events, [])

    def test_nonfinite_expected_gradient_between_samples(self):
        with watch(self.model, self.opt, expected_layers="encoder", on_alert=self.events.append):
            self.steps(20)
            self.steps(1, float("nan"))
        self.assertEqual(self.events[0]["code"], "non_finite_grad_norm")
        self.assertEqual(self.events[0]["step"], 21)

    def test_learn_only_consistently_active_layers_and_keep_names_local(self):
        with watch(self.model, self.opt, learn_steps=19, on_alert=self.events.append) as m:
            self.steps(16)
            self.steps(1, None)
            self.steps(2)
            self.assertEqual(m.learned_layers, ("head",))
            self.steps(5, 0.)
        self.assertEqual(self.events, [])
        self.assertEqual(m.feedback()["learned_layers"], 1)
        self.assertNotIn("head", json.dumps(m.feedback()))

    def test_learn_then_detect_silent_fault(self):
        with watch(self.model, self.opt, learn_steps=8, on_alert=self.events.append) as m:
            self.steps(24)
            self.steps(5, 0.)
        self.assertEqual(m.learned_layers, ("encoder", "head"))
        self.assertEqual([(e["code"], e["step"]) for e in self.events], [("vanishing_gradients", 27)])

    def test_fault_present_during_learning_excluded(self):
        with watch(self.model, self.opt, learn_steps=5, on_alert=self.events.append) as m:
            self.steps(12, 0.)
        self.assertEqual(m.learned_layers, ("head",))
        self.assertEqual(self.events, [])

    def test_invalid_learning_settings(self):
        for kwargs in (dict(learn_steps=2), dict(learn_steps=True), dict(learn_steps=5, every_n_steps=50),
                       dict(learn_steps=4, expected_layers="encoder")):
            with self.assertRaises(ValueError):
                watch(self.model, self.opt, **kwargs)

    def test_batch_keeps_gradient_step_and_reports_delivery(self):
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            with self.subTest(device=device):
                model = nn.Linear(2, 1, bias=False).to(device)
                opt = torch.optim.SGD(model.parameters(), lr=.01)
                events = []
                with watch(model, opt, expected_layers="<root>", gradient_batch_size=8,
                           on_alert=events.append) as m:
                    model.weight.grad = torch.ones_like(model.weight)
                    for i in range(1, 25):
                        m.observe(1., epoch=i)
                        model.weight.grad.fill_(0. if 17 <= i <= 19 else 1.)
                        opt.step()
                        if i < 24:
                            self.assertFalse(events)
                event, = events
                self.assertEqual((event["step"], event["delivered_step"]), (19, 24))
                self.assertEqual((event["observation"], event["epoch"]), (19, 19))
                self.assertEqual(event["code"], "vanishing_gradients")
                self.assertIsNone(event["update_fraction"])
                self.assertEqual(m.feedback()["expected_gradient_checks"], 24)

    def test_gradient_tail_flush_recovery_and_close(self):
        with watch(self.model, self.opt, expected_layers="encoder", gradient_batch_size=16,
                   on_alert=self.events.append) as m:
            self.steps(16)
            self.steps(3, 0.)
            self.assertEqual(m.feedback()["pending_gradient_steps"], 3)
            m.flush()
            self.assertEqual(len(self.events), 1)
            self.steps(1)
            self.steps(3, 0.)
        self.assertEqual([event["step"] for event in self.events], [19, 23])
        self.assertEqual(m.feedback()["pending_gradient_steps"], 0)

    def test_gradient_batch_preserves_order_at_weight_check(self):
        with watch(self.model, self.opt, expected_layers="encoder", gradient_batch_size=16,
                   on_alert=self.events.append):
            self.steps(16)
            self.steps(2, 0.)
            self.opt.param_groups[1]["lr"] = 0.
            self.steps(1, 0.)
        self.assertEqual(self.events[0]["step"], 19)
        self.assertEqual(self.events[0]["code"], "vanishing_gradients")

    def test_invalid_gradient_buffer(self):
        for size in (0, 65, True, 1.5):
            with self.assertRaises(ValueError):
                watch(self.model, self.opt, gradient_batch_size=size)

    def test_buffered_nonfinite_gradient_cannot_be_hidden_by_recovery(self):
        with watch(self.model, self.opt, expected_layers="encoder", gradient_batch_size=8,
                   on_alert=self.events.append):
            self.steps(16)
            self.steps(1, float("inf"))
            self.steps(2)
        event, = self.events
        self.assertEqual((event["code"], event["step"], event["delivered_step"]),
                         ("non_finite_grad_norm", 17, 19))
        json.dumps(event, allow_nan=False)

    def test_old_gradient_peak_does_not_misdiagnose_convergence(self):
        self.model.double()
        with watch(self.model, self.opt, expected_layers="encoder", gradient_batch_size=8,
                   on_alert=self.events.append):
            self.steps(1, 100.)
            self.steps(200)
            self.steps(4, 1.e-5)
        self.assertEqual(self.events, [])

    def test_relative_collapse_is_independent_of_previous_bucket_boundary(self):
        for peak_step in (20, 31, 32, 63, 64):
            for buffered in (1, 8):
                with self.subTest(peak_step=peak_step, buffered=buffered):
                    self.events.clear()
                    self.opt.zero_grad(set_to_none=True)
                    with watch(self.model, self.opt, expected_layers="encoder", gradient_batch_size=buffered,
                               on_alert=self.events.append):
                        self.steps(peak_step - 1, 0.2)
                        self.steps(1, 1.)
                        self.steps(3, 0.75e-6)
                    alerts = [e for e in self.events if e["code"] == "vanishing_gradients"]
                    self.assertEqual([e["step"] for e in alerts], [peak_step + 3])
