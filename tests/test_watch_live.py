"""Regression tests for live checks on real PyTorch optimizers."""
import unittest

import torch
from torch import nn

from modeldoctor_client import watch


class LiveTests(unittest.TestCase):
    def setUp(self):
        self.model = nn.Linear(2, 1)
        self.opt = torch.optim.SGD([{"params": [self.model.weight]}, {"params": [self.model.bias]}], lr=.01)
        self.events = []

    def start(self, **kwargs):
        monitor = watch(self.model, self.opt, on_alert=self.events.append, **kwargs)
        self.addCleanup(monitor.close)
        return monitor

    def steps(self, count):
        for _ in range(count):
            self.opt.zero_grad()
            self.model(torch.ones(1, 2)).sum().backward()
            self.opt.step()

    def test_partial_zero_rate_and_recovery(self):
        self.start()
        self.steps(20)
        for length in (2, 4, 3):
            self.opt.param_groups[0]["lr"] = 0.
            self.steps(length)
            self.opt.param_groups[0]["lr"] = .01
            self.steps(1)
        self.assertEqual([(e["code"], e["step"]) for e in self.events],
                         [("partial_zero_lr", 26), ("partial_zero_lr", 31)])
        self.assertEqual(self.events[0]["parameters"], ["weight"])
        self.assertGreater(self.events[0]["update_fraction"], 0)

    def test_late_missing_optimizer_member(self):
        self.opt = torch.optim.SGD([self.model.bias], lr=.01)
        self.start()
        for _ in range(20):
            self.model.bias.grad = torch.ones(1)
            self.opt.step()
        self.assertFalse(self.events)
        self.steps(1)
        event, = self.events
        self.assertEqual((event["code"], event["step"], event["parameters"]),
                         ("missing_optimizer_params", 21, ["weight"]))

    def test_nested_nonfinite_activation_between_weight_checks(self):
        class Outputs(nn.Module):
            def forward(self, x):
                return {"state": (x, [x + 1]), "flag": True}

        self.model.add_module("outputs", Outputs())
        self.start(activation_layers="outputs")
        self.steps(22)
        layer = self.model.outputs
        layer.eval()
        layer(torch.tensor(float("nan")))
        layer.train()
        for value in (1., float("inf"), float("nan"), 1., float("nan")):
            layer(torch.tensor(value))
        self.assertEqual([e["code"] for e in self.events], ["non_finite_activation"] * 2)
        self.assertEqual(self.events[0]["output_paths"], ["output['state'][0]", "output['state'][1][0]"])
        self.assertEqual(self.events[0]["next_step"], 23)

    def test_accumulation_detects_early_missing_extra_and_short_tail(self):
        with self.start() as monitor:
            for epoch, (count, updates) in enumerate([(2, (1,)), (2, (2,)), (2, ()), (1, (1,)), (2, (1, 2))]):
                self.opt.zero_grad()
                monitor.begin_window(epoch=epoch, expected_batches=count)
                for i in range(1, count + 1):
                    loss = self.model(torch.ones(1, 2)).sum() / count
                    monitor.observe(loss, epoch=epoch)
                    loss.backward()
                    if i in updates:
                        self.opt.step()
        self.assertEqual([(e["epoch"], e["optimizer_calls"], e["batches_at_update"]) for e in self.events],
                         [(0, 1, 1), (2, 0, None), (4, 2, 2)])

    def test_no_window_alert_on_training_exception(self):
        with self.assertRaises(RuntimeError), self.start() as monitor:
            monitor.begin_window(expected_batches=2)
            raise RuntimeError("interrupted")
        self.assertFalse(self.events)

    def test_residual_gradients_even_after_warmup(self):
        monitor = self.start()
        self.steps(22)
        for _ in range(3):
            monitor.begin_window()
            self.opt.step()
        self.assertEqual(self.events[0]["layers"], ["<root>"])

    def test_scaler_skip_and_recovery(self):
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            with self.subTest(device=device):
                model = nn.Linear(2, 1).to(device)
                opt = torch.optim.SGD(model.parameters(), lr=.01)
                scaler = torch.amp.GradScaler(device)
                alerts = []
                with watch(model, opt, on_alert=alerts.append) as monitor:
                    for overflow in (True, True, True, False, True, True, True):
                        opt.zero_grad()
                        monitor.begin_window(expected_batches=1)
                        loss = model(torch.ones(1, 2, device=device)).sum()
                        monitor.observe(loss, expect_step=True)
                        scaler.scale(loss).backward()
                        if overflow:
                            model.weight.grad.fill_(float("inf"))
                        with monitor.amp_update(scaler):
                            scaler.step(opt)
                            scaler.update()
                self.assertEqual([e["code"] for e in alerts], ["amp_skips", "amp_skips"])
                self.assertEqual(monitor.feedback()["amp_skips"], 6)
                self.assertEqual(monitor.feedback()["amp_checks"], 7)
                self.assertEqual(monitor.summary()["optimizer_steps"], 1)

    def test_sparse_embedding_carryover_checks_coalesced_gradients(self):
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for device in devices:
            with self.subTest(device=device):
                model = nn.ModuleDict({"embedding": nn.Embedding(8, 2, sparse=True)}).to(device)
                embedding = model["embedding"]
                optimizer = torch.optim.SGD(model.parameters(), lr=.01)
                ids = torch.tensor([2, 2], device=device)
                signs = torch.tensor([[1.], [-1.]], device=device)
                events = []
                with watch(model, optimizer, on_alert=events.append) as monitor:
                    (embedding(ids) * signs).sum().backward()
                    gradient = embedding.weight.grad
                    self.assertEqual(gradient._nnz(), 2)
                    for _ in range(3):
                        monitor.begin_window()
                    self.assertEqual(events, [])
                    optimizer.zero_grad(set_to_none=True)
                    embedding(ids).sum().backward()
                    gradient = embedding.weight.grad
                    for _ in range(3):
                        monitor.begin_window()
                    event, = events
                    self.assertEqual((event["code"], event["layers"]),
                                     ("gradient_carryover", ["embedding"]))
                    self.assertIs(embedding.weight.grad, gradient)
                    optimizer.zero_grad(set_to_none=True)
                    monitor.begin_window()
                    incident, = monitor.incident_history()["incidents"]
                    self.assertEqual(incident["status"], "cleared")

    def test_partial_relu_channels_with_recovery_and_moving_sparsity(self):
        self.model.add_module("relu", nn.ReLU())
        self.start(relu_channel_dims={"relu": 1})
        values = torch.tensor([1., -1., 1., -1.]).reshape(1, 4, 1, 1)
        for i in range(10):
            self.model.relu(values.roll(i, 1))
        self.assertFalse(self.events)
        for _ in range(2):
            self.model.relu(torch.ones_like(values))
            for _ in range(10):
                self.model.relu(values)
        self.assertEqual([e["code"] for e in self.events], ["inactive_relu_channels"] * 2)
        self.assertEqual(self.events[0]["example_indices"], [1, 3])

    def test_whole_relu_and_invalid_axis(self):
        self.model.add_module("relu", nn.ReLU())
        self.start(relu_channel_dims={"relu": -1})
        for _ in range(10):
            self.model.relu(torch.zeros(3, 5))
        self.model.relu(torch.ones(()))
        self.assertEqual([e["code"] for e in self.events], ["inactive_relu", "invalid_channel_dim"])

    def test_cuda_memory_rejects_cpu_before_hooks(self):
        with self.assertRaisesRegex(ValueError, "CUDA model"):
            self.start(cuda_memory_limit_mib=100)
        self.assertFalse(self.opt._optimizer_step_pre_hooks)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA hardware required")
    def test_cuda_memory_budget_rearms_on_device(self):
        self.model = self.model.cuda()
        self.opt = torch.optim.SGD(self.model.parameters(), lr=.01)
        device = self.model.weight.device
        # Initialize cuBLAS workspaces before measuring the steady-state budget.
        self.model(torch.ones(1, 2, device=device)).sum().backward()
        self.opt.step()
        threshold = torch.cuda.memory_allocated(device) / 2**20 + 4
        with self.start(cuda_memory_limit_mib=threshold) as monitor:
            for _ in range(2):
                block = torch.empty(3 * 2**20, device=device, dtype=torch.float32)
                for _ in range(2):
                    self.opt.zero_grad()
                    self.model(torch.ones(1, 2, device=device)).sum().backward()
                    self.opt.step()
                del block
                self.opt.step()
        self.assertEqual([e["code"] for e in self.events], ["cuda_memory_limit"] * 2)
        self.assertGreater(monitor.summary()["peak_observed_cuda_mib"], threshold)
        self.assertNotIn("peak_observed_cuda_mib", monitor.feedback())

    def test_bad_optional_probe_does_not_disable_optimizer_checks(self):
        from unittest.mock import patch
        self.model.add_module("probe", nn.Identity())
        monitor = self.start(activation_layers="probe")
        with patch.object(monitor, "_check_reset", side_effect=ValueError("test")):
            monitor.begin_window()
        with patch.object(torch.Tensor, "isfinite", side_effect=ValueError("test")):
            self.model.probe(torch.ones(1))
        self.opt.param_groups[0]["lr"] = 0.
        self.steps(3)
        self.assertEqual([e["code"] for e in self.events],
                         ["reset_check_error", "activation_error", "partial_zero_lr"])
        self.assertEqual(monitor.feedback()["optimizer_coverage"], "every_step")

    def test_partial_gradient_regressions_with_moving_bias(self):
        from torch.nn import functional as F

        for batch in (1, 8):
            with self.subTest(batch=batch):
                self.events.clear()
                with self.start(expected_layers="<root>", gradient_batch_size=batch) as monitor:
                    self.steps(20)
                    for zero in (False, True):
                        before = self.model.weight.detach().clone()
                        old_bias = self.model.bias.detach().clone()
                        for _ in range(3):
                            self.opt.zero_grad(set_to_none=True)
                            weight = self.model.weight.detach()
                            if zero:
                                weight = weight + 0 * self.model.weight
                            F.linear(torch.ones(1, 2), weight, self.model.bias).sum().backward()
                            self.opt.step()
                        self.assertTrue(torch.equal(before, self.model.weight))
                        self.assertFalse(torch.equal(old_bias, self.model.bias))
                        monitor.flush()
                        self.steps(1)
                self.assertEqual([(e["code"], e["parameter"], e["step"]) for e in self.events],
                                 [("partial_missing_gradients", "weight", 23),
                                  ("partial_vanishing_gradients", "weight", 27)])

    def test_learning_excludes_intentionally_disconnected_parameter(self):
        with self.start(learn_steps=16) as monitor:
            self.steps(20)
        self.assertEqual(monitor.learned_layers, ("<root>",))
        self.events.clear()
        with self.start(learn_steps=16):
            for _ in range(24):
                self.opt.zero_grad(set_to_none=True)
                self.model.bias.sum().backward()
                self.opt.step()
        self.assertFalse(self.events)

    def test_expanded_sampling_does_not_misdiagnose_local_embedding_updates(self):
        for sparse, rows in ((False, 1024), (False, 32768), (True, 32768)):
            with self.subTest(sparse=sparse):
                model = nn.Embedding(rows, 64, sparse=sparse)
                opt = torch.optim.SGD(model.parameters(), lr=.1)
                events = []
                with watch(model, opt, expected_layers="<root>", on_alert=events.append) as m:
                    before = model.weight[3].detach().clone()
                    for _ in range(10):
                        opt.zero_grad(set_to_none=True)
                        model(torch.tensor([3])).sum().backward()
                        opt.step()
                self.assertFalse(events)
                self.assertFalse(torch.equal(before, model.weight[3]))
                self.assertGreater(m.feedback()["unverified_weight_checks"], 0)
                self.assertEqual(m.feedback()["expanded_weight_checks"] > 0, rows == 1024)
                self.assertEqual(m.feedback()["block_weight_checks"] > 0, rows == 32768)

    def test_confirms_partial_stall_after_expanding_sample(self):
        class BiasOnly(torch.optim.SGD):
            @torch.no_grad()
            def step(self, closure=None):
                self.param_groups[1]["params"][0].add_(-.1)

        self.model = nn.Linear(100, 4)
        self.opt = BiasOnly([{"params": [self.model.weight]}, {"params": [self.model.bias]}], lr=.01)
        with self.start(expected_layers="<root>") as monitor:
            for _ in range(6):
                self.opt.zero_grad()
                self.model(torch.ones(1, 100)).sum().backward()
                self.opt.step()
        event, = self.events
        self.assertEqual((event["code"], event["parameters"]), ("partial_unchanged_weights", ["weight"]))
        self.assertEqual(event["weight_evidence"], "complete")
        self.assertGreaterEqual(monitor.feedback()["expanded_weight_checks"], 3)

    def test_reference_roundtrip_on_new_model_and_optimizer(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as work:
            path = Path(work, "healthy.json")
            with self.start(mode="auto") as monitor:
                with self.assertRaises(ValueError):
                    monitor.save_reference(path)
                self.steps(16)
            monitor.save_reference(path)
            self.model = nn.Linear(2, 1)
            self.opt = torch.optim.SGD(self.model.parameters(), lr=.01)
            with self.start(mode="reference", reference=path):
                for _ in range(3):
                    self.opt.zero_grad(set_to_none=True)
                    self.model.bias.sum().backward()
                    self.opt.step()
            event, = self.events
            self.assertEqual((event["code"], event["parameter"]), ("partial_missing_gradients", "weight"))
            with self.assertRaisesRegex(ValueError, "does not match"):
                model = nn.Linear(3, 1)
                watch(model, torch.optim.SGD(model.parameters(), lr=.01), reference=path)

    def test_modes(self):
        with self.start(mode="debug") as monitor:
            self.steps(20)
        self.assertEqual(monitor.summary()["sampled_steps"], 20)
        with self.assertRaises(ValueError):
            self.start(mode="reference")

    def test_terminal_report_shows_coverage_and_next_action(self):
        import contextlib
        import io

        output = io.StringIO()
        with contextlib.redirect_stderr(output):
            with self.start(report=True, expected_layers="<root>") as monitor:
                self.steps(3)
                monitor.observe(float("nan"))
            monitor.close()
        report = output.getvalue()
        self.assertEqual(report.count("ModelDoctor training report"), 1)
        self.assertIn("Optimizer calls: 3 | Weight checks: 3", report)
        self.assertIn("CUDA allocation checks: 0", report)
        self.assertIn("Suggested check:", report)

    def test_reference_flush_rejects_pending_nan_and_preserves_existing_file(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as work, self.start(loss_batch_size=16) as monitor:
            path = Path(work, "healthy.json")
            self.steps(16)
            monitor.save_reference(path)
            before = path.read_bytes()
            monitor.observe(torch.tensor(float("nan")))
            self.assertEqual(self.events, [])
            with self.assertRaisesRegex(ValueError, "no warnings"):
                monitor.save_reference(path)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual([e["code"] for e in self.events], ["non_finite_loss"])

    def test_reference_flush_rejects_pending_gradient_warning(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as work, self.start(gradient_batch_size=8) as monitor:
            path = Path(work, "healthy.json")
            self.steps(18)
            for _ in range(3):
                self.opt.zero_grad(set_to_none=True)
                self.model.bias.sum().backward()
                self.opt.step()
            self.assertFalse(self.events)
            with self.assertRaisesRegex(ValueError, "no warnings"):
                monitor.save_reference(path)
            self.assertFalse(path.exists())
            event, = self.events
            self.assertEqual((event["code"], event["step"]), ("partial_missing_gradients", 21))

    def test_reference_requires_complete_step_and_window(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as work, self.start() as monitor:
            self.steps(16)
            monitor.observe(1., expect_step=True)
            with self.assertRaisesRegex(ValueError, "pending training checks"):
                monitor.save_reference(Path(work, "healthy.json"))

    def test_large_stall_warns_with_bounded_block_coverage(self):
        class NoUpdate(torch.optim.SGD):
            def step(self, closure=None):
                pass

        model = nn.Embedding(32768, 64)
        opt = NoUpdate(model.parameters(), lr=.01)
        events = []
        with watch(model, opt, expected_layers="<root>", on_alert=events.append) as monitor:
            for _ in range(10):
                opt.zero_grad(set_to_none=True)
                model(torch.tensor([31999])).sum().backward()
                opt.step()
        event, = events
        self.assertEqual(event["code"], "suspected_weight_stall")
        self.assertEqual(event["step"], 4)
        self.assertEqual(event["checked_values"], 3 * 65536)
        self.assertEqual(event["parameter_values"], model.weight.numel())
        self.assertEqual(monitor.feedback()["expanded_weight_checks"], 0)

    def test_light_escalates_on_partial_missing_and_reduces_coverage_after_recovery(self):
        with self.start(profile="light", expected_layers="<root>") as monitor:
            self.steps(30)
            before = monitor.feedback()["expected_gradient_checks"]
            for _ in range(3):
                self.opt.zero_grad(set_to_none=True)
                self.model.bias.sum().backward()
                self.opt.step()
            self.steps(10)
        event, = self.events
        self.assertEqual((event["code"], event["step"]), ("partial_missing_gradients", 33))
        self.assertEqual(before, 17)
        self.assertEqual(monitor.feedback()["expected_gradient_checks"], 22)

    def test_deep_uses_every_update_without_disabling_learning(self):
        with self.start(profile="deep", mode="auto") as monitor:
            self.steps(25)
        self.assertEqual(monitor.summary()["sampled_steps"], 25)
        self.assertEqual(monitor.learned_layers, ("<root>",))

    def test_partial_gradient_alert_reports_evidence_and_ranked_checks(self):
        with self.start(expected_layers="<root>") as monitor:
            for _ in range(3):
                self.opt.zero_grad(set_to_none=True)
                self.model.bias.sum().backward()
                self.opt.step()
        event, = self.events
        self.assertTrue(event["optimizer_member"])
        self.assertTrue(event["peer_gradient_present"])
        self.assertIn("detached", event["ranked_checks"][0])
        self.assertIn("Checks in order of relevance", monitor.report())

    def test_multiple_stalled_weights_at_and_above_verification_budget(self):
        class Pair(nn.Module):
            def __init__(self, size):
                super().__init__()
                self.w1 = nn.Parameter(torch.ones(size))
                self.w2 = nn.Parameter(torch.ones(size))

        class NoUpdate(torch.optim.SGD):
            def step(self, closure=None):
                pass

        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)
        for size in (524_287, 524_288, 524_289, 600_000):
            with self.subTest(size=size):
                model = Pair(size)
                opt = NoUpdate(model.parameters(), lr=.01)
                events = []
                for p in model.parameters():
                    p.grad = torch.ones_like(p)
                with watch(model, opt, expected_layers="<root>", on_alert=events.append) as monitor:
                    for _ in range(10):
                        opt.step()
                event, = events
                self.assertEqual(event["code"], "unchanged_weights")
                self.assertEqual(set(event["evidence_steps"]), {"w1", "w2"})
                exact = tuple(event["evidence_steps"].values())
                self.assertTrue(all(len(steps) == 3 for steps in exact))
                if size <= 524_288:
                    self.assertEqual(event["step"], 4)
                    self.assertEqual(event["weight_evidence"], "complete")
                    self.assertEqual(exact[0], exact[1])
                else:
                    self.assertEqual(event["step"], 7)
                    self.assertEqual(event["weight_evidence"], "complete_on_separate_steps")
                    self.assertFalse(set(exact[0]) & set(exact[1]))
                    self.assertGreater(monitor.feedback()["block_weight_checks"], 0)

    def test_scattered_peer_update_cancels_layer_stall_evidence(self):
        class MovingPeer(torch.optim.SGD):
            @torch.no_grad()
            def step(self, closure=None):
                if self.calls >= 3:
                    self.param_groups[0]["params"][1][-1].sub_(.1)
                self.calls += 1

        model = nn.Module()
        model.w1 = nn.Parameter(torch.ones(600_000))
        model.w2 = nn.Parameter(torch.ones(600_000))
        opt = MovingPeer(model.parameters(), lr=.01)
        opt.calls = 0
        events = []
        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)
        for p in model.parameters():
            p.grad = torch.ones_like(p)
        with watch(model, opt, expected_layers="<root>", on_alert=events.append):
            for _ in range(12):
                opt.step()
        event, = events
        self.assertEqual(event["code"], "partial_unchanged_weights")
        self.assertEqual(event["parameters"], ["w1"])
        self.assertEqual(list(event["evidence_steps"]), ["w1"])

    def test_zero_rate_and_no_update_in_the_same_layer(self):
        class NoUpdate(torch.optim.SGD):
            def step(self, closure=None):
                pass

        self.opt = NoUpdate([{"params": [self.model.weight], "lr": 0.},
                             {"params": [self.model.bias], "lr": .01}], lr=.01)
        with self.start() as monitor:
            self.steps(6)
        self.assertEqual([(e["code"], e["parameters"], e["step"]) for e in self.events],
                         [("partial_zero_lr", ["weight"], 3),
                          ("partial_unchanged_weights", ["bias"], 3)])
        incident, = monitor.incident_history()["incidents"]
        self.assertEqual(incident["layer"], "<root>")
        self.assertEqual(incident["status"], "open")
        self.assertEqual(len(incident["findings"]), 2)

    def test_active_incident_tracks_parameter_changes_without_duplicate_alerts(self):
        class Weights(nn.Module):
            def __init__(self):
                super().__init__()
                self.w1 = nn.Parameter(torch.ones(1))
                self.w2 = nn.Parameter(torch.ones(1))
                self.w3 = nn.Parameter(torch.ones(1))

            def forward(self, tensor):
                return tensor * (self.w1 + self.w2 + self.w3)

        self.model = Weights()
        self.opt = torch.optim.SGD([{"params": [p]} for p in self.model.parameters()], lr=.01)
        first, second, _ = self.opt.param_groups

        def finding(monitor):
            incident, = monitor.incident_history()["incidents"]
            result, = incident["findings"]
            self.assertEqual(result["event"]["parameters"], ["w1"])
            self.assertEqual(result["event"]["step"], 3)
            return result

        with self.start(every_n_steps=1) as monitor:
            first["lr"] = 0.
            self.steps(3)
            self.assertEqual(list(finding(monitor)["parameter_status"]), ["w1"])
            second["lr"] = 0.
            self.steps(4)
            states = finding(monitor)["parameter_status"]
            self.assertEqual({name: state["confirmed_at"]["step"] for name, state in states.items()},
                             {"w1": 3, "w2": 6})
            self.assertTrue(all(state["cleared_at"] is None for state in states.values()))
            first["lr"] = .01
            self.steps(3)
            states = finding(monitor)["parameter_status"]
            self.assertEqual(states["w1"]["cleared_at"]["step"], 8)
            self.assertIsNone(states["w2"]["cleared_at"])
            self.assertIn("partial_zero_lr currently affects w2", monitor.report())
            second["lr"] = .01
            self.steps(1)
            final = finding(monitor)
            self.assertEqual(final["cleared_at"]["step"], 11)
            self.assertEqual(final["parameter_status"]["w2"]["cleared_at"]["step"], 11)
        self.assertEqual(len(self.events), 1)
        self.assertEqual(self.events[0]["parameters"], ["w1"])

    def test_incident_export_records_recovery_for_local_review(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with self.start(mode="debug") as monitor:
            self.opt.param_groups[0]["lr"] = 0.
            self.steps(3)
            self.opt.param_groups[0]["lr"] = .01
            self.steps(1)
        with TemporaryDirectory() as work:
            path = Path(work, "incidents.json")
            monitor.export_incidents(path)
            exported = json.loads(path.read_text(encoding="utf-8"))
        incident, = exported["incidents"]
        finding, = incident["findings"]
        self.assertEqual(incident["status"], "cleared")
        self.assertEqual(finding["event"]["step"], 3)
        self.assertEqual(finding["cleared_at"]["step"], 4)
        self.assertEqual(exported["coverage"]["fully_checked_tensors"], 2)
        self.assertEqual(exported["coverage"]["sampled_only_tensors"], 0)

    def test_cleared_findings_do_not_evict_an_open_incident(self):
        with self.start(every_n_steps=1) as monitor:
            self.opt.param_groups[0]["lr"] = 0.
            self.steps(3)
            for _ in range(35):
                monitor.observe(float("nan"))
                monitor.observe(1.)
            history = monitor.incident_history()
            active, = [incident for incident in history["incidents"] if incident["status"] == "open"]
            self.assertEqual(active["findings"][0]["event"]["code"], "partial_zero_lr")
            self.assertEqual(len(history["incidents"]), 33)
            self.assertEqual(history["dropped_findings"], 3)
            self.opt.param_groups[0]["lr"] = .01
            self.steps(1)
            history = monitor.incident_history()
            cleared, = [incident for incident in history["incidents"] if incident["layer"] == "<root>"]
            self.assertEqual(cleared["status"], "cleared")
            self.assertEqual(cleared["findings"][0]["cleared_at"]["step"], 4)
            self.assertEqual(len(history["incidents"]), 32)
            self.assertEqual(history["dropped_findings"], 4)

    def test_cleared_incident_history_has_a_fixed_size(self):
        with self.start() as monitor:
            for _ in range(50):
                monitor.observe(float("nan"))
                monitor.observe(1.)
        history = monitor.incident_history()
        self.assertEqual(history["dropped_findings"], 18)
        self.assertEqual(len(history["incidents"]), 32)
        self.assertTrue(all(i["status"] == "cleared" for i in history["incidents"]))
        self.assertEqual(monitor.feedback()["alerts"]["non_finite_loss"], 50)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is optional")
    def test_cuda_flush_preserves_positions_when_buffers_share_a_read(self):
        self.model.cuda()
        self.opt = torch.optim.SGD(self.model.parameters(), lr=.01)
        with self.start(expected_layers="<root>", gradient_batch_size=8, loss_batch_size=16) as monitor:
            for step in range(1, 21):
                self.opt.zero_grad(set_to_none=True)
                output = self.model(torch.ones(1, 2, device="cuda"))
                loss = output.sum()
                monitor.observe(loss, epoch=step)
                loss.backward()
                if step >= 18:
                    self.model.weight.grad = None
                self.opt.step()
            monitor.observe(torch.tensor(float("nan"), device="cuda"), epoch=21)
            monitor.flush()
        self.assertEqual([(e["code"], e["epoch"]) for e in self.events],
                         [("partial_missing_gradients", 20), ("non_finite_loss", 21)])
        self.assertEqual(self.events[0]["step"], 20)
        self.assertGreater(monitor.feedback()["shared_buffer_reads"], 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is optional")
    def test_dense_transposes_keep_cuda_norms_grouped(self):
        from unittest.mock import patch

        model = nn.Linear(3, 2).cuda()
        opt = torch.optim.SGD(model.parameters(), lr=.01)
        first = torch.arange(24, device="cuda", dtype=torch.float32).reshape(4, 6)
        transposed = first.transpose(0, 1)
        zero = torch.zeros_like(first)
        non_finite = torch.full_like(first, float("inf"))
        gradients = [first, transposed, zero.transpose(0, 1), non_finite.transpose(0, 1)]
        with watch(model, opt) as monitor, patch.object(torch, "_foreach_norm", wraps=torch._foreach_norm) as group:
            actual = monitor._gradient_norms(gradients)
        expected = [torch.linalg.vector_norm(grad).item() for grad in gradients]
        self.assertEqual(group.call_count, 1)
        self.assertTrue(all(grad.is_contiguous() for grad in group.call_args.args[0]))
        torch.testing.assert_close(torch.tensor(actual), torch.tensor(expected))
        self.assertFalse(transposed.is_contiguous())
