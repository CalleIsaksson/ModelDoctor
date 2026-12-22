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
