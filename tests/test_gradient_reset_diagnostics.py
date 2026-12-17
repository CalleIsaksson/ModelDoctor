import unittest

from src.modeldoctor.diagnostics.gradient_reset_diagnostics import GradientResetModel, reset_features
from sdk.modeldoctor_client.gradient_reset_probe import GradientResetProbe


class GradientResetTests(unittest.TestCase):
    def test_probe_separates_residue_from_planned_microbatch_accumulation(self):
        import torch

        model = torch.nn.Linear(2, 1)
        opt = torch.optim.SGD(model.parameters(), lr=.01)
        probe = GradientResetProbe(model)
        x = torch.ones(1, 2)

        for clear in (True, False, True):
            if clear:
                opt.zero_grad(set_to_none=False)
            probe.observe_start()
            for _ in range(3):
                model(x).sum().backward()
            opt.step()
        self.assertEqual(probe.end_epoch(), {"reset_windows": 3, "reset_windows_with_gradients": 1})
        self.assertEqual(probe.end_epoch(), {"reset_windows": 0, "reset_windows_with_gradients": 0})

    def test_model_requires_measured_comparable_windows_and_clean_reference(self):
        clean = [{"reset_windows": 4, "reset_windows_with_gradients": 0}] * 2
        dirty = [{"reset_windows": 4, "reset_windows_with_gradients": 3}] * 2
        invalid = [{"reset_windows": 4, "reset_windows_with_gradients": 5}] * 2
        different_schedule = [{"reset_windows": 8, "reset_windows_with_gradients": 0}] * 2
        self.assertEqual(reset_features(dirty, clean), (.75, 0.))
        self.assertIsNone(reset_features(dirty, [{}] * 2))
        self.assertIsNone(reset_features(invalid, clean))
        self.assertIsNone(reset_features(dirty, different_schedule))
        model = GradientResetModel()
        self.assertTrue(model.predict(*reset_features(dirty, clean)))
        self.assertFalse(model.predict(*reset_features(clean, clean)))
        self.assertFalse(model.predict(*reset_features(dirty, dirty)))
