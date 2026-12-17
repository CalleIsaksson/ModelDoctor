import json
import unittest
from unittest.mock import patch

from src.modeldoctor.diagnostics.network_diagnostics import context_category, observations
from src.modeldoctor.diagnostics.network_policy import ValidatedNetworkModel, validation_gap


REFERENCE = {"parameters": 1000, "parameterized_modules": 4, "dropout_max": .1, "weight_decay_max": .01}


class NetworkDiagnosticsTests(unittest.TestCase):
    def test_pytorch_summary_measures_capacity_and_regularization(self):
        import torch
        from sdk.modeldoctor_client.model_context import model_context

        model = torch.nn.Sequential(torch.nn.Linear(8, 4), torch.nn.Dropout(.25), torch.nn.Linear(4, 2))
        optimizer = torch.optim.AdamW([{"params": model[0].parameters(), "weight_decay": .02},
                                      {"params": model[2].parameters(), "weight_decay": 0.}])
        before = torch.get_rng_state()
        self.assertEqual(model_context(model, optimizer), {"parameters": 46, "parameterized_modules": 2,
                                                           "dropout_max": .25, "weight_decay_max": .02})
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_mixed_and_invalid_metadata_cannot_supply_a_category(self):
        self.assertEqual(context_category({**REFERENCE, "parameters": 70}, REFERENCE), "layer_fault")
        self.assertEqual(context_category({**REFERENCE, "dropout_max": .8}, REFERENCE), "regularization_fault")
        self.assertIsNone(context_category({**REFERENCE, "parameters": 70, "dropout_max": .8}, REFERENCE))
        self.assertIsNone(context_category({**REFERENCE, "dropout_max": float("nan")}, REFERENCE))
        self.assertIsNone(context_category({**REFERENCE, "parameters": 100.0}, REFERENCE))
        self.assertIsNone(context_category(REFERENCE, REFERENCE))

    def test_observed_gap_is_reported_without_replacing_missing_values(self):
        def row(values):
            return {"num_epochs": 3, "train_acc": json.dumps(values), "val_acc": json.dumps(values),
                    "val_loss": "[1.0, 0.7, 0.5]"}
        context = {**REFERENCE, "weight_decay_max": .3}
        label, features, explanation = observations(row([.3, .4, .4]), row([.4, .6, .8]), context, REFERENCE)
        self.assertEqual(label, "regularization_fault")
        self.assertAlmostEqual(features[0], (.4 + .6 + .8 - .3 - .4 - .4) / 3)
        self.assertEqual(explanation["network_signals"][0]["target"], .3)
        self.assertIsNone(observations(row([None, .4, .4]), row([.4, .6, .8]), context, REFERENCE))

    def test_validation_gate_checks_the_last_three_measurements(self):
        reference = {"val_acc": "[0.3, 0.8, 0.85, 0.88]"}
        similar = {"val_acc": "[0.1, 0.78, 0.83, 0.86]"}
        degraded = {"val_acc": "[0.3, 0.50, 0.64, 0.30]"}
        self.assertAlmostEqual(validation_gap(similar, reference), .02)
        with patch("src.modeldoctor.diagnostics.network_policy.NetworkDiagnosticModel") as tree:
            suggestion = ("regularization_fault", {})
            tree.return_value.predict.return_value = suggestion
            model = ValidatedNetworkModel()
            self.assertIsNone(model.predict(similar, reference, {}, {}))
            self.assertEqual(model.predict(degraded, reference, {}, {}), suggestion)


if __name__ == "__main__":
    unittest.main()
