import unittest

from src.modeldoctor.telemetry.fault_data import FAULT_LABELS
from src.modeldoctor.inference.hybrid_inference import HybridModel, decide, intervention_features


class HybridTests(unittest.TestCase):
    def test_llama_cannot_emit_activation_or_hyperparameter(self):
        policy = {"hyper_min_score": .8, "llama_min_scores": {"weight_fault": .6}}
        for ignored in ("activation_fault", "hyperparameter_fault"):
            scores = [.9 if label == ignored else .01 for label in FAULT_LABELS]
            self.assertEqual(decide(.1, scores, policy), (None, None))
        self.assertEqual(decide(.8, None, policy), ("hyperparameter_fault", "catboost"))
        scores = [.9 if label == "weight_fault" else .01 for label in FAULT_LABELS]
        self.assertEqual(decide(.1, scores, policy), ("weight_fault", "llama"))

    def test_intervention_requires_one_recorded_change_and_comparable_curves(self):
        curves = {"train_loss": "[2,1]", "val_loss": "[2,1]",
                  "train_acc": "[0,1]", "val_acc": "[0,1]"}
        base = {"learning_rate": .01, "epochs": 2, "batch_size": 8}
        self.assertIsNotNone(intervention_features(curves, curves, {**base, "epochs": 4}, base))
        self.assertIsNone(intervention_features(curves, curves, {}, base))
        self.assertIsNone(intervention_features(curves, curves, base, base))
        self.assertIsNone(intervention_features(curves, curves, {**base, "epochs": 4, "dropout": .1}, base))
        self.assertIsNone(intervention_features({**curves, "val_loss": "[2,null]"}, curves, {**base, "epochs": 4}, base))

    def test_multiple_known_changes_abstain_before_model_scoring(self):
        model = HybridModel.__new__(HybridModel)
        self.assertEqual(model.predict({}, {}, {"width": 24, "dropout": .1},
                                       {"width": 48, "dropout": .3}), (None, None))
