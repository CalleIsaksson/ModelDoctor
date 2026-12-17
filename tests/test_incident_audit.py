import unittest

from research.experiments.audit_incidents import ambiguity_controls, as_csv


class IncidentAuditTests(unittest.TestCase):
    def test_two_causes_can_produce_identical_metric_logs(self):
        cases = ambiguity_controls()
        skipped, zeroed = (cases[name] for name in ("missing_step", "zero_initialization"))
        self.assertEqual(as_csv(skipped, curves_only=True), as_csv(zeroed, curves_only=True))
        self.assertNotEqual(as_csv(skipped), as_csv(zeroed))
        self.assertGreater(skipped[0]["probe_initial_std"], 0)
        self.assertEqual(zeroed[0]["probe_initial_std"], 0)
        self.assertLess(cases["healthy"][-1]["val_loss"], zeroed[-1]["val_loss"])
