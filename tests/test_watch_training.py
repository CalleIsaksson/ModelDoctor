"""Small CPU regression suite for the real training loop, without a dataset download."""

import unittest

import torch

from research.experiments.silent_layers import CONTROLS, FAULTS, trial


class MonitorTrainingTests(unittest.TestCase):
    def test_late_faults_and_controls(self):
        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            rng = torch.Generator().manual_seed(7)
            x = torch.rand(256, 28, 28, generator=rng)
            y = torch.randint(0, 10, (256,), generator=rng)
            for onset, interval in ((4, None), (24, None), (24, 1)):
                for case in (*FAULTS, *CONTROLS):
                    if case == "omitted":
                        continue  # Optimizer membership is fixed before the first step.
                    if case == "zero_gradient" and onset == 24 and interval is None:
                        continue  # A zero tensor between samples need not trigger a check.
                    with self.subTest(case=case, onset=onset, interval=interval):
                        row = trial(x, y, "mlp", 31, case, interval, onset + 6, onset)
                        self.assertTrue(row["correct"], row)
                        if case in FAULTS:
                            self.assertTrue(onset < row["step"] <= onset + 3, row)
