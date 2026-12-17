import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

from research.experiments.fit_pd1_outcomes import MEMBER, METRICS, available_indices, inputs, make_pairs, read_trials


class PublishedOutcomeTests(unittest.TestCase):
    def test_trial_loading_keeps_validation_when_training_curves_are_missing(self):
        trial = {"dataset": "lm1b", "model": "transformer", "status": "done", "trial_dir": "one",
                 "hparams": {"lr_hparams": {"initial_value": .01, "power": 1., "decay_steps_factor": .5},
                             "opt_hparams": {"momentum": .9}},
                 "global_step": list(range(12)), METRICS[0]: None, METRICS[1]: [2.] * 12,
                 METRICS[2]: [None] * 12, METRICS[3]: [0.2] * 9 + [0.1] * 3}
        content = gzip.compress((json.dumps(trial) + "\n").encode())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pd1.tar"
            with tarfile.open(path, "w") as archive:
                member = tarfile.TarInfo(MEMBER)
                member.size = len(content)
                archive.addfile(member, io.BytesIO(content))
            groups = read_trials(path, {"lm1b"})
            self.assertEqual(len(groups), 1)
            self.assertEqual(read_trials(path, {"imagenet"}), {})
        _, _, early, late = next(iter(groups.values()))[0]
        self.assertEqual(early, [None, [2.] * 3, None, [0.2] * 3])
        self.assertAlmostEqual(late, .1)

    def test_pairing_and_early_features_are_independent_of_late_outcomes(self):
        key = ("task", "model", "recipe", tuple(range(12)))
        early = [None, [2., 1.5, 1.], None, [.4, .3, .2]]
        target = min(("00", "01"), key=lambda name: hashlib.sha256(name.encode()).digest())
        trials = [(f"{index:02}", (rate, power, .3, .7), early, .5 if f"{index:02}" == target else .2)
                  for index, (rate, power) in enumerate(((0., .1), (1., .1), (0., .8), (1., .8)))]
        first = make_pairs({key: trials})
        expected = [(pair["target"], pair["reference"], pair["features"]) for pair in first]
        alternative = [(*trial[:-1], .4 if trial[0] == target else trial[-1]) for trial in trials]
        second = make_pairs({key: alternative})
        self.assertEqual([(pair["target"], pair["reference"], pair["features"]) for pair in second], expected)
        self.assertNotEqual([pair["late_error_gap"] for pair in first], [pair["late_error_gap"] for pair in second])
        used = [pair[field] for pair in first for field in ("target", "reference")]
        self.assertEqual(len(used), len(set(used)))
        self.assertFalse(available_indices(first, "early_curves").any())
        self.assertEqual(inputs(first, "early_validation_curves"), [[0.] * 6] * 2)


if __name__ == "__main__":
    unittest.main()
