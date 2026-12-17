# Hyperparameter evidence experiment

This exploratory comparison added 108 controlled, measured training runs with
recorded learning-rate, batch-size, batching-mode and epoch changes. The 36
Seeds runs are development data from the same generator and instrumentation,
with different input data. These are changed-setting labels, not verified
real-world bugs. The input datasets are disjoint, but the programs share a
generator, and Seeds has been used in prior development.

| Evaluation | Control | Added evidence |
| --- | ---: | ---: |
| Grouped original-training programs: seven-category accuracy | 56.9% | 55.5% |
| Grouped original-training programs: hyperparameter recall | 38.7% | 38.6% |
| Reused original validation: seven-category accuracy | 57.3% | 57.2% |
| Reused original validation: hyperparameter recall | 7/224 (3.1%) | 5/224 (2.2%) |
| Controlled Seeds development: seven-category accuracy | 8/36 (22.2%) | 27/36 (75.0%) |
| Controlled Seeds development: hyperparameter recall | 4/24 (16.7%) | 17/24 (70.8%) |

The program-held-out training selection rule chose the control before the
validation data was scored. The improvement on Seeds is encouraging for the
controlled generator family, but does not generalize to the reused original
validation programs. These percentages describe raw forced-category predictions
and are not the app's selective suggestions. Activation examples remain in the
original validation data but cannot be predicted by this seven-category model.
Neither candidate was deployed. Both models reproduced predictions after reload.
No previously held-out test was opened.

Complete confusion matrices, metrics, hashes and per-example predictions are
in [report.json](report.json), [control predictions](control_validation_predictions.csv),
and [added-evidence predictions](new_evidence_validation_predictions.csv).
