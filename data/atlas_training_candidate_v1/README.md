# Training Failure Atlas: experimental candidate

The source is [Training Failure Atlas](https://github.com/riddhimaSD/training-failure-atlas),
revision `0b5c851573e2f6117eb9016219d1c774f1ee05e9`, © 2026 Riddhima Bhargava,
licensed under MIT. The original license and source files are preserved in
`../external_candidates/training_failure_atlas/`. UCI digits, which was used
to create the traces, is attributed in `../uci_faults_v1/README.md`.

The candidate contains 23 baseline, 13 high-learning-rate and 23
low-learning-rate trajectories. The published scenario definitions document
these learning-rate settings; the labels describe the configured experiment,
not independently verified production incidents. We excluded 10 quickly diverged
high-learning-rate runs with only one logged epoch because the reference-based
workflow requires at least two: this biases the sample.

All 59 runs come from one MLP program on the digits data. Previous project
experiments also used digits; these are not 59 independent programs or a fresh
external benchmark. The four metric curves are taken from the telemetry. None
of the 23 Deep4ge dynamic fields is directly available with a confirmed matching
definition, so all are recorded as missing. Source predictions, seed, scenario
and IDs are never supplied to the model as features. A separate known baseline
is assigned using scenario metadata to simulate user selection.

The full provenance, source and output checksums, baseline mappings and excluded
seeds are in `manifest.json`. Recreate into a new directory by changing the
protected output path in `prepare_atlas_candidates.py`. The candidate is not
mixed into the app model or the existing data snapshot.

The targeted program-held-out comparison is in
`../../results/short_approach/atlas_hyper_v1/report.json`. At five epochs the
existing specialist had 39.3% precision, 44.0% recall and 0.415 F1; adding this
candidate gave 39.4% precision, 43.0% recall and 0.411 F1. At 15 and 30 epochs
results vary, with precision/recall tradeoffs. This exploratory experiment is
not evidence of a reliable improvement and did not use the existing final-test
splits. It did not replace the app model.
