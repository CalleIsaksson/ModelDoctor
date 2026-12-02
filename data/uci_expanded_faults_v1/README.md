# Expanded UCI controlled training runs

This collection adds measured training trajectories from project-authored
PyTorch programs using real UCI datasets. It is **synthetic fault injection**:
the category records the intentionally changed setting. It is not evidence of
a confirmed defect, real incident, or repair; some changes can be valid choices.

| Role | UCI input datasets | Runs | Model programs |
| --- | --- | ---: | --- |
| Training | Banknote Authentication, Ionosphere, Spambase | 108 | Dense and GRU per input dataset |
| Development | Seeds | 36 | Dense and GRU |
| Frozen controlled test | Sonar | 36 | Dense and GRU |

Each program uses two split seeds, a known baseline and eight controlled
one-setting mutations. The 23 dynamic measurements and four learning curves are
computed from actual runs. Their PyTorch instrumentation is related to the
project's earlier generator but is not proven identical to Deep4ge's TensorFlow
measurements. Programs share a generator, mutation definitions and instrumentation;
for model fitting all new training runs are one provenance family. Seeds is a
new input dataset but shares the same generator. None of these is a prospective
real-world diagnostic evaluation. Public input datasets may also have been used
in historical Deep4ge seed programs; a text search of the released seed code did
not find their names, but cannot prove the absence of overlap.

Training and validation raw files, exact single-setting diffs, seeds, CSV/source
and input hashes, split-index fingerprints and quality counts are in the two
`manifest.json` files. `prepare_expanded_training.py` verifies every raw log,
config, label and hash and makes `../deep4ge_expanded_v1` without overwriting
prior snapshots. The Sonar archive was reserved at preparation time, and two
models and the test code were frozen before it was opened. The test has now been
scored, so it is **not available as a fresh final test for later model selection**.
Sonar shares neither input dataset nor generated rows with the training/dev
collection, but its test runs share generator design and are not an independent
real-incident test. See [frozen results](../../results/sonar_controlled_holdout_v1/report.json).

The source inputs are licensed CC BY 4.0 and are credited as follows:

- Lohweg (2012), [Banknote Authentication](https://doi.org/10.24432/C55P57).
- Sigillito, Wing, Hutton and Baker (1989), [Ionosphere](https://doi.org/10.24432/C5W01B).
- Hopkins, Reeber, Forman and Suermondt (1999), [Spambase](https://doi.org/10.24432/C53G6X).
- Charytanowicz et al. (2010), [Seeds](https://doi.org/10.24432/C5H30K).
- Sejnowski and Gorman (1988), [Sonar](https://doi.org/10.24432/C5T01Q), frozen controlled test.

Raw input files are in `../uci_expanded_inputs_v1/`. The Python sources used to
make the runs are `../../generate_expanded_uci_runs.py` and
`../../generate_uci_fault_benchmark.py`; the manifest pins both hashes.
