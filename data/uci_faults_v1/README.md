# UCI-based controlled mutation collection

These runs use real, small UCI input datasets distributed with scikit-learn,
but **the programs and configuration mutations were authored for this project**.
The answer key records which single configuration value was deliberately changed.
It is not a set of observed real-world failures or proof that each change harms
training. A softmax before cross entropy, for example, can still achieve high
accuracy despite violating the usual logits input contract.

| Split | Input data | Program groups | Runs |
| --- | --- | ---: | ---: |
| Training | Handwritten digits | 2 | 36 |
| Development | Wine | 2 | 36 |
| Frozen test | Iris and breast cancer | 4 | 72 |

Each program group has two data seeds, one reference and eight controlled
mutations per seed. Mutation comparisons use a different run from the same
program; a mutated run is paired with its same-seed reference. All programs use
the same generator, mutation definitions and telemetry implementation, so they
are correlated. Split disjointness is verified within this collection; the
historical Deep4ge programs cannot be guaranteed never to have used the same
public input datasets. This benchmark is not a prospective real-world test.

The following datasets are made available by UCI under CC BY 4.0:

- E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49).
- S. Aeberhard and M. Forina (1992), [Wine](https://doi.org/10.24432/C5PC7J).
- R. A. Fisher (1936), [Iris](https://doi.org/10.24432/C56C76).
- W. Wolberg, O. Mangasarian, N. Street and W. Street (1993), [Breast Cancer Wisconsin (Diagnostic)](https://doi.org/10.24432/C5DW2B).

The files in `train/`, `validation/` and `test/` contain our measured trajectories
and per-run provenance; the original datasets are loaded from scikit-learn's
bundled copies and are not redistributed here. The benchmark uses no external
program execution. Check the split manifests for dataset fingerprints, source
and CSV hashes, baseline quality and the exact known changed settings.

The frozen test was generated only after the compared models were fixed. Its
[freeze and results](../../research/results/uci_frozen_holdout_v1/SUMMARY.md) document
the limited scope and prevent mistaking these results for general deployment
accuracy. The previous Deep4ge holdout has also already been used and must not
be reused for a claim of independent model selection.
