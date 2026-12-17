# Telemetry-aligned controlled runs

This collection contains 80 training and 40 development runs from project-owned
PyTorch programs on CC BY 4.0 UCI data. Each run makes zero or one documented
configuration change; labels identify the change and are not verified real-world
defects or proof that a change harmed training. Training uses Banknote and
Ionosphere inputs; development uses Seeds. Each split has a single correlated
generator family, not dozens of independent program sources. Attribution and
input provenance are in [the expanded UCI documentation](../uci_expanded_faults_v1/README.md).

Compared with the earlier generator, this one uses 50 epochs and adds hidden
ReLU-to-sigmoid, ReLU-to-tanh and ReLU-to-linear changes. Its PyTorch logger
approximates several operations documented in the Deep4ge TensorFlow callback:
learning rate is multiplied by 0.9 after each epoch; gradient statistics are
aggregated per parameter tensor; and indicator/count conventions follow the
documented callback where possible. This is **not a verified identical
implementation**: the framework, training process, probe sampling and model
architectures differ. The source callback examined was `src/callback.py` in
the locally archived Deep4ge v1.0.0, SHA-256
`0c4afb1e1b4ebad4ced385361725129b21dfa57bb605e9aad53dd102d701f8d7`;
[Deep4ge](https://github.com/SigmaJahan/deep4ge) describes its code license and attribution.

Source, exact mutations, seed, dataset hashes, CSV checksums and recorded
measurements are in each split's `manifest.json`. `aligned_data.py` checks raw
files, input hashes, zero/one setting changes, group provenance and the recorded
learning-rate schedule before training. Historical test sets were not opened to
select or train these candidates. No new final test is claimed.

Training the added-data activation specialist still found 0/146 activation
cases on the one held-out original training program, at all explored thresholds
from 0.1 to 0.9. The best hyperparameter variant improved a reused training-fold
tradeoff but failed on the previously examined validation programs. Neither was
deployed. See [the complete investigation](../../research/results/short_approach/shared_signal_specialists_v1/SUMMARY.md).
