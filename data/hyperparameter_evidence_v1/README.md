# Controlled hyperparameter evidence

This collection records 108 training runs on Banknote, Ionosphere and Spambase
and 36 development runs on Seeds. It uses two project-owned PyTorch model
architectures and two seeds per dataset. These runs are related through a
shared generator and measurement implementation; datasets or runs must not
be presented as independent real-world incidents.

Each run either leaves its settings unchanged or changes exactly one of initial
learning rate, batch size, batching mode, epoch count, layer width or dropout.
The manifest records both configurations, the changed key, effective batch
size, optimizer steps, effective learning rates by epoch, raw dataset hashes,
and the raw measurement file hash. A change label means only that the setting
was changed; it does not prove that it caused a defect. Some settings may be
valid or beneficial.

The telemetry approximates parts of the earlier Deep4ge logger but uses
PyTorch rather than TensorFlow and different gradient probes. See the [UCI
data attribution](../uci_expanded_faults_v1/README.md). Seeds has already
been used for development and is not a fresh independent test. Neither the
historical test nor the reserved Sonar data was opened for this collection.

`train_hyperparameter_evidence_v1.py` verifies raw traces, input hashes,
configuration changes, source dataset hashes, effective learning-rate
schedule and optimizer step counts. It uses only measured telemetry as model
features; configuration and mutation labels are provenance, not features.
