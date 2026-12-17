# New controlled UCI holdout

The existing app model and one experimental model were frozen before generating
the new test. The experimental candidate was chosen after inspecting Wine
development results; the original grouped Deep4ge selection had instead retained
the control. No test result was used to select or deploy a model.

| Measure | Existing app model | Experimental candidate |
| --- | ---: | ---: |
| Correct eight-category predictions | 62 / 72 (86.1%) | 64 / 72 (88.9%) |
| Macro F1 | 0.822 | 0.871 |
| Injected activation changes identified | 16 / 16 | 16 / 16 |

The test contains 72 controlled runs, four authored program variants and two
input datasets. Each program uses two seeds and known same-program references.
The deployed app's selective policy accepted 8 of 72 runs and all eight matched
their injected categories. The candidate has no deployed selective policy.

The original input datasets contain real observations, while the model
programs and mutations are synthetic. The test shares a generator,
instrumentation and mutation definitions with the new training/development
collection. It is therefore **not a real-world incident benchmark**, and its
small, correlated sample does not establish that an activation mutation is a
true defect or that the model generalizes to unrelated applications. The
candidate also failed to improve activation recall in grouped Deep4ge training
folds. It has not replaced the app model.

Dataset attribution, split design and manifests are in
[data/uci_faults_v1](../../../data/uci_faults_v1/README.md). The immutable hashes,
individual category metrics and per-program results are recorded in
[frozen_manifest.json](frozen_manifest.json) and [report.json](report.json).
