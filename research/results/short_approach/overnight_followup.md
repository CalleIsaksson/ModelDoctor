# Follow-up after the overnight run

## Reload investigation

The selected v5 artifact and its best-checkpoint adapter have identical keys
and all 225 tensors match exactly. Fresh loads with seeds 42 and 777 have the
same base-parameter fingerprints and predictions on the first 32 development
examples. Repeated inference also matches. Reconstructing the training-time PEFT
setup on a fresh base yields the same predictions as reloading the artifact,
not the old in-memory predictions: the maximum difference on those 32 examples
is 0.0424. Tokenizer hash, special tokens and chat template match. The full
original comparison found 21 changed labels in 1,827 examples and maximum
probability difference 0.05335. These observations do not establish the cause.

The four-step real-GPU training probe reproduced its predictions exactly after
fresh base/adapter reload, both with and without restoring an intermediate
adapter. Its frozen parameter fingerprints did not change. This is a small
training-only probe and does not establish that a five-hour run can be exactly
reproduced. No old results or saved weights were overwritten. Results:
`../reload_investigation_v1.json`, `../training_setup_investigation_v1.json`,
`../fresh_gpu_roundtrip_v1.json`, `../fresh_gpu_restore_roundtrip_v1.json`.

The overnight supervisor now reports `complete_unverified` unless both the
eight-example strict check and full validation comparison match; an inference
that merely runs successfully is not treated as proof of reproducibility.
The status command also warns on the already-completed v5 run, whose original
process record is preserved.

## Evidence available for weak categories

The training snapshot has 190 activation examples from only three provenance
groups: 146 from one Deep4ge program, 36 from one project-generated family,
and eight from the generated UCI-digits family. The 24 activation validation
examples come from a single other source program. Hyperparameter has 1,973
training examples from 22 provenance groups and 224 validation examples from
three programs. Generated examples within one family are not independent real
incidents. No identical compact inputs with different labels were found within
either split; this does not rule out less obvious ambiguity or overlap in the
signals. Counts: `../weak_fault_data_audit_v1.json`.

Previous program-held-out experiments adding generated activation runs did not
improve activation recall, so repeating this recipe cannot establish a solution.
A search identified [Training Failure Atlas](https://github.com/riddhimaSD/training-failure-atlas),
an MIT-licensed controlled benchmark with activation and learning-rate scenarios.
Its documented scope is one digits dataset and one MLP, with a different set of
measurements and scenario labels. The described 95% result is on unseen seeds of
that setup, not unseen programs or ModelDoctor's eight-category task. It cannot
be inserted into this model's 22-signal schema on that description alone.
No independently verified new real-world incidents were obtained in this audit.

## Short hyperparameter specialist

A new paired-input binary PyTorch specialist was trained for 5, 15 and 30
epochs, with three group-weight settings. Selection used three source-program
held-out folds of the original training examples, with original synthetic and
UCI-digit training examples only on the fitting side. Scores use a fixed 0.5
threshold and are not calibrated probabilities. The selected variant took part
in a nine-option exploratory search and scored 858 true positives, 1,327 false
positives, 1,093 false negatives and 6,642 true negatives across 9,920 eligible
original examples: precision **39.3%**, recall **44.0%**, F1 **0.415**. Correct
positive predictions came from 12 groups. The search took about 16 seconds on
the local GPU. It was not deployed. These grouped folds are development data
that informed earlier design, not a new independent evaluation. Full details:
`hyper_torch_v1/report.json`; reproduce in a new output directory after changing
the protected output path in `hyperparameter_specialist_torch.py`.

No new general accuracy or real-world diagnostic performance claim follows from
these checks. Additional independently collected, clearly licensed program runs
with measured, comparable signals and verified configuration changes remain
necessary for activation, together with an untouched final evaluation.
