# Fixed-seed ensemble: hyperparameter specialist

Five binary specialists trained on the GPU were combined by averaging their
scores. Seeds and training settings were fixed in advance. A threshold was
chosen using original program-held-out training folds, preferring at least 50%
recall and 50% precision, and otherwise the highest F1. No threshold achieved
both targets on those folds. The selected threshold achieved 44.3% recall,
40.9% precision and 0.425 F1 there.

On the previously inspected validation set, the ensemble detected 94 of 224
hyperparameter examples (42.0% recall). It made 450 hyperparameter suggestions,
94 correct (20.9% precision) and 356 false; binary F1 was 0.279. Among the
false suggestions were 197 examples with no injected change. Results varied
markedly by program, including 2/75 and 73/74 detected on two different
programs. These are binary predictions, not multiclass accuracy or macro F1.

The ensemble improves validation recall over the earlier ten-hour specialist
(49/224) but produces substantially more false suggestions (356 vs. 182).
It is not deployed. Validation and the source programs have been used in prior
development; this is not an independent final test. Controlled examples label
configuration changes rather than confirmed fault causes. Individual saved
models were reloaded on CPU and compared with GPU outputs: maximum probability
drift was 0.00000114, and no validation prediction lay close enough to the
threshold for that drift to change a decision. No historical test was opened.

The [report](report.json) contains per-category and per-program counts, and
[validation predictions](validation_predictions.csv) list each case.
