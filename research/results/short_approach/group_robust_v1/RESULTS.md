# Program-balanced GPU experiments

This experiment tested whether giving underrepresented source programs more
weight improves generalization. GPU models were trained for up to 800 trees,
with 400- and 800-tree checkpoints and three program-weighting schemes. All
model selection used the previously explored original-training program folds.
The fixed selection rule chose the ordinary weighting at 400 trees; neither
program-balanced alternative met its improvement gate.

The selected seven-label model scored 59.12% accuracy and 0.4313 macro F1 on
the seven supported categories of the reused original validation. Including
activation examples in the denominator, accuracy was 58.35% and macro F1 was
0.3736. It detected 13/224 hyperparameter examples (5.8% recall), and 13 of
48 hyperparameter predictions were correct (27.1% precision). The prior
seven-label candidate detected 8/224 and had 57.80% all-category accuracy and
0.3649 all-category macro F1. The current deployed eight-label classifier had
58.3% accuracy and 0.366 macro F1 on this reused validation. These figures are
raw forced predictions, not the app's selective-response metrics.

An additional [reference-difference experiment](../reference_delta_v1/report.json)
tested using only differences from a trusted same-program reference. It did not
pass the training-fold improvement gate; it selected the same control and
produced identical validation results.

The validation set and training folds were used in past decisions, so these
changes do not establish an independent or reliable improvement. Activation is
excluded as an output but retained in all-category evaluation. Controlled
examples describe changed settings, not verified root causes. The candidate is
not deployed. Both trained artifacts reproduced their validation probabilities
after reload. The historical test was not opened.

See [prediction frequencies](validation_response_frequencies.md),
[metrics and provenance](report.json), and
[pre-validation selection](choice_before_validation.json).
