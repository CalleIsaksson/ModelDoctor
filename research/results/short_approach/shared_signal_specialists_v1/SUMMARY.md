# Activation and hyperparameter generalization investigation

## Data and observability

All 146 original Deep4ge activation-training examples in the existing split
come from one source program. The 24 development-validation activation examples
come from one other program. The full Deep4ge source manifest contains activation
examples from only three source programs. Synthetic examples use different
PyTorch instrumentation and must not be counted as independently observed bugs.

For all 224 hyperparameter examples in reused validation, the **last logged**
`adjusted_lr` and logged epoch count equal those of the selected same-program
reference. This does not prove identical optimizer behavior or establish which
hyperparameter was mutated; other signals may differ. It does establish that
those two specific logged values alone cannot distinguish these particular
examples from their selected reference.

On original training data, the last `dying_relu` flag is 1 in 23/146 activation
examples, but also 568/3,010 no-injected-change examples. A logged flag is not a
unique fault category or proof of causation. The full counts and missing values
are in [signal_observability_v1.json](../signal_observability_v1.json).

The last `saturated_activation` value is 0 in all 10,014 original training and
1,827 reused validation examples. The archived Deep4ge callback checks sigmoid
or tanh outputs against thresholds ±5; ordinary outputs of those functions lie
between −1 and 1. This makes that particular source flag a poor basis for
identifying saturation in these logs. Other instrumentation or later versions
may behave differently, and this finding does not establish that every case
is indistinguishable from the remaining signals.

## Group-held-out specialist experiment

Binary CatBoost specialists were trained on original program-separated folds,
using either full telemetry or only architecture and curve features, with and
without additional controlled data. References simulate user-supplied known
baselines. Program identifiers, target labels and mutation descriptions are not
input features. No validation or test split was opened during the OOF search.
This is reused exploratory training data and the OOF training setup has already
influenced multiple earlier design choices.

All activation specialists found **0/146** activation cases on the held-out
program at every inspected threshold from 0.1 to 0.9. In particular, removing
framework-specific internal telemetry did not solve generalization. This is
evidence of an unresolved failure on one held-out program, not proof that every
activation problem is inherently impossible.

At a fixed 0.5 score, the full-signal hyperparameter specialist without new data
found 503/1,951 hyperparameter cases and made 63 false suggestions. With new data
it found 596/1,951 and made 72 false suggestions. At the subsequently inspected
0.7 threshold, the latter made 499/499 correct suggestions across eight
programs in this OOF comparison. Thresholds and design were explored on these
same data and the scores are uncalibrated: these are not independent guarantees.

The post-hoc 0.7 candidate and its control were then fitted on all original
training groups and compared on the **previously used** Deep4ge validation.
The added-data model made zero suggestions; the control made one, which was
wrong. In a descriptive sweep of already fitted added-data scores, threshold
0.4 found five hyperparameter cases and made six false suggestions; threshold
0.1 found 59 and made 556 false suggestions. These are not suitable reasons to
select a threshold on validation. No specialist was deployed.

The [OOF report](report.json), [saved-specialist comparison](../hyperparameter_specialist_v2/report.json)
and [fixed-threshold audit](../hyperparameter_threshold_audit_v1/report.json)
contain the full counts and per-category response tables. Both saved models
reproduced their validation probabilities after a fresh reload.

As a further exploratory test, the earlier train and already-inspected
validation programs were pooled as development data and split again by source
program. The two programs with activation examples were deliberately assigned
to opposite folds. At threshold 0.5, both activation variants found 0/170
activation examples and made 73 or 74 false suggestions. In the augmented
hyperparameter variant, threshold 0.7 found 519 cases and made 11 false
suggestions, but none of the true positives came from the three programs in the
old validation split. This is a reused two-fold development resplit, not an
independent test; see [pooled_program_specialists_v1](../pooled_program_specialists_v1/report.json).

The original Deep4ge callback also changes learning rate by 0.9 each epoch and
aggregates several signals differently from the project's original PyTorch
generator. A new 50-epoch, telemetry-aligned PyTorch collection therefore added
hidden activation mutations and approximated those operations. It is still not
verified equivalent to TensorFlow, and its runs are controlled synthetic
changes. The activation specialist still found 0/146 original held-out-program
cases at every threshold inspected (0.1–0.9). At threshold 0.5, the aligned
hyperparameter specialist found 604/1,951 OOF training cases with 49 false
suggestions, versus the control's 503 with 63 false suggestions. However, the
subsequently fitted aligned specialist made three suggestions on previously
used Deep4ge validation, all wrong; the control made five, one correct. These
are exploratory development results, not a generalization improvement.
Both specialists were saved, reloaded and compared without deploying them. See
[aligned specialist OOF](../aligned_specialists_v1/report.json),
[saved specialist evaluation](../aligned_hyperparameter_v1/report.json), and
[data provenance](../../../../data/telemetry_aligned_50_v1/README.md).

## Practical evidence added to the app

The app can now show three consecutive source-logged `dying_relu` or
`gradient_vanish` indicators and three consecutive zero `adjusted_lr` values.
These are labelled as source-provided observations with unverified definitions,
not model predictions or confirmed faults. Guidance asks the user to check the
measurement, per-layer activations/gradients, effective optimizer-group learning
rates and scheduler. A zero learning rate can be intentional. Missing values
never trigger these observations. These rules have not been validated as fault
classifiers and are not included in any reported diagnostic accuracy.

## Remaining work

Collect genuinely distinct, licensed and well-instrumented program families
with recorded configuration and independently checked target/fix evidence;
reserve new programs before model selection. The historical activation groups
and current holdouts have already influenced the project and cannot serve as a
fresh independent evaluation of a newly selected approach. A strong general
accuracy claim or reliable activation diagnosis remains unsupported.
