# Pooled hyperparameter specialist experiments

Previously examined training and validation programs were pooled for
five-fold source-program development. The previously opened historical test
was used to assess candidates; the mixture design followed inspection of the
two preceding candidates' results on that same test. Therefore none of these
figures is an independent final evaluation. All models are binary specialists:
they suggest a hyperparameter issue or abstain; they do not diagnose other
categories. All examples below have a known same-program reference. They may
include cases the deployed app would exclude for missing signal measurements.

| Candidate | Grouped development recall | Grouped development precision | Reused historical test recall | Reused historical test precision | Test false suggestions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Three-model full-signal ensemble | 54.0% | 39.6% | 177/321 (55.1%) | 177/557 (31.8%) | 380 |
| Curve-only specialist | 57.4% | 30.7% | 152/321 (47.4%) | 152/769 (19.8%) | 617 |
| Full-signal and curve mixture | 50.4% | 43.9% | 159/321 (49.5%) | 159/436 (36.5%) | 277 |

Selection prioritized candidates achieving both 50% recall and precision on
development folds, falling back to highest F1 when none achieved both. The
mixture's weight and threshold were chosen on those folds, but the decision to
test a mixture was made after seeing historical-test results. Repeated model
design and selection further limit interpretation of both splits.

The ensemble's pooled-test recall exceeded 50%, but its precision was 31.8%.
It detected only 1/75 hyperparameter examples from one source program and 0/69
from another, while detecting 148/148 from a third. Thus the pooled percentage
does not demonstrate consistent performance across programs. The ensemble made
183 false hyperparameter suggestions on examples with no injected change.

All models reproduced their GPU scores after CPU reload to within 0.00001.
The models remain experimental and were not deployed. Earlier user-facing app
results cannot be compared directly with these binary specialist results or
their wider input eligibility. Controlled mutation labels describe a setting
change and do not establish a root cause or verified real defect.

Reports and per-example predictions:
[ensemble](../pooled_hyper_ensemble_v2/report.json),
[curve-only](../pooled_curves_specialist_v1/report.json),
[mixture](report.json), and [mixture predictions](historical_test_predictions.csv).
