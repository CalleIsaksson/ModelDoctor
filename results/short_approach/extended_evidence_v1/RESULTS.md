# Extended seven-category GPU experiment

The controlled evidence collection includes unchanged settings, learning-rate
changes and other setting changes. A program-grouped comparison trained GPU
CatBoost models for up to 1,600 trees with checkpoints at 400, 800 and 1,600.
The candidate using the added data and extra hyperparameter weight was selected
at 400 trees using original-training program folds, before validation was read.
The final model was trained to 1,600 trees and saved at the selected checkpoint.

| Reused original validation | Previous seven-category model | New model |
| --- | ---: | ---: |
| Seven-category accuracy | 57.35% | 58.57% |
| Seven-category macro F1 | 0.4216 | 0.4210 |
| Accuracy including activation cases | 56.60% | 57.80% |
| Macro F1 including activation cases | 0.3657 | 0.3649 |
| Hyperparameter recall | 7/224 (3.1%) | 8/224 (3.6%) |

The new model predicted hyperparameter 55 times, of which eight were correct
(14.5% precision). In the program-grouped training folds, hyperparameter recall
was 47.8% for the selected candidate and 37.8% for the control, but this gain
did not transfer to the reused validation programs. The existing application
model achieved 58.3% eight-category accuracy and 0.366 macro F1 on the same
reused validation, so the new candidate did not establish an improvement over
the app. Raw forced predictions are not the app's selective decisions.

Activation examples remain in the all-category score, though activation is
excluded from the candidate's outputs. Neither validation nor the controlled
data provides a new independent final test. Added examples are configuration
changes, not verified real defects. The candidate's saved predictions matched
exactly after reload; it was not deployed and no historical test was opened.
[Response frequencies by category](validation_response_frequencies.md),
[metrics and source hashes](report.json), and
[selection before validation](selection_before_validation.json) are available.
