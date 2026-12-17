# Longer training: validation response frequencies

Previously inspected development data; not a fresh test. Forced raw class predictions, not app decisions.
Activation excluded from fitting, retained in validation and must be misclassified by this seven-class classifier.

## Actual: no_injected_fault (637 examples)

| Predicted | Count | Percent |
| --- | ---: | ---: |
| no_injected_fault | 410 | 64.4% |
| hyperparameter_fault | 76 | 11.9% |
| layer_fault | 147 | 23.1% |
| loss_fault | 1 | 0.2% |
| weight_fault | 2 | 0.3% |
| regularization_fault | 1 | 0.2% |

## Actual: hyperparameter_fault (224 examples)

| Predicted | Count | Percent |
| --- | ---: | ---: |
| no_injected_fault | 143 | 63.8% |
| hyperparameter_fault | 10 | 4.5% |
| layer_fault | 70 | 31.2% |
| optimization_fault | 1 | 0.4% |

## Actual: layer_fault (193 examples)

| Predicted | Count | Percent |
| --- | ---: | ---: |
| no_injected_fault | 124 | 64.2% |
| hyperparameter_fault | 14 | 7.3% |
| layer_fault | 50 | 25.9% |
| weight_fault | 5 | 2.6% |

## Actual: loss_fault (306 examples)

| Predicted | Count | Percent |
| --- | ---: | ---: |
| no_injected_fault | 5 | 1.6% |
| hyperparameter_fault | 2 | 0.7% |
| loss_fault | 296 | 96.7% |
| weight_fault | 3 | 1.0% |

## Actual: activation_fault (24 examples)

| Predicted | Count | Percent |
| --- | ---: | ---: |
| no_injected_fault | 1 | 4.2% |
| layer_fault | 9 | 37.5% |
| loss_fault | 8 | 33.3% |
| weight_fault | 2 | 8.3% |
| regularization_fault | 4 | 16.7% |

## Actual: optimization_fault (180 examples)

| Predicted | Count | Percent |
| --- | ---: | ---: |
| no_injected_fault | 153 | 85.0% |
| layer_fault | 14 | 7.8% |
| optimization_fault | 13 | 7.2% |

## Actual: weight_fault (225 examples)

| Predicted | Count | Percent |
| --- | ---: | ---: |
| no_injected_fault | 5 | 2.2% |
| hyperparameter_fault | 3 | 1.3% |
| loss_fault | 7 | 3.1% |
| weight_fault | 210 | 93.3% |

## Actual: regularization_fault (38 examples)

| Predicted | Count | Percent |
| --- | ---: | ---: |
| layer_fault | 3 | 7.9% |
| weight_fault | 32 | 84.2% |
| regularization_fault | 3 | 7.9% |
