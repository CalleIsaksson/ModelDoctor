# Seven-category experiment: validation response frequencies

Previously inspected validation set; raw forced predictions, not app decisions or an independent test. Activation examples are retained to expose misdiagnosis.

## Actual: no_injected_fault (637 examples)

| Predicted | Count | Percent |
| --- | ---: | ---: |
| no_injected_fault | 482 | 75.7% |
| hyperparameter_fault | 4 | 0.6% |
| layer_fault | 150 | 23.5% |
| weight_fault | 1 | 0.2% |

## Actual: hyperparameter_fault (224 examples)

| Predicted | Count | Percent |
| --- | ---: | ---: |
| no_injected_fault | 144 | 64.3% |
| hyperparameter_fault | 7 | 3.1% |
| layer_fault | 73 | 32.6% |

## Actual: layer_fault (193 examples)

| Predicted | Count | Percent |
| --- | ---: | ---: |
| no_injected_fault | 142 | 73.6% |
| hyperparameter_fault | 3 | 1.6% |
| layer_fault | 43 | 22.3% |
| weight_fault | 5 | 2.6% |

## Actual: loss_fault (306 examples)

| Predicted | Count | Percent |
| --- | ---: | ---: |
| no_injected_fault | 35 | 11.4% |
| loss_fault | 266 | 86.9% |
| optimization_fault | 4 | 1.3% |
| weight_fault | 1 | 0.3% |

## Actual: activation_fault (24 examples)

| Predicted | Count | Percent |
| --- | ---: | ---: |
| no_injected_fault | 1 | 4.2% |
| layer_fault | 9 | 37.5% |
| loss_fault | 13 | 54.2% |
| weight_fault | 1 | 4.2% |

## Actual: optimization_fault (180 examples)

| Predicted | Count | Percent |
| --- | ---: | ---: |
| no_injected_fault | 134 | 74.4% |
| layer_fault | 29 | 16.1% |
| optimization_fault | 17 | 9.4% |

## Actual: weight_fault (225 examples)

| Predicted | Count | Percent |
| --- | ---: | ---: |
| no_injected_fault | 1 | 0.4% |
| hyperparameter_fault | 2 | 0.9% |
| layer_fault | 2 | 0.9% |
| optimization_fault | 2 | 0.9% |
| weight_fault | 217 | 96.4% |
| regularization_fault | 1 | 0.4% |

## Actual: regularization_fault (38 examples)

| Predicted | Count | Percent |
| --- | ---: | ---: |
| hyperparameter_fault | 1 | 2.6% |
| layer_fault | 9 | 23.7% |
| weight_fault | 26 | 68.4% |
| regularization_fault | 2 | 5.3% |
