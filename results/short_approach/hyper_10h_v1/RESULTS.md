# Ten-hour hyperparameter specialist: validation results

The development validation was examined in earlier work; this is not an independent test. The specialist only suggests hyperparameters or abstains; an abstention is not a diagnosis.

| Actual category | Examples | Hyperparameter suggestion | Abstained |
| --- | ---: | ---: | ---: |
| no_injected_fault | 637 | 104 | 533 |
| hyperparameter_fault | 224 | 49 | 175 |
| layer_fault | 193 | 29 | 164 |
| loss_fault | 306 | 4 | 302 |
| activation_fault | 24 | 0 | 24 |
| optimization_fault | 180 | 43 | 137 |
| weight_fault | 225 | 1 | 224 |
| regularization_fault | 38 | 1 | 37 |

Hyperparameter recall: 49/224 (21.9%). Precision: 49/231 (21.2%). F1: 0.215.

The 2,775 training trials repeatedly used the same training folds, so training-fold selection can overfit. These are not the multiclass model’s overall accuracy or macro F1. The specialist was not deployed.
