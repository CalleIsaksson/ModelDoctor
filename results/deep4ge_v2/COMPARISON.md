# Second Llama experiment: validation comparison

| Model | Accuracy | Macro F1 | Balanced accuracy |
| --- | ---: | ---: | ---: |
| First Llama run | 26.93% | 0.1823 | 27.67% |
| Second Llama run | 37.44% | 0.3372 | 35.06% |
| CPU Random Forest | 34.32% | 0.2638 | 38.94% |

Macro F1 change from the first run: +0.1549.
Advantage over CPU reference under the existing criteria: True.

| Category | First-run recall | Second-run recall |
| --- | ---: | ---: |
| no_injected_fault | 2.20% | 35.64% |
| hyperparameter_fault | 0.00% | 33.48% |
| layer_fault | 2.07% | 0.52% |
| loss_fault | 81.05% | 42.81% |
| activation_fault | 0.00% | 0.00% |
| optimization_fault | 25.00% | 55.00% |
| weight_fault | 74.22% | 57.78% |
| regularization_fault | 36.84% | 55.26% |

Exploratory validation selection; final test remains unscored. Changes were bundled, not an ablation.
