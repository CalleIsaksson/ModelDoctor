# First Llama run: validation error audit

Complete validation predictions; the final test was not read or scored.

| Category | Validation support | Recall | Predicted count | Train programs | Expected repeats, old sampler | New sampler |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| no_injected_fault | 637 | 2.20% | 65 | 38 | 0.42 | 0.70 |
| hyperparameter_fault | 224 | 0.00% | 46 | 20 | 0.64 | 0.87 |
| layer_fault | 193 | 2.07% | 46 | 39 | 1.34 | 1.25 |
| loss_fault | 306 | 81.05% | 641 | 9 | 0.76 | 0.95 |
| activation_fault | 24 | 0.00% | 121 | 1 | 8.57 | 3.18 |
| optimization_fault | 180 | 25.00% | 257 | 10 | 1.42 | 1.29 |
| weight_fault | 225 | 74.22% | 361 | 35 | 0.98 | 1.08 |
| regularization_fault | 38 | 36.84% | 290 | 8 | 7.07 | 2.89 |

Repeats are expected draws per individual training example per epoch, not measured draws.
The new sampler still gives rare classes more weight, with a smaller imbalance in exposure.

Activation faults occur in only one training source program. A different sampler cannot
supply the missing program diversity; independent additional training logs may be necessary.

| Epoch | Training loss | Validation loss |
| --- | ---: | ---: |
| 1 | 0.2064 | 0.4013 |
| 2 | 0.1105 | 0.4723 |
| 3 | 0.0877 | 0.6460 |

Falling training loss alongside rising validation loss suggests overfitting.

## Next experiment

Start from the same base model with the same prompts and program-separated splits.
Use sampling power 0.5 instead of 1, a learning rate of 0.00005 instead of 0.0002,
and at most two epochs. Validate every 250 optimizer steps on the complete validation split.
Stop after two validations without improvement and retain the lowest-loss adapter.
Final evaluation still covers all 1,827 validation examples and compares macro F1,
accuracy, per-category recall and baseline flag rate with the first run and CPU reference.
This bundles several changes; an improvement would not identify which change caused it.
Repeated validation selection limits the evidence; preserve the final test for a later benchmark.

Validation errors and sampling exposure motivate a new exploratory experiment. They do not establish that oversampling caused the errors. Published mutation labels may not be uniquely inferable from logs. No final test data is read by this audit.
