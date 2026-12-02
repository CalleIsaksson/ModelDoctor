# Model advantage: validation only

| Measure | Candidate | CPU reference |
| --- | ---: | ---: |
| accuracy | 0.2693 | 0.3432 |
| macro_f1 | 0.1823 | 0.2638 |
| balanced_accuracy | 0.2767 | 0.3894 |
| parsed_rate | 1.0000 | 1.0000 |
| baseline_flag_rate | 0.9780 | 0.9906 |
| mutation_miss_rate | 0.0429 | 0.0059 |

Advantage under the recorded comparison criteria: **False**.
Criteria: higher macro F1, all responses parsed, no higher baseline flag rate than the CPU reference.

Baseline flag rate refers to no-injected-fault source programs, not verified healthy production training. Independent real-user evaluation and workflow benefit remain required.

This is a validation comparison, not commercial certification. The final test remains untouched.
