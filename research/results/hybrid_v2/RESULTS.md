# ModelDoctor hybrid evaluation

The experiment fitted a six-category head on top of the existing fine-tuned Llama adapter. It saw which recorded settings changed between two runs. CatBoost saw a single recorded hyperparameter change and measurements from the training logs. Activation was outside the evaluation and is never a hybrid output.

Training used Banknote, Ionosphere and Spambase. Seeds was used for development. The saved models and thresholds were frozen before any runs were generated from the reserved Wireless Indoor Localization and red Wine Quality datasets. Each reserved dataset supplied a dense and a recurrent program. All used the same training harness and a fixed set of interventions.

| Evaluation on the reserved programs | Results |
| --- | ---: |
| Correct hybrid suggestions | 102 of 107 (95.3%) |
| Runs with a suggestion | 107 of 156 (68.6%) |
| Runs with a correct suggestion | 102 of 156 (65.4%) |
| Llama, assigned categories with recorded settings | 84 of 84 correct |
| Original Llama with a single log on those same cases | 20 of 84 correct |
| CatBoost suggestions | 18 correct, 5 false positives |
| Harmful hyperparameter changes found | 18 of 18 |

The Llama cases identify the category of a known configuration change. The comparison head sees the changed fields directly, which makes this a test of interpreting recorded evidence. The result does not measure diagnosis of hidden causes. The original Llama was given less information, so the comparison does not isolate the effect of training the new head.

For hyperparameters, a change counted as harmful if balanced accuracy fell by at least five percentage points on separate assessment data and a matched rerun restored that performance. The assessment scores were used for labels only. In one Wi-Fi case, reducing the learning rate lowered balanced accuracy from 96.9% to 46.5%. Restoring the original rate returned it to 96.9%. CatBoost flagged the case.

The telemetry-only CatBoost made 44 suggestions on the older Deep4ge development set. Only 15 were correct, so this route is disabled. When settings are missing, the original Llama can suggest a weight issue or abstain. On the older development set this limited mode answered 197 of 1,803 cases and got 179 correct. The hybrid also abstains if several of its known settings differ at once.

See [predictions and per-program results](reserved_programs.json), the [freeze manifest](freeze.json), and [dataset attribution](../../../data/reversal_inputs_v1/README.md). The exact evaluated source files are in `source_snapshot/`. The app adds the abstention rule for multiple setting changes outside the tested matched-intervention protocol.
