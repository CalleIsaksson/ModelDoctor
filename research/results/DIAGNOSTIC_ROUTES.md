# Diagnostic routes and their limits

These are frozen evaluations on different sets of run pairs. A suggestion carries a diagnosis and a check the user can perform. Coverage is the share of pairs with a suggestion. The denominators in the diagnosis columns are the labelled faults of that type. The control column counts alerts on labelled controls. An abstention on a fault is a miss. A dash means the evaluation had no pairs of that type.

| Route and test set | Suggestions / pairs | False alerts / controls | Optimization | Initialization | Loss | Layers | Regularization | Hyperparameters |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Browser CPU telemetry](cpu_telemetry_v1/heldout.json) | 58/108 | 1/12 | 12/24 | 12/12 | 12/12 | 5/24 | 14/24 | — |
| [Python instrumented model with the capacity specialist](diagnosis_v3/heldout_scores.json) | 98/420 | 1/260 | 30/30 | 30/30 | 26/30 | 11/44 | 0/26 | — |
| [Optimizer-step probe alone](step_probe_v1/reserved_scores.json) | 60/120 | 0/24 | 36/36 | 24/24 | 0/12 | 0/12 | 0/12 | — |
| [Gradient-reset specialist alone](gradient_reset_v1/evaluation.json) | 18/36 | 0/18 | 18/18 | — | — | — | — | — |
| [Experimental layer and regularization route alone](network_v2/reserved_scores.json) | 11/192 | 5/133 | 0/16 | 0/16 | 0/16 | 4/5 | 2/6 | — |
| [CatBoost with one recorded hyperparameter change](hybrid_v2/reserved_programs.json) | 23/72 | 5/54 | — | — | — | — | — | 18/18 |
| [Frozen Llama comparison head with a recorded change](hybrid_v2/reserved_programs.json) | 72/84 | 0/12 | 12/12 | 12/12 | 12/12 | 24/24 | 12/12 | — |

The instrumented v3 test covered 420 pairs across three held-out programs. Accuracy was **84.8%**, macro-F1 was **0.702**, and **97 of 160** labelled faults were correctly diagnosed. Its 260 controls contribute to overall accuracy. The earlier **95.8%** estimate came from [288 pairs on a different controlled test](diagnosis_v2/RESULTS.md). The browser ships the smaller CPU classifier, so its evaluation is the browser row.

The CatBoost test used labelled reversals. It counts a changed hyperparameter as harmful when balanced accuracy dropped by at least five points on separate assessment data and restoring the original setting recovered performance. The Llama comparison head saw the changed field directly. Its reported 84/84 assignments include 12 controls classified as no injected fault. Routes are evaluated on controlled interventions, so the numbers cannot estimate how often a new user's logs will get a useful diagnosis.

## What Llama adds on the same inputs

The rule reads the exact configuration edits used to create the 84 saved Llama comparisons. It maps an isolated change in width, loss, optimizer updates, initialization or dropout to the corresponding category. Both the rule and Llama assigned **84/84** categories correctly, with **0/12** control alerts each. This measures recognition of a recorded change. Fault attribution requires evidence that the change harmed training. Reproduce the comparison with `python -m research.experiments.compare_configuration_rule`.

On the separate gradient-reset holdout, both the measured classifier and the frozen threshold rule found **18/18** faults with **0/18** control alerts. The continued Llama adapter found **16/18** faults and alerted on **8/18** controls in forced-choice mode. Llama remains a frozen, opt-in research path until a matched evaluation shows a useful gain over these checks. [Gradient-reset comparison](gradient_reset_v1/RESULTS.md)

## Independently reported PyTorch incidents

We reproduced three newly reviewed public PyTorch reports through the installed SDK, the HTTP ingestion endpoint and the default CPU paired API. Each report used its own reduced training program with generated inputs, three seeds, four epochs and a repaired reference. Each control compared two repaired runs with different minibatch orders. No thresholds were changed after running the audit.

| Report | Reduced reproduction | Correct suggestions | False alerts |
|---|---|---:|---:|
| [Detached ranking scores](https://discuss.pytorch.org/t/optimizer-step-doesnt-work/191373) | Compare two cosine scores with margin ranking loss. Detach the scores before backpropagation. The reduced program uses a GRU encoder. | 3/3 | 0/3 |
| [Optimizer pointing to replaced weights](https://discuss.pytorch.org/t/optimizer-step-not-working-though-grads-exist-after-requires-grad-switch/64226) | Replace a dense classifier after creating its optimizer. Recreate the optimizer for the repaired run. | 3/3 | 0/3 |
| [Gradients cleared immediately before the optimizer step](https://discuss.pytorch.org/t/unable-to-train-cnn-model-on-cifar-10/203187) | Move the extra gradient clearing call between backpropagation and the update in a small CNN. | 3/3 | 0/3 |

All nine fault runs returned an optimization suggestion from the optimizer-step probe. It shows the update measurements and proposes inspecting the relevant part of the training loop. It does not identify the exact line of code. All nine controls abstained. This tests one diagnosis category across three independent reports. The audit uses reduced reproductions instead of the reporters' original models, datasets and telemetry.

With the SDK installed (`python -m pip install -e sdk`) and a CPU build of PyTorch, run `python -m research.experiments.audit_external_sdk` from the repository root.
