# Diagnosing training failures with optimizer-step measurements

An optimizer step can silently do nothing when `loss.backward()` was skipped. Flat loss curves can look similar when the optimizer call is missing or the model was badly initialized. The PyTorch SDK can measure whether gradients are attached at an expected update, how many sampled parameters changed, and how the weights were initialized. The step model uses those measurements from the run under investigation and a trusted reference. Its two possible suggestions are optimization and weight initialization. Other cases go to the existing CPU or hybrid model.

## Measured benchmark

I fitted the step model on 180 paired training runs across Banknote, Ionosphere and Spambase. I selected a threshold for each diagnosis on 120 pairs from Seeds and Glass and recorded the model, inputs and policy checksums in `freeze.json`. The held-out 120 runs use two new datasets and model families, residual networks and one-dimensional CNNs. Each program contributed cases with omitted backward calls, omitted or intermittent updates, zero or constant initialization, wrong loss, reduced width, and high dropout. Repeated runs and intentionally accumulated gradients were negative controls. [UCI Letter Recognition](https://doi.org/10.24432/C5ZP40) · [UCI MAGIC Gamma Telescope](https://doi.org/10.24432/C52C8B)

| Model | Correct suggestions | Precision | Coverage |
|---|---:|---:|---:|
| Previous CPU telemetry | 55 of 65 | 84.6% | 54.2% |
| Step measurements alone | 60 of 60 | 100% | 50.0% |
| Step measurements plus previous CPU telemetry | 77 of 85 | 90.6% | 70.8% |

The step model caught 36 of 36 optimization faults and 24 of 24 initialization faults. It made zero suggestions on the 24 controls. The combined CPU system inherited five false suggestions on controls from the previous model. It caught 3 of 12 layer faults, 10 of 12 loss faults and 4 of 12 regularization faults. On the 70 injected cases where assessment balanced accuracy fell by at least five percentage points, the combination got 58 of 61 suggestions right. The ten scenarios for each seed and program share a reference. The per-case predictions are in `reserved_scores.json`.

## Reproducing a reported PyTorch failure

Three runs reproduced the polynomial regression bug reported by a PyTorch user. With `loss.backward()` missing, zero of 800 expected steps changed the weights in each run. After the call was restored, all 800 steps changed the weights and validation MSE dropped below 0.001. The previous CPU model picked optimization on one of the three runs and weight initialization on the other two. The step model picked optimization on all three. These are three seeds for one incident, with telemetry measured during reproduction. [Original PyTorch discussion](https://discuss.pytorch.org/t/parametres-not-updating-after-optimizer-step/152630)

## Llama experiments

The complete hybrid on the same 120 reserved pairs improved from 43 correct suggestions out of 50 (86.0% precision at 41.7% coverage) to 71 out of 76 (93.4% precision at 63.3% coverage). The five wrong suggestions included one control. Testing the Llama telemetry fallback on its own gave 33 correct suggestions out of 33 with the frozen classification head. Adding the step measurements to that fallback gave 71 out of 71.

The reserve covers optimization, initialization, layers, loss and regularization. I verified the separate CatBoost route using 72 recorded changes from the earlier hyperparameter benchmark. CatBoost flagged all 18 changes that caused the measured degradation, plus five of the 54 other changes. [Full hybrid and CatBoost checks](complete_hybrid.json) · [Llama fallback comparison](llama_comparison.json)

I also continued the locally saved Llama 3.2 1B adapter for 36 LoRA steps. Its 216 replay inputs included paired runs with and without step measurements as well as examples from the earlier training set. Of these, 77 included the new measurements. I calibrated the policy on the development programs before scoring the reserved programs.

| Direct Llama classifier | Forced accuracy on 120 pairs | Accepted suggestions |
|---|---:|---:|
| Parent adapter, using original telemetry | 18.3% | 0 |
| Continued adapter, using original telemetry | 21.7% | 0 |
| Continued adapter, with step measurements | 16.7% | 0 |

These are results from the direct classifier attached to each adapter. The hybrid telemetry path uses the earlier adapter with the separately fitted and frozen classification head. The experimental candidate and its weights are saved locally. [LoRA training and development scores](llama_training.json) · [Reserved predictions and accuracy](llama_heldout.json)

A follow-up compared two six-way classification heads fitted on the same 180 training pairs. The head using measurements alone reached 72.5% forced accuracy and got 56 of 56 suggestions right. Adding embeddings from the newly continued adapter reached 70.8% forced accuracy and got 54 of 55 suggestions right. This exploratory comparison used the same reserve as the main study. [Head comparison and thresholds](llama_head_trials.json)

## Reproduce the scores

Run the following from the repository root with PyTorch, NumPy and scikit-learn installed. The saved holdout scores and incident report are included for inspection. The evaluation commands write fresh output files, so run in a separate checkout and move the two existing output reports aside before repeating them.

```powershell
python -m research.experiments.fit_step_diagnostics reserved
python -m research.experiments.fit_step_diagnostics incident
```

The GPU experiments use the local Llama and adapters described in the main README. Run `python -m research.experiments.fit_step_diagnostics llama` for the frozen-head comparison and then `python -m research.experiments.compare_step_probe_hybrid` for the complete hybrid. The continuation also uses the prepared local replay dataset in `data/deep4ge_overnight_v1`. Run `python -m research.experiments.continue_step_probe_llama fit` followed by the same module with `reserved` to evaluate that candidate. Run `python -m research.experiments.compare_step_probe_llama_head` to fit and compare the two candidate heads.

The test demonstrates transfer across datasets and architectures for controlled interventions. Production training can freeze layers intentionally, skip mixed-precision updates, or encounter different initialization failures. Compare runs with the same intended update schedule and treat each suggestion as an area to investigate.
