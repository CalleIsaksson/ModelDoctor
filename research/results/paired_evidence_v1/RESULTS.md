# ModelDoctor paired telemetry experiment

This experiment resumes the ModelDoctor Llama adapter and optimizer from `llama_replay_matched_v1`. Paired inputs give Llama measured target and reference values alongside their relative differences. They include curve summaries, gradient statistics and how often the weight summaries stayed fixed. The model sees only the observations needed for comparison.

Each optimizer step uses one example per active category. Four are drawn from matched measurements and two from the existing single-run data. One example of each input type has its internal signals masked. The 270 matched pairs cover Banknote, Ionosphere and Spambase. Seeds and Glass supply development runs. The models, evidence representation, and thresholds are locked before collecting reserved runs.

The recorded labels identify controlled interventions. Some interventions leave performance similar to the reference. The evaluation includes examples where the change reduces balanced accuracy by at least five percentage points on a separate assessment partition.

## Continued fine-tuning

The saved Llama ran for 120 additional optimizer steps. On the existing 120-case development dashboard, full-telemetry accuracy rose from 59 of 120 (49.2%) to 64 of 120 (53.3%). Single-run curves alone fell from 56 of 120 (46.7%) to 50 of 120 (41.7%). [Dashboard metrics and checkpoint checksum](../llama_paired_evidence_v1/comparison.json)

On 140 distinct pairs from the Seeds and Glass development programs, the preceding checkpoint and the new adapter received identical measured differences. Accuracy increased from 15 of 140 (10.7%) to 21 of 140 (15.0%). The previous raw paired-curve representation reached 42 of 140 (30.0%). The new adapter guessed loss on 117 of the 140 runs. [Paired development scores](../llama_paired_evidence_v1/paired_evidence_development.json)

A supervised classification head fitted on Llama representations reached 33 of 140 (23.6%). The selected head used those representations and the measured differences as numeric features. It reached 83 of 140 (59.3%) and made 64 correct suggestions from 70 accepted predictions at its general confidence threshold. The head used the continued adapter and all 270 measured training pairs, plus 66 copies with internal signals masked. [Head selection and predictions](../llama_paired_evidence_v1/readout_development.json)

## Reserved programs

The final evaluation uses residual and convolutional programs on two separately sourced UCI datasets. The training and development programs use dense and recurrent architectures. Faults include narrower and wider layers, an alternative loss, skipped and intermittent optimizer updates, zero initialization, and two levels of increased dropout. The comparison also includes repeated runs with the original settings. [UCI Vehicle Silhouettes](https://doi.org/10.24432/C5HG6N) · [UCI Image Segmentation](https://doi.org/10.24432/C5P01G)

| Model and input | Six-way accuracy | Macro F1 |
| --- | ---: | ---: |
| Earlier Llama checkpoint, paired curves | 50/144 (34.7%) | 0.256 |
| Prior matched checkpoint, paired curves | 46/144 (31.9%) | 0.232 |
| Prior matched checkpoint, measured differences | 17/144 (11.8%) | 0.061 |
| Continued Llama, measured differences | 18/144 (12.5%) | 0.066 |
| Continued Llama with selected classification head | 96/144 (66.7%) | 0.707 |

The selected head correctly labeled 65 of 87 (74.7%) interventions that reduced balanced accuracy by at least five points. Overall it got 23 of 32 layer cases, 16 of 32 optimization cases, 18 of 32 regularization cases, all 16 loss cases, all 16 zero-initialization cases, and 7 of 16 unchanged repeats. Its general threshold yielded 73 correct suggestions out of 82 (89.0% precision at 56.9% coverage). The app uses the frozen category thresholds, which gave 40 correct suggestions out of 41 (97.6% precision at 28.5% coverage). Those thresholds cover loss, optimization, and regularization. [Frozen policy and model hashes](freeze.json) · [Reserved predictions and metrics](reserved_evaluation.json)

An exploratory linear head trained on the same numeric measurements reached 87 of 140 (62.1%) on development and 94 of 144 (65.3%) on the reserved cases. It got 66 of 67 suggestions correct under its general development threshold. The reserved score for this control was measured after the primary evaluation. The numerical evidence accounted for most of the gain in this experiment.

## Documented optimizer failure

An independent replay followed a published PyTorch report where the training loop referenced the backward method without calling it. The repair invokes the method. Each before-and-after pair uses the same polynomial task, inputs, linear layer, optimizer, loss, and training schedule. The replay adds a validation grid and measured weight and gradient signals. [Original report and confirmed repair](https://discuss.pytorch.org/t/parametres-not-updating-after-optimizer-step/152630)

| Seed | Validation MSE before repair | Validation MSE after repair |
| --- | ---: | ---: |
| 7 | 5.15775 | 0.000912682 |
| 42 | 12.4278 | 0.000477142 |
| 113 | 1.67009 | 0.0000630001 |

All three broken runs logged zero parameter updates. The selected head ranked optimization first on one seed and weight initialization first on the other two. This is one incident measured at three seeds. [Measured replay](../real_missing_backward_v1/replay.json) · [Model predictions](../real_missing_backward_v1/llama_paired_evidence_v1_predictions.json)

On the Kerasma replay, the selected head ranked layers first for seed 113 and regularization for the other two seeds. Seed 113 was the only replay where the later layer widths improved the measured result. The app’s telemetry fallback has thresholds for three categories and does not issue layer suggestions. [Replay measurements](../real_kerasma_v1/replay.json) · [New classification head predictions](../real_kerasma_v1/llama_paired_evidence_v1_evidence_readout_predictions.json)

## Local app

The optional telemetry route runs for comparable saved logs with internal signals and equal epoch counts when both runs lack recorded settings and the existing hybrid abstains. CatBoost handles recorded hyperparameter changes. The app uses the locked category thresholds and returns its usual uncertain result when the threshold is unmet.

```powershell
python web_server.py --hybrid-model-dir models/modeldoctor_hybrid_v2 --hybrid-telemetry-freeze research/results/paired_evidence_v1/freeze.json
```

The saved-run API returned `loss_fault` through the new route on a measured benchmark pair. The check used the HTTP handler with an in-memory connection and loaded both actual models. With the new route enabled, the configured learning-rate replay returned `hyperparameter_fault` from CatBoost. All 25 direct classifier, service, and hybrid unit tests passed.
