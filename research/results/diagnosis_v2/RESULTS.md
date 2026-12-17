# Paired training diagnosis

We trained an ExtraTrees classifier on 1,356 measured pairs from 11 program families and calibrated its alert thresholds on 360 pairs from five separate development programs. We also continued the paired Llama 3.2 1B LoRA adapter for 48 optimizer steps with 288 program- and class-balanced training examples. Both candidates were frozen before the held-out runs were collected.

The test contains 288 pairs from three additional PyTorch training programs. Each program ran a residual and a convolutional network with four seeds. We measured the same runs with the accepted policy and the previous policies. [UCI HTRU2](https://archive.ics.uci.edu/dataset/372/htru2) · [UCI Raisin](https://archive.ics.uci.edu/dataset/850/raisin%2Bdataset) · [UCI Steel Plates Faults](https://archive.ics.uci.edu/dataset/198/steel%2Bplates%2Bfaults)

| Policy | Accuracy | Macro-F1 | Alert precision | False alerts on 196 controls |
|---|---:|---:|---:|---:|
| Previous CPU policy | 87.8% | 0.751 | 79/103 | 22 |
| Previous hybrid policy | 86.5% | 0.636 | 74/100 | 21 |
| Instrumented policy | **95.8%** | **0.859** | **81/83** | **1** |

| Diagnosis | Held-out cases | Correct alerts | Previous CPU F1 | Instrumented F1 |
|---|---:|---:|---:|---:|
| Layer | 9 | 4 | 0.286 | 0.615 |
| Regularization | 11 | 5 | 0.348 | 0.588 |
| Loss | 24 | 24 | 0.958 | 0.980 |
| Optimization | 24 | 24 | 1.000 | 1.000 |
| Weight initialization | 24 | 24 | 1.000 | 1.000 |
| No alert on controls | 196 | 195 kept quiet | 0.913 | 0.973 |

Accuracy and macro-F1 score abstentions as the no-alert class. On a labelled fault, an abstention counts as a miss. Alert precision is the fraction of issued diagnoses that matched the fault label. The data are real and the faults are controlled interventions. Controls include healthy reruns and architecture or regularization interventions that reduced balanced accuracy by less than five points on a separate assessment partition. Layer and regularization detection still miss roughly half their small samples. Hyperparameter diagnosis has a separate CatBoost route and is outside this benchmark. [CatBoost evaluation](../hybrid_v2/RESULTS.md)

The instrumented policy preserves confident optimizer-step and gradient-reset diagnoses. It otherwise classifies eligible pairs with ExtraTrees and abstains when its score misses the development threshold. The testbench supplied the SDK optimizer probe to both runs. The model also accepts optional model summaries. In the hybrid, the new policy is used on eligible pairs without recorded settings. The existing Llama and CatBoost paths cover the other hybrid inputs.

The continued Llama adapter improved from 21.9% to 35.1% accuracy and from 0.222 to 0.406 macro-F1 on the same held-out pairs when required to choose one of six labels. The standalone adapter remains experimental.

We replayed four held-out pairs through the saved-run API in both CPU and hybrid modes. Three produced the expected layer, regularization and loss diagnoses and the fourth produced no alert. In a separate regression check, the hybrid also diagnosed all nine fault runs from the earlier incident audit and left all nine repaired controls without alerts. [Incident audit](../gradient_reset_v1/RESULTS.md)

## Which measurements mattered

We replayed the same 288 frozen pairs after removing selected measurements from both runs. The audit verified the model checksums and reproduced every original diagnosis before comparing the reduced inputs.

| CPU input | Accuracy | Macro-F1 | False alerts | Regularization detected |
|---|---:|---:|---:|---:|
| Optimizer steps and model summaries | 95.8% | 0.859 | 1 | 5/11 |
| Optimizer steps with model summaries omitted | 95.5% | 0.844 | 1 | 4/11 |
| Original training telemetry without optimizer steps | 87.8% | 0.751 | 22 | 4/11 |

Record optimizer steps in both runs to use the instrumented model. All three rows retain the original training curves and internal signals. Removing the optional model summary changed one diagnosis. Removing optimizer steps switched the CPU path to its existing fallback and changed 28 diagnoses. These results apply to the same three controlled benchmarks and the CPU fallback. [Audit metrics](instrumentation_audit.json) · [SDK logging instructions](../../../web/README.md#measure-optimizer-steps-in-pytorch)

## Reproduce the benchmark

Use the analysis environment from the project root. Put the UCI test archives in `runs/` with the names shown in the collector. Save UCI's `seeds_dataset.txt` as `data/uci_expanded_inputs_v1/seeds.txt`. [Collector and archive URLs](../../experiments/collect_diagnosis_v2.py) · [UCI Seeds](https://archive.ics.uci.edu/dataset/236/seeds)

```powershell
python -m research.experiments.collect_diagnosis_v2 development
python -m research.experiments.train_diagnosis_v2 fit
python -m research.experiments.train_diagnosis_v2 freeze
python -m research.experiments.collect_diagnosis_v2 heldout
python -m research.experiments.train_diagnosis_v2 heldout
```

For the full GPU comparison, run `python -m research.experiments.finetune_diagnosis_v2` before freezing, add `--llama` to the freeze command and add `--hybrid --llama` to the final score command. Use the existing local hybrid and Llama weights. The new LoRA weights are saved locally under `runs/diagnosis_v2/llama_adapter`. [Freeze manifest](freeze.json) · [LoRA training results](llama_training.json) · [Held-out predictions](heldout_scores.json)

To replay the instrumentation audit with the same held-out measurements, run `python -m research.experiments.audit_diagnosis_instrumentation`.
