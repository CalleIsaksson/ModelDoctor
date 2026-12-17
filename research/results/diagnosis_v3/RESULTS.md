# Diagnosing measured changes in model capacity

We trained two classifiers to assess the impact of recorded model changes when the previous model was uncertain. Training used 1,860 measured pairs, including 504 newly collected pairs with changes at different severities. We calibrated the alert thresholds on 420 pairs from five separate development programs. We required at least 90% precision for additional development alerts and correct alerts from at least two program families.

The final test contained 420 PyTorch run pairs from three additional programs. Each program ran residual and convolutional networks with five seeds. The test used the same saved models and thresholds for every pair. [UCI Blood Transfusion](https://archive.ics.uci.edu/dataset/176/blood%2Btransfusion%2Bservice%2Bcenter) · [UCI Climate Model Simulation Crashes](https://archive.ics.uci.edu/dataset/252/climate%2Bmodel%2Bsimulation%2Bcrashes) · [UCI Occupancy Detection](https://archive.ics.uci.edu/dataset/357/occupancy-detection)

| Metric | Previous instrumented model | With the measured-change specialist |
|---|---:|---:|
| Accuracy | 84.0% | **84.8%** |
| Macro-F1 | 0.686 | **0.702** |
| Correct diagnoses among alerts | 94/95 | **97/98** |
| False alerts on 260 controls | 1 | 1 |
| Layer faults detected | 8/44 | **11/44** |
| Regularization faults detected | 0/26 | 0/26 |

The extra layer diagnoses raised layer F1 from 0.302 to 0.393. The default app uses this specialist when paired model summaries show a capacity change and the instrumented model would otherwise abstain. The regularization candidate produced no additional diagnosis on this cohort and remains experimental.

We replayed all three additional layer diagnoses and one control through the saved-run API in CPU and hybrid modes. Both modes returned the expected diagnoses with their measured evidence and left the control without an alert.

The local Llama adapter received 36 further optimizer steps with replay focused on layer and regularization faults. When required to choose one of six labels on the same final test, its accuracy rose from 37.6% to 41.7% and macro-F1 from 0.376 to 0.499. It detected 10 of 26 regularization faults, up from 6, but issued alerts on 190 of 260 controls in that forced-choice test. This continuation remains experimental.

Accuracy counts an abstention on a labelled fault as a miss, and counts a control with no alert as correct. Layer and regularization labels require a drop of at least five percentage points in balanced accuracy on separate assessment data. The test uses controlled interventions and a small set of program families. The CatBoost route for recorded hyperparameter changes is outside this evaluation.

## Regularization and the validation metric

We replayed all 150 regularization changes, including 26 labelled faults and 124 controls. The audit reproduced the original log hashes and assessment scores. It then replaced only the validation accuracy curve with balanced accuracy, which gives each class equal weight. The classifier, alert threshold, training runs and assessment labels were fixed.

| Validation curve supplied to the specialist | Faults with a five-point gap over the last three measurements | Correct alerts | False alerts |
|---|---:|---:|---:|
| Ordinary accuracy | 7/26 | 0/26 | 0/124 |
| Balanced accuracy | 20/26 | 12/26 | 0/124 |

All 12 extra alerts came from the Climate program, which contributed 23 of the 26 faults. Six flagged extreme dropout, five flagged extreme weight decay, and one flagged the intermediate dropout setting. The replay shows that the choice of logged validation metric can hide a measurable decline. The result is a follow-up on the original test cohort. A model trained with balanced validation accuracy needs a fresh test on other programs before it is enabled in the app. [Audit results by program](regularization_metric_audit.json)

## Reproduce the benchmark

Use the analysis environment and the data from the earlier benchmark. Save the original headerless Banknote, Ionosphere and Spambase tables under `data/uci_expanded_inputs_v1/` as `banknote.csv`, `ionosphere.csv` and `spambase.csv`. Save the new UCI test archives as `runs/diagnosis_v3_transfusion.zip`, `runs/diagnosis_v3_climate.zip` and `runs/diagnosis_v3_occupancy.zip`. [Training data sources](../../../data/uci_expanded_faults_v1/README.md) · [Collector and archive names](../../experiments/collect_diagnosis_v3.py) · [Earlier benchmark setup](../diagnosis_v2/RESULTS.md#reproduce-the-benchmark)

```powershell
python -m research.experiments.collect_diagnosis_v3 train development
python -m research.experiments.train_diagnosis_v3 fit
python -m research.experiments.train_diagnosis_v3 freeze
python -m research.experiments.collect_diagnosis_v3 heldout
python -m research.experiments.train_diagnosis_v3 heldout
```

For the GPU continuation, run `python -m research.experiments.continue_diagnosis_v3` before freezing and add `--llama` to the freeze command. The new adapter is saved under `runs/diagnosis_v3/llama_adapter`. [Frozen experiment](freeze.json) · [Held-out scores and predictions](heldout_scores.json) · [Llama training log](llama_training.json)

To reproduce the regularization replay, run `python -m research.experiments.audit_regularization_metric` with the original held-out measurements and archives.
