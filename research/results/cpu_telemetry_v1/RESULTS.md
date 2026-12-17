# Portable CPU telemetry model

The model compares two training logs using measured values and their relative differences. The supervised linear head was trained on 270 matched pairs from Banknote, Ionosphere and Spambase, with 66 masked copies. Its 0.45 suggestion threshold was selected on Seeds and Glass and frozen before opening the two holdout datasets. On development, 62 of 65 suggestions matched the recorded labels. [Development scores](development.json) · [Freeze](freeze.json)

The test covers 108 measured cases from four programs. Residual and convolutional networks were trained on each of Landsat Satellite and Rice. The benchmark includes controlled layer-width, loss, optimizer, initialisation and dropout changes, plus same-configuration repeats. Each model saw the same pair of logs. Sources are attributed alongside the measured demo. [Dataset attribution](../../../data/cpu_telemetry_holdout_v1/README.md)

| Model | Correct suggestions | Precision | Coverage |
| --- | ---: | ---: | ---: |
| Previous CPU model | 12 of 16 | 75.0% | 14.8% |
| New CPU telemetry model | 55 of 58 | 94.8% | 53.7% |

The new model got 74 of 108 cases right when forced to select one of six categories, with macro F1 of 0.721. It abstained on 11 of the 12 same-configuration repeats. Of the 58 accepted suggestions, 12 of 12 optimizer suggestions matched the recorded change. Five of seven layer suggestions matched it. The benchmark measures identification of controlled changes. Reliability on original incident logs remains unverified. [Per-program metrics and predictions](heldout.json)

The distributed CPU model is about 74 kB and runs with NumPy. The demo reuses the saved-run API and reports `loss_fault` on a measured pair selected from the holdout. The fine-tuned Llama and CatBoost hybrid has its own evaluation. [Hybrid report](../paired_evidence_v1/RESULTS.md)
