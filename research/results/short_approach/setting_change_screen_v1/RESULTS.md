# Controlled setting-change screening

This separate GPU experiment classifies **unchanged settings**, **learning-rate
changes**, and **other configuration changes** in the controlled PyTorch
collection. These are labels for changes made by the generator; they do not
establish a training fault or its cause. We compared using the logged learning
rate against excluding it, and chose the checkpoint on dataset-grouped training
folds. The chosen 400-tree model used logged learning rate. The other variants
and folds are recorded in [report.json](report.json).

On the previously used Seeds development dataset, the selected model achieved
34/36 accuracy (94.4%) and 0.876 macro F1:

| Actual setting | Correct | Total | Correct rate |
| --- | ---: | ---: | ---: |
| Unchanged | 2 | 4 | 50% |
| Learning rate changed | 8 | 8 | 100% |
| Other setting changed | 24 | 24 | 100% |

Two unchanged runs were called other changes. The datasets share the same
generator, model families and logging conventions, and the set is small.
When the learning rate is logged, its change directly exposes the corresponding
label, so these figures must not be reported as fault-detection accuracy or
assumed to transfer to different instrumentation. The model's predictions
matched after reload. It is not deployed and no held-out test was opened.
