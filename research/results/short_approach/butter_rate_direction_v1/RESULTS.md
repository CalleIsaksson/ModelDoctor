# Exploratory learning-rate direction experiment

The independent BUTTER collection contains aggregate median loss curves for
matched network sizes at different learning rates. We trained a separate GPU
model using only the first 50 training-loss values of each paired curve. Its
task was to say whether the target's learning rate was higher or lower than
the reference rate; neither rate nor task identity was a model feature.

Two tasks supplied 480 ordered training comparisons. On a third, preselected
development task, the model got 196 of 240 ordered comparisons right (81.7%).
A simple rule based on which curve had lower final training loss got 178/240
(74.2%). The 240 ordered comparisons are two directions of 120 underlying
pairs, with shared experiment curves, and are not 240 independent incidents.
The training and development tasks use the same BUTTER source, architecture
family and logging method. This result is not diagnostic accuracy.

In a subsequent exploratory transfer to previously used controlled PyTorch
runs with a known high learning-rate change, the frozen model got 14/16 ordered
comparisons right in the training collection and 8/8 in the development
collection. These are two directions of 8 and 4 underlying pairs, respectively.
This is a small, previously examined controlled dataset, and the comparison
contains no same-rate cases. It does not establish how often the model would
wrongly indicate a change, whether the changed rate was harmful, or whether it
can identify other hyperparameter problems.

The saved model reproduced its scores after reload. It is isolated from the
app because its direction task and evidence do not establish fault detection.
The original fault benchmark and reserved BUTTER datasets were not opened in
this experiment. See [report.json](report.json) and
[pytorch_transfer.json](pytorch_transfer.json) for counts and provenance.
