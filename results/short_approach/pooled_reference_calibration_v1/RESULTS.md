# Pooled specialist: extra-reference calibration

This experiment tested whether scoring an investigated run relative to up to
three additional distinct, trusted same-program baseline runs improves the
fixed three-model specialist. The benchmark's known unchanged examples simulate
the user's trusted references; target labels are not used as prediction inputs.

On five program-held-out pooled-development folds, the best relative-score
candidate reached 43.95% recall, 43.65% precision and 0.438 F1. The existing
absolute-score candidate reached 54.02% recall, 39.64% precision and 0.457 F1.
The predeclared selection rule therefore retained the absolute score; it did not
choose extra-reference calibration. On the reused historical test the selected
candidate was identical to the previous ensemble: 177/321 (55.1%) recall,
177/557 (31.8%) precision and 380 false suggestions.

This is exploratory: pooled development and the historical test were inspected
in earlier model design, and the test is not an independent final evaluation.
No model was deployed. The relative method would require several genuinely
trusted same-program reference runs, which the current app does not request.
See [report.json](report.json) for the threshold search and per-program counts.
