# Reference-calibrated hyperparameter specialist

This experiment compared an absolute score with a score adjusted against up to
three additional trusted unchanged same-program reference runs. Candidate
thresholds were chosen on original program-held-out training folds. The
selection rule chose the absolute score, so the extra reference calibration was
not used by the selected candidate.

On previously examined validation it identified 73/224 hyperparameter cases
(32.6% recall), but only 73/268 suggestions were correct (27.2% precision),
including 122 false suggestions on examples with no injected change. These
are binary suggestions, not multiclass accuracy. The model is experimental,
not deployed, and the validation is not an independent final test. Detailed
counts and the selection rationale are in [report.json](report.json).
