# Independent-source pairs and missing-telemetry training

This GPU experiment compared a full-signal binary specialist with a candidate
trained on the same data plus 452 matched BUTTER learning-rate-change pairs.
The candidate also randomly masked internal telemetry while fitting, so it
could not always rely on fields absent from the BUTTER source. No setting
values or mutation descriptions were model inputs. BUTTER pairs describe
changed rates, not confirmed faults, and reuse runs and references.

Three original-program-grouped folds on pooled previously examined development
data selected the augmented candidate at threshold 0.9. Its selected grouped
development metrics were 26.2% recall, 67.6% precision and 0.378 F1. The best
control F1 was 0.319. No candidate met both 50% recall and 50% precision.

On the previously opened historical test, the selected candidate made 73
hyperparameter suggestions, of which 58 were correct: 79.5% precision and
18.1% recall (58/321 cases). It made 15 false suggestions. All 58 correctly
identified cases came from one source program; four other source programs with
hyperparameter cases had none identified. These examples include cases the
app's current measurement requirements would exclude. This is not an
independent test and is not multiclass accuracy.

The candidate is saved separately and was not deployed: the requested 50%
recall and reliable cross-program behavior were not established. The CPU/GPU
reload probability difference was at most 0.00000096. The [report](report.json)
contains the threshold search and category and program counts.

### What happens if the app calls this specialist when it is uncertain?

On the previously examined historical split, the paired app model answered
263 of the 1,709 eligible cases. Of those answers, 261 were correct. We matched the saved
specialist decisions to those same cases by example ID, verifying source
program and expected label. We kept the specialist's saved threshold of 0.9
and used its suggestions only when the app abstained. This added 14 answers,
all incorrect (nine in program 73146829 and five in 67155624). Combined
precision fell from 261/263 to 261/277. This retrospective comparison uses the
eligibility rules in the original frozen evaluation. The candidate remains
experimental.
