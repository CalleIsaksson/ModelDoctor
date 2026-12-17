# ModelDoctor research notes

## Update history

- **August 2026** · Started with a Llama text-generation baseline for training diagnoses. [Initial baseline commit](https://github.com/CalleIsaksson/ModelDoctor/commit/f92056f)
- **September 2026** · Evaluated ModelDoctor v3 on a separate final benchmark. [V3 results](../research/results/v3/final_metrics.json)
- **October 2026** · Added the labeled Deep4ge training pipeline and the interactive log-comparison app. [Deep4ge and app commit](https://github.com/CalleIsaksson/ModelDoctor/commit/16dc9b2)
- **November 2026** · Benchmarked a reference-based CPU classifier, then fitted a hybrid with fine-tuned Llama for six categories and CatBoost for hyperparameter diagnosis. [CPU benchmark](../research/results/independent_holdout_v1/report.json) · [Hybrid evaluation](../research/results/hybrid_v2/RESULTS.md)
- **December 2026** · Continued fine-tuning, introduced a classification head for paired telemetry, and measured the opt-in app mode on reserved programs and incident replays. [Continued training](../research/results/llama_replay_reference_v1/RESULTS.md) · [Paired telemetry evaluation](../research/results/paired_evidence_v1/RESULTS.md)
- **December 2026** · Shipped a portable telemetry model for the CPU demo and compared its frozen suggestions with the previous CPU model on 108 new cases. [CPU telemetry evaluation](../research/results/cpu_telemetry_v1/RESULTS.md)

## Archived project overview

The overview below preserves earlier methods, measurements and setup instructions. Paths to old checkpoints and source datasets refer to the original experiment workspace. [Current README](../README.md) · [README commit history](https://github.com/CalleIsaksson/ModelDoctor/commits/main/README.md)

# ModelDoctor

ModelDoctor is an experimental tool for investigating neural-network training
problems. It compares a training run with a **known reference run from the same
program** and suggests areas to inspect when the available evidence is strong
enough. A local web app shows the curves, the comparison and the result.

The project explores a practical question: can a small model use training
measurements to help identify injected faults, without a lengthy language-model
training run? The current prototype uses CatBoost, recorded training telemetry,
and a policy that can explicitly say **“uncertain”**.

## Results and scope

| Development-validation measurement | Result |
| --- | ---: |
| Eight-category accuracy | 58.3% |
| Eight-category macro F1 | 0.366 |
| Examples receiving an accepted suggestion | 431 / 1,827 (23.6%) |
| Accepted suggestions matching the published category | 396 / 431 (91.9%) |
| Programs represented in validation | 8 |

These figures require a trusted reference as an extra input. The last percentage
is **precision among accepted suggestions**, not overall accuracy. The app
currently permits loss- and weight-related suggestions. Its allowed categories
were selected after inspecting this reused development-validation set, so the
selective precision is not an independent final estimate. All 24 activation-fault
examples in validation were missed. Predictions also change with the reference
selected.

The [selective-response audit](../research/results/short_approach/selective_validation_audit_v1/SVAR_PER_KATEGORI.md)
shows the saved policy's actual suggestions and abstentions for each expected
category. On this reused validation set it answered 431 of 1,827 cases, with
396 correct answers: 91.9% among the answers, or 21.7% correct out of all cases.
The remaining cases include abstentions; this is not a new independent result.
The proposed evidence and evaluation changes are described in
[DIAGNOSIS_DESIGN.md](DIAGNOSIS_DESIGN.md).
An exploratory short specialist experiment reduced some weight/regularization
confusions by abstaining more, while also removing some correct answers. It used
fold-specific historical policy predictions and reused training programs; it was
not deployed and requires a new independent evaluation.

### Frozen held-out test

The existing application model and its two-category policy were frozen before
opening the held-out Deep4ge test. Among 2,139 examples from nine source programs,
430 did not meet the app's measurement requirements, leaving 1,709 examples from
seven programs. On those eligible examples the raw eight-category classifier
achieved **50.9% accuracy and 0.360 macro F1**. It missed all 142 eligible
activation-mutation examples.

The deployed selective policy produced 263 suggestions, of which 261 matched
the published category: **99.2% precision on accepted suggestions**, covering
15.4% of eligible examples or **12.3% of all test examples**. Suggestions came
from five programs; the loss results came from only one program. These figures
require a user-supplied known reference, cover only loss and weight suggestions,
and are not overall diagnostic accuracy. This is a held-out split of the same
public benchmark, not an evaluation on prospective real-world incidents. Model,
policy, code and test hashes were recorded before scoring in the
[freeze manifest](../research/results/independent_holdout_v1/frozen_manifest.json); full
counts and per-program results are in the [held-out report](../research/results/independent_holdout_v1/report.json).
Do not tune the model on this test and continue to describe it as independent.

An additional nested evaluation derived thresholds separately inside each
training fold, then scored held-out source programs. It accepted 1,470 of 9,920
examples (14.8%) and got 1,282 accepted suggestions correct (87.2%) across 38
programs. A program-level bootstrap gave a 95% interval of 78.8–95.4% for this
selective precision. This evaluates the training-and-threshold procedure with
fold-specific thresholds, not the exact deployed artifact. Earlier design choices
used this same data, so it is still not a fresh independent final evaluation.
Details: [nested evaluation](../research/results/short_approach/nested_triage/report.json).

The labels describe injected mutation categories, not independently verified
root causes or repairs. The app is an experimental investigation aid, and does
not certify a run as fault-free. See the full [results and limitations](../research/results/short_approach/RESULTAT.md).

## Try the app

From the project directory, install the analysis dependencies and CatBoost,
then start the local server:

```powershell
python -m pip install -r requirements-analysis.txt "catboost==1.2.10"
python web_server.py
```

Open **http://127.0.0.1:8000**. The demo and curve inspection work without a
trained model. Model inference additionally requires the local artifacts in
`models/modeldoctor_paired_v2/`; model artifacts are ignored by Git and must be
transferred or reproduced when setting up a new checkout. Inference runs on CPU.

To use the learned comparison:

1. Save two completed runs with the same explicit project, dataset, architecture
   and metric. Each must have at least two measured training and validation
   losses and all 22 internal training signals used by the paired model
   (excluding learning rate); a loss-only CSV is not enough for model inference.
2. In **Körningar**, select the known reference first and the run to investigate
   second. Use **Byt plats på A och B** if necessary.
3. Confirm that A is a trusted reference for the same program and analyze B.
   The model either proposes a supported area or reports uncertainty.

When both saved runs contain explicit configuration fields, the comparison also
lists recognized changed settings such as `output_activation`, `loss`,
`learning_rate` and `dropout`. This is a direct comparison of supplied metadata,
not a learned diagnosis: an intentional change is not proof of a fault, and
missing settings are never treated as changes. Add settings to the optional JSON
configuration when saving a run or through the Python client's `config` field.
For example, a reference with `{"output_activation":"identity"}` and a second
run with `{"output_activation":"sigmoid"}` will display the changed output
activation as user-supplied evidence. The application cannot determine from
that difference alone whether the new activation is wrong.

The application cannot verify that the selected reference is appropriate; this
is supplied by the user, nor can it verify whether each uploaded signal uses
the benchmark's measurement definition. Of the 9,920 paired original training
targets, 9,826 had at least one recorded value for each of these 22 signals;
all their references and all 1,827 development-validation targets and
references did; the [coverage audit](../research/results/short_approach/telemetry_coverage.json)
records the distribution. See the
[data dictionary](../data/deep4ge/source/docs_DATA_DICTIONARY.md) for their intended
definitions. More setup and API details are in [web/README.md](../web/README.md).

The log inspection separately surfaces three consecutive source-provided
`dying_relu` or `gradient_vanish` flags, or three logged zero `adjusted_lr`
values. These are observations with unverified source definitions, not
diagnoses. The guidance asks users to check per-layer measurements or effective
optimizer settings; a zero learning rate can be intentional, and missing values
do not trigger these checks.

## How it works

```mermaid
flowchart LR
    A[Known reference run] --> C[Observed numeric features]
    B[Run to investigate] --> C
    C --> D[Reference differences]
    D --> E[CatBoost classifier]
    E --> F[Selective response policy]
    F --> G[Suggestion or uncertain]
```

Program identifiers, file names and target labels are not classifier features.
For experiments, program identity is used to keep all runs from a source program
in the same split. The benchmark selects known unchanged baseline runs as
references, simulating what the user supplies at inference time. Their original
random seeds are not guaranteed to match the target runs.

The source data consists of prepared [Deep4ge](https://github.com/SigmaJahan/deep4ge)
logs: 10,014 training examples from 41 source programs and 1,827 validation
examples from eight other programs. The selected experiment excludes 94 training
rows without a separate reference and adds 162 measured synthetic trajectories
from one procedural family to the fitting data. Those synthetic examples are
not independent real-world source programs. The frozen held-out test contains
nine additional source programs, of which seven met the app's input requirements.

## Training and experiments

An overnight single-log Llama experiment on 20–21 November 2026 used the
existing Deep4ge/reference data plus 36 controlled UCI digit runs. It stopped
early after about five hours. After a fresh reload, it achieved **37.8% accuracy
and 0.304 macro F1** on the reused development validation; it missed all 24
activation and all 224 hyperparameter examples. It is separate from the paired
app model and was not deployed. The original training-time and reloaded answers
also differed for 21 of 1,827 rows, so the artifact did not pass exact reload
verification. Both scores are development results, not a new independent test.

The saved adapter tensors exactly match the best recorded checkpoint. Two fresh
loads with different random seeds matched each other, and four-step GPU probes
with and without restoring a previous checkpoint also reproduced exactly after
a fresh reload. The cause of the longer run's discrepancy remains unresolved.
The supervisor's completion gate now requires both sample and full-validation
reload checks to match. The [follow-up report](../research/results/short_approach/overnight_followup.md)
records the data audit and a short hyperparameter specialist experiment.

Per-category reports show, for every expected class, the number and percentage
of each answer: [Llama v5 after reload](../research/results/overnight_v5/SVAR_PER_KATEGORI.md)
and [paired app classifier before its abstention policy](../research/results/short_approach/paired_improvements/SVAR_PER_KATEGORI.md).
Both use reused development validation. The app classifier needs a trusted
reference as extra input and its raw guesses are not the same as the app's
selective outputs.

The MIT-licensed Training Failure Atlas contributed a separate candidate of 59
measured learning-rate and reference runs from one MLP on UCI digits. Its 23
dynamic fields do not have confirmed equivalents in the current schema and are
recorded as missing. Ten single-epoch divergences were excluded. In a short,
paired program-held-out hyperparameter experiment, adding this candidate did not
improve the previously selected five-epoch specialist. It is not included in the
app; provenance and results are [documented here](../data/atlas_training_candidate_v1/README.md).

On the development RTX 4060 Ti, the search that selected the app model took
about **106 seconds**; the final fit after model selection took about **4 seconds**.
Hardware, data and settings affect these times. A prior single-log Llama model
reached 37.4% validation accuracy, but it did not have the extra reference input,
so the numbers are not a like-for-like comparison.

Later short experiments tested multiple references, group weighting, relative
features, category specialists and tree depth. The best relative-feature variant
reached 59.3% accuracy and 0.377 macro F1 on reused validation, but its other
results were mixed and it did not replace the app model. More independent data
and useful configuration signals are needed for weak categories. Reports and
reproduction commands are in [RESULTAT.md](../research/results/short_approach/RESULTAT.md).

We also safely parsed explicitly defined layer and compile facts from the
original reference programs, without executing them or supplying program IDs to
the classifier. On grouped training folds the best reference-code variant scored
0.4138 macro F1 versus 0.4384 using trajectories alone; the reused validation
scores were 0.3748 and 0.3660 respectively. Both missed the validation activation
examples. Supplying source code is an additional input, and the mixed evidence
does not justify replacing the model. See the [reference-code report](../research/results/short_approach/reference_code/report.json).

A further local experiment generated 45 measured synthetic trajectories across
three new toy tasks. For training it selects only nine baselines and nine
batch-axis softmax mutations; other activation changes can be valid choices and
are excluded. All 45 trajectories come from one correlated procedural family,
not from independent real-world incidents. Augmentation with one, five or 20
copies produced zero activation recall on held-out original training programs;
the grouped selection retained the original data. The new trajectories have
therefore not been added to the application model. See the
[`augmentation report`](../research/results/short_approach/activation_augmentation/report.json).

### Additional data and a new held-out experiment

We collected measured runs using three-way, dataset-family separation: 36
training trajectories on handwritten digits, 36 development trajectories on
wine measurements, and 72 frozen-test trajectories on iris and breast-cancer
datasets. The input datasets contain real observations, but our model programs
and injected configuration mutations are synthetic. Labels identify a known
change; they do not prove that a change is a real-world bug. All runs share a
generator and telemetry implementation, and examples within a program share
two seeds. We cannot guarantee the underlying public datasets were absent from
every historical source program. See [data and licensing](../data/uci_faults_v1/README.md).

An experimental CatBoost model trained with the extra digit runs scored 64/72
(88.9% accuracy, 0.871 macro F1) on the new held-out runs, compared with 62/72
(86.1%, 0.822 macro F1) for the existing model. Both identified 16/16 injected
activation mutations there. The programs and mutations are closely related, so
these numbers are **not** evidence of comparable accuracy on real incidents or
on the earlier Deep4ge activation cases. On grouped Deep4ge training folds the
new data did not improve activation recall; the experimental model is not in the
app. Models were frozen before the new test was generated. See the
[new holdout report](../research/results/uci_frozen_holdout_v1/SUMMARY.md).

For real-world incidents we also audited the pinned, openly licensed metadata
of [AIFaultBench](https://github.com/mehilshah/AIFaultBench). The metadata audit
did not verify any matched baseline/target training trajectories with this
model's 22 signals and a verified single-mutation label. We have not included
those records in model training. The partial file audit, including
its corrected limitation, is recorded [here](../research/results/short_approach/new_data_search/aifaultbench_audit.json).

A separate small PyTorch network trained on the GPU in short program-held-out
folds. Its best grouped OOF macro F1 was 0.2915 versus the existing tree model's
0.4384, and its Deep4ge validation accuracy was 46.8%; it was not deployed.
The earlier holdout results were already known when this later experiment was
designed, so a new independent evaluation would be required for this network.
See [`torch_paired/report.json`](../research/results/short_approach/torch_paired/report.json).

To reproduce the current search without overwriting existing artifacts:

```powershell
python -m research.experiments.paired_improvement_experiments --output-dir research/results/short_approach/new_run --model-dir models/modeldoctor_paired_new
python -m research.experiments.build_paired_policy --report research/results/short_approach/new_run/report.json --model-dir models/modeldoctor_paired_new
python web_server.py --paired-model-dir models/modeldoctor_paired_new
```

The search requires the prepared local data and a compatible CUDA GPU. It selects
model settings using grouped training folds, then reports development validation.
The separate policy builder applies a post-hoc gate using that validation; its
output should not be described as an independent test result.

### Recent two-stage comparison

A short experiment combined the paired eight-category classifier with a binary
injected-change detector. Its OOF macro-F1 selection retained the eight-category
control (57.3% accuracy, 0.4384 macro F1). A separately examined, post-hoc blend
selected for OOF accuracy reached 59.2% accuracy and 0.4375 macro F1; its layer
recall fell from 16.5% to 10.1% and activation recall remained zero. On reused
development validation that blend obtained **58.8% accuracy and 0.3656 macro F1**,
against 58.3% and 0.3660 for the control; layer recall fell from 19.2% to 17.6%
and activation recall stayed zero. These are exploratory, reused-data results,
not evidence of a robust improvement. The saved components reproduced the
same validation scores after a fresh native reload. They are isolated in
`models/modeldoctor_hierarchical_experimental_v1/` and are not used by the app.
Full [per-category responses](../research/results/short_approach/hierarchical_accuracy_candidate_v1/SVAR_PER_KATEGORI.md)
and the [experiment report](../research/results/short_approach/hierarchical_accuracy_candidate_v1/report.json)
include the model-selection caveat.

A separate one-reference ensemble trained one component with multiple reference
choices and selected its mixture using grouped training folds. In the reused
training-program OOF comparison, its accuracy was 58.5% and macro F1 0.457,
compared with 57.3% and 0.438 for the control. It reached 58.4%
accuracy and 0.371 macro F1 on reused development validation, compared with
58.3% and 0.366 for its control. Activation recall was still zero, hyperparameter
recall was 2.2%, and some other categories declined. Using the app's **unchanged**
selective policy, the ensemble made 418 suggestions, 386 correct; the deployed
model made 431 suggestions, 396 correct on those same 1,827 examples. Its raw
development metric improvement therefore does not establish improved app
behavior. The comparison is exploratory and [documented here](../research/results/short_approach/reference_mixture_policy_v1/report.json).
Both saved ensemble components exactly reproduced their prior validation scores
after a fresh reload; neither was deployed.

Full-signal and curves-only activation and hyperparameter specialists were
tested on original program-held-out training folds. None found an activation
case on the single original held-out activation program at the inspected score
thresholds. The most promising exploratory hyperparameter specialist made no
suggestions on reused Deep4ge validation at its post-hoc chosen threshold.
Neither was deployed; [details and signal audit](../research/results/short_approach/shared_signal_specialists_v1/SUMMARY.md)
explain the data limitations and thresholds.
Additional 50-epoch controlled runs approximated the original TensorFlow logger's
learning-rate decay and tensor-wise gradient summaries while varying hidden
activations. They did not improve activation detection on the held-out original
training program, and the aligned hyperparameter specialist failed to generalize
on reused development validation. The PyTorch logger is not proven equivalent
to the source callback. [Data provenance](../data/telemetry_aligned_50_v1/README.md)
and the investigation report record these limits; the app model remains unchanged.

### Expanded data preparation and GPU training

An isolated training snapshot adds 108 measured controlled runs on Banknote,
Ionosphere and Spambase, with 36 separate Seeds development runs. These are
config-injection labels using shared PyTorch instrumentation, not real incident
diagnoses. On grouped original-training programs, the app-design control achieved
57.3% accuracy and 0.438 macro F1; the best added-data variant achieved 56.6%
and 0.426, with zero activation recall in both. Lower weights for the added
data did not pass the same development gate. Full models were saved and reloaded
exactly, but the current app model was not replaced.

After freezing the two full models and test code, 36 controlled runs were
generated from a reserved Sonar dataset: the control got 33/36 right, the
added-data model 34/36. The test uses a different input dataset but the same
generator and fault definitions; it is small and does not establish real-world
diagnostic accuracy. It has now been opened and must not be called a fresh test
after further tuning. Full [preparation, results and category tables](../research/results/short_approach/expanded_training_v1/RESULTAT.md)
record the limitations and [UCI attribution](../data/uci_expanded_faults_v1/README.md).

VS Code's workspace settings hide generated caches, local dependencies, and
some historical experiment files in the Explorer. They remain on disk to support
reproduction; change `.vscode/settings.json` to make them visible again.

### Seven-category experiment

An experimental GPU-trained classifier excludes activation changes from its
seven output labels. A grouped original-program cross-validation comparison
selected the control over the additional telemetry-aligned examples: the
control achieved 56.9% accuracy on in-scope examples and 38.7% hyperparameter
recall. On previously inspected validation data it achieved 57.3% in-scope
accuracy, but detected only 7 of 224 hyperparameter examples (3.1%). Including
all eight original categories, its accuracy was 56.6%. All 24 activation cases
were forced into other categories. These raw predictions are not app decisions,
and reused validation is not an independent final test. The additional examples
are controlled synthetic measurements, not independent incidents.

The candidate is saved separately and its reloaded probabilities matched
exactly; the existing app model was not replaced. See the [experiment report](../research/results/short_approach/seven_category_v1/report.json)
and [per-category response frequencies](../research/results/short_approach/seven_category_v1/validation_response_frequencies.md).
The untouched original test split was not opened in this experiment. The
candidate still requires a trustworthy same-program reference run.

A subsequent longer GPU experiment trained up to 1,600 trees per fold and
compared normal class balancing with twice the weight on hyperparameter cases.
On grouped training programs, the weighted 400-tree checkpoint increased
hyperparameter recall from 37.8% to 42.4% and was selected by a predeclared
development rule. On reused validation it found 10 of 224 hyperparameter
examples (4.5%), but only 10 of its 105 hyperparameter predictions were
correct (9.5% precision); seven-category accuracy fell to 55.0%. Longer
training did not increase hyperparameter recall in this comparison. The
selected 400-tree prefix was saved, and reload predictions matched exactly.
It was not deployed. These results are exploratory, not an independent final
test, and require a trusted same-program reference. The [full results](../research/results/short_approach/long_hyperparameter_v1/report.json)
and [category response tables](../research/results/short_approach/long_hyperparameter_v1/validation_response_frequencies.md)
include activation cases as misclassifications. No historical test was opened.
The [per-program error audit](../research/results/short_approach/hyperparameter_program_audit_v1/REPORT.md)
shows why the aggregate score hides a generalization failure: the model
recognized 0 of 74 hyperparameter cases in one validation program and made
85 false hyperparameter predictions on a different program. The published
hyperparameter category combines several kinds of changed training setting;
the archived manifest does not retain the individual mutation for these rows.

A new [controlled hyperparameter evidence collection](../data/hyperparameter_evidence_v1/README.md)
records 108 training runs and 36 development runs with explicit changed settings,
effective batch size, optimizer steps and learning-rate schedules. After checks
and GPU training, adding these runs improved hyperparameter recall on the
controlled Seeds development dataset from 4/24 to 17/24, but reduced recall on
the reused original validation from 7/224 to 5/224. The new programs share a
generator and instrumentation; the result does not establish independent
generalization or real fault diagnosis. The grouped original-program selection
chose the control and neither model was deployed. [Results and caveats](../research/results/short_approach/hyperparameter_evidence_v1/RESULTS.md).

An independently produced [BUTTER subset](../data/butter_hyper_v1/README.md)
adds measured learning-rate sweeps. A separate experimental model predicted
which of two different rates was higher from aggregate loss curves: 196/240
ordered comparisons on one held-out BUTTER task versus 178/240 for a simple
loss rule. Those comparisons reuse curves in both orders and share one source.
On a small previously used PyTorch collection, it scored 8/8 ordered development
comparisons. This is a direction-comparison task, not detection of faulty or
unchanged settings, and the model is not deployed. [Details and limitations](../research/results/short_approach/butter_rate_direction_v1/RESULTS.md).

Extended GPU training with the additional controlled examples selected a
400-tree checkpoint after testing up to 1,600 trees in source-program folds. On
reused original validation, seven-category accuracy was 58.57% and macro F1
0.4210; hyperparameter recall was 8/224 (3.6%). Including activation cases,
accuracy was 57.80% and macro F1 0.3649. This did not beat the deployed model's
eight-category validation metrics or fix hyperparameter generalization. The
candidate was saved but not deployed. See [extended results](../research/results/short_approach/extended_evidence_v1/RESULTS.md).

A separate [setting-change screen](../research/results/short_approach/setting_change_screen_v1/RESULTS.md)
compared unchanged, learning-rate and other changes on controlled data. Its
94.4% accuracy and 0.876 macro F1 on 36 reused development examples describe
recognizing the generator's settings, with logged learning rate available; they
are not fault-detection results or a new independent evaluation.

Two further GPU comparisons tested program-balanced training and using only
reference differences. Neither alternative passed the grouped-training
selection gate, which chose the ordinary 400-tree control. On reused original
validation that experimental seven-label model scored 59.12% accuracy and
0.4313 macro F1 within its scope, and detected 13/224 hyperparameter examples
(5.8% recall; 13/48 hyperparameter guesses correct). Including activation,
accuracy was 58.35% and macro F1 0.3736. The candidate was not deployed and
these reused-development figures do not establish independent performance.
Full [results and per-category frequencies](../research/results/short_approach/group_robust_v1/RESULTS.md).

### Ten-hour hyperparameter specialist run

`overnight_hyper_10h.py` runs a separate CUDA binary specialist search for up
to ten hours. It distinguishes hyperparameter suggestions from abstentions and
uses program-held-out training folds to select candidates and thresholds. Its
goal is at least 50% recall with at least 50% precision on those training folds;
the fallback selects the best F1 when no candidate reaches both. Repeated
searches can overfit these previously explored folds, so these figures do not
guarantee performance on unseen programs. Controlled examples are changed
settings, not verified real defects.

The process updates `research/results/short_approach/hyper_10h_v1/status.json`, appends
`trials.jsonl`, and saves the best completed model under
`models/modeldoctor_hyper_10h_v1/candidate.pt`. Console output is in
`runs/hyper_10h_v1/stdout.log` and errors in `stderr.log`. It evaluates the
already-used validation set once when the run finishes; it does not open the
historical test or deploy a model automatically. An interruption leaves the
latest completed candidate, but the process does not automatically resume.

The completed ten-hour search selected a candidate after 2,775 trials. On the
previously inspected validation set the specialist identified 49 of 224
hyperparameter cases (21.9% recall), while 49 of 231 hyperparameter suggestions
were correct (21.2% precision; F1 0.215). The other 182 suggestions were false
positives. Extensive selection on the same training folds can overfit them;
these results do not represent independent final accuracy. The specialist is
not deployed. [Results by category](../research/results/short_approach/hyper_10h_v1/RESULTS.md).

Two further approaches tested program-reference calibration and a fixed
five-seed GPU ensemble. The reference-calibrated selection chose an unadjusted
score and found 73/224 hyperparameter cases on reused validation, with 195 false
suggestions. The ensemble found 94/224 (42.0% recall), but its 450 suggestions
included 356 false positives (20.9% precision). It did not meet the 50% recall
and precision goal on grouped training folds and was not deployed. Results are
exploratory, binary, and not a fresh independent test. See
[ensemble results](../research/results/short_approach/hyper_seed_ensemble_v1/RESULTS.md) and
[reference comparison](../research/results/short_approach/reference_calibrated_hyper_v1/RESULTS.md).

Further pooled-development GPU experiments trained full-signal and curve-only
specialists, plus a mixture chosen after prior test results had been inspected.
The full-signal ensemble reached 177/321 (55.1%) hyperparameter recall on the
previously opened historical test, but only 177/557 (31.8%) of suggestions were
correct. Recall varied from 0/69 to 148/148 across programs. The mixture reduced
false suggestions but reached 49.5% recall and 36.5% precision. These are
binary results on reused data, not independent final metrics or multiclass
accuracy. Neither model was deployed. [Detailed comparisons](../research/results/short_approach/pooled_hyper_mixture_v1/RESULTS.md).
An additional [trusted-reference calibration experiment](../research/results/short_approach/pooled_reference_calibration_v1/RESULTS.md)
did not pass the grouped-development selection gate and retained the existing
ensemble score, with the same reused-test results and limitations.

The [BUTTER individual-run sample](../data/butter_individual_v1/README.md) adds
452 matched training pairs and 214 development pairs, contrasting recorded
learning-rate changes with unchanged settings. GPU transfer pretraining improved
the curve-only grouped-development F1 from 0.296 to 0.310, but the selected
model reached only 38.9% recall and 20.9% precision on the previously inspected
historical Deep4ge test. The BUTTER examples reuse individual runs and record
settings, not verified faults. The model was not deployed. [Details](../research/results/short_approach/butter_transfer_hyper_v1/RESULTS.md).

An additional [missing-telemetry experiment](../research/results/short_approach/hyper_telemetry_dropout_v1/RESULTS.md)
used the BUTTER pairs alongside full-signal training examples and randomly
masked internal signals. It selected an augmented specialist on grouped reused
development (26.2% recall, 67.6% precision). On the previously inspected
historical test it produced 58 correct and 15 false suggestions: 18.1% recall
and 79.5% precision, with all correct suggestions from one program. It did not
meet the recall goal or establish independent generalization and was not
deployed.

## Checks and history

```powershell
python -m unittest discover -s tests -p test_fast_approach.py -v
python -m unittest discover -s tests -p test_web_service.py -v
python -m unittest discover -s tests -p test_paired_integration.py -v
node --test web/tests/csv.test.mjs web/tests/pilot.test.mjs web/tests/guidance.test.mjs web/tests/onboarding.test.mjs
```

The saved model was also reloaded and checked on all 1,827 validation examples.
The local browser flow was exercised with real paired inference and reference
confirmation. Earlier language-model training, data preparation, and project
history remain available in [README_HISTORY.md](README_HISTORY.md).

---

# ModelDoctor — historical README

This is a snapshot of the longer project history on 20 November 2026. The
[current README](../README.md) contains the latest app instructions and status;
claims below should be read as historical observations, not current defaults.

ModelDoctor explores classification of neural-network training faults from
observed logs and published Deep4ge mutation-category labels. Its current local
prototype compares a run with a user-supplied trusted reference from the same
program. It can suggest two categories or abstain when the evidence is weak.
Earlier experiments also fine-tuned `meta-llama/Llama-3.2-1B-Instruct`.

## Current status

The current reference-based CatBoost model reached **58.3% eight-category
accuracy** on 1,827 development-validation examples from eight held-out programs.
A conservative policy gave an accepted suggestion on 23.6% of the examples, of
which 91.9% matched the published category. The two permitted categories were
chosen after inspecting this reused validation set, so that precision is not an
independent final estimate. Activation faults were not recognized. A trusted
reference is an additional input that earlier single-log models did not receive.
The final test has not been scored. See [results and limitations](../research/results/short_approach/RESULTAT.md).

In a further short experiment, training with three reference choices improved
grouped training-fold macro F1 from 0.4384 to 0.4525, while development
validation accuracy changed from 58.29% to 56.98% and macro F1 from 0.3660 to
0.3674. Across three reference choices, 17.7% of the original model's raw
predictions changed, versus 18.0% for the new candidate. These experiments
reuse development validation and do not demonstrate a dependable improvement;
the application still uses the previous verified artifact. Details and commands:
[`reference_robustness_experiments.py`](../research/experiments/reference_robustness_experiments.py),
[`reference_stability_check.py`](../research/experiments/reference_stability_check.py), and
[`stability.json`](../research/results/short_approach/reference_robustness/stability.json).
An additional three-reference prediction averaged the model outputs and achieved
57.25% accuracy and 0.3682 macro F1 on the same reused validation set, still
missing all activation examples. It requires three known baselines and has not
been adopted. A further experiment added relative input features.
Relative signed-log differences gave 59.28% accuracy and 0.3766 macro F1 on the
same development set, versus 58.29% and 0.3660 previously. Grouped training-fold
macro F1 was 0.4361 versus 0.4384; changing the reference still changed 16.4%
of predictions. Its current selective policy covered 423 examples with 384
correct, compared with 431 and 396 for the current model. This mixed, reused
validation evidence does not establish a better replacement, and activation
recall was still zero. See [`relative_features/report.json`](../research/results/short_approach/relative_features/report.json).
Five one-vs-rest specialist models were also screened with grouped training
folds. Only hyperparameter and optimization specialists met the training OOF
precision gate; on validation the former accepted one incorrect example and
the latter accepted 12 correct examples from only one program. They were not
added to the application. Details: [`specialists/report.json`](../research/results/short_approach/specialists/report.json).
A sweep over tree depths 4–8 and 200–600 trees selected depth 6 and 400 trees
on grouped training folds; validation was 56.98% accuracy and 0.3674 macro F1,
so this also did not replace the current artifact. The sweep took about 128 s;
each candidate was a short fit. See [`depth_sweep/report.json`](../research/results/short_approach/depth_sweep/report.json).

The following paragraphs describe earlier experiments and preparation history.

The labeled dataset is prepared. Data validation, unit tests and an
offline training test with a tiny random model have passed, including adapter
saving/reloading and exact CPU recovery after interrupted training.

All 13,980 examples passed the official Llama tokenizer check. The largest
context requirement is 1,669 tokens, including 24 reserved generation tokens,
within the default 4,096-token budget. A CPU Random Forest baseline and a
visual review of 24 original training logs are available below.

The first full Deep4ge Llama run completed on 2026-10-30 at 00:50
Europe/Stockholm, using three epochs of 4-bit QLoRA on an RTX 4060 Ti (8 GB).
The best validation-loss adapter, from epoch 1, is saved to
`models/modeldoctor_deep4ge`. CUDA training and checkpoint save/resume completed.

On all 1,827 validation examples it achieved **26.93% accuracy and 0.1823 macro
F1**, below the CPU Random Forest's 34.32% and 0.2638. Training loss decreased
while validation loss increased after epoch 1, consistent with overfitting.
All answers parsed, but this run has not demonstrated reliable diagnosis or an
advantage over the reference. The final test remains unscored. See the
[training report](../research/results/deep4ge/training_report.json) and
[validation comparison](../research/results/product_assessment/ASSESSMENT.md).

A second experiment completed on 2026-10-30 at 17:25 Europe/Stockholm with
milder class balancing and a lower learning rate. It reached 37.44% accuracy
and 0.3372 macro F1 on full validation, stopping after one epoch and retaining
step 1,000. Its [comparison](../research/results/deep4ge_v2/COMPARISON.md) is better than the
first run on those measures, but activation/layer recall remains very weak.
The exploratory program-level interval does not establish a clear general
advantage over the CPU reference. The final test remains unscored.

[Preparation for the next experiment](../research/results/pretraining_review/REVIEW.md)
audits data coverage, documents signal shifts, corrects clustered validation
checks and prepared separate controlled comparisons. The [performance check](../research/results/pretraining_review/PERFORMANCE.md)
uses frozen forward passes only, with no optimizer steps.

An [external data search](../research/results/external_data_search/SEARCH.md) reviewed eight
research repositories and prepared 45 additional activation trajectories as
separate candidates. They could extend activation coverage from one to two
training programs. Missing telemetry and unstated source reuse terms remain
to be resolved before adoption; the active dataset is unchanged.

Those external blockers were subsequently addressed through an alternative:
[162 original measured reference trajectories](../research/results/data_resolution/RESOLUTION.md)
from six procedural tasks, with baselines and all fault categories represented.
The separate `data/deep4ge_reference_v1` version has 10,176 training examples;
frozen validation/test files are unchanged. The added data is synthetic, every
input signal is measured, and the entire reference family stays in one leakage
group. No DynFault traces are used. Later experiments used this version; see
the current results above.

## Website

The website begins with a plain-language product introduction, followed by an
optional interactive demo and then setup for your own training. The interface
uses rounded cards, pill controls and soft mint, peach and lavender accents.
It includes automatic Python collection, saved history, project filters,
comparisons of curves/settings, inspection checks and CSV/JSON export.

Three illustrative scenarios explain diverging, improving and flat curves.
Play/pause reveals successive training rounds; they are clearly labelled UI
illustrations, trigger no model inference and never enter training data. Three
original Deep4ge training logs are also available through the technical details.
Their published labels remain separate from the visible assessment and export.

Manual upload accepts a simple `epoch,train_loss,val_loss` CSV; `val_loss` can be
empty or omitted, although that prevents assessing validation development.
The importer expands missing telemetry as blanks for the existing API contract.
Complete original logs are preserved. The model type is optional and hidden
under advanced settings; terms such as loss and validation are explained at the graph.

The main result describes an observed pattern, such as increasing validation
loss after the best recorded epoch. Explore loss, metrics, gradients and learning
rate, toggle curves, select epochs, or focus the best validation epoch. The
investigation plan offers interactive checklists with what to inspect and how
to follow up. Choosing a task or an area adapts these human-written guides only;
it never changes model inputs or training targets. Review marks last for the
current page session and are included in JSON exports; they do not certify a fix.

**Hyperparameters** and **loss function** are not shown as the customer's diagnosis.
The result card describes a measured training pattern and a concrete next check.
`assessment.mjs` supplies this versioned pattern assessment independently of the
experimental classifier. Raw model/dataset categories are available only in
technical details and remain separate in exports. The current answer
key supplies no verified cause or repair; detailed guides help users investigate
without claiming the classifier has learned explanations. Task-specific PyTorch
loss checks link to the official documentation.

Private browser-only preview:
[ModelDoctor](https://modeldoctor-lab.mysticmacaw64.chatgpt.site).

```powershell
python web_server.py
```

Open http://127.0.0.1:8000. No frontend installation is needed. The reference
model is available when its local artifacts and CatBoost dependencies are
installed. Select two completed runs with matching project, dataset, architecture
and metric, and explicitly confirm that run A is a trusted reference for the
same program. Both runs need recorded loss curves and internal training signals.
The server uses CPU for this inference. `--disable-model` disables model inference;
the older Llama adapter is enabled only with an explicit `--adapter-dir`.
Illustrative demos supply no classifier label. The hosted static interface
saves manually selected runs in the current browser; automatic Python collection
uses the local server and its separate database under ignored `runs/`.

Try collection without training any model:

```powershell
python examples/collect_run.py
```

For your own training, install the independent client with
`python -m pip install ./sdk`, or download its standalone module from the UI.
Existing CSV producers can use `python watch_logs.py logs`: create a
`filename.csv.done` marker after closing each completed log. Simple loss logs
are expanded with missing telemetry rather than invented measurements.
See [PRODUCT_PILOT.md](PRODUCT_PILOT.md) for integration, replay, measurement
semantics, customer pilot criteria and honest product claims;
[web/README.md](../web/README.md) documents the API and web checks.

After training, compare complete validation predictions with the CPU reference:

```powershell
python -m research.experiments.assess_product --predictions research/results/deep4ge/finetuned_validation_predictions.csv
```

This loads no model weights and does not read the final test. It checks complete
coverage and reports macro F1, baseline flag rate, missed mutations and uncertainty
over source programs. A learned-model advantage and production accuracy have not
yet been demonstrated. [web_checks.json](../research/results/web_checks.json) records the
website checks.

## Ready training data

The source archive has 14,227 training logs. Importing it produced **13,980
usable examples**. We excluded 247 files with repeated/decreasing epoch numbers,
which appear to interleave trajectories. Every exclusion is recorded in
`data/deep4ge/excluded_logs.csv`; the original archive is preserved under `raw`.

| Split | Examples | Independent source programs | File |
| --- | ---: | ---: | --- |
| Train | 10,014 | 41 | `data/deep4ge/modeldoctor_train.csv` |
| Validation | 1,827 | 8 | `data/deep4ge/modeldoctor_validation.csv` |
| Test | 2,139 | 9 | `data/deep4ge/modeldoctor_test.csv` |

All eight categories occur in each split. Every variant of a source program
stays in one split, and identical model inputs cannot cross split boundaries.
The split search balances label coverage and counts approximately; it does not
force an exact 70/15/15 ratio. Repeated inputs with contradictory labels would
be excluded, with counts reported (none were found in this import).

The `diagnosis` column is the answer key:

- `no_injected_fault`: baseline without an injected mutation
- `hyperparameter_fault`: batch size, learning rate, epochs, or batching
- `layer_fault`: architecture/layer configuration
- `loss_fault`: loss function
- `activation_fault`: activation functions
- `optimization_fault`: optimizer/gradient clipping
- `weight_fault`: weight initialization/bias
- `regularization_fault`: dropout/regularizer

Inputs contain architecture family, 12 sampled points from each loss/metric
curve, and summaries of observed internal gradient, activation, weight and
learning-rate signals over the complete log. Missing/nonfinite measurements
remain `null`. Hardware utilization, filenames, source IDs and labels never
enter the prompt. The source's `train_acc`/`val_acc` metric is not always
classification accuracy: some regression runs use `1 - MAPE/100`.

The output is **only** `Diagnosis: <category>`. Deep4ge has no reviewed prose
explanations or repair targets. `Hyperparameter` does not specify a learning
rate direction; baseline does not guarantee healthy training. These classes
are not equivalent to the previous seven symptom diagnoses. See
[FAULT_LABELING_GUIDE.md](FAULT_LABELING_GUIDE.md) for the exact target meanings.

Source: [Deep4ge](https://github.com/SigmaJahan/deep4ge),
[archived release](https://doi.org/10.5281/zenodo.20337241), pinned repository
revision `1d895afac1985876f289fbcdc2ee56c62f612071`.
The original index is `data/deep4ge/source/manifest.csv`. Source documentation,
citation and attribution are preserved in the same folder. Generated dataset
files use CC BY 4.0; adapted seed programs have separate attribution rules.
We import data files only and do not execute the source programs.

## Train

Use your Python environment with a CUDA-enabled PyTorch installation for
QLoRA. If needed, select the appropriate installation command on
[PyTorch's official setup page](https://pytorch.org/get-started/locally/).
Installing the requirements does not convert an existing CPU-only PyTorch
installation into a CUDA build.

```powershell
python -m pip install -r requirements-gpu.txt
python -c "import torch; print(torch.cuda.is_available())"
python -m research.experiments.train --check-data
python -m research.experiments.train
```

The Llama model requires access on its
[Hugging Face model page](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct).
If it is not cached, authenticate using `hf auth login` with an account that
has access. You can choose another instruction model with `--model-id`.

Default settings are 4-bit QLoRA, rank 8, batch size 1, gradient accumulation
8, three epochs, and a context budget of 4,096 tokens. Only answer tokens
contribute to loss. Inverse-frequency sampling balances the training categories;
validation/test retain their observed distributions. The best validation-loss
adapter is saved, followed by validation accuracy, macro F1, balanced accuracy,
per-class results and a confusion matrix in `research/results/deep4ge`. Development runs
use validation by default; the final test must be requested explicitly.

An existing adapter is protected from accidental replacement. Use a new
`--adapter-dir` or explicitly `--overwrite` when starting another experiment.
The new adapter starts from the base model, not from the old synthetic adapter.

For a shorter first experiment, optional before/after comparison, and evaluation:

```powershell
python -m research.experiments.train --epochs 1 --max-train-examples 512 --max-eval-examples 64
python -m research.experiments.train --with-baseline --adapter-dir models/modeldoctor_deep4ge_comparison
python -m research.experiments.train --evaluate-only
python -m research.experiments.train --evaluate-only --evaluation-split test
```

Example limits are recorded in the training report; limited evaluation is not
the full benchmark. Each limited subset includes every category. `--baseline-only`
runs only the untrained model on the chosen evaluation split. Compare against
the CPU baseline using the complete validation split, without `--max-eval-examples`.
Test results should not guide checkpoint selection; further development after
inspecting them requires a fresh final benchmark for an unbiased final estimate.

For a development experiment with milder class balancing, more frequent
validation and early stopping:

```powershell
python -m research.experiments.train --adapter-dir models/modeldoctor_deep4ge_v3_schedule_control --results-dir research/results/deep4ge_v3_schedule_control --epochs 2 --learning-rate 0.00005 --class-balance-power 0.5 --validation-every 250 --early-stopping-patience 2 --checkpoint-every 25
```

Sampling power 1 (the original default) gives each class equal expected draws;
power 0.5 reduces repetition of scarce examples. Power 0 samples examples
uniformly with replacement. Validation and final evaluation keep their observed
distributions. `--validation-every` counts optimizer steps; full validation also
runs at each epoch boundary. Scheduled step checks within half the requested
interval of an epoch boundary or previous validation are skipped. Nearby
epoch-end checks can improve a checkpoint but cannot consume multiple patience
rounds. Early stopping counts sufficiently spaced checks without improvement,
rather than epochs. Both controls default to disabled.

The default selects the lowest validation-loss adapter, including within an
epoch. Optional `--selection-metric macro_f1` instead generates category answers
for the validation rows at each check and maximizes macro F1, using lower loss
to break ties. This adds generation cost. Per-check predictions and classification
metrics are saved; the final test is never used for checkpoint selection.
`best_step`, `best_score` and `validation_history` record selection. With macro
F1 selection, `best_validation_loss` means the loss of the selected checkpoint,
not necessarily the lowest loss seen. The optional `--early-stopping-min-delta`
controls patience while still retaining the actual best checkpoint.
The new policy enters the resume signature; use a fresh experiment directory
for the corrected controls instead of resuming an old-policy experiment.
See the [first-run error audit](../research/results/deep4ge_error_analysis/ANALYSIS.md)
for the evidence motivating this experiment; an improvement is not established yet.

## Save and resume training

Training saves `latest.pt` every 200 optimizer steps and after each epoch to
`models/modeldoctor_deep4ge_checkpoints/`. `--checkpoint-every` changes the interval.
Each checkpoint includes adapter weights, optimizer/scaler, random states,
sampler position, loss history and the best validation adapter. Writes replace
the previous file only after the new file is complete.

```powershell
python -m research.experiments.train --checkpoint-every 50
python -m research.experiments.train --resume-from models/modeldoctor_deep4ge_checkpoints
```

Use the same model, data, subset limits, seed, batch size, accumulation, learning
rate, tokenizer and runtime settings when resuming; mismatches are rejected.
Repeat any class-balance, validation-interval and early-stopping arguments too.
Repeat any custom arguments from the original run. `--epochs` can be increased.
Ctrl+C resumes from the last completed checkpoint, so steps since that save
will be repeated. For a planned short run, stop at a saved optimizer boundary:

```powershell
python -m research.experiments.train --stop-after-steps 20
python -m research.experiments.train --resume-from models/modeldoctor_deep4ge_checkpoints
```

The CPU tests compare uninterrupted training with recovery midway through an
epoch, immediately before validation, and after a completed epoch. They recover
identical adapter tensors and loss history with LoRA dropout, weighted sampling
and a partial final accumulation window, including step validation and early
stopping across an interruption. The first full CUDA run resumed successfully
on the target GPU; exact CUDA equivalence with an uninterrupted run has not been
established. A compact `progress.json` beside `latest.pt` records the most
recently saved position, running loss, best step and validation history.

## CPU baseline, token lengths and data review

```powershell
python -m pip install -r requirements-analysis.txt
python -m research.experiments.check_token_lengths
python -m research.experiments.cpu_baseline
python -m research.experiments.review_training_data
```

The token check downloads only the selected model's tokenizer and checks every
training/validation/test input, answer masking and generation budget. It does
not score the final test. The report is
[token_length_report.json](../research/results/token_lengths/token_length_report.json).
Rerun it if inputs, model or context length change.

The fixed Random Forest uses numerical summaries from the same observed inputs.
Its vectorizer and missing-value imputer are fitted on training only, with no
label or source identity in the features. It evaluates the 1,827 validation
examples from eight separate programs; the final test is not evaluated.

| Validation baseline | Accuracy | Macro F1 | Balanced accuracy |
| --- | ---: | ---: | ---: |
| Always predict the training majority category | 34.87% | 0.0646 | 12.50% |
| Random Forest | 34.32% | 0.2638 | 38.94% |

The forest misses all `layer_fault` and `activation_fault` examples and nearly
all baseline examples in validation. Its higher macro F1 does not establish
reliable diagnosis. Use per-category results to assess future Llama runs. These
numbers describe the CPU baseline, not Llama. Full results and the confusion
plot are in [research/results/deep4ge_cpu/SUMMARY.md](../research/results/deep4ge_cpu/SUMMARY.md).
The saved CPU model is `models/modeldoctor_cpu_baseline.joblib`.

The visual review selects three training logs per category, prioritizing distinct
source programs, and verifies each source checksum and prepared input. It plots
the original epoch curves for loss, source metric, gradients and learning rate.
See [overview.png](../research/results/data_review/overview.png),
[training_examples.pdf](../research/results/data_review/training_examples.pdf) and
[REVIEW.md](../research/results/data_review/REVIEW.md). The audit records missing and flat
curves; targets are kept as published mutation categories. Specific observations
from the plotted examples are in [OBSERVATIONS.md](../research/results/data_review/OBSERVATIONS.md).

## Offline pipeline checks

The V4 development attempt uses `train_fault_classifier.py`: a direct eight-class
Llama sequence classifier with a separately trained score head, compact observed
inputs, class/program sampling and macro F1 checkpoint selection. It preserves
all measured fields and uses the same representation in `diagnose_fault.py`.
Full settings, live logs, checks and recovery instructions are in
[`research/results/deep4ge_v4_classifier/RUN.md`](../research/results/deep4ge_v4_classifier/RUN.md).
This changes several training choices together; improvement is measured on the
unchanged validation split, with the final test held back.

After the paired original/reference-data experiment, the user-authorized
`post_training_improvements.py` worker waits for the second supervisor to finish
successfully and exit, then reviews per-program errors, coverage and
reproducibility. It screens a fixed two-flag input ablation with five source-group
CPU folds and prepares isolated follow-up experiments. It never starts a third
ModelDoctor training run. Live status and details are in
[`research/results/post_v3_reference/README.md`](../research/results/post_v3_reference/README.md).
This preparation cannot reconstruct missing layer configuration or manufacture
independent real-world source programs.

CPU preparation and testing need no GPU or model downloads:

```powershell
python -m pip install -r requirements.txt
python -m research.experiments.train --check-data
python -m unittest discover -s tests -v
python -m research.experiments.train --smoke-test
```

The smoke test trains a tiny randomly initialized model on actual rows, checks
answer masking and optimized loss, generates answers, saves/reloads its LoRA
adapter, and verifies reload consistency. It discards the temporary adapter and
saves only a check report under `research/results/deep4ge_smoke`. It does not train Llama
or establish classification quality. Full CPU training is available explicitly
through `python -m research.experiments.train --cpu`, but is slow and uses unquantized weights.

## Rebuild data or classify a new log

Data preparation uses only Python's standard library:

```powershell
python -m research.experiments.prepare_fault_data --download
```

This reuses the local pinned archive when present. The preparation report records
archive/CSV hashes, exclusions, classes and split groups. `train.py` verifies the
checksums before training. If you change the data preparation options, train a
new adapter for the resulting dataset.

After training, classify a CSV with the observed columns documented in
`data/deep4ge/source/docs_DATA_DICTIONARY.md`:

```powershell
python -m research.experiments.diagnose_fault path/to/training_log.csv --architecture CNN
```

This command applies the saved adapter and the same input transformation. The
log filename is not passed to the model. Deep4ge logs remain available in the
source ZIP; it is not necessary to extract or run its training code.

## Scope of the answer key

The labels identify the experiment's baseline/injected mutation category. They
are independent of ModelDoctor, but do not prove a unique cause can be inferred
from the log or that every mutation harmed performance. This is a controlled
mutation benchmark. Real-world diagnosis, exact learning-rate directions,
data leakage, explanations and validated fixes require additional supervision.

## Previous experiments

The files directly under `data/`, such as `modeldoctor_all.csv` and
`modeldoctor_validation.csv`, belong to the earlier synthetic experiments.
The current trainer reads the labeled files under `data/deep4ge/`.

The old trainer is preserved as `train_synthetic.py`. `evaluate_model.py`
evaluates the old v3 adapter. Historical results remain in `research/results/`,
`research/results/v2/` and `research/results/v3/`; they do not measure the Deep4ge classifier.
