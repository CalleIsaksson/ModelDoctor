# ModelDoctor website

The website starts with an introduction, optional demo, then your own training.
Rounded cards and pill controls use soft mint, peach and lavender accents. All assets are local:
HTML, CSS, JavaScript and SVG. No frontend build or npm installation is needed
to run the app. The source stays in this repository under `web/dist/`.

From the repository root:

```powershell
python -m pip install numpy
python web_server.py --demo
```

Open http://127.0.0.1:8000. The server binds to localhost by default. The static
site can run without Python. CSV parsing, charts and the portable CPU telemetry model
run in the browser. The local server serves the same interface and adds the model API,
including the opt-in Llama and CatBoost hybrid.

CSV selection validates the file and displays loss, source metrics, gradient
and learning-rate curves. Toggle series, show the last ten epochs, select an
epoch with a click or keyboard-accessible slider, and jump to the lowest
recorded validation loss. The analysis button calls Python in local mode. Files are processed in
memory unless **Spara körning** is selected. Saved local-server runs are persisted
in `runs/modeldoctor.sqlite3`; automatic client snapshots are stored in
`runs/outbox`. Both are ignored by Git and separate from training data/adapters.
In the hosted static demo, manually saved history uses browser IndexedDB. Downloads
and report exports work in both modes. Neither static mode nor Sites receives
Python training updates. See [PRODUCT_PILOT.md](../docs/PRODUCT_PILOT.md) for setup.

Upload accepts at least `epoch,train_loss`, with `val_loss` recommended. A simple
three-column example template is linked at the upload step. `normalizeUploadCsv`
expands missing observed columns as empty fields, preserving actual zero values
and rejecting malformed rows; unknown annotation columns do not become inputs.
Full original logs remain unchanged. The API's existing 28-column schema is
unchanged. In the UI, architecture and detailed telemetry are optional advanced
context, rather than prerequisites to see a graph.

The **Körningar** view filters projects, displays live collected snapshots and
compares two validation curves plus changed configuration keys. It warns about
different/unspecified datasets and cannot establish causal effects. Inspection
checks expose their evidence and explicit heuristic thresholds, independently
of the classifier. Missing measurements stay missing. Feedback on saved model
predictions is kept for manual review and is never fed into training automatically.
The numerical validation loss difference requires the same dataset, recorded loss
definition, and an explicit matching `validation_split` in both configurations.
Use a split identifier that refers to the same validation examples in both runs.

The public site's **Prova diagnosen** button opens a measured comparison from UCI Rice.
The portable CPU model infers a diagnosis from the supplied CSV measurements directly
in the browser. The curves-only copy demonstrates when it abstains. [Open the public demo](https://modeldoctor-lab.tommy491567.chatgpt.site/)

**Jämför två loggar** opens the two-file upload. It shows the diagnosis, model
source, concrete checks and how to verify the result. The public default
processes both CSVs in the browser, including when a hosted server is offline.

The curve demo uses three clearly labelled **illustrative scenarios**, generated
only for the interface by `demo.mjs`. Play/pause progressively reveals each
scenario's 24 rounds; the displayed assessment covers the full scenario, as
stated beside playback. No model inference is requested and no mutation label
is assigned. They do not enter training or evaluation data. Switching back to
your own training restores the last open log in the current page session.

Three original public Deep4ge training logs remain available in technical details.
Published mutation labels appear only there and separately in report exports,
never as the customer's diagnosis. Uploaded logs inherit no example target.
Attribution is in `dist/examples/ATTRIBUTION.md`.

## Connect the trained model

Install the CPU inference runtime, then start the local server:

```powershell
python -m pip install numpy
python web_server.py
```

Select two completed runs with the same explicit project, dataset, architecture
and metric.
Confirm that A is a known reference for the same program; B is the run under
investigation. The selection guide shows their order, and **Byt plats på A och B**
reverses it while requiring a new reference confirmation. The reference analysis
is shown before the comparison chart; configuration details can be expanded.
Both runs need at least two measured training and validation losses. The SDK
optimizer-step route can give a focused diagnosis with optimizer measurements.
Broader suggestions require the 22 internal training signals and comparable
settings. The app preserves observed zeros and reports when evidence is
insufficient. [Evaluation by route](../research/results/DIAGNOSTIC_ROUTES.md)

The comparison separately shows recognized fields present in both saved
configurations when their values differ. For example, changing
`output_activation` from `identity` to `sigmoid` displays an activation change.
This is based only on user-supplied configuration, is not a classifier output,
and does not assert that the change is faulty. Unknown or missing values are not
invented. See the optional configuration JSON when saving a run.

The CV demo includes the paired model. Other trained models and local dependencies are excluded. The older single-log
Llama adapter is opt-in with a separate training environment and saved weights, for example `python web_server.py --adapter-dir
models/modeldoctor_deep4ge_v2`. `--disable-model` disables both model paths.
Collection never triggers inference and no Llama weights are downloaded on startup.

For future internet access to the full inference API, host the Python API behind
the website's own authenticated HTTPS origin. The hosted static version performs
inspection and portable CPU inference in the browser. Sites hosting does not run this local Python
model server. `dist/config.js` reserves an API-origin setting for a later
authenticated deployment. The local server overrides that file to enable its
same-origin API. Cross-origin browser writes are rejected by the local server.
The server is a single-user local pilot. Non-loopback binding requires
`MODELDOCTOR_API_TOKEN`; authenticated callers send `Authorization: Bearer ...`.
The UI accepts the token through **Koppla in träningen** and keeps it in page
memory. This does not replace multi-user identity/permissions or HTTPS for an
internet product.

### Experimental Llama and CatBoost hybrid

The experimental paired policy runs CatBoost for a single recorded hyperparameter change. With the saved hybrid artifacts, install the app dependencies and run it without a Llama adapter.

```powershell
python -m pip install -r requirements-app.txt
python web_server.py --hybrid-model-dir models/modeldoctor_hybrid_v2
```

To reproduce the earlier Llama experiment, use the saved fine-tuned Llama 3.2 1B adapter and the GPU environment. This route is frozen while a configuration rule matches its result on the same inputs.

```powershell
python -m pip install -r requirements-gpu.txt -r requirements-app.txt
python web_server.py --hybrid-model-dir models/modeldoctor_hybrid_v2 --experimental-llama --hybrid-telemetry-freeze research/results/paired_evidence_v1/freeze.json
```

Use comparable runs with the same data split and metric. [Same-input rule comparison](../research/results/DIAGNOSTIC_ROUTES.md#what-llama-adds-on-the-same-inputs) · [SDK optimizer measurements](#measure-optimizer-steps-in-pytorch)

## API contract (version 1)

`GET /api/status` returns model availability, mode, required columns, history
availability, inference enabled/disabled and whether API authentication is required.

`POST /api/analyze` accepts `Content-Type: application/json`:

```json
{
  "api_version": 1,
  "architecture": "RNN",
  "csv": "epoch,train_loss,...\n0,1.0,..."
}
```

A single log only requires epoch and train_loss. Add grad_norm to show the
gradient norm before and at a numerical failure. Use blank cells for unknown
values. NaN, inf and -inf are treated as reported numerical failures.
For full telemetry use all 28 columns in the template:
`epoch`, four curves and 23 dynamic measurements. Filenames, targets and source
identifiers are never passed to the model. Limits: 5 MB of CSV and 10,000 epochs.

The response contains `api_version`, `architecture`, `num_epochs`, `epochs`,
`curves`, `signals`, `data_quality`, `final`, `mode`, `model`, `diagnosis` and
`warnings`. Curve arrays use JSON null for gaps and non-finite numbers. A reported NaN,
infinity or overflowing scalar also sets mode to critical and populates
numerical_issues with the first affected epoch per signal, the last finite
value and optional grad_norm context. Paired comparisons report
numerical_issues_by_run and suppress predictions. Blank cells carry no such alert. `mode` is `preview`
until inference succeeds, then `llama`. `diagnosis` is either `null` or one of
the eight supported categories. No confidence or invented repair recommendation
is returned. The additive `inspection` field contains versioned pattern checks,
best validation epoch, evidence and suggestions to investigate. These are distinct
from a learned diagnosis. Errors use `{"error": "..."}` and an HTTP error status.

## Investigation guides

`assessment.mjs` produces a readable result from logged patterns, independently
of classifier output. It does not map a mutation label to overfitting or a repair.
For example, falling training loss plus validation regression is described as
diverging development, with overadaptation mentioned as a possibility to check.
Fewer than five rounds or missing endpoints cannot certify an improving trend.
The classifier's raw category is confined to the technical-details dialog.
`guidance.mjs` provides human-written checks with a reason, an
inspection step and a follow-up, keyed by observations and the selected area.
These are not generated explanations or validated repairs. Unknown task type
is the default; classification/regression selections adapt the guide, not the
classifier input. Loss guides conditionally describe PyTorch loss contracts and
link to official documentation. Hyperparameter guides request actual settings
and controlled comparisons rather than guessing a learning-rate direction.

Users may select an area themselves before an adapter is trained; this is
labelled as their choice and creates no prediction. A published example target,
learned proposal, user choice and observed pattern retain their separate sources.
Checklist marks mean reviewed, not repaired; they reset on a new log or changed
guide context and last for the current page session. JSON exports include the
versioned `assessment`, `investigation` guide and reviewed IDs separately from `diagnosis` and
`published_example_target`. The Python API and training targets are unchanged.

### Saved runs

`POST /api/runs` collects a snapshot and **never** invokes the model:

```json
{
  "api_version": 1,
  "run_id": "unique-run-id",
  "revision": 1,
  "name": "experiment-01",
  "project": "my-project",
  "architecture": "CNN",
  "status": "running",
  "dataset": "images-v2 / split-42",
  "metric_name": "accuracy",
  "config": {"learning_rate": 0.001},
  "csv": "epoch,train_loss,...\n0,1.0,...\n"
}
```

It returns `{ "accepted": true, "run": { ... } }`. Repeated identical revisions
are idempotent, older revisions are ignored, and changed data at the same revision
is rejected. New revisions may append epochs and finalize to `completed`/`failed`;
run identity/config and previous epochs remain immutable. Terminal runs cannot
be replaced. Start a new ID for a new/resumed job.

- `GET /api/runs`: latest 200 run summaries.
- `GET /api/runs/<id>`: full saved CSV, metadata, report and input hash.
- `POST /api/runs/<id>/analyze` with `{}`: explicit inference on a completed run.
  A result cannot replace a newer revision.
- `POST /api/runs/<id>/feedback`: `{ "verdict": "useful|incorrect|unsure", "note": "optional" }`.
  Requires a model result; kept separately from inputs/targets.
- `DELETE /api/runs/<id>`: deletes server history, not client outbox copies.

The CPU and Llama telemetry models use measured logs. CatBoost's hyperparameter
route also uses recorded setting changes. The SDK collects training signals and
metadata such as project and dataset names.

In CPU telemetry and hybrid modes, `POST /api/paired-analyze` can return HTTP
200 with `status: "uncertain"`. The reason `identical_observations` indicates
that the available diagnostic measurements are identical. The reason
`missing_training_signals` includes the combined `missing_signals` list and
`missing_signals_by_run` with separate lists for the `reference` and `target`
logs. Open **Visa saknade mätningar** in the comparison to see which CSV
columns need data for the full telemetry analysis. Both saved runs remain
available for chart comparison and CSV export. The CPU route also reports
`different_configuration`, `different_epoch_counts`, `insufficient_curve_points`
and `uncertain_model`.

When the reference has zero measured gradients or weight movement,
invalid_reference lists the zero_signals in optimizer_check. The step
comparison uses only jointly observed epochs. insufficient_overlap shows
shared_epochs and required_epochs. Direct uploads to the local CPU server
use these checks too. The standalone site displays the first measured
difference per probe field and identifies the Python-only checks.

When the optimizer probe is enabled, `optimizer_check.status` reports its
outcome. `epoch_mismatch` and `learning_rate_mismatch` identify incompatible
comparisons. `no_deviation_detected` means the measured step check completed
without a suggestion. `missing_measurements` includes `insufficient_runs`
with each affected run. The separate `missing_signals_by_run` lists inputs
needed for the wider telemetry model when they are available in the response.

### Measure optimizer steps in PyTorch

Run the [complete SDK example](../examples/pytorch_runs.py) against the local
CPU telemetry server. It trains two small PyTorch models with the same data
and initial parameters. In B the loop calls `backward()` and skips
`optimizer.step()`. The SDK sends both runs to the API. The comparison reports
gradients present and zero sampled weight updates in B.

```sh
python -m pip install -e sdk
python -m examples.pytorch_runs
```

Use the numerical evidence to check the update boundary in the training loop.
The CSV importer shows whether a log has validation points, broader telemetry,
or measurements for the local optimizer and gradient-reset routes. A log with
four curves can be plotted immediately. Broader diagnostics also need the
measured internal signals listed in the [SDK schema](../sdk/modeldoctor_client/__init__.py).

Install the SDK with `python -m pip install -e sdk` from the repository root.
Create the probe after model initialization and before training. Use the same
instrumentation on both runs, with matching dataset, architecture, split,
metric, epoch numbers and recorded settings.

```python
from modeldoctor_client import Run
from modeldoctor_client.gradient_reset_probe import GradientResetProbe
from modeldoctor_client.step_probe import StepProbe

probe = StepProbe(model)  # every step for debugging
reset_probe = GradientResetProbe(model)
with Run("investigation", project="classifier", dataset="images-v2 / split-42",
         architecture="CNN", metric_name="accuracy", step_probe=True) as run:
    for epoch in range(epochs):
        for inputs, targets in train_loader:
            optimizer.zero_grad(set_to_none=True)
            reset_probe.observe_start()
            loss = criterion(model(inputs), targets)
            loss.backward()
            with probe.measure():
                optimizer.step()
        train_loss, val_loss, train_acc, val_acc = evaluate_epoch()
        run.log(epoch, train_loss=train_loss, val_loss=val_loss,
                train_acc=train_acc, val_acc=val_acc,
                signals={**probe.end_epoch(), **reset_probe.end_epoch()})
```

For lighter monitoring use `StepProbe(model, every_n_steps=50)` in both runs and omit
the separate reset probe and its calls. The first step is always measured, then one
random position per subsequent block. probe_steps counts sampled steps only.
Both runs need valid measurements in the same two or more epochs covering at
least half the log. Sparse sampling can miss brief faults. [GPU timings and misses](../research/results/sdk_overhead/RESULTS.md)

With intentional gradient accumulation, call `observe_start()` only before
the first backward of each planned update window, after the expected reset.
It samples gradients already present at that point. The comparison requires
matching measured window counts per epoch and a reference with no sampled
carry-over. The suggested check covers sampled dense gradients. The
comparison shows affected windows out of all measured windows in each run
and the first recorded target epoch with carry-over.

With gradient accumulation, wrap only the boundary where an update is expected,
including the final partial accumulation if your loop updates there. With
mixed precision, wrap `scaler.step(optimizer)`; a skipped step will show no
observed movement. The probe samples up to 32 values per trainable tensor,
so very small or localized updates can be missed. Sampling on accelerators
synchronizes the sampled measurements at each observed boundary.

Use the CPU telemetry mode or enable the experimental hybrid telemetry
fallback. Compare two completed runs under **Körningar** and mark A as the
trusted reference. A confident step-based suggestion includes the observed
gradient, update and initialization statistics for both runs. The comparison
suggests a code check when the target has missing gradients, gradients with
no observed updates, or constant sampled starting weights. Two or more measured
epochs covering at least half the run are required.

### Measure layer and regularization changes

Gather the model summary after initializing the PyTorch model and optimizer.
Add it to the SDK configuration for each run.

```python
from modeldoctor_client import Run
from modeldoctor_client.model_context import MODEL_CONTEXT, model_context

config = {MODEL_CONTEXT: model_context(model, optimizer), "learning_rate": 0.001}
run = Run("experiment", project="classifier", dataset="images-v2 / split-42",
          architecture="CNN", metric_name="accuracy", config=config)
```

Log `train_loss`, `val_loss`, `train_acc` and `val_acc` through at least three
epochs. Use the same epoch numbers, dataset split, architecture family and
other recorded settings on both runs. Add `--network-telemetry` to the CPU or
hybrid server command to enable experimental suggestions based on the
summary and curves. The summary describes
explicit PyTorch dropout modules and optimizer groups. Compare one kind of
change at a time and verify the suggestion with a matched rerun.

## Checks

```powershell
python -m unittest discover -s tests -v
node --test web/tests/csv.test.mjs web/tests/pilot.test.mjs web/tests/guidance.test.mjs web/tests/onboarding.test.mjs
python verify_web_contract.py
```

The first command also checks the actual HTTP contract and model adapter wiring
with a mocked model. The JavaScript tests check CSV validity and target isolation.
The last command requires Node and compares browser reports with Python for all
three original demo logs and the missing-value template. Python-only app use
does not require Node. Regenerate the public examples with
`python -m research.experiments.prepare_web_examples`.

The interface was checked in headless Edge at desktop and mobile sizes, including
file selection, invalid uploads, demo switching, all chart tabs, report export,
history persistence, comparison, client download, deletion and live snapshots.
Guide checks also cover task selection, reviewed-state reset, source separation,
curve visibility, best-epoch navigation and keyboard epoch selection. Responsive
layout was checked at 360, 390, 620, 768, 1024, 1280 and 1440 pixels. The onboarding
checks cover the initial explanation, all three demos, play/pause, simple log
normalization, upload preservation when changing mode and zero demo inference.
Real Llama inference still requires the trained adapter and target hardware.
