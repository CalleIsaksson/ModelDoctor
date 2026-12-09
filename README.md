# ModelDoctor

ModelDoctor saves neural-network training and validation metrics, compares runs with a trusted reference, and suggests where to investigate when the measurements support a diagnosis.

[Project history](README_HISTORY.md) · [README commits](https://github.com/CalleIsaksson/ModelDoctor/commits/main/README.md)

## Run the CPU demo

From the project directory on Windows, run these commands with Python 3.14.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install numpy
.\.venv\Scripts\python web_server.py --cpu-telemetry --demo --once
```

The terminal prints `loss_fault` for two measured training runs from the held-out UCI Rice benchmark. Omit `--once` to open the local app at **http://127.0.0.1:8000**. Under **Körningar**, select **A - Reference** and **B - Investigate**, click **Jämför valda körningar** and confirm the reference to run the diagnosis.

## Save your own training runs

Import a CSV or record each epoch with the PyTorch SDK. The local app keeps training and validation loss, metric values and run settings in its history. Open any saved run to export the CSV or a JSON report. [SDK and log format](web/README.md)

## What we have verified

On 288 pairs of measured PyTorch runs from three held-out programs, the instrumented model reached **95.8% accuracy** and **0.859 macro-F1**. The previous CPU route scored **87.8%** and **0.751** on the same pairs. The faults were introduced under controlled conditions. [Benchmark and per-category results](results/diagnosis_v2/RESULTS.md)

In an audit of **three reported incidents**, the hybrid identified two with the original measurements and all three after adding gradient reset measurements to the MNIST logs. It withheld diagnosis across all comparisons with metric curves alone. [Gradient reset evaluation](results/gradient_reset_v1/RESULTS.md) · [Earlier product audit](results/incident_audit_v1/RESULTS.md)

Controlled results are available for [optimizer and initialization faults](results/step_probe_v1/RESULTS.md), [layer and regularization changes](results/network_v2/RESULTS.md), and [configuration-based hyperparameter warnings](results/hybrid_v2/RESULTS.md).

## Try the experimental hybrid

The hybrid uses a fine-tuned Llama 3.2 1B adapter and a CatBoost specialist for recorded hyperparameter changes. The CPU and hybrid modes also use a trained comparison model when both runs provide matching optimizer-step measurements and full training telemetry. The public checkout includes the CPU demo, training code and evaluation reports. Run the hybrid from the project directory with its saved local model artifacts and GPU environment.

```powershell
python -m pip install -r requirements-gpu.txt -r requirements-app.txt
python web_server.py --hybrid-model-dir models/modeldoctor_hybrid_v2 --hybrid-telemetry-freeze results/paired_evidence_v1/freeze.json
```

Use comparable runs with the same data split and metric. [Record relevant settings and training measurements](web/README.md#measure-optimizer-steps-in-pytorch) · [Published-run CatBoost study](results/real_training_v1/RESULTS.md)
