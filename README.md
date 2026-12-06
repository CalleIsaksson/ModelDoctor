# ModelDoctor

ModelDoctor compares neural-network training logs with a trusted reference and suggests where to investigate. The project includes a fine-tuned Llama, a CatBoost hyperparameter specialist, and a lightweight telemetry model you can try on CPU.

[Project history](README_HISTORY.md) · [README commits](https://github.com/CalleIsaksson/ModelDoctor/commits/main/README.md)

## Run the CPU demo

From the project directory on Windows, run these commands with Python 3.14.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install numpy
.\.venv\Scripts\python web_server.py --cpu-telemetry --demo --once
```

The terminal prints `loss_fault` for two measured training runs from the held-out UCI Rice benchmark. Omit `--once` to open the local app at **http://127.0.0.1:8000**. Under **Körningar**, select **A - Reference** and **B - Investigate**, click **Jämför valda körningar** and confirm the reference to run the diagnosis.

For CPU suggestions, the comparison shows up to three measured changes that most increased the model's preference for its suggested category over its next choice. Each item shows the values from both runs.

## How well does it work?

On 108 controlled cases from four held-out programs, the CPU telemetry model made 58 suggestions and got **55 right (94.8% precision at 53.7% coverage)**. Its six-way accuracy was **68.5%**. The previous CPU model got 12 of 16 suggestions right on the same pairs. [Evaluation and limits](results/cpu_telemetry_v1/RESULTS.md)

With optional optimizer-step measurements, the CPU model correctly identified **60 of 60 optimizer and initialization faults** in a separate 120-case held-out benchmark. Across all six categories, it got **77 of 85 suggestions right**, up from **55 of 65** on the same pairs. It also caught a reported missing-backward bug in all three measured reproductions. [Results and reproduction](results/step_probe_v1/RESULTS.md) · [Collect the measurements](web/README.md#measure-optimizer-steps-in-pytorch)

## Try the experimental Llama and CatBoost model

The hybrid uses the fine-tuned Llama to identify which recorded settings changed. It handles loss, layers, optimization, weight initialization, regularization, and no injected change. CatBoost checks whether a recorded change in learning rate, batch size, or epoch count is consistent with worse training. The hybrid can abstain and excludes activation as a diagnosis.

The GPU experiments use a cached Llama 3.2 1B base model and local trained adapters. The public checkout includes the CPU demo, training code and evaluation reports. To run the hybrid with its saved local models, start it from the project directory in your GPU environment.

```powershell
python -m pip install -r requirements-gpu.txt -r requirements-app.txt
python web_server.py --hybrid-model-dir models/modeldoctor_hybrid_v2
```

Compare a known reference with the run under investigation in **Körningar**. Both runs need comparable data and a matching metric. For configuration-based analysis, record `learning_rate`, `batch_size`, `epochs`, `width`, `loss`, `optimizer_step`, `initialization` and `dropout` for both runs. If one recorded hyperparameter changed, CatBoost can use measured loss and metric curves alone. The other routes require internal training signals. Use the [input and API guide](web/README.md) to collect your own runs.

On 156 controlled runs from two reserved datasets, the hybrid made 107 suggestions and 102 matched the benchmark labels (**95.3% precision at 68.6% coverage**). The setup supplies a trusted reference and explicitly recorded settings. See the [experiment results and limits](results/hybrid_v2/RESULTS.md).

For paired logs with internal signals, equal epoch counts and no recorded settings, enable the experimental telemetry fallback with this command.

```powershell
python web_server.py --hybrid-model-dir models/modeldoctor_hybrid_v2 --hybrid-telemetry-freeze results/paired_evidence_v1/freeze.json
```

The fallback combines the continued Llama adapter with measured differences between the runs. Its frozen policy made 41 suggestions across 144 controlled cases and got 40 right (**97.6% precision at 28.5% coverage**). The policy covers loss, optimization, and regularization. [Paired telemetry results](results/paired_evidence_v1/RESULTS.md)

On the separate 120-case optimizer-step benchmark, adding the step measurements raised the hybrid from **43 correct suggestions out of 50** to **71 out of 76**. [Hybrid telemetry comparison](results/step_probe_v1/RESULTS.md#llama-experiments)

An external check uses published training runs and a separate reproduction of a reported MNIST error. [Published-run evaluation and MNIST replay](results/real_training_v1/RESULTS.md)

For layer and regularization changes, the optional `--network-telemetry` experiment uses a PyTorch model summary and a validation gap. [Training and held-out results](results/network_v2/RESULTS.md)
