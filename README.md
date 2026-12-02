# ModelDoctor

ModelDoctor helps investigate why a neural network trained differently from a known reference run. Its local web app compares curves, training signals, and recorded settings. The experimental hybrid uses a fine-tuned Llama and a CatBoost hyperparameter specialist. A lightweight CatBoost demo also runs on CPU.

[Project history](README_HISTORY.md) · [README commits](https://github.com/CalleIsaksson/ModelDoctor/commits/main/README.md)

## Try a real prediction

From the project directory on Windows, run these commands with Python 3.14:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-app.txt
.\.venv\Scripts\python web_server.py --demo
```

The terminal prints `weight_fault` for a measured XOR training run whose weights were initialized to zero. This pair was used in training and demonstrates inference. Open **http://127.0.0.1:8000**, choose **Körningar**, and select **A - Reference** followed by **B - Investigate**. Click **Jämför valda körningar**, confirm A as the reference and click **Analysera B med A som referens** to repeat the prediction. The demo uses temporary storage and runs on CPU.

## How well does it work?

On a held-out Deep4ge benchmark, 1,709 of 2,139 runs met the measurement requirements. The classifier identified the injected category in **50.9%** of eligible runs across eight categories. The app only showed suggestions for loss and weight issues: **261 of 263 suggestions were correct**, covering **15.4%** of eligible runs. It missed all 142 eligible activation cases. These labels describe controlled changes to training programs. Accuracy on real incidents is unknown. [Benchmark report](results/independent_holdout_v1/report.json)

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
