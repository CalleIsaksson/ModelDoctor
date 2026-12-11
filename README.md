# ModelDoctor

ModelDoctor compares two neural-network training runs and suggests where to investigate when a run behaves unexpectedly. It shows the reference, the run under investigation, and the measurements behind its suggestion.

[Open ModelDoctor](https://modeldoctor-lab.tommy491567.chatgpt.site/) and choose **Jämför två loggar** to upload your own CSVs. When the cloud hybrid is available, ModelDoctor compares them using the fine-tuned Llama and CatBoost pipeline. It displays the diagnosis, which model produced it, and how to verify the suggested action. **Prova diagnosen** runs the example in the browser.

On **288 PyTorch run pairs from three held-out programs**, the instrumented model reached **95.8% accuracy** and **0.859 macro-F1**. The faults were introduced under controlled conditions and both runs included optimizer-step measurements. The model found 4 of 9 layer faults and 5 of 11 regularization faults. [Benchmark and limitations](results/diagnosis_v2/RESULTS.md)

On a further 420 pairs with new fault severities, the capacity specialist found three more layer faults with no additional false alerts. Regularization remained undetected in that test. [Latest evaluation](results/diagnosis_v3/RESULTS.md)

![ModelDoctor comparing two measured UCI Rice runs, showing their validation curves and suggesting a check of the loss function.](docs/images/cpu-demo.png)

## What the demo shows

- **A + B — Check the loss function.** Two PyTorch runs use the same UCI Rice data. B deliberately uses L1 loss on its logits. ModelDoctor suggests checking the loss function and points to measurements including the logged mean gradient, which moved from 0.0002 in A to −0.0176 in B. The runs use different objectives, so their loss magnitudes need to be interpreted separately. [Demo data and provenance](data/cpu_telemetry_holdout_v1/README.md)
- **A + C — Insufficient measurements.** C contains B’s exact loss and accuracy curves with the internal measurements omitted. ModelDoctor displays the curves, leaves the cause open, and lists the measurements missing from C.

## Run the CPU demo

Use Git and Python 3.14. The demo installs NumPy and uses the logs and model already in the repository. No GPU or API key is required.

**Windows PowerShell**

```powershell
git clone --depth 1 https://github.com/CalleIsaksson/ModelDoctor.git
cd ModelDoctor
py -3.14 -m venv .venv
.\.venv\Scripts\python -m pip install numpy
.\.venv\Scripts\python web_server.py --cpu-telemetry --demo
```

<details>
<summary>macOS or Linux</summary>

```sh
git clone --depth 1 https://github.com/CalleIsaksson/ModelDoctor.git
cd ModelDoctor
python3.14 -m venv .venv
.venv/bin/python -m pip install numpy
.venv/bin/python web_server.py --cpu-telemetry --demo
```

</details>

1. Open [the local app](http://127.0.0.1:8000) and click **Körningar** (Runs).
2. Select **A - Reference** first, then **B - Investigate**. Click **Jämför valda körningar** (Compare selected runs).
3. Check the box confirming A is your reference, then click **Analysera B med A som referens** (Analyze B against A). The suggestion should say **Lossfunktion**.
4. Deselect B, select **C - Curves only**, and repeat the comparison to see which measurements are missing.

For a terminal-only check, add `--once` to the last command. Expect `Measured UCI Rice training example: loss_fault`.

## Try it with your training

Import a CSV or record epochs with the PyTorch SDK. Use a known reference from the same program and dataset split. [SDK and log format](web/README.md)

Trying ModelDoctor for the first time? Follow the demo on a fresh checkout and tell me where you got stuck, what you understood from the result, and whether it would help with a real training run. [Share first-run feedback](https://github.com/CalleIsaksson/ModelDoctor/issues/new?template=cpu-demo-feedback.yml)

[Project history](README_HISTORY.md) · [README commits](https://github.com/CalleIsaksson/ModelDoctor/commits/main/README.md) · [Run the experimental hybrid](web/README.md#experimental-llama-and-catboost-hybrid) · [Reported incident audit](results/gradient_reset_v1/RESULTS.md)
