# ModelDoctor

**Open-source PyTorch beta.** ModelDoctor warns when a layer stops learning while the rest of the model keeps training. The warning names the parameter when the measurements support it and suggests what to check first. It runs locally on one CPU or CUDA GPU. Your training data stays on your machine, and setup requires no account.

[Install and run the offline demo](sdk/README.md#first-diagnosis) · [Test on your own PyTorch loop](docs/developer-trial.md)

The demo saves a healthy run as a reference, then deliberately disconnects the encoder weight. At optimizer step 3, ModelDoctor points to `encoder.weight` and suggests checking `detach()`. The bias and head keep updating.

[![Two terminal views showing falling loss and a disconnected encoder weight](docs/media/modeldoctor-live-demo.png)](https://raw.githubusercontent.com/CalleIsaksson/ModelDoctor/main/docs/media/modeldoctor-live-demo.mp4)

[Watch the 30-second demo](https://raw.githubusercontent.com/CalleIsaksson/ModelDoctor/main/docs/media/modeldoctor-live-demo.mp4) · [Checks and limits](sdk/README.md#extra-checks-for-debugging)

**On your own code**, wrap training in `md.watch(model, optimizer, report=True)`. The monitor learns which parameters get gradients during a healthy start. For faults that may exist from step one, save and reuse a healthy reference.

**Try a hidden failure.** Run `python -m modeldoctor_client.demo --split`. The bias still moves while the weight stops. The demo identifies the affected parameter, restores its learning rate and verifies the next three updates.

**What the checks cover.** ModelDoctor can point to a disconnected or stalled parameter even when its layer still updates other parameters. See the [fault tests and GPU measurements](research/results/monitor_workloads/README.md), [monitoring profiles](research/results/monitor_profiles/README.md), [beta checklist](docs/MONITOR_BETA.md), and [developer pilot](docs/developer-trial.md).

[Monitor your own loop](sdk/README.md) · [Report a missed issue or false alarm](https://github.com/CalleIsaksson/ModelDoctor/issues/new?template=live-monitor.yml) · [GPU timings and limitations](research/results/sdk_overhead/WATCH.md)

## Analyze existing CSV files

ModelDoctor flags numerical failures in a single training log and compares two PyTorch runs to suggest what to check next.

**Try one log.** Open the [app](https://modeldoctor-lab.tommy491567.chatgpt.site/) and choose **Se ett NaN-fel i en enda logg** or upload [this three-row CSV](examples/non_finite.csv). The example records a NaN at epoch 14 after a loss of 0.4281. The logged gradient norm jumps from 2.31 to 1847.62. Check the learning rate, gradient scale and mixed precision. These are possible causes. Only the measurements are known.

[Open ModelDoctor](https://modeldoctor-lab.tommy491567.chatgpt.site/) and choose **Prova diagnosen** for the measured example or **Jämför två loggar** to try your own CSVs. The website analyzes them in your browser and displays a suggestion, a check, and the measurements behind it. Use the local CPU server below to try the PyTorch SDK and optimizer-step diagnosis.

On 420 controlled pairs from three held-out PyTorch programs, the instrumented Python model reached **84.8% accuracy** and **0.702 macro-F1**. It correctly diagnosed **97 of 160** labelled faults, including **11 of 44** layer faults and **0 of 26** regularization faults. It made one false alert on 260 controls. Three independently reported PyTorch update failures also produced the expected optimization suggestion in reduced SDK reproductions. [Results by route and diagnosis](research/results/DIAGNOSTIC_ROUTES.md)

## Where to start in the code

The [local server](src/modeldoctor/api/web_server.py) serves [the web app](web/dist/) and calls [the diagnosis service](src/modeldoctor/api/web_service.py). The CPU demo needs the runtime, SDK, bundled models and example data. Training scripts and evaluation reports live under [research](research/README.md). [Repository map](docs/layout.md)

## What the demo shows

- **A + B — Check the loss function.** Two PyTorch runs use the same UCI Rice data. B deliberately uses L1 loss on its logits. ModelDoctor suggests checking the loss function and points to measurements including the logged mean gradient, which moved from 0.0002 in A to −0.0176 in B. The runs use different objectives, so their loss magnitudes need to be interpreted separately. [Demo data and provenance](data/cpu_telemetry_holdout_v1/README.md)
- **A + C — Insufficient measurements.** C contains B’s exact loss and accuracy curves with the internal measurements omitted. ModelDoctor displays the curves, leaves the cause open, and lists the measurements missing from C.

## Run the CPU demo

Use Git and Python 3.12 or newer. The demo uses NumPy and the logs and model already in the repository. No GPU or API key is required.

**Windows PowerShell**

```powershell
git clone --depth 1 https://github.com/CalleIsaksson/ModelDoctor.git
cd ModelDoctor
python -m venv .venv
.\.venv\Scripts\python -m pip install numpy
.\.venv\Scripts\python web_server.py --demo
```

<details>
<summary>macOS or Linux</summary>

```sh
git clone --depth 1 https://github.com/CalleIsaksson/ModelDoctor.git
cd ModelDoctor
python3.12 -m venv .venv
.venv/bin/python -m pip install numpy
.venv/bin/python web_server.py --demo
```

</details>

1. Open [the local app](http://127.0.0.1:8000) and click **Körningar** (Runs).
2. Select **A - Reference** first, then **B - Investigate**. Click **Jämför valda körningar** (Compare selected runs).
3. Check the box confirming A is your reference, then click **Analysera B med A som referens** (Analyze B against A). The suggestion should say **Lossfunktion**.
4. Deselect B, select **C - Curves only**, and repeat the comparison to see which measurements are missing.

For a terminal-only check, add `--once` to the last command. Expect `Measured UCI Rice training example: loss_fault`.

## Try it with your training

Keep the CPU server running. In an environment with PyTorch, run `python -m pip install -e sdk` and `python -m examples.pytorch_runs` from the repository root. The example runs two actual training loops, shows the optimization diagnosis, and leaves both logs in **Körningar** for inspection. Use the same hooks around optimizer steps in your own loop. [SDK and log format](web/README.md#measure-optimizer-steps-in-pytorch)

Trying ModelDoctor for the first time? Follow the demo on a fresh checkout and tell me where you got stuck, what you understood from the result, and whether it would help with a real training run. [Share first-run feedback](https://github.com/CalleIsaksson/ModelDoctor/issues/new?template=cpu-demo-feedback.yml)

Using the optimizer probe on your own PyTorch loop? Share the first check that helped, how long it took and what the app said on a healthy run pair. [Join the developer trial](docs/developer-trial.md) · [Three automated integration checks](research/results/optimizer_pilot/RESULTS.md)

[Project history](docs/README_HISTORY.md) · [README commits](https://github.com/CalleIsaksson/ModelDoctor/commits/main/README.md) · [Run the experimental hybrid](web/README.md#experimental-llama-and-catboost-hybrid) · [Reported incident audit](research/results/gradient_reset_v1/RESULTS.md)
