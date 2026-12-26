# GPU benchmarks beyond MNIST

ModelDoctor 0.9 was tested on seven eager PyTorch training loops on an RTX 4060 Ti using PyTorch 2.13.0+cu130. All experiments use public training data and controlled injections. The experiments measure diagnosis and cost. External debugging time and field accuracy remain unmeasured.

The 56-step tests use three seeds for healthy timing and three different seeds for faults. Plain and monitored healthy runs alternate order after warmup and share seed, data and optimizer. We report the ratio of medians. Additional VRAM is the difference of the median peak PyTorch allocations above the pre-training allocation. A separate 18-step healthy run creates the parameter reference. The monitor buffers eight gradient and 16 loss measurements. Time covers observer attachment, training, final flush and CUDA synchronization.

Each fault starts at step 25 in one parameter and persists until the end. We remove its gradient, zero it or set its optimizer group's learning rate to zero. A correct first warning must identify the injected symptom and layer. Affected steps count how far training progressed by the time the callback received that warning, including any buffering.

| Workload | Overhead | Extra peak VRAM | Correct first warning | Healthy runs with alerts | Affected steps to alert | Wrong layer in first alert |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-18 · CIFAR-10 | +5.6% | +0.488 MiB | 9/9 | 0/3 | 3–8 | 0 |
| ResNet-50 · CIFAR-100 | +2.8% | +1.265 MiB | 9/9 | 0/3 | 3–8 | 0 |
| Transformer · WikiText-2 | +19.2% | +0.227 MiB | 9/9 | 0/3 | 3–8 | 0 |
| BERT fine-tuning · IMDb | +49.1% | +0.156 MiB | 9/9 | 0/3 | 3–8 | 0 |
| LSTM · Jena climate | +24.5% | +0.082 MiB | 9/9 | 0/3 | 3–8 | 0 |
| Autoencoder · Fashion-MNIST | +33.6% | +0.065 MiB | 9/9 | 0/3 | 3–8 | 0 |
| LoRA · WikiText-2 | +20.5% | +0.019 MiB | 9/9 | 0/3 | 3–8 | 0 |

The [per-run records](faults.json) show 63 of 63 injected cases localized and zero alerts in 21 healthy runs. These are three repeated fault mechanisms. The pretrained BERT has two encoder blocks and is fine-tuned with embeddings and the first block frozen. The LoRA test uses rank-eight adapters on the output layer of a small Transformer trained for 64 steps before the benchmark. Inputs are small slices of each dataset. ResNet-18 and ResNet-50 use CIFAR-sized stems.

CUDA kernels used their normal settings for timing. The last ResNet batch losses varied across matched runs. In a separate deterministic 12-step probe, plain and monitored runs matched for both ResNets.

## Longer healthy runs

These 256-step runs quantify overhead after the dense startup checks. See [all measurements](long_runs.json).

| Workload | Overhead | Extra peak VRAM | Healthy runs with alerts |
|---|---:|---:|---:|
| Autoencoder · Fashion-MNIST | +13.4% | +0.065 MiB | 0/3 |
| BERT fine-tuning · IMDb | +20.4% | +0.160 MiB | 0/3 |
| ResNet-18 · CIFAR-10 | +2.9% | +0.488 MiB | 0/3 |

The 5% goal was met on the 56-step ResNet-50 and 256-step ResNet-18 workloads. Several other models still exceeded it. Only one GPU was used. The additional MNIST replay matched the first finding in all 672 cases between immediate and buffered delivery. [Delivery results](mnist_gradient_delivery.json)

## Checking a known suspect layer

In two more 256-step repetitions per workload, we limited gradient expectations to the task head. Weight checks still sampled other layers. In that scope, we localized 18 of 18 injected head faults, with zero alerts in six healthy runs. This targeted test gives no assurance for faults in other layers.

| Workload | Overhead | Extra peak VRAM | Correct first warning |
|---|---:|---:|---:|
| ResNet-18 · CIFAR-10 | +1.7% | +0.283 MiB | 6/6 |
| BERT fine-tuning · IMDb | +5.9% | +0.098 MiB | 6/6 |
| Autoencoder · Fashion-MNIST | +14.1% | +0.045 MiB | 6/6 |

For a similar investigation, set `expected_layers` to the suspect module. The [raw records](focused_runs.json) use a healthy parameter reference limited to the specified head. Full training overhead and broad coverage remain separate decisions.

## Log watcher comparison

We also replayed the same printed losses from 21 fault runs and seven healthy runs through the published mldoct 1.0.0 watchdog. Its log check produced no warnings in either group. ModelDoctor had direct access to optimizer groups and gradients, and localized all 21 cases in those replays. The watchdog saw one scalar loss per batch. This measures the difference in available signals under this setup. Static checks, memory features and end-to-end watchdog overhead were outside the comparison. The [earlier replay](../silent_layers/README.md#what-the-log-watcher-saw) verifies positive controls for visible scalar failures.

## Reproduce

Install the SDK and matching CUDA PyTorch, torchvision, transformers, Pillow, NumPy and pyarrow. Download the files in [the input manifest](inputs.json) to a local directory, preserving relative paths and checking SHA-256. For the optional watchdog comparison, install Rich and download the pinned mldoct wheel. The protocol expects each Parquet file to contain only its original training split.

~~~sh
python -m research.experiments.monitor_workloads data/monitor_workloads faults.json --steps 56 --rounds 3 --watchdog-wheel mldoct-1.0.0-py3-none-any.whl
python -m research.experiments.monitor_workloads data/monitor_workloads extended.json --models autoencoder bert resnet18 --steps 256 --rounds 3 --skip-faults
python -m research.experiments.monitor_workloads data/monitor_workloads focused.json --models autoencoder bert resnet18 --steps 256 --rounds 2 --focus-head
~~~
