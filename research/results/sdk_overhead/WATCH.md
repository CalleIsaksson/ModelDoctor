# Layer monitor on CUDA

## SDK 0.6.0 · cost of checking three CNN layers

[Eight rotated trials per mode](declared_cnn.json) on an RTX 4060 Ti, PyTorch 2.13.0+cu130, AdamW, three epochs, all 60,000 MNIST training images. All monitor modes used a 16-loss buffer. No alerts were recorded. Background development tasks continued during the test.

| Mode | Median elapsed | Overhead | Weight checks / 1,407 steps |
|---|---:|---:|---:|
| Plain training | 2.292 s | — | — |
| No layer expectations | 2.431 s | +6.1% | 43 |
| All three layers declared | 2.883 s | +25.8% | 43 |
| All three declared, every step | 3.839 s | +67.5% | 1,407 |

Declaring layers adds a gradient norm reduction and a device read between weight checks. The extra cost exceeds the 5% target. Try a short replay first. These numbers cover one small CNN and exclude learning the layer list. Other architectures and fewer declared layers need separate measurements.

~~~sh
python -m research.experiments.benchmark_watch path/to/mnist.npz --model cnn --compare-layers
~~~

## Automatic sampling (SDK 0.5 development build b82d8c2)

[Raw CNN measurements](auto_cnn.json) from eight rotated trials per mode on the RTX 4060 Ti using the same MNIST protocol below. Median times were 2.403 s plain, 2.435 s with layer checks (+1.3%), 2.564 s with immediate losses (+6.7%) and 2.552 s with buffered losses (+6.2%). Both loss modes exceeded the 5% goal in this run. Other development work ran concurrently.

The monitor checked 43 of 1,407 steps, with zero alerts. No expected layers were declared. These timings exclude the additional gradient availability checks for declared layers. Only the CNN was remeasured. Use the command below with the current SDK for automatic sampling.

## SDK 0.4 at 7781159

Median elapsed time over eight rotated trials per configuration. Each row links to the raw runs. Percentages use plain training on the same architecture as the baseline.

| Network | Plain PyTorch | Layer checks | Layers + immediate loss | Layers + 16-loss buffer |
|---|---:|---:|---:|---:|
| [CNN](layers_cnn.json) | 2.815 s | 2.849 s (+1.2%) | 3.021 s (+7.3%) | 2.943 s (+4.5%) |
| [MLP](layers_mlp.json) | 1.963 s | 1.929 s (-1.7%) | 2.222 s (+13.2%) | 2.070 s (+5.4%) |
| [GRU](layers_gru.json) | 3.200 s | 3.225 s (+0.8%) | 3.735 s (+16.7%) | 3.295 s (+2.9%) |

The 5% overhead target was met on two of three architectures with buffered loss checks. Immediate per-batch loss checks exceeded it on all three. The lower MLP hooks-only median is within the timing variation and does not establish a speedup. Other development tasks ran on the machine during benchmarking. These results are illustrative, not performance guarantees.

Each run used an RTX 4060 Ti, PyTorch 2.13.0+cu130, AdamW, three epochs on all 60,000 MNIST training images and batches of 128. We warmed up each mode before measurement. Timing covers attachment, training, flushing and CUDA synchronization. The GRU processes image rows as a sequence. Each monitored run sampled 28 of 1,407 steps, with zero alerts. These repeated healthy runs use one seed. Follow-up checks on suspected faults may increase cost.

The immediate and buffered modes both checked 1,407 losses. Buffering can delay a warning by up to 15 subsequent loss observations. Close or flush to check the tail. These timings exclude every-step debugging, activation hooks, accumulation checks and AMP scale checks. See [detection results and misses](../silent_layers/README.md).

With the SDK installed, CUDA PyTorch, NumPy and an [MNIST archive](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz), run this command for each of cnn, mlp and gru.

~~~sh
python -m research.experiments.benchmark_watch path/to/mnist.npz --model cnn
~~~

## Historical baseline before layer monitoring

Three epochs of a two-convolution classifier on the 60,000 MNIST training images, AdamW, batch size 128. PyTorch 2.13.0+cu130 on an RTX 4060 Ti. Each mode ran a warm-up and six timed trials in balanced order. Timing includes optimizer hooks, any loss observations and final CUDA synchronization.

| Mode | Median time | Observed range |
|---|---:|---:|
| Plain PyTorch | 2.622 s | 2.32–2.73 s |
| Optimizer hooks | 2.503 s | 2.36–2.60 s |
| Hooks and loss checked on every batch | 2.746 s | 2.42–2.95 s |

The full monitor added **4.7%** relative to the plain median in this run. The ranges overlap. The lower hooks-only median is consistent with timing variability. Do not infer a speedup or a general overhead bound from this test.

Each monitored trial sampled 28 of 1,407 optimizer steps. Every-batch loss monitoring also checked 1,407 scalar losses. No alerts fired in these healthy trials. These are repeated timings with the same seed. They do not measure error detection accuracy or the false alarm rate on other projects. This benchmark uses the watch API, separate from the [StepProbe benchmark](RESULTS.md).

[Original trials](watch.json)
