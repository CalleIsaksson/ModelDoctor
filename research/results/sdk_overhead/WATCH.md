# Layer monitor on CUDA

## SDK 0.8 · gradient buffering and alert delivery

On an RTX 4060 Ti, PyTorch 2.13.0+cu130, we measured paired plain and monitored runs with alternating order after warmup. Each used all 60,000 MNIST training images for three epochs, AdamW and batches of 128. Each monitored run declared all parameterized layers, checked gradient norms on 1,407 steps, sampled weights on 43 steps and buffered losses in groups of 16. No alerts fired. Each row uses its own plain median. Background development work continued during measurements.

| Mode and raw trials | Pairs | Plain median | Monitored median | Overhead |
|---|---:|---:|---:|---:|
| [CNN, SDK 0.7 immediate gradients](v07_cnn.json) | 8 | 2.448 s | 3.091 s | +26.26% |
| [CNN, buffered gradients](batched_cnn.json) | 8 | 2.488 s | 2.858 s | +14.86% |
| [MLP, buffered gradients](batched_mlp.json) | 4 | 1.748 s | 2.014 s | +15.24% |
| [GRU, buffered gradients](batched_gru.json) | 4 | 2.945 s | 3.477 s | +18.05% |

**The 5% goal remains open.** Only the CNN has a matched SDK 0.7 comparison. The buffered CNN used the development build before the version bump, so its metadata still says 0.7.0. Its `batched` mode uses eight-step buffering and grouped reductions. The two optimizations were measured together.

Separate PyTorch Profiler traces cover the first 64 steps, including warmup checks. For the CNN, `cudaStreamSynchronize` counts fell from 92 to 53 (7 plain), and CUDA kernel launches from 3,520 to 3,289 (2,710 plain). The trace shows 64 grouped norm calls in place of 384 individual reductions. These are counts, not a time breakdown. Gradient scalars stay on the device until read together. Threshold and streak logic still runs on the CPU.

### When do users actually see a warning?

[Delivery results](latency.json) compare SDK 0.8 immediate and buffered gradients on the [six controlled scenarios](../silent_layers/README.md), using immediate losses to isolate gradient delivery. All 672 paired replays agreed on the first alert code, layer and measured step, including silent cases. There were 60 controls per scenario with zero alerts. These repeat a small set of injected bugs. They do not measure performance on new projects.

In each of the declared, learned and CUDA late-fault scenarios, all 48 faults were localized. The median first warning arrived on the third affected step in both modes. For the 12 zero-gradient cases per scenario it arrived on the sixth affected step with buffering, three steps later. Short runs flushed the tail on close. A buffer of eight can delay a gradient warning by up to seven further steps. No layer expectations still yielded 12/48. Learning on a faulty start yielded 24/60, versus 60/60 with a healthy reference. Buffered checks cannot reconstruct weight changes retroactively or guarantee alert order across simultaneous faults.

### Reproduce

From the repository root with the SDK installed, CUDA PyTorch, NumPy and the MNIST archive linked below, use these commands. For the first row install the SDK at 272d654 and keep the current benchmark harness.

~~~sh
python -m research.experiments.profile_watch mnist.npz baseline.json --mode declared
python -m research.experiments.profile_watch mnist.npz cnn.json --mode batched
python -m research.experiments.profile_watch mnist.npz mlp.json --mode batched --model mlp --rounds 4
python -m research.experiments.profile_watch mnist.npz gru.json --mode batched --model gru --rounds 4
python -m research.experiments.compare_delivery mnist.npz latency.json
~~~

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
