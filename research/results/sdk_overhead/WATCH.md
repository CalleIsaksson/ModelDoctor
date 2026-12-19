# Local monitor on CUDA

Three epochs of a two-convolution classifier on the 60,000 MNIST training images, AdamW, batch size 128. PyTorch 2.13.0+cu130 on an RTX 4060 Ti. Each mode ran a warm-up and six timed trials in balanced order. Timing includes optimizer hooks, any loss observations and final CUDA synchronization.

| Mode | Median time | Observed range |
|---|---:|---:|
| Plain PyTorch | 2.622 s | 2.32–2.73 s |
| Optimizer hooks | 2.503 s | 2.36–2.60 s |
| Hooks and loss checked on every batch | 2.746 s | 2.42–2.95 s |

The full monitor added **4.7%** relative to the plain median in this run. The ranges overlap. The lower hooks-only median is consistent with timing variability. Do not infer a speedup or a general overhead bound from this test.

Each monitored trial sampled 28 of 1,407 optimizer steps. Every-batch loss monitoring also checked 1,407 scalar losses. No alerts fired in these healthy trials. These are repeated timings with the same seed. They do not measure error detection accuracy or the false alarm rate on other projects. This benchmark uses the watch API, separate from the [StepProbe benchmark](RESULTS.md).

Run from the repository root with the SDK installed, CUDA PyTorch, NumPy and an [MNIST archive](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz).

~~~sh
python -m research.experiments.benchmark_watch path/to/mnist.npz
~~~

[Raw trials](watch.json)
