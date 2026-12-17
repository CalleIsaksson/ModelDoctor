# Sampling optimizer steps on CUDA

**One measurement per block of 50 steps** added 2.7% to median SDK time (3.6% vs plain training) on this workload. It detected both controlled failures. This is a starting point for monitoring long epochs. Use every step for debugging short or rare failures.

| Mode | Median seconds | Extra vs SDK | No updates | Every second update skipped | Healthy alert |
|---|---:|---:|---|---|---|
| Plain PyTorch | 3.778 | — | — | — | — |
| SDK only | 3.810 | — | — | — | — |
| Every step | 5.864 | 53.9% | Detected | Detected | No |
| Block of 10 | 4.084 | 7.2% | Detected | Detected | No |
| Block of 50 | 3.914 | 2.7% | Detected | Detected | No |
| Block of 100 | 3.944 | 3.5% | Detected | Missed | No |

Six warmed, rotated timing trials per mode on the RTX 4060 Ti, PyTorch 2.13.0+cu130, five epochs over all 60,000 MNIST training images with a two-convolution AdamW classifier and batches of 128. Timings include local logging and queued CUDA work. HTTP is stubbed. Only StepProbe is enabled. Counters stay on the GPU until the epoch ends. The separate gradient reset probe was excluded.

For each interval, the frozen step classifier compared the same healthy reference with two controlled skips and a fresh-seed healthy control. These are three cases per mode, too few for a population accuracy estimate. No cutoff was tuned. The first fixed-stride version missed the periodic fault at both 10 and 50 steps. We used that observation to change the sampler and reran the same cases. The new schedule measures step one of every epoch and selects one position per subsequent block using a private seeded generator. A partial final block may contribute no sample. Isolated or periodic faults can still go unseen.

[Raw trials](sampling.json) · [Initial fixed stride](fixed_stride.json)

## Original baseline before sampling

# SDK overhead on CUDA

A two-convolution classifier trained on all 60,000 MNIST training images for five epochs with AdamW and a batch size of 128. The benchmark ran on an NVIDIA GeForce RTX 4060 Ti using PyTorch 2.13.0 with CUDA 13.0. It warmed up all three configurations and rotated their order across three trials. Wall time includes local SDK logging and completion of queued CUDA work. The uploader used a stub to isolate local logging and measurement from HTTP latency.

| Configuration | Trial 1 | Trial 2 | Trial 3 | Median |
|---|---:|---:|---:|---:|
| Plain PyTorch | 4.261 s | 4.422 s | 3.804 s | 4.261 s |
| SDK, one loss per epoch | 3.704 s | 4.525 s | 3.953 s | 3.953 s |
| SDK and StepProbe at every optimizer step | 6.303 s | 6.746 s | 6.601 s | 6.601 s |

With the probe, the median rose by **2.648 s (67%)** relative to the SDK-only runs. The SDK-only and plain training times overlapped across trials. Mean loss in the final epoch was approximately 0.0344 in each configuration. This is one small model and one GPU. Overhead depends on model structure, update speed and the number of sampled steps.

A separate 1,000-epoch full-telemetry fixture submitted **386,879,601 bytes** to local writes. The final CSV and JSON files totalled **770,218 bytes**, a ratio of about **502×**. The measurement counts UTF-8 bytes passed to the snapshot writer, including the final status snapshot. Storage caching and physical drive writes are outside this measurement.

Run the benchmark from the repository root in an environment with PyTorch CUDA and NumPy. Use the original MNIST archive with `x_train` and `y_train`. [MNIST archive](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz)

```sh
python -m research.experiments.benchmark_sdk_overhead path/to/mnist.npz
```
