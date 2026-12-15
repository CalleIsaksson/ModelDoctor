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
python -m experiments.benchmark_sdk_overhead path/to/mnist.npz
```
