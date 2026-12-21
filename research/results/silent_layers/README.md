# Silent layer checks

We injected five faults into the encoder of an MLP, a CNN and a GRU on real MNIST images. The head remained trainable. Each model used four seeds. For each run we scored the first alert against the expected symptom and module. A zero-rate hit additionally required measured zero learning rate. Any alert on a control counted as a false alarm.

## SDK 0.6.1 · effect of layer expectations

The first alert must identify the right layer and symptom **after** the fault starts. These controlled comparisons reuse fault types and architectures. The CPU test starting at step 25 was used for development. The CUDA run uses four different seeds and a later onset. No developer productivity or field accuracy was measured.

| How layers were selected | First faulty step / total | Correct first alert | Control runs with alerts | Median step among hits |
|---|---:|---:|---:|---:|
| [No layer expectations](undeclared_24.json) | 25 / 30 | 12/48 | 0/60 | 27 |
| [Explicit names](declared_24.json) | 25 / 30 | 48/48 | 0/60 | 27 |
| [Learn from first 16 steps](learned_24.json) | 25 / 30 | 48/48 | 0/60 | 27 |
| [Learn from first 16 steps, CUDA](learned_cuda_61.json) | 62 / 67 | 48/48 | 0/60 | 64 |
| [Learn when the fault already exists](learned_0.json) | 1 / 30 | 24/60 | 0/60 | 2 |
| [Reuse a healthy run's layer names](reference_0.json) | 1 / 30 | 60/60 | 0/60 | 3 |

Without expectations only the zero learning rate was localized in the delayed test. Automatic sampling now reads gradient norms for expected layers at every step. This recovers the 12 zero-gradient cases missed in SDK 0.5 and adds [CUDA overhead](../sdk_overhead/WATCH.md). Other layers still use sampled checks.

The startup test includes a fifth fault, omission from the optimizer. Learning on a faulty run missed the detached, frozen and zero-gradient cases. We repeated that test with a separate healthy reference (seed 191, 16 steps) for each architecture and planned training policy. Intentional freezing and training with a second optimizer have their own matching references. Only layer names are reused. The test assumes you know which modules are intentionally excluded. Changing the training policy mid-run can trigger false alarms.

### Reproduce the comparisons

Use the MNIST archive and setup below. Add `--output report.json` to save a report. The first two runs used 57ab810 with the new harness. The remaining runs use the same gradient logic with learning enabled.

~~~sh
python -m research.experiments.silent_layers mnist.npz --onset 24 --steps 30 --no-expectations
python -m research.experiments.silent_layers mnist.npz --onset 24 --steps 30
python -m research.experiments.silent_layers mnist.npz --onset 24 --steps 30 --learn-steps 16
python -m research.experiments.silent_layers mnist.npz --onset 61 --steps 67 --learn-steps 16 --device cuda --seeds 103 127 149 163
python -m research.experiments.silent_layers mnist.npz --steps 30 --learn-steps 16
python -m research.experiments.silent_layers mnist.npz --steps 30 --reference-steps 16
~~~

## Historical SDK 0.5 automatic checks

| Fault starts / run length | Correct first alert and layer | Controls with alerts | Median alert step among hits |
|---|---:|---:|---:|
| [1 / 10](auto_0.json) | 60/60 | 0/60 | 3 |
| [5 / 10](auto_4.json) | 48/48 | 0/60 | 7 |
| [25 / 30](auto_24.json) | 36/48 | 0/60 | 27 |
| [25 / 30 with every_n_steps=1](debug_24.json) | 48/48 | 0/60 | 27 |
| [34 / 110](auto_33.json) | 48/48 | 0/60 | 36 |

The new default checks steps 1–16 and one step per subsequent 50-step block. A change in a Python numeric learning rate's zero status or in the gradient availability or frozen state of an expected layer also triggers a check. Suspicions get immediate follow-ups.

In the 30-step run, all 12 misses were zero-valued gradients. The tensors still existed and the next scheduled check was at step 51. A full replay with every step checked recovered them. In the 110-step run those faults were first reported at step 53. Median timing hides this delay. No unassisted developer trials are included.

## Historical SDK 0.4

| Test | Correct first alert and layer | Controls with alerts | Median alert step among hits |
|---|---:|---:|---:|
| [10 steps, original sampling](before_short.json) | 24/60 | 0/60 | 1 |
| [10 steps, immediate follow-up](short.json) | 60/60 | 0/60 | 3 |
| [160 steps, original sampling](before_long.json) | 60/60 | 0/60 | 131 |
| [160 steps, immediate follow-up](long.json) | 60/60 | 0/60 | 3 |
| [33 healthy steps then a fault, fresh seeds](delayed.json) | 48/48 | 0/60 | 53 |
| [10 steps, fault after 4 healthy steps, default sampling](gap_50.json) | 0/48 | 0/60 | — |
| [Same late faults, checking every step](gap_1.json) | 48/48 | 0/60 | 7 |

The improvement targets a failure seen in the original short test. We reused those cases for development. The delayed and gap rows use four new seeds and four fault types. Optimizer membership is fixed at startup so omission was excluded from the delayed test. Step 53 is the twentieth affected step. The random sampling schedule has a fixed seed. A fault that starts and ends between checks can escape detection.

The five faults are omitted optimizer parameters, zero learning rate, a detached encoder, a frozen encoder and zero gradients. Controls cover healthy training, two-step warmup at zero, intentional freezing, a second optimizer and two-batch accumulation. The caller declares which layers should train and which are managed elsewhere. Controls with intentional exclusions reflect correct configuration. This suite is 5 repeated fault mechanisms, not 60 unrelated bugs. It cannot establish field accuracy or time saved. The live checks use deterministic rules, separate from the paired ML benchmark.

In the gap test the first sample was healthy and training ended before the next scheduled check. Follow-up sampling only begins after an observed anomaly. Use every step for debugging short runs. These results concern optimizer checks. Loss observations still cover every submitted value.

## What the log watcher saw

We replayed one printed training loss per batch from the 10-step runs through the published [mldoct 1.0.0](https://pypi.org/project/mldoct/1.0.0/) watchdog. Its log checks raised zero alerts on 60 silent faults and zero on 60 controls. Both tools caught standalone NaN and infinity. Only mldoct warned on a standalone finite loss of 20,000. Whether a large finite loss is a problem depends on the objective.

This compares available signals. ModelDoctor had access to parameters, gradients, optimizer groups and layer expectations. The watchdog saw plain training loss lines, without validation or layer telemetry. The harness substitutes recorded stdout for the subprocess, captures alert panels and disables VRAM polling. It does not evaluate static linting, corrective actions, overall tool quality or comparative runtime. [Per-case outputs and positive controls](watchdog.json)

## Reproduce

From the repository root, install the SDK in an environment with PyTorch and NumPy. Use the [MNIST archive](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) with x_train and y_train. Historical rows use the harness at 7781159 with the monitor from f4e60fa for original sampling or 7781159 for immediate follow-up. The optional replay requires Rich and the matching wheel. Its SHA-256 is checked before import.

~~~sh
python -m research.experiments.silent_layers mnist.npz --steps 10
python -m research.experiments.silent_layers mnist.npz --onset 24 --steps 30
python -m research.experiments.silent_layers mnist.npz --onset 24 --steps 30 --interval 1
python -m research.experiments.silent_layers mnist.npz --onset 33 --steps 110
python -m research.experiments.silent_layers mnist.npz --onset 4 --steps 10
python -m pip download --only-binary=:all: --no-deps mldoct==1.0.0
python -m research.experiments.compare_watchdog mnist.npz mldoct-1.0.0-py3-none-any.whl
~~~
