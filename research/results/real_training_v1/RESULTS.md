# Evaluating on published training runs and a reported MNIST error

## Early warnings on archived PD1 runs

I trained CatBoost on 3,094 pairs of archived training runs and calibrated the warning thresholds on 2,054 pairs. The data came from the unmatched second collection phase of PD1. Training used CIFAR-10, Fashion-MNIST and SVHN. Development used CIFAR-100 and MNIST. ImageNet and the One Billion Word Language Modeling Benchmark (LM1B) were reserved for evaluation. [PD1 data and license](https://github.com/google-research/hyperbo#pd1-benchmark) · [Study](https://arxiv.org/abs/2109.08215)

Each pair used completed runs with the same model, dataset, batch size, fixed recipe and measurement grid. The pair was formed deterministically from the recorded settings. The initial rates differed by a factor of at least two, with bounds on differences in decay and momentum. Each source run appears in at most one pair. The models saw relative loss and error statistics from the first quarter of observation checkpoints. A warning was correct if the target's validation error exceeded the reference's by five percentage points on average across the final three checkpoints.

| Model on the full reserve | Correct warnings | Precision | Recall |
|---|---:|---:|---:|
| Early validation error gap | 760 of 911 | 83.4% | 91.6% |
| CatBoost with early validation curves | 735 of 850 | 86.5% | 88.6% |

The validation-only CatBoost had higher warning precision and lower recall. It was right in 525 of 635 warnings on 1,551 ImageNet pairs and 210 of 215 on 680 LM1B pairs. LM1B lacks the corresponding training curves. On the 1,551 ImageNet pairs, the experimental model with early training curves, validation curves and settings was right in 530 of 638 warnings. See [frozen inputs and thresholds](pd1_freeze.json) and [per-pair scores](pd1_reserved.json).

This tests early prediction of later underperformance. The source experiments vary several optimizer settings and the target may also differ in its realized seed. Diagnosis and causal attribution need additional evidence. The deployed hybrid continues to use its existing CatBoost specialist.

## Reported missing gradient reset on MNIST

I reimplemented the reported convolutional classifier and isolated the suggested gradient reset. Both versions use the reported architecture, Adam at 0.01, five epochs and batches of 30. The replay uses standard intensity scaling, 3,000 original MNIST training images, 600 separate logged validation images and a fixed 2,000-image assessment subset from the official test partition. These are new measurements at three seeds for one incident. [Original question and suggested fix](https://stackoverflow.com/questions/60335387/pytorch-mnist-example-not-converge) · [MNIST](https://keras.io/api/datasets/mnist/)

| Seed | Assessment accuracy before | After resetting gradients |
|---|---:|---:|
| 7 | 10.3% | 94.1% |
| 42 | 11.7% | 92.7% |
| 113 | 11.7% | 90.4% |

The CPU classifier pointed to initialization on all three seeds. The step model withheld a suggestion. The Llama telemetry fallback withheld a suggestion in all three offline comparisons. The missing reset leaves gradients attached and weights moving, which the current step measures can also observe in healthy training. [Replay and CPU predictions](mnist_replay.json) · [Llama predictions](mnist_llama.json)

## Reproduce the experiments

Use the [PD1 archive](https://storage.googleapis.com/gresearch/pint/pd1.tar.gz) and [Keras MNIST archive](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz). Run in a fresh checkout with NumPy, CatBoost, scikit-learn and PyTorch. The scripts use exclusive output files. Set aside the corresponding tracked result files in the reproduction checkout before rerunning them. The optional Llama command requires the saved local adapter and head.

```powershell
python -m research.experiments.fit_pd1_outcomes fit path/to/pd1.tar.gz
python -m research.experiments.fit_pd1_outcomes reserved path/to/pd1.tar.gz
python -m research.experiments.replay_mnist_zero_grad --mnist path/to/mnist.npz
python -m research.experiments.replay_mnist_zero_grad --llama
```

The PD1 per-pair results are derived from published measurements by Zi Wang and colleagues under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original archives and model weights are stored locally.
