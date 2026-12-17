# Automated optimizer integration tests on three PyTorch loops

All three SDK scripts took longer than the prepared direct checks. They performed different work. There are no human debugging times or repeat-use results in this dataset. [Developer trial protocol](../../../docs/developer-trial.md)

Three agents chose and instrumented separate PyTorch loops using the SDK documentation. Each used public training data and adapted a reported optimizer symptom. The comparisons ran through the SDK uploader and local paired API over HTTP. Each tester also ran a healthy control with a separate initialization seed.

| Loop and reported symptom | Fault and healthy control | Direct check | SDK and paired diagnosis |
|---|---|---:|---:|
| CNN on [MNIST](http://yann.lecun.com/exdb/mnist/), [AMP skipping the optimizer step](https://discuss.pytorch.org/t/amp-scaler-step-never-work/156783) | The AMP scale halved. Both runs had gradients and sampled weight movement went from 90.50% to 0%. The healthy control gave no alert. | 6.99 s | 8.16 s |
| GRU on [SMS Spam Collection](https://doi.org/10.24432/C5CC84), [warmup learning rate stuck at zero](https://discuss.pytorch.org/t/learning-rate-always-zero-with-sequentiallr/171990) | Both runs had gradients and sampled weight movement went from 97.4% to 0%. The healthy control gave no alert. | 2.265 s | 3.294 s |
| MLP on [Banknote Authentication](https://archive.ics.uci.edu/dataset/267/banknote+authentication), [custom SGD stopped updating parameters](https://discuss.pytorch.org/t/custom-sgd-was-not-updating-parameters/202114) | Both runs had gradients and sampled weight movement went from 100% to 0%. The exhausted parameter iterator explained the failure. The healthy control gave no alert. | 0.042 s | 0.200 s |

With comparable logged settings, the app suggested checking the optimizer boundary in all three fault comparisons. The tester could then verify skipped AMP updates, a stuck scheduler or an exhausted optimizer iterator. A separate comparison containing the changed learning-rate schedule caused the old API to abstain with a generic missing-signals response. The healthy comparisons also surfaced that misleading message despite valid optimizer measurements.

The direct timings cover prepared manual checks. The SDK timings also measure training two runs and receiving the API response. The agents knew the fault mechanisms and used either the same prepared fault or two known variants. These timings describe the scripts. A timed study with developers debugging their own unfamiliar failures is still needed to measure time saved.

## Setup and reporting

The agents used an existing PyTorch environment and the local SDK source. The Windows Python launcher did not list an interpreter for one tester, and the sandbox's temporary directory blocked an editable install attempt. A separate fresh virtual environment successfully installed and imported the SDK after switching to `python -m venv`. That check took 14.5 seconds including the failed launcher attempt and excluded installing PyTorch. The documented Windows commands now use the selected Python interpreter.

For a developer trial, use one recent optimizer fault and one comparable healthy pair in your own training code. Record setup time and the first place you get stuck. If you have two unfamiliar faults of similar difficulty, use your usual debugging process for one and ModelDoctor for the other. Alternate the order across participants. Time each from the first look at the symptom to the first code check that the repair later verifies. Retain the order and note any differences in difficulty. Record any suggestion on the healthy pair. [Optimizer pilot feedback](https://github.com/CalleIsaksson/ModelDoctor/issues/new?template=optimizer-pilot.yml)
