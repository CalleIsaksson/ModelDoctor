# Live monitoring beta · SDK 0.6.1

The goal is to help a PyTorch developer identify the first correct check faster on their own training loop. The live monitor uses local measurements and rules. Paired CSV analysis is a separate workflow.

## Engineering

- [x] Verify a pinned GitHub install and [both offline demos](../sdk/README.md) outside the source directory.
- [x] Test startup, late faults and healthy controls on an MLP, CNN and GRU. [Results](../research/results/silent_layers/README.md)
- [x] Detect collapsed gradients between weight checks for declared layers.
- [x] Compare no expectations, explicit layers, same-run learning and a separate healthy reference.
- [x] Run a later fault test on CUDA with different seeds and record false alarms.
- [x] Record [runtime cost](../research/results/sdk_overhead/WATCH.md) and include a feedback report without names or measured values.
- [ ] Reduce overhead toward 5% with expected layers enabled. Repeat timings on multiple architectures and rerun the same fault and control cases after each change.
- [ ] Publish a verified PyPI distribution after selecting a package name. Use the pinned GitHub installation until then.

## Field validation

- [ ] Three independent developers install without coaching and test their own code. Record installation failures and setup time.
- [ ] Collect a known-good run and a reproducible incident per developer. Verify each suspected cause by correcting it and replaying the run.
- [ ] Compare time to the first correct check against usual debugging on comparable incidents. Alternate which method goes first. Record missed issues and false alarms even if the developer stops early.
- [ ] Publish aggregate findings with participant count, denominators, limitations and consent.

[Beta instructions](../sdk/README.md#try-the-beta-on-your-own-code) · [Optional public feedback](https://github.com/CalleIsaksson/ModelDoctor/issues/new?template=live-monitor.yml)

Keep private code, logs, layer names and project identifiers local. Count repeated seeds as repetitions of the same incident. Automated replays do not count as external users.
