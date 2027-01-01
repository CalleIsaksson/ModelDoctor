# Live monitoring beta · SDK 0.11.3

The goal is to help a PyTorch developer identify the first correct check faster on their own training loop. The live monitor uses local measurements and rules. Paired CSV analysis is a separate workflow.

## Live checks

- [x] Localize stalled layers, missing optimizer members and zero-rate parameters hidden by other updates.
- [x] Check gradient collapse in expected layers and non-finite values in selected forward outputs.
- [x] Check residual gradients and microbatch counts at declared accumulation boundaries.
- [x] Track scale drops without optimizer calls on CPU and CUDA with a single AMP scaler.
- [x] Flag fully silent ReLU outputs and sustained inactivity of a group of channels.
- [x] Warn when observed CUDA allocations reach a user-specified budget.

See the [opt-in checks and limits](../sdk/README.md#extra-checks-for-debugging) and [regression cases](../tests/test_watch_live.py). Automatic code edits and batch resizing remain deferred. Users control all training changes.

- [x] Detect a stopped parameter within an otherwise active layer and verify weight-sampling misses.
- [x] Save and reload a healthy parameter reference and show a terminal report.
- [x] Exercise optional Trainer and Lightning callbacks on real optimizer steps and interrupted jobs. Verify timing parity against eager PyTorch.
- [x] Report residual gradients for sparse embeddings on CPU and CUDA. Clear a missing-step incident when a subsequent optimizer call completes.
- [x] Reject saving a reference when a buffered loss or gradient warning is pending.
- [x] Probe large weights with rotating blocks and report provisional evidence.
- [x] Share exact verification fairly between weights that exceed the combined budget. Preserve per-parameter evidence across steps.
- [x] Discount stale gradient peaks based on elapsed optimizer steps and test collapses across step 32 and 64.
- [x] Report zero-rate and positive-rate stalls together when they affect the same layer.
- [x] Export incident histories with parameter recovery, all open findings and bounded cleared history. Show exact versus sampled weight coverage.
- [x] Publish a [30-second demo](media/README.md) using measurements from an actual local run.
- [x] Rank suggested checks using optimizer and gradient evidence.

## Engineering

- [x] Verify a pinned GitHub install and [all three offline demos](../sdk/README.md) outside the source directory.
- [x] Test startup, late faults and healthy controls on an MLP, CNN and GRU. [Results](../research/results/silent_layers/README.md)
- [x] Detect collapsed gradients between weight checks for declared layers.
- [x] Compare no expectations, explicit layers, same-run learning and a separate healthy reference.
- [x] Run a later fault test on CUDA with different seeds and record false alarms.
- [x] Record [runtime cost](../research/results/sdk_overhead/WATCH.md) and include a feedback report without names or measured values.
- [x] Measure first alerts, false alarms, delivery time, overhead and extra GPU memory on seven [workloads beyond MNIST](../research/results/monitor_workloads/README.md).
- [x] Replay the measured training losses through a pinned log watcher.
- [x] Compare monitoring profiles, randomized internal incidents and native/manual baselines. [Results](../research/results/monitor_profiles/README.md)
- [x] Test 100,000 optimizer calls on one GPU with memory and hook checkpoints, a plain control and a late incident. [Endurance report](../research/results/monitor_endurance/README.md)
- [ ] Repeat endurance testing on other accelerators and larger workloads.
- [x] Measure combined CUDA buffer reads on BERT with interleaved timing pairs.
- [x] Group dense transposed CUDA gradients and compare BERT and Transformer fault timing. [Measurements](../research/results/monitor_endurance/README.md#grouped-cuda-norms-for-transposed-gradients)
- [x] Measure paired overhead across 10 seeds and repeat both workloads for 10,000 steps. [Results](../research/results/monitor_endurance/README.md#matched-timings-for-the-pilot)
- [ ] Reduce overhead toward 5% with expected layers enabled. Repeat timings on multiple architectures and rerun the same fault and control cases after each change.
- [ ] Publish a verified PyPI distribution using [the SDK release workflow](SDK_RELEASE.md). The distribution name is modeldoctor-client.

## Field validation

### Draft invitation for the five-person pilot

> Do you train PyTorch models on one CPU or GPU? I'm looking for five developers to test ModelDoctor on their own training code. It runs locally and can flag a layer that stops learning while the rest of the model keeps training.
>
> Start with the [two-run demo](../sdk/README.md#first-diagnosis). Then try a known-good run and, if available, a bug you can reproduce. Please time setup and the first useful check. I'd especially like to hear about missed issues, confusing steps and false alarms. No source code or training logs needed. [Feedback form](https://github.com/CalleIsaksson/ModelDoctor/issues/new?template=live-monitor.yml)

[Pilot protocol](developer-trial.md)

### Evidence still needed

- [ ] Five independent developers install without coaching and test their own code. Record installation failures and setup time.
- [ ] Collect a known-good run and a reproducible incident per developer. Verify each suspected cause by correcting it and replaying the run.
- [ ] Compare time to the first correct check against usual debugging on comparable incidents. Alternate which method goes first. Record missed issues and false alarms even if the developer stops early.
- [ ] Check whether developers choose to use ModelDoctor again within a week.
- [ ] Publish aggregate findings with participant count, denominators, limitations and consent.

[Beta instructions](../sdk/README.md#try-the-beta-on-your-own-code) · [Optional public feedback](https://github.com/CalleIsaksson/ModelDoctor/issues/new?template=live-monitor.yml)

Keep private code, logs, layer names and project identifiers local. Count repeated seeds as repetitions of the same incident. Automated replays do not count as external users.
