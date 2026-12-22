# Monitor a PyTorch run locally

Use an environment with PyTorch already installed. This beta targets standard eager PyTorch training on one CPU or CUDA device. Install this tested revision directly from GitHub and run the offline demo. The archive is about 21 MB. Only the SDK is installed.

~~~sh
python -m pip install "https://github.com/CalleIsaksson/ModelDoctor/archive/5c2635f93cd65dca93655b316a253700bc315e8e.zip#subdirectory=sdk"
python -m modeldoctor_client.demo
~~~

If you already cloned the repository, you can instead install from the repository root.

~~~sh
python -m pip install ./sdk
python -m modeldoctor_client.demo
~~~

Expect two warnings. At epoch 4 the demo sets only the encoder learning rate to zero. At epoch 6 the monitor identifies the encoder and reports its last sampled change at step 3. The head keeps training. At epoch 7 the loss becomes NaN. The demo uses a tiny linear layer and needs no dataset, account, server or API key. The unrelated PyPI package named `modeldoctor` is a different project.

Run `python -m modeldoctor_client.demo --split` to see a single zero-rate weight group hidden by a moving bias. The demo identifies `encoder.weight` on step 3 and verifies movement after the demo changes the rate. The monitor itself never changes optimizer settings.

## Pick a mode

- **Debugging a problem or running a short job:** start with `every_n_steps=1`. Every optimizer call is checked. This can slow training substantially.
- **Monitoring a long job:** use `md.watch(model, optimizer, loss_batch_size=16)`. The first 16 steps and a sample of later steps are checked. Loss is buffered. A quiet monitor does not prove that the run is healthy.

- **Watching a specific layer:** pass `expected_layers=["encoder"]` if that layer should always be active. Automatic mode checks its gradient norm at each optimizer step and samples weight changes. On a small CNN, monitoring all three layers with buffered loss added 25.8% to elapsed time. The same setup without layer expectations added 6.1%. [GPU measurements](../research/results/sdk_overhead/WATCH.md)

## Learn which layers to monitor

Run the two-run demo with `python -m modeldoctor_client.demo --reference`. Run A identifies active layers. In run B the encoder output is detached from the computation graph. At step 3 the monitor points to the encoder and suggests checking `detach()`, backward and gradient reset order.

With your own code, pass `learn_steps=16` to watch a known-good start. The monitor observes the first 16 optimizer steps and then tracks layers with finite, nonzero gradient norms throughout that window. It only considers monitored parameters managed by this optimizer. This is a local rule. No model is fitted or uploaded.

~~~python
import modeldoctor_client as md

# Use your own training function for each run.
with md.watch(model_a, optimizer_a, learn_steps=16) as reference:
    train(model_a, optimizer_a)

layers = reference.learned_layers
print(layers)  # Review locally. Remove optional or intentionally frozen branches.
if not layers:
    raise RuntimeError("No consistent active layers. Check the run length and gradients.")

with md.watch(model_b, optimizer_b, expected_layers=layers) as monitor:
    train(model_b, optimizer_b)

print(monitor.feedback())
~~~

Use matching module names and the same intended training policy. A layer that is active during warmup but later becomes optional can cause false alarms. Learning on a faulty run can silently exclude a broken layer. Use explicit expectations for faults suspected from step one. In the controlled startup test, same-run learning localized 24/60 cases and a separate healthy reference localized 60/60. [All comparisons](../research/results/silent_layers/README.md)

Use `learn_steps` with automatic sampling and without `expected_layers`. The minimum is three optimizer steps. The list is empty until that window finishes. `feedback()` includes the count. Only `learned_layers` contains the names.

## Choose the layers you expect to train

The default monitor checks for missing optimizer membership when a trainable parameter has a gradient. To catch a frozen encoder or a detached branch, declare what should be active. Select exact names of modules that directly own parameters. Use the names printed by the first line below. A root-only model uses `<root>`.

~~~python
print([name or "<root>" for name, layer in model.named_modules()
       if list(layer.parameters(recurse=False))])
~~~

For a model with two linear modules named encoder and head, replace the watch line below with `with md.watch(model, optimizer, every_n_steps=1, expected_layers=["encoder", "head"]) as monitor:`. A declared layer should receive gradients on every step. Omit optional branches from this list. Pass `ignore_layers=["encoder"]` instead when a second optimizer manages the encoder. Reattach after changing the parameter groups, replacing modules or unfreezing previously excluded layers.

## Use your own loop

~~~python
import modeldoctor_client as md

with md.watch(model, optimizer, every_n_steps=1) as monitor:
    for epoch in range(1, epochs + 1):
        for inputs, targets in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs), targets)
            monitor.observe(loss, epoch=epoch)
            loss.backward()
            optimizer.step()

print(monitor.feedback())
~~~

For an existing loop, assign `monitor = md.watch(model, optimizer)` before training and call `monitor.close()` in a finally block. Both forms remove the hooks on exit. Attach one monitor per optimizer after moving the model to its final device.

- **Loss.** By default each call to `observe` checks one scalar immediately. For lower CUDA overhead, pass `loss_batch_size=16` to watch. Tensor losses are checked together with up to 15 subsequent observations of delay. They retain their original positions. Use `monitor.flush()` at epoch boundaries. Closing also flushes the tail. Passing a CUDA tensor synchronizes with the device. If you already log a scalar, pass that value. Without this line the monitor only checks optimizer steps and cannot determine the epoch.
- **Missing calls.** If every observed loss should lead to one optimizer step, set `expect_step=True` in `observe`. The next observation or close checks that a step occurred. Leave this off for gradient accumulation and intentional skips. AMP may legitimately skip an update.
- **Sampling.** Automatic mode checks steps 1–16 and one position per subsequent block of 50 (51–100, 101–150, etc.). Declared and learned layers receive a separate gradient check even between weight checks. A change to or from zero in a Python numeric learning rate triggers an extra optimizer check. Tensor rates are inspected only during a sampled stall. Changes in whether a declared layer is trainable or receives gradients can also trigger a check. These triggers occur at optimizer time and cannot recover earlier forwards. An explicit integer interval disables these extra triggers and replaces automatic mode with step 1 and one sample per subsequent block of that size. If a sampled layer shows signs of a stall, missing gradients or vanishing gradients, the monitor samples the next steps immediately to confirm. Use `every_n_steps=1` for short runs or debugging. The monitor inspects up to 32 entries per monitored tensor. A reported 0% refers to the current sample. The last update is the last observed change. Brief or localized problems may be missed.
- **Alerts.** Expected layers additionally flag three consecutive samples with zero gradient norm or a norm below one millionth of the previous peak. A frozen expected layer can be reported immediately. The monitor warns on a non-finite loss, non-finite gradient norm or sampled weight, three sampled steps with missing gradients or three with nonzero gradients but unchanged sampled weights. A gradient spike means at least 100 times the previous positive sampled norm and a norm of at least 10. These are inspection prompts. Learning rate schedules and clipping affect the observations.
- **Privacy.** The monitor prints to stderr, keeps counters and the latest alert in memory, and never starts the SDK uploader. Pass `on_alert=events.append` for a local list of event dictionaries. A custom callback runs synchronously and controls its own data handling. Repeated alerts for an ongoing condition are suppressed. The training code decides whether to stop.
- **Scope.** Fixed optimizer parameter groups, dense floating-point gradients, eager execution. Closure-based optimizers, distributed training, compiled graphs and CUDA graph capture are outside this pilot. The live checks use measured values and thresholds. The separate [paired diagnosis](../web/README.md) can investigate runs after training.

## Try the beta on your own code

1. Run the offline demo, then a short known-good training loop using the example above. Record setup time and any false alarms.
2. Replay a known failing run if available. Record the first useful check and how long it took. Verify the suspected cause with a code change and rerun. Compare with your usual debugging process.
3. After the context exits, inspect `monitor.feedback()`. It shows how many steps and losses were checked. `max_unchecked_steps` counts the longest stretch without an optimizer sample. `no_steps` and `disabled` indicate missing coverage. Even `every_step` checks only a subset of large tensors.
4. [Share feedback](https://github.com/CalleIsaksson/ModelDoctor/issues/new?template=live-monitor.yml) only if you choose. Review the aggregate report first. It includes versions, device type, counts and sampling settings. Keep raw logs, model details and `summary()` private because the last alert can expose layer names and values.

## Extra checks for debugging

These options add work and may synchronize CUDA. Start with one suspect module.

### Parameter groups

Automatic mode checks for newly active parameters outside the optimizer between samples. If a module still updates but a parameter with nonzero gradients has zero learning rate and no sampled change for three checks, `partial_zero_lr` lists the affected parameters. Check group membership, intentional freezes and scheduler settings. A deliberate zero rate can trigger this warning.

### Forward outputs and ReLU

- Pass `activation_layers=["encoder.block"]` to check a named module's training outputs for NaN and infinity. Tensors inside tuples, lists and dictionaries are checked. The alert includes their paths. Automatic mode checks every training forward of selected modules. Explicit sampling follows the optimizer schedule.
- Three consecutive all-zero ReLU outputs trigger `inactive_relu`. For per-channel checks, set `relu_channel_dims={"encoder.relu": 1}` for NCHW tensors or use `-1` for features on the last axis. This option also enables the forward check. If at least half the channels stay zero for eight forwards, the alert gives a count and up to eight example indices. Check masking, input distribution and bias before treating this as a fault. Shared modules can run multiple times per update.

### Gradient accumulation and AMP

Call `begin_window` once immediately after the intended reset. It samples gradients at every declared boundary and names layers with residual values at three consecutive boundaries. For an optional count check, supply the intended microbatch count and call `observe` once per microbatch. The next boundary or a normal close checks the count and position of the update. This counts observed losses and optimizer calls, and cannot prove that backward ran or that scaling was correct.

For an existing loop with one optimizer and one GradScaler, each `window` below is a nonempty list of microbatches. A short last window uses its actual length.

~~~python
with md.watch(model, optimizer) as monitor:
    for window in windows:
        optimizer.zero_grad(set_to_none=True)
        monitor.begin_window(expected_batches=len(window))
        for inputs, targets in window:
            loss = criterion(model(inputs), targets) / len(window)
            monitor.observe(loss)
            scaler.scale(loss).backward()
        with monitor.amp_update(scaler):
            scaler.step(optimizer)
            scaler.update()
~~~

Without AMP, use `loss.backward()` and `optimizer.step()`. The wrapper observes the scaler before and after the block. The manual alternative is `monitor.observe_amp(before_scale, after_scale)` once per update. Use one method. A scale drop without an optimizer call counts as a skipped attempt. Three in a row trigger a warning. Startup overflow can be temporary. Internal skips inside fused optimizer calls may be invisible.

### GPU allocation budget

Set `cuda_memory_limit_mib=4096` on a CUDA model to warn when PyTorch allocations on its device reach 4 GiB. Sampling occurs just before optimizer calls. The warning rearms below the budget. `monitor.summary()["peak_observed_cuda_mib"]` is the maximum observed at those times. It excludes other processes and cached unused blocks. Peaks between calls and out-of-memory failures before the first step may be missed. This check never changes batch size.

- Use `on_alert=print` to inspect event dictionaries, including layer, sampled update fraction, gradient norm and last observed update when available. Pre-step events carry the upcoming step number.

[Controlled layer evaluation](../research/results/silent_layers/README.md) · [GPU measurements](../research/results/sdk_overhead/WATCH.md) · [Report a redacted issue](https://github.com/CalleIsaksson/ModelDoctor/issues/new?template=live-monitor.yml)
