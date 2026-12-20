# Monitor a PyTorch run locally

Use an environment with PyTorch already installed. This beta targets standard eager PyTorch training on one CPU or CUDA device. Install this tested revision directly from GitHub and run the offline demo. The archive is about 21 MB. Only the SDK is installed.

~~~sh
python -m pip install "https://github.com/CalleIsaksson/ModelDoctor/archive/e6d1d8466e4ec3e57c71ec49e833e2dccc7a9d94.zip#subdirectory=sdk"
python -m modeldoctor_client.demo
~~~

If you already cloned the repository, you can instead install from the repository root.

~~~sh
python -m pip install ./sdk
python -m modeldoctor_client.demo
~~~

Expect two warnings. At epoch 4 the demo sets only the encoder learning rate to zero. At epoch 6 the monitor identifies the encoder and reports its last sampled change at step 3. The head keeps training. At epoch 7 the loss becomes NaN. The demo uses a tiny linear layer and needs no dataset, account, server or API key. The unrelated PyPI package named `modeldoctor` is a different project.

## Pick a mode

- **Debugging a problem or running a short job:** start with `every_n_steps=1`. Every optimizer call is checked. This can slow training substantially.
- **Monitoring a long job:** use `md.watch(model, optimizer, loss_batch_size=16)`. The first 16 steps and a sample of later steps are checked. Loss is buffered. A quiet monitor does not prove that the run is healthy.

SDK 0.5 localized 48/48 injected faults beginning at step 5 of 10. For faults beginning at step 25 of 30, it localized 36/48. The other 12 had zero-valued gradient tensors between samples. Checking every step recovered all 12. [Timing and detection trade-offs](../research/results/silent_layers/README.md)

## Choose the layers you expect to train

The default monitor checks for missing optimizer membership when a trainable parameter has a gradient. To catch a frozen encoder or a detached branch, declare what should be active. Select exact names of modules that directly own parameters. Use the names printed by the first line below. A root-only model uses `<root>`.

~~~python
print([name or "<root>" for name, layer in model.named_modules()
       if list(layer.parameters(recurse=False))])
~~~

For a model with two linear modules named encoder and head, replace the watch line below with `with md.watch(model, optimizer, every_n_steps=1, expected_layers=["encoder", "head"]) as monitor:`. A declared layer should receive gradients on every sampled step. Omit optional branches from this list. Pass `ignore_layers=["encoder"]` instead when a second optimizer manages the encoder. Reattach after changing the parameter groups, replacing modules or unfreezing previously excluded layers.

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
- **Sampling.** Automatic mode checks steps 1–16 and one position per subsequent block of 50 (51–100, 101–150, etc.). A change to or from zero in a Python numeric learning rate triggers an extra optimizer check. Tensor rates are inspected only during a sampled stall. Changes in whether a declared layer is trainable or receives gradients can also trigger a check. These triggers occur at optimizer time and cannot recover earlier forwards. An explicit integer interval replaces automatic mode with step 1 and one sample per subsequent block of that size. If a sampled layer shows signs of a stall, missing gradients or vanishing gradients, the monitor samples the next steps immediately to confirm. Use `every_n_steps=1` for short runs or debugging. The monitor inspects up to 32 entries per monitored tensor. A reported 0% refers to the current sample. The last update is the last observed change. Brief or localized problems may be missed.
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

- Pass `activation_layers=["encoder.relu"]` to watch a named module with one tensor output. It checks sampled training forwards for non-finite values and three all-zero ReLU outputs. This does not establish that a neuron is permanently dead. Shared modules can run multiple times per update.
- Call `monitor.begin_window(epoch=epoch)` after the intended gradient reset, before the first backward of each update window. Three sampled windows with residual gradients trigger a warning. Do not call it between microbatches in one window.
- With a single AMP scaler and optimizer, save `before = scaler.get_scale()` before stepping. Call `monitor.observe_amp(before, scaler.get_scale())` after every scaler update. Three successive scale decreases without optimizer calls trigger a warning. Do not also require a step on every loss. Initial overflow can be temporary.
- Use `on_alert=print` to inspect event dictionaries, including layer, sampled update fraction, gradient norm and last observed update when available. Pre-step events carry the upcoming step number.

[Controlled layer evaluation](../research/results/silent_layers/README.md) · [GPU measurements](../research/results/sdk_overhead/WATCH.md) · [Report a redacted issue](https://github.com/CalleIsaksson/ModelDoctor/issues/new?template=live-monitor.yml)
