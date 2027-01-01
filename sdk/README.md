# Monitor a PyTorch run locally

## First diagnosis

Use an existing Python 3.10+ environment with PyTorch installed. This beta targets standard eager training on one CPU or CUDA device. From any directory, install the pinned SDK from GitHub and run two tiny offline training loops.

~~~sh
python -m pip install "https://github.com/CalleIsaksson/ModelDoctor/archive/ace3c36c69caff9678ee3504f6875d565fefc29b.zip#subdirectory=sdk"
python -m modeldoctor_client.demo --reference
~~~

Look for **step 3, layer encoder** and **Reference check passed**. Run A saves its active parameters in a temporary JSON file. In run B the encoder weight is disconnected while its bias and the head keep training. Inspect `detach()` first. The demo needs no downloads after installation, server, account or API key. The archive is about 21 MB. The unrelated PyPI package named `modeldoctor` is a different project.

## Monitor an existing run

Put your normal training call inside the context. `watch(model, optimizer)` learns which parameters get finite, nonzero gradients throughout the first 16 steps. Set `learn_steps=0` to skip this inference. The learning window assumes training starts healthy.

~~~python
import modeldoctor_client as md

with md.watch(model, optimizer, mode="auto", report=True):
    train(model, optimizer)  # replace with your training call
~~~

| Mode | When to use it |
|---|---|
| `mode="auto"` | Learn from a healthy start. Provide `expected_layers` if you already know which layers must train. |
| `mode="debug"` | Check every optimizer call during a short reproduction. Add `expected_layers` for the layers you want to inspect. |
| `reference="healthy.json"` | Reuse expectations from a healthy run when a fault might exist from step one. |

Conditional branches and intentional freezes can affect expectations. Compare runs with the same intended trainable parameters. Reports explain which checks ran, show the latest warning and give a suggested action. `monitor.feedback()` returns aggregate counters for sharing. Keep the report and reference private if names are sensitive.

## Choose monitoring cost

| Profile | Coverage |
|---|---|
| `profile="balanced"` | Default. Check expected gradients at each step and sample weights. CUDA buffers intermediate gradients in groups of eight. |
| `profile="light"` | Check expected gradient values approximately every eight steps when stable. Check sooner when expected gradients disappear, a rate changes to zero or a sampled check finds trouble. Brief numerical changes can be missed. |
| `profile="deep"` | Check expected gradients and take weight samples at every optimizer call. Use for short reproductions where overhead is acceptable. |

Set `gradient_batch_size=1` in balanced mode for immediate gradient warnings. CUDA buffering can delay a warning by up to seven optimizer steps. Call `monitor.flush()` at epoch boundaries or use the context manager to drain pending measurements. `loss_batch_size=16` sets the loss buffer. On CUDA, flushes can read both sets of pending scalars in one transfer. `shared_buffer_reads` counts combined transfers. [Measured overhead and missed alerts](../research/results/monitor_profiles/README.md)

After cloning, install with `python -m pip install ./sdk`. Try `python -m modeldoctor_client.demo --split` to verify a learning-rate fix.

## Save a healthy reference

~~~python
with md.watch(model_a, optimizer_a, mode="auto") as healthy:
    train(model_a, optimizer_a)  # at least 16 successful optimizer steps

healthy.save_reference("healthy.json")

# This can run in another Python process.
with md.watch(model_b, optimizer_b, reference="healthy.json", report=True):
    train(model_b, optimizer_b)
~~~

The JSON contains parameter names and shapes. ModelDoctor verifies both at load time. Use a known-good reference with the same training policy. A learning run that already contains the fault can omit a broken parameter. Saving flushes pending gradients and losses. It requires a completed learning window, an active monitor and no warnings or unfinished step checks. Saving after the context exits also checks the final accumulation window.

## Read and export a training report

Use `report=True` to print the report when training finishes. The report lists weight checks, numbers of fully compared and sampled-only tensors, gradient checks and recent incidents. It groups overlapping findings for the same layer. For example, a zero-rate weight and a still bias with a positive rate can appear under one incident.

~~~python
with md.watch(model, optimizer, mode="auto", report=True) as monitor:
    train(model, optimizer)

history = monitor.incident_history()
monitor.export_incidents("training-incidents.json")
~~~

The export is local and includes coverage counts, all open findings and the 32 most recently cleared findings. Older cleared findings are counted as omitted. `cleared_at` marks when a monitored condition stopped triggering. For findings that name multiple parameters, `event` holds the original alert and `parameter_status` shows when each parameter was last confirmed or cleared. A parameter with no `cleared_at` value is still flagged. Weight coverage counts tensors compared at least once over the run. Review the export before sharing because it contains layer and parameter names.

## Choose the layers you expect to train

The default monitor checks for missing optimizer membership when a trainable parameter has a gradient. To catch a frozen encoder or a detached branch, declare what should be active. Select exact names of modules that directly own parameters. Use the names printed by the first line below. A root-only model uses `<root>`.

~~~python
print([name or "<root>" for name, layer in model.named_modules()
       if list(layer.parameters(recurse=False))])
~~~

For two always-active linear modules named encoder and head, you can debug every step with `with md.watch(model, optimizer, every_n_steps=1, expected_layers=["encoder", "head"]) as monitor:`. A declared layer should receive gradients on every step. Omit optional branches from this list. Pass `ignore_layers=["encoder"]` instead when a second optimizer manages the encoder. Reattach after changing the parameter groups, replacing modules or unfreezing previously excluded layers.

## Use your own loop

Replace `encoder` with a module name from your network before running this example.

~~~python
import modeldoctor_client as md

with md.watch(model, optimizer, expected_layers=["encoder"]) as monitor:
    for epoch in range(1, epochs + 1):
        for inputs, targets in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs), targets)
            monitor.observe(loss, epoch=epoch)
            loss.backward()
            optimizer.step()

print(monitor.feedback())
~~~

For an existing loop, assign `monitor = md.watch(model, optimizer)` before training and call `monitor.close()` after it finishes. If you catch a training exception, use `monitor.close(interrupted=True)` so an unfinished batch cannot be treated as a completed check. The context manager handles both paths and removes the hooks on exit. Attach one monitor per optimizer after moving the model to its final device.

- **Loss.** By default each call to `observe` checks one real scalar immediately. For lower CUDA overhead, pass `loss_batch_size=16` to watch. Tensor losses are checked together with up to 15 subsequent observations of delay. They retain their original positions. Use `monitor.flush()` at epoch boundaries. Closing also flushes the tail. Passing a CUDA tensor synchronizes with the device. If you already log a scalar, pass that value. Without this line the monitor only checks optimizer steps and cannot determine the epoch.
- **Missing calls.** If every observed loss should lead to one optimizer step, set `expect_step=True` in `observe`. The next observation or close checks that a step occurred. A completed optimizer call clears the active warning, even between weight checks. Leave this off for gradient accumulation and intentional skips. AMP may legitimately skip an update.
- **Sampling.** Automatic mode checks steps 1–16 and one position per subsequent block of 50 (51–100, 101–150, etc.). Declared and learned layers receive a separate gradient check even between weight checks. A change to or from zero in a Python numeric learning rate triggers an extra optimizer check. Tensor rates are inspected only during a sampled stall. The expanded verification budget is shared across parameters. When several tensors compete for it, the monitor rotates which ones receive exact checks. A parameter needs three exhaustive observations without measured change. A layer warning may combine that evidence from different optimizer steps, listed in `evidence_steps`. A sampled update clears the corresponding parameter's history. Additional block and gradient-coordinate samples can support a **suspected weight stall**. The report shows positions checked across different updates. Block evidence alone cannot confirm a stall. Changes in whether a declared layer is trainable or receives gradients can also trigger a check. These triggers occur at optimizer time and cannot recover earlier forwards. An explicit integer interval disables these extra triggers and replaces automatic mode with step 1 and one sample per subsequent block of that size. If a sampled layer shows signs of a stall, missing gradients or vanishing gradients, the monitor samples the next steps immediately to confirm. Use `every_n_steps=1` for short runs or debugging. The monitor inspects up to 32 rotating entries per monitored tensor and can expand to a full comparison within a fixed budget. The same indices are used before and after each update. An inconclusive sample counts toward `unverified_weight_checks`. A stalled-weight warning requires full coverage or measured zero learning rate. The last update is the last observed change. Brief or localized problems may be missed.
- **Alerts.** Expected layers additionally flag three consecutive samples with zero gradient norm or a norm below one millionth of the recent peak. Each peak decays continuously with a half-life of 32 optimizer steps from when it was observed. A frozen expected layer can be reported immediately. The monitor warns on a non-finite loss, non-finite gradient norm or sampled weight, three sampled steps with missing gradients or three with nonzero gradients but unchanged sampled weights. A gradient spike means at least 100 times the previous positive sampled norm and a norm of at least 10. These are inspection prompts. Learning rate schedules and clipping affect the observations.
- **Privacy.** The monitor prints to stderr, keeps counters and the latest alert in memory, and never starts the SDK uploader. Pass `on_alert=events.append` for a local list of event dictionaries. A custom callback runs synchronously and controls its own data handling. Repeated alerts for an ongoing condition are suppressed. The training code decides whether to stop.
- **Scope.** Fixed optimizer parameter groups, floating-point parameters in eager execution. Gradient norms and reset checks support dense and sparse COO gradients. Closure-based optimizers, distributed training, compiled graphs and CUDA graph capture are outside this pilot. The live checks use measured values and thresholds. The separate [paired diagnosis](../web/README.md) can investigate runs after training.

## Try the beta on your own code

1. Run the offline demo, then a short known-good training loop using the example above. Record setup time and any false alarms.
2. Replay a known failing run if available. Record the first useful check and how long it took. Verify the suspected cause with a code change and rerun. Compare with your usual debugging process.
3. After the context exits, inspect `monitor.feedback()`. It shows how many steps and losses were checked. `max_unchecked_steps` counts the longest stretch without an optimizer sample. `no_steps` and `disabled` indicate missing coverage. Even `every_step` checks only a subset of large tensors.
4. [Share feedback](https://github.com/CalleIsaksson/ModelDoctor/issues/new?template=live-monitor.yml) only if you choose. Review the aggregate report first. It includes versions, device type, counts and sampling settings. Keep raw logs, model details and `summary()` private because the last alert can expose layer names and values.

## Use Trainer or Lightning

The callbacks attach to one optimizer in an eager, single-process setup. For an optimizer that runs backward in a closure, the monitor checks after that closure and before parameters move. The Lightning timing tests cover CPU, accumulation and mixed precision. They inspect optimizer steps. Add `monitor.observe(loss)` to a custom loop when you need per-batch loss coverage. The dependencies are optional.

For [Hugging Face Trainer](https://huggingface.co/docs/transformers/trainer_callbacks), use the callback context so hooks are removed on exceptions.

~~~python
from modeldoctor_client.integrations import trainer_callback

with trainer_callback(reference="healthy.json", report=True) as monitor_callback:
    trainer.add_callback(monitor_callback)
    trainer.train()
~~~

For [PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/optional-api/api/lightning.pytorch.callbacks.Callback), add `lightning_callback(...)` to `Trainer(callbacks=[...])`. Refer to names relative to the `LightningModule`. The callback detaches after fit or an exception. Interrupted runs still report buffered measurements and cannot produce a healthy reference.

## Extra checks for debugging

These options add work and may synchronize CUDA. Start with one suspect module.

### Parameter groups

Automatic mode checks for newly active parameters outside the optimizer between samples. If a module still updates but a parameter with nonzero gradients has zero learning rate and no sampled change for three checks, `partial_zero_lr` lists the affected parameters. Check group membership, intentional freezes and scheduler settings. A deliberate zero rate can trigger this warning.

### Forward outputs and ReLU

- Pass `activation_layers=["encoder.block"]` to check a named module's training outputs for NaN and infinity. Tensors inside tuples, lists and dictionaries are checked. The alert includes their paths. Automatic mode checks every training forward of selected modules. Explicit sampling follows the optimizer schedule.
- Three consecutive all-zero ReLU outputs trigger `inactive_relu`. For per-channel checks, set `relu_channel_dims={"encoder.relu": 1}` for NCHW tensors or use `-1` for features on the last axis. This option also enables the forward check. If at least half the channels stay zero for eight forwards, the alert gives a count and up to eight example indices. Check masking, input distribution and bias before treating this as a fault. Shared modules can run multiple times per update.

### Gradient accumulation and AMP

Call `begin_window` once immediately after the intended reset. It samples dense gradients and checks the stored values of sparse COO gradients after combining duplicate entries. The warning names layers with residual values at three consecutive boundaries. For an optional count check, supply the intended microbatch count and call `observe` once per microbatch. The next boundary or a normal close checks the count and position of the update. This counts observed losses and optimizer calls, and cannot prove that backward ran or that scaling was correct.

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
