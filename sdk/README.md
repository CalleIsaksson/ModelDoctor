# Monitor a PyTorch run locally

Use an environment with PyTorch already installed. This beta targets standard eager PyTorch training on one CPU or CUDA device. Install this tested revision directly from GitHub and run the offline demo. The archive is about 21 MB. Only the SDK is installed.

~~~sh
python -m pip install "https://github.com/CalleIsaksson/ModelDoctor/archive/7ffa2f68c29398fba070c34b5b484395c3b71070.zip#subdirectory=sdk"
python -m modeldoctor_client.demo
~~~

If you already cloned the beta branch, you can instead install from the repository root.

~~~sh
python -m pip install ./sdk
python -m modeldoctor_client.demo
~~~

Expect two warnings. At epoch 6 the sampled weights have stopped moving after a deliberate learning rate of zero. At epoch 7 the loss becomes NaN. The demo uses a tiny linear layer and needs no dataset, account, server or API key. The unrelated PyPI package named `modeldoctor` is a different project.

## Use your own loop

~~~python
import modeldoctor_client as md

with md.watch(model, optimizer) as monitor:
    for epoch in range(1, epochs + 1):
        for inputs, targets in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs), targets)
            monitor.observe(loss, epoch=epoch)
            loss.backward()
            optimizer.step()

print(monitor.summary())
~~~

For an existing loop, assign `monitor = md.watch(model, optimizer)` before training and call `monitor.close()` in a finally block. Both forms remove the hooks on exit. Attach one monitor per optimizer after moving the model to its final device.

- **Loss.** Each call to `observe` checks one scalar immediately. Passing a CUDA tensor synchronizes with the device. If you already log a scalar, pass that value. Without this line the monitor only checks optimizer steps and cannot determine the epoch.
- **Missing calls.** If every observed loss should lead to one optimizer step, set `expect_step=True` in `observe`. The next observation or close checks that a step occurred. Leave this off for gradient accumulation and intentional skips. AMP may legitimately skip an update.
- **Sampling.** By default the first optimizer step and one position per subsequent block of 50 are sampled. Use `every_n_steps=1` for short runs or debugging. The monitor inspects up to 32 entries per optimized tensor. Brief or localized problems may be missed.
- **Alerts.** The monitor warns on a non-finite loss, non-finite gradient norm or sampled weight, three sampled steps with missing gradients or three with nonzero gradients but unchanged sampled weights. A gradient spike means at least 100 times the previous positive sampled norm and a norm of at least 10. These are inspection prompts. Learning rate schedules and clipping affect the observations.
- **Privacy.** The monitor prints to stderr, keeps counters and the latest alert in memory, and never starts the SDK uploader. Pass `on_alert=events.append` for a local list of event dictionaries. A custom callback runs synchronously and controls its own data handling. Repeated alerts for an ongoing condition are suppressed. The training code decides whether to stop.
- **Scope.** Fixed optimizer parameter groups, dense floating-point gradients, eager execution. Closure-based optimizers, distributed training, compiled graphs and CUDA graph capture are outside this pilot. The live checks use measured values and thresholds. The separate [paired diagnosis](../web/README.md) can investigate runs after training.

[GPU measurements](../research/results/sdk_overhead/WATCH.md) · [Report a redacted issue](https://github.com/CalleIsaksson/ModelDoctor/issues/new?template=optimizer-pilot.yml)
