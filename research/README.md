# Research and evaluation

For the supported app, use the [CPU demo](../README.md#run-the-cpu-demo). Start with [results by route](results/DIAGNOSTIC_ROUTES.md) and [sampling measurements](results/sdk_overhead/RESULTS.md). No training is needed.

Run commands from the repository root. The first is a standard-library replay. The second needs PyTorch and the installed SDK. The third also needs CUDA, NumPy and the MNIST archive.

~~~sh
python -m research.experiments.compare_configuration_rule
python -m research.experiments.audit_external_sdk
python -m research.experiments.benchmark_sdk_overhead path/to/mnist.npz
~~~

The rule replay reads [the original intervention definitions](frozen/reversal_data.py) as data and verifies their bytes against the original manifest. The active experiment modules use the new imports. Historical manifests retain original paths and SHA-256 values. Use the revision for the corresponding study when rerunning a source-locked evaluation. A mismatch must stop evaluation. Some research runs require datasets or private adapters outside this checkout.

[Automated integration tests](results/optimizer_pilot/RESULTS.md) · [Human trial](../docs/developer-trial.md)
