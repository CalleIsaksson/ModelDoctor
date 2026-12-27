# Monitoring profiles and internal fault replay

## CUDA cost

The RTX 4060 Ti runs used the same 256-step workload protocol, a healthy parameter reference, batch size 32 and two alternating timed pairs per cell. The reference covers consistently active parameters. Values are median overhead relative to each profile's plain control. Timings are illustrative, especially when they are close to zero. Raw records include GPU allocation deltas, per-run counts and warning delay. The SDK metadata still says 0.9.0 because the trials ran on the 0.10 development build before the version bump. [Raw GPU measurements](timing.json)

| Workload | Light | Balanced | Deep |
|---|---:|---:|---:|
| transformer | +7.6% | +12.4% | +58.2% |
| bert | +3.2% | +13.1% | +75.7% |
| lora | +6.0% | +6.3% | +21.4% |

Every cell localized six persistent head faults on the first alert and had zero alerts across two healthy runs. Light reduced expected gradient reads during stable training. Balanced remained the default. The 3% light and 5% balanced targets still need broader validation.

## Randomized internal faults

A four-block eager PyTorch network ran 14 cases over seeds 109, 251 and 421, with randomized internal target and injection start. Scoring required the expected symptom and module, and credited both findings in simultaneous incidents. The two-run startup and separate checkpoint paths keep the expected parameter names stable across reloading. The replay uses synthetic inputs and selected instrumentation for forward, accumulation and AMP checks.

| Profile | Expected findings | Healthy runs with alerts | Unexpected warnings |
|---|---:|---:|---:|
| Light | 33/36 | 0/9 | 0 |
| Balanced | 36/36 | 0/9 | 0 |
| Deep | 36/36 | 0/9 | 0 |

All three light misses were zero gradients that lasted only three steps. Partial detach changes gradient presence and triggers extra checks; zero-valued tensors can remain present between samples. Targets and start times vary. These are repeated controlled mechanisms and shared experiment seeds. See event steps and delivered steps in the [per-run records](stress.json).

## Same training input and optimizer for the baselines

We replayed one healthy run and four fault cases on the same model, inputs and optimizer. A hand-written debugger knew the suspect layer and inspected its gradients and learning rate after backward. ModelDoctor watched the same expected layer and also performed its usual optimizer checks. Both flagged detach, zero gradients and zero rate at step 12 after an injection at step 10. PyTorch anomaly detection did not flag those finite backward paths. All three flagged the NaN backward on step 10. Anomaly detection stopped the run and identified the backward operation. No tool flagged the healthy run.

This illustrates coverage and what each tool reports. It does not measure time to a confirmed fix, general accuracy or performance against TensorBoard, Profiler or W&B. [Raw comparison](native_comparison.json) · [PyTorch anomaly detection documentation](https://docs.pytorch.org/docs/stable/autograd.html#debugging-and-anomaly-detection)

## Reproduce

~~~sh
python -m research.experiments.monitor_stress stress.json
python -m research.experiments.compare_gradient_checks native.json
python -m research.experiments.monitor_workloads data/monitor_workloads timing.json --models transformer bert lora --steps 256 --rounds 2 --profile light
~~~

Repeat the timing command with `balanced` and `deep`. See [benchmark inputs](../monitor_workloads/inputs.json).
