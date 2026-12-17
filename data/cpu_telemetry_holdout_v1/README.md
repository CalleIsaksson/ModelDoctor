# CPU telemetry benchmark inputs

The two UCI archives are available under the [Creative Commons Attribution 4.0 license](https://creativecommons.org/licenses/by/4.0/). ModelDoctor uses them to generate held-out training logs with controlled interventions.

- `landsat.zip` contains Statlog (Landsat Satellite) by Ashwin Srinivasan. [UCI dataset](https://doi.org/10.24432/C55887)
- `rice.zip` contains Rice (Cammeo and Osmancik), published in 2019. [UCI dataset](https://doi.org/10.24432/C5MW4Z)

The demo CSVs are measured reference and target runs from the Rice residual program. The target uses an L1 loss on logits. The pair was selected from the benchmark after scoring to demonstrate the app. [Benchmark report](../../research/results/cpu_telemetry_v1/RESULTS.md)
