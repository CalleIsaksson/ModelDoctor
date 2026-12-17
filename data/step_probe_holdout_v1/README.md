# Datasets reserved for optimizer-step evaluation

- `letters.zip` is the [UCI Letter Recognition dataset](https://doi.org/10.24432/C5ZP40) by David Slate, licensed under CC BY 4.0.
- `gamma.zip` is the [UCI MAGIC Gamma Telescope dataset](https://doi.org/10.24432/C52C8B) by R. Bock, licensed under CC BY 4.0.

The original UCI ZIP archives are redistributed under the [Creative Commons Attribution 4.0 license](https://creativecommons.org/licenses/by/4.0/). The experiment reads one data file from each ZIP, takes stratified training, validation and assessment subsets, and standardizes features with the training subset. It records the measured neural-network training runs in `research/results/step_probe_v1`.
