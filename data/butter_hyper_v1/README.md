# BUTTER learning-rate development subset

Source: Charles Tripp, Jordan Perr-Sauer, Lucas Hayne and Monte Lunacek,
*BUTTER – Empirical Deep Learning Dataset* (2022), National Renewable Energy
Laboratory, [DOI:10.25984/1872441](https://doi.org/10.25984/1872441).
The [OEDI source](https://data.openei.org/submissions/5708) identifies the
dataset license as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
See the [source schema and documentation](https://github.com/openEDI/documentation/blob/main/BUTTER.md).

The download script extracts 12 public parquet objects (159,759,068 bytes)
for three datasets, four learning rates, fixed batch size and a rectangular
depth-two network. The source objects are unmodified; object URLs, sizes, ETags,
SHA-256 hashes and split choices are recorded in `manifest.json`. Data was
collected independently by BUTTER, but all rows here share the BUTTER framework.
Each row is an aggregate over repeated experiments, not an individual run.
The task named `529_pollen` was reserved as development before training;
`sleep`, `mnist` and `connect_4` were not opened by this subset.

The source experiments investigate setting choices; they do not label bugs or
verify root causes. A changed learning rate is not necessarily a fault. The
current app requires additional signals absent from this subset, so these
records have not been added to its training data or called app-ready examples.
