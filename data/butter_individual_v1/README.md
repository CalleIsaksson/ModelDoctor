# BUTTER individual-run sample

Source: Charles Tripp, Jordan Perr-Sauer, Lucas Hayne and Monte Lunacek,
*BUTTER – Empirical Deep Learning Dataset* (2022), National Renewable Energy
Laboratory, [DOI:10.25984/1872441](https://doi.org/10.25984/1872441).
The [OEDI source](https://data.openei.org/submissions/5708) identifies its
license as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); see
the [dataset schema](https://github.com/openEDI/documentation/blob/main/BUTTER.md).

The download script stores a bounded selection of individual-run parquet
objects. The generated manifest records source URLs, object sizes, ETags and
SHA-256 digests. A separate 2.5 MB probe file was also downloaded; it was
inspected but is not included in the prepared training pairs. The source
records are unmodified.

Preparation selects matching task, network size and architecture details and
compares independent repetitions with either the same recorded learning rate or
a different recorded learning rate. It creates 452 training pairs from two
datasets and 214 development pairs from a third. Pairs reuse source runs and
references, so they are not 666 independent experiments. Training curves are
retained; validation metrics and internal signals not used by this preparation
are explicitly marked missing rather than inferred. The prepared JSONL files
and their manifest are derived from the source data.

The labels describe an experimental setting difference. They do not establish
that a fault occurred or which setting caused a training problem. All pairs
share the BUTTER experimental framework. The remaining datasets named in the
download manifest were not opened.
