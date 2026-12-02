# Measured procedural reference traces

This collection contains 162 measured CPU training trajectories from six
original procedural reference tasks (FNN, CNN, GRU and LSTM), three seeds and
nine treatments per task/seed. The data is not collected from real-world users.

Reproduce into a new directory with the project's GPU Python environment:

```powershell
python generate_reference_logs.py --output-dir data/reference_faults_reproduction
```

The generator uses CPU only and never imports or trains ModelDoctor/Llama.
No external dataset or downloaded program is used. Only the installed PyTorch
library and new reference program code are required. Raw CSVs and the manifest
include hashes, seeds, configuration changes and measurement definitions.

Each injection changes exactly one field. The target is that injected category,
not proof that accuracy must fall. Baselines and all seven mutation categories
exist for each task/seed. All input telemetry is measured on a fixed training
probe after each epoch; gradient norms group parameter tensors by module.
Activation summaries describe the recorded latent features, not every internal
gate or every output activation. The Deep4ge indicator thresholds are retained;
no matching latent ReLU/tanh units means the corresponding indicator is false.

No new public license grant for the whole workspace is made by this collection.
It is original locally generated project data; no DynFault reuse terms are
assumed. Existing Deep4ge data, when combined, retains its separate attribution.
