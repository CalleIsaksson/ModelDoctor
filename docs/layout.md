# ModelDoctor repository

Start at the repository root with Python 3.12+ and NumPy. Run python web_server.py --demo --once to check the CPU path. Remove --once for the interactive app.

| Directory | Role |
|---|---|
| [src/modeldoctor/api](../src/modeldoctor/api/) | HTTP handlers, upload checks and routing to the right diagnosis |
| [telemetry](../src/modeldoctor/telemetry/) | CSV measurements and feature extraction |
| [diagnostics](../src/modeldoctor/diagnostics/) | Evidence checks, comparison eligibility and thresholds |
| [inference](../src/modeldoctor/inference/) | CPU classifier and optional CatBoost and Llama implementations |
| [storage](../src/modeldoctor/storage/) | Local SQLite history |
| [sdk](../sdk/) | Installable Python client and opt-in PyTorch probes |
| [web/dist](../web/dist/) | Static website including the portable model |
| [models](../models/) | Local inference artifacts |
| [data](../data/) | The CPU demo reads cpu_telemetry_holdout_v1/demo. Other corpora are for research. |
| [examples](../examples/) | One-log CSV and a complete PyTorch integration |
| [tests](../tests/) and [web/tests](../web/tests/) | Python and JavaScript regression tests |
| [research](../research/) | Experiments, frozen comparison input and evaluation reports |

The web server and hosted hybrid commands remain available at the root. The optional hosted adapter uses a frozen manifest under research/results. No Python module in the runtime imports an experiment. Run research commands from the repository root using the module form shown in the [research guide](../research/README.md).
