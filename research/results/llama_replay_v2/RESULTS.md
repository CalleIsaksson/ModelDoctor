# Continued Llama training and public incident replays

The run continued the original ModelDoctor LoRA with 48 optimizer steps, then restored that adapter and optimizer state for 24 more. Each step included one example per assigned category, sampled across training programs, with internal signals omitted for half the examples. Loss, layers, optimization, weights, regularization, and no injected change are the six targets. The active hybrid still uses its original adapter and its separately calibrated comparison head.

| Same 120 reused development examples | Original | After 48 steps | After 72 steps |
| --- | ---: | ---: | ---: |
| Accuracy with full telemetry | 47.5% | 47.5% | 47.5% |
| Accuracy with curves only | 43.3% | 42.5% | 46.7% |
| Macro F1 with curves only | 0.408 | 0.422 | 0.466 |

The models were reloaded for scoring. The 120 examples were selected from programs separate from training, but this is a repeatedly used development split. The gain with curves alone includes four more correct weight cases and two more correct layer cases, alongside four fewer correct optimization cases and two fewer correct loss cases. These results do not justify replacing the running hybrid.

[Per-category comparison](comparison.json). The next run can use `python -m research.experiments.resume_llama --run llama_replay_v3 --resume llama_replay_v2 --steps 24` in the same local GPU environment. The saved optimizer state is under `runs/llama_replay_v2/`.

## Replays of documented issues

**Learning rate.** The original Stack Overflow report describes slow convergence in a one-layer RMSprop model on a simple regression task. The accepted answer changed the learning rate from 0.001 to 0.1. The replay preserves the original task, optimizer, batch size and number of epochs, and measures error at intermediate inputs. In PyTorch, the repair reduced final validation MSE from 11.64–38.98 before the repair to 0.003–0.044 after it. The frozen CatBoost route flagged the issue through the app API on all three matched reruns. The API rejected the sparse runs when the configuration was omitted. This is one independently reported incident replayed at three seeds. [Original report and accepted answer](https://stackoverflow.com/questions/51181393). [Replay results and API outputs](../real_learning_rate_v1/report.json).

**Layer widths.** The Kerasma repository's author changed several hidden-layer widths without changing the loss, optimizer or training schedule. The published fault study also covers Kerasma; its benchmark's buggy architecture differs from the original repository. The replay follows the original revisions using PyTorch and adds a stratified validation split. The change improved last-ten-epoch validation accuracy for one of the three seeds. The original and continued Llama both guessed regularization from all six isolated logs. These observations do not establish that the original architecture problem reproduced under the chosen protocol. [Original revision change](https://github.com/eangelou/kerasma/commit/9b3e2c7110a6060c5bfdcde55474044b5e003911). [Replayed measurements](../real_kerasma_v1/replay.json). [Llama outputs](../real_kerasma_v1/llama_replay_v2_predictions.json).

The replay logs are new measurements of real reported cases. An independent evaluation on original incident logs still needs documented diagnoses, matched references and comparable measurements. The inspected fault-localisation replication archive did not provide matching original before-and-after traces for these cases. [Fault-localisation study](https://doi.org/10.1007/s10664-025-10657-7).
