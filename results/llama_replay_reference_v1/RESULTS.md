# Continued ModelDoctor Llama training

All three trials resumed the [72-step ModelDoctor checkpoint](../llama_replay_v2/RESULTS.md) and its saved optimizer state. The targeted trial took 24 additional steps and hid internal signals more often for layer, loss and optimization examples. Two 36-step trials added reference curves when internal signals were missing. The first paired each log with a separate run from the same program. The second used matched runs from Banknote, Ionosphere and Spambase, with the original replay data supplying the full-telemetry examples.

Llama predicts six categories covering layers, loss, optimizer behavior, weight initialization, regularization and no injected change. The app’s hyperparameter route uses CatBoost. Activation is excluded.

## One run at a time

| Development or controlled check | 72 steps | Targeted, 96 steps | Same-program references, 108 steps | Matched references, 108 steps |
| --- | ---: | ---: | ---: | ---: |
| Full telemetry, reused 120-case dashboard | 57/120 (47.5%) | 59/120 (49.2%) | 61/120 (50.8%) | 59/120 (49.2%) |
| Curves only, same dashboard | 56/120 (46.7%) | 56/120 (46.7%) | 54/120 (45.0%) | 56/120 (46.7%) |
| Curves only, 178 other development cases | 79/178 (44.4%) | 80/178 (44.9%) | — | — |
| Curves only, 84 controlled cases | 18/84 (21.4%) | 20/84 (23.8%) | — | — |

On the 178 additional cases, the targeted trial increased macro F1 from 0.419 to 0.440. It diagnosed three more layer cases and one more optimization case, while getting three fewer loss cases and three fewer unchanged runs correct. It identified just one of 24 layer cases and zero of 12 optimization cases on the 84-case check.

[Targeted trial on the 120 cases](../llama_replay_v3/comparison.json) · [Targeted trial on the additional and controlled cases](../llama_replay_v3/additional_evaluation.json) · [Same-program reference trial on the 120 cases](comparison.json) · [Matched reference trial on the 120 cases](../llama_replay_matched_v1/comparison.json)

## Comparing two sets of curves

Each adapter received the same target curves and a reference curve summary. Configuration, internal signals, program identities and intervention names were withheld.

| Paired curves | 72 steps | Same-program reference training | Matched reference training |
| --- | ---: | ---: | ---: |
| 178 additional development cases | 56/178 (31.5%) | 73/178 (41.0%) | 71/178 (39.9%) |
| 42 controlled development cases from Seeds | 11/42 (26.2%) | — | 12/42 (28.6%) |
| 84 controlled cases from Wi-Fi and red wine | 32/84 (38.1%) | 20/84 (23.8%) | 30/84 (35.7%) |
| Layer faults from Wi-Fi and red wine | 14/24 (58.3%) | 4/24 (16.7%) | 5/24 (20.8%) |

On the identical 84 controlled cases, giving the 72-step adapter a reference changed its result from 18 to 32 correct, including 14 additional layer diagnoses. On the 178 development cases, adding a reference to that same adapter changed its result from 79 to 56 correct. Matched training raised macro F1 on the 84 cases from 0.258 to 0.304, driven by gains on regularization, optimizer issues and unchanged training. It lost nine correct layer diagnoses. The Wi-Fi and red wine datasets were excluded from fine-tuning and had already been used for evaluation in this project. [Same-program reference predictions](reference_evaluation.json) · [Matched reference predictions](../llama_replay_matched_v1/reference_evaluation.json)

## Documented layer change

All three continuations guessed regularization for all three replays of the Kerasma layer-width change. The later revision improved end-of-run validation accuracy on one of the three replays. The replays leave the original failure mechanism unresolved. [Replay measurements](../real_kerasma_v1/replay.json) · [Single-log predictions](../real_kerasma_v1/llama_replay_v3_predictions.json) · [Same-program reference predictions](../real_kerasma_v1/llama_replay_reference_v1_paired_predictions.json) · [Matched reference predictions](../real_kerasma_v1/llama_replay_matched_v1_paired_predictions.json)

## Checkpoints and app verification

Each continuation has an adapter under `models/` and an optimizer state under `runs/` with the same run name. The app uses the existing calibrated hybrid because the new checkpoints traded accuracy across tasks and missed the documented layer change. The frozen hybrid artifact checksums matched. All nine direct classifier tests and all three hybrid inference tests passed. The sandbox blocked the loopback integration test. The same saved-run fixture returned the expected responses through the HTTP handler using an in-memory connection to the real CatBoost model.
