# Layer and regularization diagnostics

The new experimental route checks for an isolated change in parameter count, parameterized modules, dropout or optimizer weight decay. Two shallow trees use differences in learning curves to identify changes that may have degraded performance. The deployment policy also requires a validation gap before adding a suggestion.

## Training and calibration

The trees were fitted on 288 matched cases in six programs across Banknote, Ionosphere and Spambase. The initial thresholds were selected on 216 cases from Seeds, Glass and Balance. A layer or regularization change was labeled harmful when balanced accuracy dropped by at least five percentage points on a separate assessment partition. The trees used logged training and validation curves. The assessment scores supplied the labels.

The first frozen evaluation covered 192 cases from Car Evaluation and Pendigits. The new route caught 16 of 17 harmful layer changes and 21 of 22 harmful regularization changes. It gave 18 false suggestions on controls. Those results motivated an additional validation gate. I reopened the exploratory reserve for calibration, chose minimum logged validation gaps of five points for layers and 7.5 points for regularization, and froze that policy before collecting the final benchmark. [First benchmark and predictions](../network_v1/reserved_scores.json) · [Policy and calibration](freeze.json)

## Final benchmark

The final 192 cases use Dry Bean and Chess, neither of which was used to fit the trees or choose the gate. There were five harmful layer cases and six harmful regularization cases. Other pairs included changes whose assessment drop was below five points, repeated healthy references, and separate faults in optimization, initialization and loss. Each seed and program shares a matched reference. [Test data sources](../../../data/network_holdout_v2/README.md)

| Model | Harmful layer cases found | Harmful regularization cases found | Correct suggestions |
|---|---:|---:|---:|
| Existing CPU model and step measurements | 1 of 5 | 0 of 6 | 48 of 67 |
| With the experimental network route | 4 of 5 | 2 of 6 | 53 of 75 |
| Existing Llama and CatBoost hybrid | 0 of 5 | 0 of 6 | 46 of 54 |
| Hybrid with the experimental network route | 4 of 5 | 2 of 6 | 52 of 65 |

The stricter route produced five false suggestions on its own. The first route produced 20 false suggestions on the same pairs. In the hybrid, overall suggestion precision fell from 85.2% to 80.0%. The tested route is exposed as an experiment through `--network-telemetry`. [Final CPU scores](reserved_scores.json) · [Final hybrid scores](hybrid_scores.json) · [SDK setup](../../../web/README.md#measure-layer-and-regularization-changes)

## Reproduce the evaluation

Use the [exploratory archives](../../../data/network_holdout_v1/README.md) and the [final archives](../../../data/network_holdout_v2/README.md) and the existing Python training environment. The frozen model and run summaries are included. Run in a separate checkout and set aside the score reports before repeating a scoring command.

```powershell
python -m research.experiments.fit_network_diagnostics reserved
python -m research.experiments.validate_network_policy reserved
python -m research.experiments.validate_network_policy hybrid
```

The hybrid command uses the local fine-tuned Llama adapters and the saved CatBoost policy. To repeat training and data collection, run `python -m research.experiments.network_benchmark train` and `development`, then `python -m research.experiments.fit_network_diagnostics fit` and `python -m research.experiments.network_benchmark reserved`. The two stages of the final benchmark are `python -m research.experiments.validate_network_policy freeze` and the same module with `collect`. Those commands require fresh output paths.
