# Gradient resets between optimizer updates

The previous app missed the published MNIST incident where training kept gradients from prior batches. The PyTorch SDK can now sample gradients at the start of a planned update window. With intentional gradient accumulation, it takes one measurement before the first backward in the window. The measured comparison requires matching epoch schedules and update window counts and a clean reference. [Reported MNIST failure](https://stackoverflow.com/questions/60335387/pytorch-mnist-example-not-converge)

## What changed in the app

I fitted a logistic classifier on 54 measured PyTorch comparisons from Banknote, Ionosphere and Spambase. I selected its threshold on 36 comparisons from Seeds and Glass, then opened the Letter and MAGIC holdout. The heldout programs used a residual network and a one-dimensional CNN. The classifier caught **18 of 18** missing or intermittent reset cases and emitted **zero suggestions on 18 controls**, including intentional accumulation and in-place zeroing. The previous CPU route identified zero of those faults. A simple rule using a clean reference and at least 50% contaminated windows also scored 18 of 18 with no control warnings on this test. [Fitting and split manifest](training.json) · [Per-case scores](evaluation.json)

The full hybrid received the same audited training runs twice. The second pass included the two newly measured CSV fields. Both passes used the same saved models and settings.

| Reported incident | Fault runs diagnosed without the fields | Fault runs diagnosed with the fields |
|---|---:|---:|
| Skipped backward call | 3 of 3 | 3 of 3 |
| Missing gradient reset on MNIST | 0 of 3 | 3 of 3 |
| Learning rate too low | 3 of 3 | 3 of 3 |

Both passes emitted zero suggestions on nine repaired controls. With curves alone, the hybrid withheld a diagnosis on all 18 comparisons. The incident audit contains three reports, each reproduced with three seeds. The controlled test uses two held-out programs. [Without the measurements](hybrid_without_reset.json) · [With the measurements](hybrid_with_reset.json)

## Llama continuation

I continued the local Llama 3.2 1B paired adapter for 18 LoRA updates using 54 examples with the new observations and 54 earlier replay examples. On the controlled holdout, forced six-category accuracy improved from 0 of 36 to 26 of 36 with the same prompt and observations. It recognized 16 of 18 faults and mislabeled 8 of 18 controls as optimization faults. It correctly labeled all six MNIST comparisons, including three controls. The app uses the measured reset classifier for this case. The experimental adapter remains in the local model directory. [LoRA training](llama_training.json) · [LoRA predictions](llama_evaluation.json)

## Reproduce the evaluation

Run from the root with the documented GPU environment and the [MNIST archive](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz). The hybrid and Llama commands require their saved local model artifacts. Choose a fresh output directory for each repetition.

```powershell
$out = "runs/gradient_reset_recheck"
python -m research.experiments.fit_gradient_reset fit --out $out --model "$out/model.json"
python -m research.experiments.fit_gradient_reset capture-mnist --out $out --model "$out/model.json"
python -m research.experiments.fit_gradient_reset evaluate --out $out --model "$out/model.json"
python -m research.experiments.audit_incidents --collect data/real_training_inputs_v1/mnist.npz --measure-resets --fixtures "$out/incidents.json"
python -m research.experiments.audit_incidents --report "$out/hybrid_without_reset.json" --omit-reset-telemetry --fixtures "$out/incidents.json"
python -m research.experiments.audit_incidents --report "$out/hybrid_with_reset.json" --fixtures "$out/incidents.json"
python -m research.experiments.continue_gradient_reset_llama --out $out --candidate models/llama_gradient_reset_recheck
```
