# What the recorded runs can diagnose

ModelDoctor saves training and validation measurements by epoch. Its local API accepts run snapshots, stores the original measurements and metadata in SQLite, and returns them for comparison or export. The audit reread every saved run and checked the four metric series against the input.

## Product audit

The audit used the actual hybrid service with its saved Llama and CatBoost artifacts and optimizer-step telemetry enabled. Three externally reported incidents were reproduced with three seeds each. Fixed runs with alternate initializations or seeds served as nine controls. Both versions consumed the same captured fixtures. These incidents were already known to the project and serve as a regression check.

| Reported incident | Fault runs diagnosed with available evidence | Evidence |
|---|---:|---|
| Skipped backward call | 3 of 3 | Sampled optimizer steps after backward |
| Gradients accidentally carried between MNIST updates | 0 of 3 | Existing step measurements; the app abstained |
| Learning rate too low | 3 of 3 | Recorded learning rates and matched curves |

With the available extra evidence, the hybrid identified two of three incidents. It emitted zero warnings on the nine repaired controls and abstained on all nine. With metric curves alone, it abstained on all 18 pairs. The earlier product returned a validation error in those same 18 cases. The new response preserves comparison and tells the user which measurements are missing. The six successful diagnoses were the same before and after the change. [Previous service responses](baseline.json) · [Updated service responses](verified.json)

The replay sources describe a [missing backward call](https://discuss.pytorch.org/t/parametres-not-updating-after-optimizer-step/152630), a [missing gradient reset](https://stackoverflow.com/questions/60335387/pytorch-mnist-example-not-converge), and a [learning-rate fix](https://stackoverflow.com/questions/51181393).

## A controlled example of ambiguity

I ran a small PyTorch program twice with distinct causes of stalled training. One version skipped `optimizer.step()`. The other used a zero initialization that prevented the network from learning. Their four per-epoch training and validation curves matched byte for byte. The healthy run reduced final validation MSE from 0.3243 to 0.0041. Optimizer and initialization instrumentation supplied the distinguishing measurements. A model given only the identical metrics would receive the same input for both causes.

## Criteria for the next model comparison

- Reserve entire incident families or repositories. Verify the original failure, inputs and repair before assigning a label. Repeated seeds check reproducibility within an incident. [Study of real deep-learning fault benchmarks](https://arxiv.org/abs/2412.16336)
- Measure the current end-to-end app and compare any candidate against simple checks using the same evidence. Record which causes were detected, which cases abstained, and how often the app warned on healthy runs. Report denominators per diagnosis.
- Test each proposed input separately. Step-level observations can constrain some diagnoses. A classifier, including the fine-tuned Llama, earns its place by improving results over measured checks on unseen incidents. [TrainCheck study of silent training errors](https://www.usenix.org/conference/osdi25/presentation/jiang)

## Reproduce the audit

Run from the repository root with the documented GPU environment, local hybrid artifacts and the [MNIST archive](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz). The learning-rate curves are already in `research/results/real_learning_rate_v1`.

```powershell
python -m research.experiments.audit_incidents --collect path/to/mnist.npz
python -m research.experiments.audit_incidents --report runs/incident_audit_v1/recheck.json
```

The commands create fresh output files. The raw fixture is kept in the local `runs` directory. The checked-in reports record its checksum and the evaluated service and model artifacts.
