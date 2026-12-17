# V4: direct classification of observed training logs

The user authorized necessary improvements and the next training on 2026-11-01.
This experiment replaces language-answer training with a direct eight-class
classification objective on the same cached Llama 3.2 1B base. It starts a fresh
adapter and score head; it does not continue the temporary GPU probe weights.

Previous validation scores are weak: V2 accuracy 37.44% / macro F1 0.3372,
V3 original-data control 30.98% / 0.2824, V3 reference augmentation 31.53% /
0.2652. The new run is a substantive development attempt, not a guarantee of
better accuracy. Its bundled changes cannot identify an individual cause of
any improvement. The final test is reserved.

## Changes

- A trainable eight-output classification head and QLoRA adapters replace
  generated `Diagnosis: ...` targets. Cross entropy acts directly on the eight
  classes, with 0.03 label smoothing. Prior language-token loss and this new
  class loss are on different numerical scales. A low prior text loss was not
  evidence of good class accuracy; that observation does not prove it caused
  the previous errors.
- Checkpoints are selected by full-validation macro F1, with class loss as a
  tie-break. Loss and predictions are computed in the same forward pass;
  validation no longer generates text token by token.
- `compact_observations_v1` preserves all four curves and all 23 dynamic fields,
  with explicit missing values. Constant summaries are represented once,
  repeated JSON keys are removed and deterministic relative endpoint changes
  are added. No label, source ID, filename, mutation description or baseline
  comparison from the evaluation set enters model input.
- Sampling balances both categories and source programs. Class power is 0.75;
  within-class program power is 0.5. Program balancing preserves each class's
  intended total sampling mass. It does not fabricate independent programs.
- LoRA rank 16, alpha 32, dropout 0.1, and a trainable floating-point score head.
  Adapter LR 0.00005; head LR 0.0003; AdamW weight decay 0.05. Both learning
  rates warm up for 150 steps and then decay on a cosine schedule to 10%.
- Strict deterministic PyTorch algorithms, cuDNN determinism, TF32 disabled,
  fixed seeds and `CUBLAS_WORKSPACE_CONFIG=:4096:8` are recorded. Deterministic
  settings do not establish stability across other seeds, hardware or versions.

The dataset remains `data/deep4ge_reference_v1`: 10,176 training examples and
1,827 unchanged validation examples, including the 162 previously measured
procedural reference examples. These add one synthetic provenance family,
not six independent customer programs. The prior experiment did not establish
a benefit from that data. No unlicensed external candidates are mixed in.

Missing full layer/optimizer configurations and limited real source diversity
remain data limitations. They cannot be inferred into existence from logs.

## Training and verification

The selected settings are training batch 4 with accumulation 2 (effective 8),
validation batch 8, context budget 1,536, up to four epochs, full validation at
250-step intervals and epoch ends using the corrected spacing policy. Stop
after four sufficiently spaced validations without meaningful macro F1 gain
(minimum delta 0.002). Retain the actual best checkpoint. Save every 25
optimizer steps. No example is silently truncated.

Seven new tests passed for input isolation/missingness, class/program sampling,
test-label isolation, padding consistency, real score-head and LoRA updates,
fresh-base save/reload and exact resumed training including two learning
rates, warmup, cosine decay and macro F1 selection. They also check that runtime
version metadata remains safely loadable with `weights_only=True`. Twenty-two existing
pipeline, validation-policy and LoRA recovery tests also passed.

GPU preflights train temporary adapters on training-only examples, including
the longest inputs, and verify finite eight-class losses, score-head/LoRA
updates, serialized parameters and matching probabilities after adapter
reload. `preflight/gpu_probe.json` records the final settings, input lengths,
memory use and exact runtime source/data hashes. A larger-batch probe is kept
separately; the final run uses batch 4 to leave GPU memory margin.

Checking the first production checkpoint exposed a PyTorch `TorchVersion`
string-subclass in runtime metadata. The trainer was stopped, the metadata
changed to plain `str` and the checkpoint migrated from saved optimizer step
25. `metadata_repair.json` records the exact one-line source correction and
verification that adapter, optimizer, scaler, RNG and training position are
unchanged. The original checkpoint/source/configuration are preserved. GPU
preflight and all seven direct-classifier tests were repeated after the fix.

This uses the documented
[Llama sequence-classification head](https://huggingface.co/docs/transformers/model_doc/llama#transformers.LlamaForSequenceClassification)
and PEFT's
[sequence-classification head persistence](https://github.com/huggingface/peft/blob/main/docs/source/developer_guides/troubleshooting.md).
Installed implementation and real CPU/GPU probes were checked as well.

## Operation

The hidden `runner.py` supervisor prevents duplicate launches, verifies final
GPU preflight and source/data hashes, snapshots code, records package versions
and holds temporary Windows idle-sleep prevention. It releases the power
request when it exits. Live state is `process.json`; live training position and
best metrics are in
`models/modeldoctor_deep4ge_v4_classifier_checkpoints/progress.json`.

```powershell
Get-Content .\results\deep4ge_v4_classifier\training.stderr.log -Encoding UTF8 -Tail 5 -Wait
```

Validation metrics are printed in `training.stdout.log`. After completion the
selected artifact is reloaded on a fresh base and must reproduce stored
validation probabilities. Full validation is compared with V2, both V3 runs
and the existing CPU reference in `COMPARISON.md`. No final-test predictions
are generated and the model is not automatically deployed.

For recovery, after the existing supervisor has stopped:

```powershell
& 'C:\Users\carl\.vscode\Projects\ModelDoctor\.venv\Scripts\python.exe' -u research/results/deep4ge_v4_classifier/runner.py
```

Recovery resumes the classifier's own completed checkpoint, including the
score head, optimizer and random state. Pinned source/data changes are rejected.

After the artifact is saved, new raw logs use the same versioned input path:

```powershell
python -m research.experiments.diagnose_fault path/to/log.csv --architecture CNN --adapter-dir models/modeldoctor_deep4ge_v4_classifier
```

The previous causal adapters remain supported. Classifier softmax values are
not calibrated confidence estimates; accuracy and per-category recall must
be measured from held-out predictions.
