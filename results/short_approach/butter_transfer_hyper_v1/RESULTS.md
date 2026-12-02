# Transfer pretraining with independent-source training runs

This experiment compares training from scratch with pretraining on 452 matched
BUTTER individual-run pairs, then fine-tuning on pooled ModelDoctor development
programs. The pretraining task is **learning-rate change versus unchanged**;
it does not label confirmed faults. Only training-loss and training-accuracy
features are shared across sources; recorded setting values, source identities
and labels are not features. Three program-grouped development folds selected
the pretrained candidate at threshold 0.2. Scratch's best grouped-development
F1 was 0.296 and the selected pretrained candidate's was 0.310. This is an
exploratory comparison on programs already used in prior work.

On 214 held-out BUTTER pairs from one different input dataset, the selected
model found 65/108 recorded rate changes and made no suggestions on 106
unchanged-rate pairs. The examples reuse runs and share the source's training
framework; these figures are not real-fault accuracy.

On the previously opened historical Deep4ge test, the model detected 125 of
321 hyperparameter cases (38.9% recall). It made 598 hyperparameter suggestions,
125 correct (20.9% precision, F1 0.272), including 329 false suggestions on
unchanged examples. These results do not improve on the earlier full-signal
ensemble's recall/precision tradeoff. The historical test has influenced prior
model design and is not an independent final test. The specialist remains
experimental and is not deployed. Its reloaded CPU and GPU probabilities
differed by at most 0.00000033. See [report.json](report.json).
