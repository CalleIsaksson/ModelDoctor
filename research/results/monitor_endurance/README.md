# 100,000-update endurance check

We ran a small deterministic SGD training loop on an RTX 4060 Ti with PyTorch 2.13.0+cu130. The network has two linear layers and a tanh. It trains on a fixed sequence of synthetic batches. Separate processes ran a plain control, a healthy run with the balanced profile, and a run with a late fault. The monitored runs used SDK 0.10.1, automatic layer learning, CUDA gradient buffering and a 16-loss buffer. [Per-run measurements](cuda_100k.json)

The two healthy runs finished with **identical final loss and parameter bytes**. The monitor recorded **zero warnings over 100,000 healthy optimizer calls**. In the fault run, we removed the gradient from `0.weight` on steps 99,904–99,909 while the bias continued training. The monitor located the weight after the third affected step (99,906) and delivered the warning at step 99,911.

| Steps | Plain elapsed | Monitored elapsed | Overhead | Plain RAM (RSS) | Monitored RAM (RSS) | Monitored CUDA allocations |
|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 0.85 s | 1.39 s | +64.0% | 978.4 MiB | 1168.0 MiB | 64.053 MiB |
| 10,000 | 8.46 s | 11.55 s | +36.5% | 978.4 MiB | 1168.0 MiB | 64.038 MiB |
| 50,000 | 38.86 s | 54.47 s | +40.2% | 978.4 MiB | 1168.0 MiB | 64.038 MiB |
| 100,000 | 80.82 s | 107.78 s | +33.4% | 978.4 MiB | 1041.8 MiB | 64.038 MiB |

At the checkpoints, the monitored process had one pre-hook and one post-hook. Both were removed on close. No monitored state grew progressively at the measured checkpoints. Healthy peak CUDA allocations were about **64.060 MiB** with monitoring and **64.026 MiB** without. The monitored process used substantially more resident host memory after startup. RSS covers the whole Windows process and fell in the final checkpoint of one monitored run. These figures bound this experiment's observations. Larger models, different allocators and other GPUs need separate runs.

Full elapsed time including close was **80.82 s** plain and **107.78 s** with monitoring (+33.4%). This deliberately small loop makes per-step host work visible. The 5% goal remains open. There is one matched pair at the final SDK revision. The raw record also includes the earlier healthy run made with the development build.

The final SDK 0.10.2 ran an additional 100,000 healthy calls with zero warnings, identical final loss and parameter bytes, and both hooks removed. It took 110.64 s (+36.9% relative to the plain control). Its checkpoints are in the same raw record.

## 1,024-step BERT check and calibration

The first longer BERT run triggered small-gradient warnings in two of three unmodified runs. Final losses were identical to the paired controls. The unexpected alerts were driven by very small finite gradients during convergence, while the monitor still compared their scale to old peaks. We discounted each gradient peak by half every 32 optimizer steps. Exact zero detection remains in place.

| Run | Control seeds | Healthy runs with warnings | Median elapsed overhead |
|---|---|---:|---:|
| Initial SDK 0.10.1 | 101–103 | 2/3 | +14.4% |
| Same tasks after calibration | 101–103 | 0/3 | +8.5% |
| New seeds after calibration | 181–183 | 0/3 | +17.2% |

The second and third rows use the calibration from SDK 0.10.2. The raw files identify the development build as 0.10.1 because they were collected before the version bump. These are small groups and the measured overhead varied across the groups. We replayed the same [randomized internal faults](../monitor_profiles/README.md) after the change. Balanced and Deep each still matched 36/36 expected findings. Light still matched 33/36. [BERT runs and replay summary](bert_1024.json)

## Shared CUDA buffer reads

ModelDoctor can transfer pending loss and gradient scalars together when both buffers are ready on the same CUDA device. A CUDA regression test verifies that mixed buffered events retain their measured steps and observations.

We interleaved plain training, separate reads and shared reads on the same RTX 4060 Ti, rotating order within each of four seeds. Both monitors used the same reference, 1,024 optimizer steps, batch size 32 and the Balanced profile. Median BERT times were **5.39 s plain**, **6.41 s with separate reads (+18.8%)** and **5.91 s with shared reads (+9.6%)**. Shared reads combined 16–16 transfers per run. Both variants preserved final loss and produced zero warnings on these healthy runs.

Earlier sequential BERT batches moved in the opposite direction and sequential Transformer batches improved. The interleaved runs reduce order bias. More trials and GPUs are needed to establish a stronger performance estimate. The 5% Balanced target remains open. [Raw timing, coverage and loss data](buffer_reads.json)

## Grouped CUDA norms for transposed gradients

A profile of the IMDb BERT run found seven dense transposed gradients among its 20 trainable tensors. Their layout sent the entire group through individual norm reductions. SDK 0.11.1 passes contiguous views of those transposed gradients to the grouped CUDA reduction without copying data. The WikiText-2 Transformer had contiguous gradients throughout and used grouped norms in both builds.

We interleaved plain training, SDK 0.11.0 and the patch on an RTX 4060 Ti with PyTorch 2.13.0+cu130. Each configuration ran for 1,024 optimizer steps with seeds 181–183 and batch size 32. Both monitors used the same healthy reference and the Balanced preset.

| Workload | Plain median | SDK 0.11.0 median | SDK 0.11.1 median |
|---|---:|---:|---:|
| BERT · IMDb | 5.865 s | 6.706 s (+14.3%) | 6.383 s (+8.8%) |
| Transformer · WikiText-2 | 7.231 s | 7.714 s (+6.7%) | 7.384 s (+2.1%) |

The patch ran faster in two of the three BERT pairs and one of the three Transformer pairs. This table divides the median monitored runtime by the median plain runtime. Computing the overhead within each seed first gives a median of 8.8% for BERT and 5.4% for Transformer. All healthy runs had identical final loss within each seed and zero warnings. On each workload, missing gradients, zero gradients and zero learning rate each produced the correct first warning at the same layer and step in both builds. Delivery was also unchanged. These are three timing pairs per workload on a single GPU. BERT remains above the 5% overhead target. [Raw timing, fault and coverage records](gradient_layouts.json)

## Matched timings for the pilot

For SDK 0.11.2, we ran 10 new seeds (301–310) per model on the same RTX 4060 Ti, alternating which configuration ran first. Both workloads used a batch size of 32 for 1,024 optimizer steps, with a healthy reference in Balanced mode. We computed the percentage overhead against plain PyTorch within each seed before taking the median. The approximate 95% intervals resample complete pairs with replacement.

| Workload | Median matched overhead | Observed range | Bootstrap interval |
|---|---:|---:|---:|
| BERT · IMDb | 9.4% | 4.6–14.3% | 7.5–11.9% |
| Transformer · WikiText-2 | 7.3% | 5.4–10.2% | 6.5–8.5% |

All 20 monitored runs matched the final loss of their controls and produced zero warnings. Separate 72-step tests verified that each monitor reported the correct first warning for missing gradients, zero gradients and zero learning rate. A separate 10,000-step pair per workload also preserved the final loss and produced zero warnings. On seed 411 the overhead was **8.3%** for BERT and **6.9%** for Transformer. Both models remain above the 5% target in these runs.

These measurements cover one GPU. The short BERT run started before the patch version was bumped, so its coverage reports 0.11.1 while using the 0.11.2 monitor changes. [Raw timing, fault and coverage records](pilot_timings.json)

## Reproduce

Install PyTorch, the SDK and `psutil`. For the workload comparisons, follow the [dataset and dependency setup](../monitor_workloads/README.md#reproduce). Run the commands below from the repository root.

~~~sh
python -m research.experiments.monitor_endurance report.json --device cuda --steps 100000
python -m research.experiments.monitor_workloads data/monitor_workloads bert.json --models bert --steps 1024 --rounds 3 --profile balanced --skip-faults
python -m research.experiments.monitor_workloads data/monitor_workloads bert-new.json --models bert --steps 1024 --rounds 3 --profile balanced --skip-faults --seed-start 181
git show 328ee29:sdk/modeldoctor_client/monitor.py | Set-Content -Encoding utf8 baseline_monitor.py
python -m research.experiments.compare_buffer_reads data/monitor_workloads baseline_monitor.py reads.json
git show 19e6498:sdk/modeldoctor_client/monitor.py | Set-Content -Encoding utf8 baseline_monitor.py
python -m research.experiments.compare_buffer_reads data/monitor_workloads baseline_monitor.py bert-layouts.json --model bert --label grouped_norms --rounds 3 --check-faults
python -m research.experiments.compare_buffer_reads data/monitor_workloads baseline_monitor.py transformer-layouts.json --model transformer --label grouped_norms --rounds 3 --check-faults
python -m research.experiments.compare_buffer_reads data/monitor_workloads baseline_monitor.py pilot-bert.json --model bert --label sdk --rounds 10 --seed-start 301 --check-faults --skip-baseline
python -m research.experiments.compare_buffer_reads data/monitor_workloads baseline_monitor.py pilot-transformer.json --model transformer --label sdk --rounds 10 --seed-start 301 --check-faults --skip-baseline
python -m research.experiments.compare_buffer_reads data/monitor_workloads baseline_monitor.py pilot-bert-long.json --model bert --label sdk --rounds 1 --steps 10000 --seed-start 411 --check-faults --skip-baseline
python -m research.experiments.compare_buffer_reads data/monitor_workloads baseline_monitor.py pilot-transformer-long.json --model transformer --label sdk --rounds 1 --steps 10000 --seed-start 411 --check-faults --skip-baseline
~~~
