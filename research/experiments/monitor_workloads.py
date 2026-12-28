"""Measure local monitoring on real datasets and controlled faults on one CUDA GPU."""
import argparse
from contextlib import nullcontext
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import zipfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import modeldoctor_client as md


WORKLOADS = ("resnet18", "resnet50", "transformer", "bert", "lstm", "autoencoder", "lora")


def images(path, label, rows):
    from PIL import Image
    from pyarrow.parquet import ParquetFile

    batch = next(ParquetFile(path).iter_batches(batch_size=rows, columns=["img", label]))
    x = np.stack([np.asarray(Image.open(io.BytesIO(item["bytes"])).convert("RGB"))
                  for item in batch.column(0).to_pylist()])
    return torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255, torch.tensor(batch.column(1).to_pylist())


def text_examples(path, checkpoint, rows):
    from pyarrow.parquet import ParquetFile
    from transformers import AutoTokenizer

    batch = next(ParquetFile(path).iter_batches(batch_size=rows, columns=["text", "label"]))
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    data = tokenizer(batch.column(0).to_pylist(), max_length=96, padding="max_length",
                     truncation=True, return_tensors="pt")
    return data["input_ids"], data["attention_mask"], torch.tensor(batch.column(1).to_pylist())


class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(256, 96)
        self.position = nn.Embedding(96, 96)
        block = nn.TransformerEncoderLayer(96, 4, 192, batch_first=True, dropout=0.)
        self.blocks = nn.TransformerEncoder(block, 2, enable_nested_tensor=False)
        self.decoder = nn.Linear(96, 256)
        self.register_buffer("causal", torch.ones(96, 96, dtype=torch.bool).triu(1))

    def forward(self, ids):
        hidden = self.embedding(ids) + self.position.weight
        return self.decoder(self.blocks(hidden, mask=self.causal, is_causal=True))


class Adapter(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.down = nn.Linear(base.in_features, 8, bias=False)
        self.up = nn.Linear(8, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x))


class Forecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.LSTM(1, 96, 2, batch_first=True)
        self.head = nn.Linear(96, 1)

    def forward(self, x):
        return self.head(self.rnn(x)[0][:, -1])


def workload(name, directory, rows, base_weights=None):
    if name in ("resnet18", "resnet50"):
        from torchvision import models

        small = name == "resnet18"
        x, y = images(directory / ("cifar10.parquet" if small else "cifar100.parquet"),
                      "label" if small else "fine_label", rows)
        model = getattr(models, name)(num_classes=10 if small else 100)
        model.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        model.maxpool = nn.Identity()
        return model, (x, y), lambda model, x, y: F.cross_entropy(model(x), y), "fc.weight"
    if name in ("transformer", "lora"):
        from pyarrow.parquet import ParquetFile

        table = next(ParquetFile(directory / "wikitext.parquet").iter_batches(batch_size=rows, columns=["text"]))
        data = np.frombuffer("\n".join(table.column(0).to_pylist()).encode(), dtype=np.uint8).copy()
        ids = torch.from_numpy(data).long().unfold(0, 97, 96)[:rows]
        model = Transformer()
        target = "decoder.weight"
        if name == "lora":
            model.load_state_dict(base_weights)
            model.requires_grad_(False)
            model.decoder = Adapter(model.decoder)
            target = "decoder.up.weight"
        return model, (ids,), lambda model, ids: F.cross_entropy(
            model(ids[:, :-1]).flatten(0, 1), ids[:, 1:].reshape(-1)), target
    if name == "bert":
        from transformers import AutoModelForSequenceClassification

        checkpoint = directory / "bert"
        model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True)
        model.bert.embeddings.requires_grad_(False)
        model.bert.encoder.layer[0].requires_grad_(False)
        return model, text_examples(directory / "imdb.parquet", checkpoint, rows), lambda model, ids, mask, labels: (
            model(input_ids=ids, attention_mask=mask, labels=labels).loss), "classifier.weight"
    if name == "lstm":
        with zipfile.ZipFile(directory / "jena.zip") as archive, archive.open(archive.namelist()[0]) as series:
            column = np.loadtxt(series, delimiter=",", skiprows=1, usecols=2, max_rows=rows + 64, dtype=np.float32)
        values = torch.from_numpy((column - column.mean()) / max(column.std(), 1e-6)).unfold(0, 65, 1)
        return Forecast(), (values[:, :-1, None], values[:, -1, None]), lambda model, x, y: (
            F.mse_loss(model(x), y)), "head.weight"
    with gzip.open(directory / "fashion.gz", "rb") as source:
        source.read(16)
        x = torch.from_numpy(np.frombuffer(source.read(rows * 784), dtype=np.uint8).copy()).float() / 255
    model = nn.Sequential()
    model.add_module("encoder", nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 32)))
    model.add_module("decoder", nn.Sequential(nn.Linear(32, 256), nn.ReLU(), nn.Linear(256, 784)))
    return model, (x.reshape(-1, 784),), lambda model, x: F.mse_loss(model(x), x), "decoder.2.weight"


def run(name, directory, seed, steps, batch_size, settings, fault=None, save=None, onset=24, base_weights=None, log=None, monitor_factory=md.watch):
    torch.manual_seed(seed)
    model, arrays, objective, target = workload(name, directory, 4096, base_weights=base_weights)
    model.cuda()
    arrays = tuple(x.cuda() for x in arrays)
    params = dict(model.named_parameters())
    p = params[target]
    others = [x for x in params.values() if x.requires_grad and x is not p]
    optimizer = torch.optim.AdamW([{"params": [p]}, {"params": others}], lr=.001)
    epochs = []
    step = 0

    def warn(event):
        epochs.append(dict(event, received=step))

    start_allocated = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = perf_counter()
    scope = monitor_factory(model, optimizer, on_alert=warn, **settings) if settings is not None else nullcontext()
    with scope as monitor:
        for step in range(1, steps + 1):
            start_index = ((step - 1) * batch_size) % (len(arrays[0]) - batch_size + 1)
            inputs = [x[start_index:start_index + batch_size] for x in arrays]
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model, *inputs)
            if monitor is not None:
                monitor.observe(loss, epoch=1)
            if log is not None:
                log.append(f"step={step} loss={loss.item():.8f}")
            loss.backward()
            if step > onset:
                if fault == "missing":
                    p.grad = None
                elif fault == "zero":
                    p.grad.zero_()
                elif fault == "zero_lr":
                    optimizer.param_groups[0]["lr"] = 0.
            optimizer.step()
    torch.cuda.synchronize()
    seconds = perf_counter() - start
    peak = torch.cuda.max_memory_allocated() - start_allocated
    if save is not None:
        monitor.save_reference(save)
    layer, _, _ = target.rpartition(".")
    valid_codes = {"missing": {"partial_missing_gradients", "missing_gradients"},
                   "zero": {"partial_vanishing_gradients", "vanishing_gradients"},
                   "zero_lr": {"partial_zero_lr", "unchanged_weights"}}
    first = epochs[0] if epochs else None
    hit = bool(fault and first and first["received"] > onset and first["code"] in valid_codes[fault]
               and first["layer"] == layer and first.get("parameter", target) == target
               and target in first.get("parameters", [target]))
    return dict(seed=seed, seconds=seconds, peak_extra_mib=round(peak / 2**20, 3),
                loss=loss.item(), first=first, warnings=len(epochs), target=target,
                correct_first=hit, affected_steps=first["received"] - onset if hit else None,
                wrong_layer=bool(fault and first and first["layer"] != layer),
                coverage=monitor.feedback() if monitor else None)


def train_adapter_base(directory, batch_size):
    torch.manual_seed(31)
    model, arrays, objective, _ = workload("transformer", directory, 4096)
    model.cuda()
    ids = arrays[0].cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    for step in range(64):
        offset = step * batch_size % (len(ids) - batch_size + 1)
        batch = ids[offset:offset + batch_size]
        optimizer.zero_grad(set_to_none=True)
        objective(model, batch).backward()
        optimizer.step()
    return model.cpu().state_dict()


def compare_watchdog(name, directory, steps, batch_size, options, faults, base, watchdog):
    from .compare_watchdog import replay

    rows = {}
    for case in (None, *faults):
        printed = []
        row = run(name, directory, 211, steps, batch_size, options, fault=case, base_weights=base, log=printed)
        rows[case or "normal"] = dict(watchdog=replay(watchdog, printed), monitor=row["first"],
                                     correct_first=row["correct_first"])
    return rows


def measure(name, directory, rounds, steps, batch_size, buffer, faults, watchdog=None, focus_head=False, profile="balanced", seed_start=101):
    with TemporaryDirectory() as work:
        path = Path(work, "healthy.json")
        base = train_adapter_base(directory, batch_size) if name == "lora" else None
        baseline = run(name, directory, 11, 18, batch_size, dict(mode="auto"), save=path, base_weights=base)
        if focus_head:
            # Measure a known investigation target; this is deliberately not blind coverage.
            parent = baseline["target"].rpartition(".")[0]
            reference = json.loads(path.read_text(encoding="utf-8"))
            reference["parameters"] = {key: value for key, value in reference["parameters"].items()
                                       if key.rpartition(".")[0] == parent}
            path.write_text(json.dumps(reference), encoding="utf-8")
        options = dict(reference=path, loss_batch_size=16, gradient_batch_size=buffer, profile=profile)
        run(name, directory, 13, 8, batch_size, options, base_weights=base)
        trial = {"plain": [], "monitor": []}
        for seed in range(seed_start, seed_start + rounds):
            for mode in ("plain", "monitor") if seed % 2 else ("monitor", "plain"):
                trial[mode].append(run(name, directory, seed, steps, batch_size,
                                       options if mode == "monitor" else None, base_weights=base))
        issues = {fault: [run(name, directory, seed, steps, batch_size, options, fault=fault, base_weights=base)
                          for seed in range(211, 211 + rounds)] for fault in faults}
        comparison = compare_watchdog(name, directory, steps, batch_size, options, faults, base, watchdog) if watchdog else {}
    plain, monitored = [median(row["seconds"] for row in trial[key]) for key in ("plain", "monitor")]
    return dict(workload=name, steps=steps, rounds=rounds, batch_size=batch_size, gradient_batch_size=buffer,
                plain_median=plain, monitor_median=monitored, overhead_pct=100 * (monitored / plain - 1),
                focus_head=focus_head, profile=profile, peak_delta_mib=median(row["peak_extra_mib"] for row in trial["monitor"]) -
                median(row["peak_extra_mib"] for row in trial["plain"]),
                controls_with_alerts=sum(bool(row["warnings"]) for row in trial["monitor"]),
                faults=sum(map(len, issues.values())),
                correct_first=sum(row["correct_first"] for rows in issues.values() for row in rows),
                wrong_layer=sum(row["wrong_layer"] for rows in issues.values() for row in rows),
                healthy=trial, injected=issues, watchdog_replay=comparison)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--models", nargs="+", choices=WORKLOADS, default=WORKLOADS)
    parser.add_argument("--steps", type=int, default=56)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seed-start", type=int, default=101, help="First seed for the paired healthy runs")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--gradient-batch-size", type=int, default=8)
    parser.add_argument("--profile", choices=("light", "balanced", "deep"), default="balanced")
    parser.add_argument("--focus-head", action="store_true", help="Limit expectations to the injection target's layer")
    parser.add_argument("--skip-faults", action="store_true")
    parser.add_argument("--watchdog-wheel", type=Path)
    args = parser.parse_args()
    if args.profile == "light":
        args.gradient_batch_size = 1
    if args.rounds < 1 or args.steps < 30 or not 1 <= args.batch_size <= 64:
        parser.error("Use positive rounds, at least 30 steps and a batch size of 1–64")
    watchdog = None
    if args.watchdog_wheel:
        from .compare_watchdog import WHEEL_SHA256
        if sha256(args.watchdog_wheel.read_bytes()).hexdigest() != WHEEL_SHA256:
            parser.error("Use the pinned mldoct 1.0.0 wheel")
        sys.path.insert(0, str(args.watchdog_wheel.resolve() / "mldoctor"))
        try:
            import watchdog
        finally:
            sys.path.pop(0)
    torch.set_num_threads(1)
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, sdk=md.__version__, workloads=[])
    for name in args.models:
        row = measure(name, args.data, args.rounds, args.steps, args.batch_size, args.gradient_batch_size,
                      () if args.skip_faults else ("missing", "zero", "zero_lr"), watchdog=watchdog, focus_head=args.focus_head, profile=args.profile, seed_start=args.seed_start)
        report["workloads"].append(row)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print({k: v for k, v in row.items() if k not in ("healthy", "injected")}, flush=True)


if __name__ == "__main__":
    main()
