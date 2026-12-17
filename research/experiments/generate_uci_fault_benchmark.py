"""Collect documented single-mutation trajectories on separate UCI datasets.

No external code is run. Data comes from scikit-learn's bundled copies of UCI
datasets. These are controlled configuration mutations, not real-world bug
reports. Dataset families are reserved before any model selection:
digits=train, wine=development, iris and breast_cancer=new holdout.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / '.analysis-deps'))
import numpy as np
import sklearn
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, load_wine
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.nn import functional as F

from src.modeldoctor.telemetry.fault_data import CURVES, DYNAMIC_FEATURES, OUTPUT_COLUMNS, input_hash, log_to_input


PARTS = {'train': ('digits',), 'validation': ('wine',), 'test': ('iris', 'breast_cancer')}
LOADERS = {'digits': load_digits, 'wine': load_wine, 'iris': load_iris,
           'breast_cancer': load_breast_cancer}
ATTRIBUTION = {
    'digits': {'citation': 'Alpaydin and Kaynak (1998), Optical Recognition of Handwritten Digits',
               'doi': '10.24432/C50P49', 'url': 'https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits'},
    'wine': {'citation': 'Aeberhard and Forina (1992), Wine', 'doi': '10.24432/C5PC7J',
             'url': 'https://archive.ics.uci.edu/dataset/109/wine'},
    'iris': {'citation': 'Fisher (1936), Iris', 'doi': '10.24432/C56C76',
             'url': 'https://archive.ics.uci.edu/dataset/53/iris'},
    'breast_cancer': {'citation': 'Wolberg, Mangasarian, Street and Street (1993), Breast Cancer Wisconsin (Diagnostic)',
                      'doi': '10.24432/C5DW2B', 'url': 'https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic'},
}
INJECTIONS = {
    'baseline': ('no_injected_fault', None, None),
    'activation_batch_softmax': ('activation_fault', 'output_activation', 'batch_softmax'),
    'activation_softmax_before_cross_entropy': ('activation_fault', 'output_activation', 'softmax'),
    'hyperparameter_high_lr': ('hyperparameter_fault', 'learning_rate', 0.5),
    'layer_bottleneck': ('layer_fault', 'width', 1),
    'loss_l1': ('loss_fault', 'loss', 'l1_logits'),
    'optimization_no_step': ('optimization_fault', 'optimizer_step', False),
    'weight_zero': ('weight_fault', 'initialization', 'zeros'),
    'regularization_dropout': ('regularization_fault', 'dropout', 0.95),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def data_for(dataset, seed):
    bunch = LOADERS[dataset]()
    x = np.asarray(bunch.data, dtype=np.float32)
    y = np.asarray(bunch.target, dtype=np.int64)
    raw_hash = hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest()
    train_x, val_x, train_y, val_y = train_test_split(x, y, test_size=.3, random_state=seed, stratify=y)
    if len(train_x) > 512:
        train_x, _, train_y, _ = train_test_split(train_x, train_y, train_size=512, random_state=seed + 17, stratify=train_y)
    if len(val_x) > 256:
        val_x, _, val_y, _ = train_test_split(val_x, val_y, train_size=256, random_state=seed + 23, stratify=val_y)
    # Scaling is fit on the training partition only, separately for each seed.
    mean, std = train_x.mean(axis=0), train_x.std(axis=0)
    std = np.where(std > 1e-6, std, 1)
    train_x, val_x = (train_x - mean) / std, (val_x - mean) / std
    return (torch.from_numpy(train_x.astype(np.float32)), torch.from_numpy(train_y),
            torch.from_numpy(val_x.astype(np.float32)), torch.from_numpy(val_y), raw_hash,
            len(set(y.tolist())))


def configs(dataset, kind, mutation):
    base = {'dataset': dataset, 'architecture': {'dense': 'FNN', 'conv': 'CNN', 'recurrent': 'RNN'}[kind],
            'kind': kind, 'width': 24, 'output_activation': 'identity', 'learning_rate': .01,
            'loss': 'cross_entropy', 'optimizer_step': True, 'initialization': 'default', 'dropout': .1}
    label, key, value = INJECTIONS[mutation]
    changed = dict(base)
    if key is not None:
        changed[key] = value
    return base, changed, label


class UCIModel(nn.Module):
    def __init__(self, inputs, classes, config):
        super().__init__()
        width = config['width']
        self.kind, self.output_activation = config['kind'], config['output_activation']
        self.activations = []
        self.dropout = nn.Dropout(config['dropout'])
        if self.kind == 'dense':
            self.hidden = nn.Linear(inputs, width)
        elif self.kind == 'conv':
            if inputs != 64:
                raise ValueError('Convolutional program requires 8x8 digits.')
            self.conv = nn.Conv2d(1, width, 3, padding=1)
            self.hidden = nn.Linear(width * 4 * 4, width)
        elif self.kind == 'recurrent':
            self.recurrent = nn.GRU(1, width, batch_first=True)
            self.hidden = nn.Linear(width, width)
        else:
            raise ValueError('Unknown program.')
        self.head = nn.Linear(width, classes)
        if config['initialization'] == 'zeros':
            with torch.no_grad():
                for parameter in self.parameters():
                    parameter.zero_()

    def forward(self, x):
        self.activations = []
        if self.kind == 'conv':
            x = x.reshape(-1, 1, 8, 8)
            x = torch.relu(self.conv(x))
            self.activations.append(('relu', x.detach()))
            x = F.max_pool2d(x, 2).flatten(1)
        elif self.kind == 'recurrent':
            x, _ = self.recurrent(x.unsqueeze(-1))
            x = x[:, -1, :]
        x = torch.relu(self.hidden(x))
        self.activations.append(('relu', x.detach()))
        outputs = self.head(self.dropout(x))
        if self.output_activation == 'batch_softmax':
            outputs = torch.softmax(outputs, dim=0)
            self.activations.append(('softmax', outputs.detach()))
        elif self.output_activation == 'softmax':
            outputs = torch.softmax(outputs, dim=-1)
            self.activations.append(('softmax', outputs.detach()))
        return outputs


def objective(outputs, target, config):
    if config['loss'] == 'l1_logits':
        return F.l1_loss(outputs, F.one_hot(target, outputs.shape[1]).to(outputs.dtype))
    return F.cross_entropy(outputs, target)


def telemetry(model, optimizer, x, y, config, metrics, previous):
    model.eval()
    model.zero_grad(set_to_none=True)
    outputs = model(x[:64])
    objective(outputs, y[:64], config).backward()
    weights = torch.cat([p.detach().flatten() for p in model.parameters()])
    grads = [p.grad.detach().flatten() for p in model.parameters() if p.grad is not None]
    if not grads:
        raise ValueError('No measured gradients in instrumentation probe.')
    gradients = torch.cat(grads)
    by_module = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            by_module.setdefault(name.rsplit('.', 1)[0], []).append(parameter.grad.detach().flatten())
    norms = torch.stack([torch.linalg.vector_norm(torch.cat(values)) for values in by_module.values()])
    activation = torch.cat([values.flatten() for _, values in model.activations])
    relu = [values.flatten() for name, values in model.activations if name == 'relu']
    saturated = [values.flatten() for name, values in model.activations if name in ('sigmoid', 'tanh')]
    mean_weight, std_weight = weights.mean().item(), weights.std(unbiased=False).item()
    result = {
        'large_weight_count': int((weights.abs() > 10).sum()),
        'acc_gap_too_big': int(abs(metrics['train_acc'] - metrics['val_acc']) > .1),
        'loss_oscillation': int(previous is not None and abs(metrics['train_loss'] - previous['train_loss']) > .01),
        'dying_relu': int(bool(relu) and (torch.cat(relu) <= 0).float().mean().item() > .7),
        'gradient_vanish': int(gradients.abs().mean().item() < 1e-4),
        'gradient_explode': int(gradients.abs().max().item() > 70),
        'decrease_acc_count': int(previous is not None and metrics['train_acc'] < previous['train_acc']),
        'increase_loss_count': int(previous is not None and metrics['train_loss'] > previous['train_loss']),
        'cons_mean_weight_count': int(previous is not None and mean_weight == previous['weight_mean']),
        'cons_std_weight_count': int(previous is not None and std_weight == previous['weight_std']),
        'nan_weight_count': int(torch.isnan(weights).sum()), 'nan_gradients_count': int(torch.isnan(gradients).sum()),
        'saturated_activation': int(bool(saturated) and (torch.cat(saturated).abs() > .97).float().mean().item() > .5),
        'mean_gradient': norms.mean().item(), 'gradient_std': norms.std(unbiased=False).item(),
        'gradient_max': norms.max().item(), 'gradient_min': norms.min().item(),
        'gradient_median': norms.median().item(), 'adjusted_lr': optimizer.param_groups[0]['lr'],
        'mean_activation': activation.mean().item(), 'std_activation': activation.std(unbiased=False).item(),
        'mean_grad': gradients.mean().item(), 'std_grad': gradients.std(unbiased=False).item(),
    }
    if set(result) != set(DYNAMIC_FEATURES) or not all(math.isfinite(float(v)) for v in result.values()):
        raise ValueError('Non-finite or incomplete measured telemetry.')
    return result, {**metrics, 'weight_mean': mean_weight, 'weight_std': std_weight}


def collect(dataset, kind, seed, mutation, epochs):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train_x, train_y, val_x, val_y, data_hash, classes = data_for(dataset, seed)
    base, config, label = configs(dataset, kind, mutation)
    model = UCIModel(train_x.shape[1], classes, config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    history, previous = [], None
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(train_x), generator=torch.Generator().manual_seed(seed * 1000 + epoch))
        for start in range(0, len(train_x), 64):
            idx = order[start:start + 64]
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model(train_x[idx]), train_y[idx], config)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite training loss; do not replace with invented measurements.')
            loss.backward()
            if config['optimizer_step']:
                optimizer.step()
        model.eval()
        with torch.no_grad():
            train_outputs, val_outputs = model(train_x), model(val_x)
            metrics = {'train_loss': objective(train_outputs, train_y, config).item(),
                       'val_loss': objective(val_outputs, val_y, config).item(),
                       'train_acc': (train_outputs.argmax(1) == train_y).float().mean().item(),
                       'val_acc': (val_outputs.argmax(1) == val_y).float().mean().item()}
        signals, previous = telemetry(model, optimizer, train_x, train_y, config, metrics, previous)
        history.append({'epoch': epoch, **metrics, **signals})
    return history, {'dataset': dataset, 'program': f'{dataset}_{kind}', 'seed': seed, 'injection': mutation,
        'diagnosis': label, 'baseline_config': base, 'run_config': config,
        'changed_config_keys': [key for key in base if base[key] != config[key]],
        'data_sha256': data_hash, 'train_size': len(train_x), 'validation_size': len(val_x),
        'last_metrics': metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--part', choices=PARTS, required=True)
    parser.add_argument('--output-root', type=Path, default=ROOT / 'data/uci_faults_v1')
    parser.add_argument('--epochs', type=int, default=18)
    args = parser.parse_args()
    if args.epochs < 2 or args.epochs > 100:
        parser.error('Use 2–100 epochs per small source program.')
    directory = args.output_root / args.part
    if directory.exists():
        raise FileExistsError('Existing split is protected; choose a new output root.')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    (directory / 'raw').mkdir(parents=True)
    records, rows, start = [], [], time.perf_counter()
    seeds = (41, 83)
    for dataset in PARTS[args.part]:
        kinds = ('dense', 'conv') if dataset == 'digits' else ('dense', 'recurrent')
        for kind in kinds:
            for seed in seeds:
                for injection in INJECTIONS:
                    history, record = collect(dataset, kind, seed, injection, args.epochs)
                    name = f'{dataset}__{kind}__{seed}__{injection}'
                    path = directory / 'raw' / f'{name}.csv'
                    with path.open('w', encoding='utf-8', newline='') as stream:
                        writer = csv.DictWriter(stream, fieldnames=('epoch', *CURVES, *DYNAMIC_FEATURES))
                        writer.writeheader()
                        writer.writerows(history)
                    observed = log_to_input(history, record['run_config']['architecture'])
                    row = {'example_id': f'uci_v1_{name}', 'source': 'uci_faults_v1',
                           'source_group': f'uci_v1:{dataset}:{kind}', 'source_file': f'raw/{name}.csv',
                           'source_sha256': sha256(path), 'split': args.part, **observed, 'diagnosis': record['diagnosis']}
                    row['input_sha256'] = input_hash(row)
                    record.update(example_id=row['example_id'], input_sha256=row['input_sha256'],
                                  source_sha256=row['source_sha256'], source_file=row['source_file'])
                    rows.append(row)
                    records.append(record)
                    print(f'{args.part} {len(rows)} {name}: val_acc={record["last_metrics"]["val_acc"]:.3f}', flush=True)
    csv_path = directory / f'modeldoctor_{args.part}.csv'
    with csv_path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    baselines = [r['last_metrics']['val_acc'] for r in records if r['injection'] == 'baseline']
    report = {'dataset': 'uci_faults_v1', 'part': args.part, 'dataset_families': list(PARTS[args.part]),
        'kind': 'real UCI input datasets with controlled program mutations; not real-world defect reports',
        'datasets_are_small': True, 'family_partitions_predeclared': PARTS,
        'attribution': {name: {**ATTRIBUTION[name], 'license': 'CC BY 4.0'} for name in PARTS[args.part]},
        'shared_generator_and_telemetry': True, 'source_program_groups': sorted({r['source_group'] for r in rows}),
        'seed_values': list(seeds), 'epochs': args.epochs, 'torch_version': str(torch.__version__),
        'sklearn_version': sklearn.__version__, 'generator_sha256': sha256(Path(__file__)),
        'csv_sha256': sha256(csv_path), 'records': records, 'examples': len(records),
        'baseline_min_validation_accuracy': min(baselines), 'baseline_mean_validation_accuracy': sum(baselines) / len(baselines),
        'seconds': time.perf_counter() - start,
        'telemetry_note': 'Measured on a fixed training probe after each epoch; definitions approximate Deep4ge and '
                          'the two frameworks may differ. Values are not interchangeable without validation.',
        'label_note': 'Category is the known deliberately changed configuration. Some changes can be valid choices; '
                      'the label is not proof of a defect, performance regression or root cause.'}
    (directory / 'manifest.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({key: report[key] for key in ('part', 'examples', 'baseline_min_validation_accuracy',
        'baseline_mean_validation_accuracy', 'seconds')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
