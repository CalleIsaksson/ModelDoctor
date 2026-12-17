"""Compare saved models across three known references on reused validation data."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / '.analysis-deps'), str(ROOT / '.fast-deps')]
import numpy as np
from catboost import CatBoostClassifier

from research.experiments.catboost_fault_experiments import aligned_probabilities, checked_rows
from research.experiments.fast_fault_experiments import records, sha256
from src.modeldoctor.telemetry.fault_data import FAULT_LABELS
from src.modeldoctor.inference.fault_metrics import classification_metrics
from research.experiments.reference_robustness_experiments import add_relative_features, reference_matrices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dirs', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Use a new output path.')
    raw, validation_hash = checked_rows(ROOT / 'data/deep4ge', 'validation')
    report = {'validation_examples': len(raw), 'validation_sha256': validation_hash,
              'independent_final_test_evaluated': False, 'models': {},
              'note': 'Reused development validation, known same-program baselines; some choices coincide. '
                      'Different programs are independent groups; seed matching is not established.'}
    for directory in args.model_dirs:
        config = json.loads((directory / 'modeldoctor_config.json').read_text(encoding='utf-8'))
        model_path = directory / 'model.cbm'
        if sha256(model_path) != config['model_sha256'] or config['feature_set'] != 'target_delta':
            raise ValueError('Unexpected model or unsupported input format.')
        rows, matrices, _ = reference_matrices(raw, 3, config['feature_names'])
        if config.get('relative_features'):
            if config['format'] != 'experimental_relative_paired_catboost_v1':
                raise ValueError('Unexpected relative model format.')
            matrices = [add_relative_features(matrix) for matrix in matrices]
        if len(rows) != len(raw):
            raise ValueError('Some validation targets have no separate reference.')
        model = CatBoostClassifier()
        model.load_model(str(model_path))
        predictions, probabilities, summaries = [], [], []
        for i, matrix in enumerate(matrices):
            probability = aligned_probabilities(model, matrix, model.tree_count_)
            probabilities.append(probability)
            labels = np.asarray(FAULT_LABELS)[np.argmax(probability, axis=1)]
            predictions.append(labels)
            metric = classification_metrics(records(rows, labels))
            summaries.append({'reference_index': i, 'accuracy': metric['accuracy'],
                              'macro_f1': metric['macro_f1'], 'per_label': metric['per_label']})
        pred = np.stack(predictions)
        changed = np.any(pred != pred[0], axis=0)
        averaged_predictions = np.asarray(FAULT_LABELS)[np.argmax(np.mean(probabilities, axis=0), axis=1)]
        averaged = classification_metrics(records(rows, averaged_predictions))
        groups = np.asarray([r['source_group'] for r in rows])
        report['models'][str(directory)] = {'model_sha256': config['model_sha256'],
            'references': summaries, 'any_prediction_changed': int(changed.sum()),
            'fraction_any_prediction_changed': float(changed.mean()),
            'three_reference_average': averaged,
            'mean_group_fraction_changed': float(np.mean([changed[groups == group].mean() for group in set(groups)]))}
        print(f'{directory}: accuracy by reference {[round(s["accuracy"], 4) for s in summaries]}; '
              f'changed={changed.mean():.1%}', flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
