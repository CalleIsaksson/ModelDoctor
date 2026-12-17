"""Short program-held-out trials with multiple references and group weights.

Reference choices in evaluation are known baselines, as required at inference.
The untouched final test is not loaded. Validation has been reused previously.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / '.analysis-deps'), str(ROOT / '.fast-deps')]
import numpy as np
from catboost import CatBoostClassifier
from sklearn.model_selection import GroupKFold

from research.experiments.catboost_fault_experiments import aligned_probabilities, checked_rows
from research.experiments.evaluate_paired_triage import find_thresholds, threshold_metrics
from research.experiments.fast_fault_experiments import FEATURE_VERSION, features_matrix, records, sha256
from src.modeldoctor.telemetry.fault_data import FAULT_LABELS
from src.modeldoctor.inference.fault_metrics import classification_metrics
from research.experiments.paired_fault_experiments import PAIR_VERSION
from research.experiments.paired_improvement_experiments import procedural_reference_pairs


def reference_matrices(rows, reference_count, keys=None):
    """Deterministically space distinct known baseline choices within each group."""
    pool = defaultdict(list)
    for index, row in enumerate(rows):
        if row['diagnosis'] == 'no_injected_fault':
            pool[row['source_group']].append(index)
    for indexes in pool.values():
        indexes.sort(key=lambda i: rows[i]['example_id'])
    kept, choices = [], [[] for _ in range(reference_count)]
    for index, row in enumerate(rows):
        candidates = [i for i in pool[row['source_group']]
                      if rows[i]['example_id'] != row['example_id']
                      and rows[i]['input_sha256'] != row['input_sha256']]
        if not candidates:
            continue
        kept.append(index)
        for j in range(reference_count):
            choices[j].append(candidates[min(j * len(candidates) // reference_count, len(candidates) - 1)])
    features, keys = features_matrix(rows, keys)
    target = features[kept]
    return ([rows[i] for i in kept],
            [np.concatenate((target, target - features[indices]), axis=1) for indices in choices], keys)


def sample_weights(labels, groups, group_power):
    """Balance classes after downweighting overrepresented source programs."""
    group_counts = Counter(groups)
    weight = np.array([group_counts[group] ** -group_power for group in groups], dtype=float)
    class_mass = {label: weight[labels == label].sum() for label in set(labels)}
    weight *= np.array([1.0 / class_mass[label] for label in labels])
    return weight / weight.mean()


def add_relative_features(matrix):
    """Add bounded relative differences of observed signed-log measurements."""
    if matrix.shape[1] % 2:
        raise ValueError('Expected target and delta feature blocks.')
    count = matrix.shape[1] // 2
    target, delta = matrix[:, :count], matrix[:, count:]
    reference = target - delta
    with np.errstate(invalid='ignore', divide='ignore'):
        relative = delta / (np.abs(target) + np.abs(reference) + 1e-8)
    return np.concatenate((matrix, relative), axis=1)


def model_for(trees=400):
    return CatBoostClassifier(iterations=trees, depth=6, learning_rate=0.08,
        loss_function='MultiClass', task_type='GPU', devices='0', gpu_ram_part=0.35,
        random_seed=42, thread_count=2, nan_mode='Min', allow_writing_files=False, verbose=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'research/results/short_approach/reference_robustness')
    parser.add_argument('--model-dir', type=Path, default=ROOT / 'models/modeldoctor_paired_robustness')
    parser.add_argument('--evaluation-references', type=int, choices=(1, 3), default=1,
                        help='Number of user-supplied known baselines averaged during evaluation.')
    parser.add_argument('--relative-features', action='store_true',
                        help='Experimentally append normalized target-reference differences.')
    args = parser.parse_args()
    if (args.output_dir / 'report.json').exists() or args.model_dir.exists():
        raise FileExistsError('Use fresh output and model directories.')
    original, train_hash = checked_rows(ROOT / 'data/deep4ge', 'train')
    augmented, augmented_hash = checked_rows(ROOT / 'data/deep4ge_reference_v1', 'train')
    identity = lambda r: (r['example_id'], r['source_group'], r['diagnosis'], r['input_sha256'])
    if [identity(r) for r in original] != [identity(r) for r in augmented[:len(original)]]:
        raise ValueError('Augmentation does not match original rows.')
    provenance = json.loads((ROOT / 'data/deep4ge_reference_v1/preparation_report.json').read_text(encoding='utf-8'))
    manifest_path = ROOT / 'data/reference_faults_v1/collection_manifest.json'
    if sha256(manifest_path) != provenance['reference_manifest_sha256']:
        raise ValueError('Synthetic provenance mismatch.')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    synthetic, synthetic_refs = procedural_reference_pairs(augmented[len(original):], manifest)
    start = time.perf_counter()
    rows, matrices, keys = reference_matrices(original, 3)
    synthetic_x, _ = features_matrix(synthetic, keys)
    synthetic_ref_x, _ = features_matrix(synthetic_refs, keys)
    synthetic_matrix = np.concatenate((synthetic_x, synthetic_x - synthetic_ref_x), axis=1)
    if args.relative_features:
        matrices = [add_relative_features(matrix) for matrix in matrices]
        synthetic_matrix = add_relative_features(synthetic_matrix)
    labels = np.array([row['diagnosis'] for row in rows])
    groups = np.array([row['source_group'] for row in rows])
    synth_labels = np.array([row['diagnosis'] for row in synthetic])
    synth_groups = np.array([row['source_group'] for row in synthetic])
    folds = list(GroupKFold(n_splits=3).split(matrices[0], labels, groups))
    configs, probabilities_by_name = {}, {}
    for references in (1, 3):
        for group_power in (0.0, 0.5, 1.0):
            probabilities = {trees: np.zeros((len(rows), len(FAULT_LABELS))) for trees in (200, 400)}
            for fold_number, (fit, held) in enumerate(folds, 1):
                assert not (set(groups[fit]) & set(groups[held]))
                fit_x = np.concatenate([matrix[fit] for matrix in matrices[:references]] + [synthetic_matrix])
                fit_y = np.concatenate([labels[fit]] * references + [synth_labels])
                fit_groups = np.concatenate([groups[fit]] * references + [synth_groups])
                model = model_for()
                model.fit(fit_x, fit_y, sample_weight=sample_weights(fit_y, fit_groups, group_power))
                for trees in (200, 400):
                    probabilities[trees][held] = np.mean(
                        [aligned_probabilities(model, matrix[held], trees)
                         for matrix in matrices[:args.evaluation_references]], axis=0)
                print(f'refs={references}, group_power={group_power}: fold {fold_number}/3', flush=True)
            for trees in (200, 400):
                name = f'refs{references}_group{group_power}_{trees}'
                predicted = np.asarray(FAULT_LABELS)[np.argmax(probabilities[trees], axis=1)]
                metrics = classification_metrics(records(rows, predicted))
                configs[name] = {'references': references, 'group_power': group_power, 'trees': trees, 'oof': metrics}
                probabilities_by_name[name] = probabilities[trees]
                print(f'{name} OOF accuracy={metrics["accuracy"]:.2%} macro_f1={metrics["macro_f1"]:.4f}', flush=True)
    selected = max(configs, key=lambda n: (configs[n]['oof']['macro_f1'], configs[n]['oof']['accuracy']))
    choice = configs[selected]
    thresholds, evidence = find_thresholds(rows, probabilities_by_name[selected])
    # This development validation set has been used before and is not a final test.
    original_validation, val_hash = checked_rows(ROOT / 'data/deep4ge', 'validation')
    validation, val_matrices, _ = reference_matrices(original_validation, 3, keys)
    if args.relative_features:
        val_matrices = [add_relative_features(matrix) for matrix in val_matrices]
    if len(validation) != len(original_validation) or set(groups) & {r['source_group'] for r in validation}:
        raise ValueError('Validation coverage or program isolation failed.')
    if {r['input_sha256'] for r in validation} & {r['input_sha256'] for r in augmented}:
        raise ValueError('Input leak into validation.')
    fit_x = np.concatenate(matrices[:choice['references']] + [synthetic_matrix])
    fit_y = np.concatenate([labels] * choice['references'] + [synth_labels])
    fit_groups = np.concatenate([groups] * choice['references'] + [synth_groups])
    model = model_for(choice['trees'])
    fit_start = time.perf_counter()
    model.fit(fit_x, fit_y, sample_weight=sample_weights(fit_y, fit_groups, choice['group_power']))
    fit_seconds = time.perf_counter() - fit_start
    validation_results = []
    for i, matrix in enumerate(val_matrices):
        prob = aligned_probabilities(model, matrix, choice['trees'])
        predicted = np.asarray(FAULT_LABELS)[np.argmax(prob, axis=1)]
        validation_results.append({'reference_index': i, 'classification': classification_metrics(records(validation, predicted)),
                                   'triage': threshold_metrics(validation, prob, thresholds)})
    combined = np.mean([aligned_probabilities(model, matrix, choice['trees'])
                        for matrix in val_matrices[:args.evaluation_references]], axis=0)
    combined_prediction = np.asarray(FAULT_LABELS)[np.argmax(combined, axis=1)]
    combined_validation = classification_metrics(records(validation, combined_prediction))
    args.model_dir.mkdir(parents=True)
    model.save_model(str(args.model_dir / 'model.cbm'))
    metadata = {'format': 'experimental_relative_paired_catboost_v1' if args.relative_features else 'modeldoctor_paired_catboost_v2', 'feature_version': FEATURE_VERSION,
        'pair_version': PAIR_VERSION, 'feature_names': keys, 'feature_set': 'target_delta',
        'label_order': list(FAULT_LABELS), 'class_order': [str(label) for label in model.classes_],
        'selected': selected, 'thresholds': thresholds, 'model_sha256': sha256(args.model_dir / 'model.cbm'),
        'train_sha256': train_hash, 'augmented_train_sha256': augmented_hash, 'validation_sha256': val_hash,
        'synthetic_examples': len(synthetic), 'requires_user_supplied_trusted_reference_from_same_program': True,
        'evaluation_reference_count': args.evaluation_references,
        'relative_features': args.relative_features,
        'final_test_evaluated': False}
    (args.model_dir / 'modeldoctor_config.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    report = {'selected': selected, 'selection': 'Highest grouped training OOF macro F1, accuracy tie-break; validation after selection.',
        'training_examples': len(rows), 'synthetic_examples': len(synthetic), 'synthetic_families': 1,
        'candidates': configs, 'thresholds': thresholds, 'threshold_evidence_training_oof': evidence,
        'validation_alternative_references': validation_results, 'validation_averaged': combined_validation,
        'validation_averaged_triage': threshold_metrics(validation, combined, thresholds),
        'final_model_training_seconds': fit_seconds,
        'total_seconds': time.perf_counter() - start, 'model': metadata, 'final_test_opened_or_evaluated': False,
        'caveat': 'Development validation was reused. Alternative references from the same program are not guaranteed to match seed.'}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(f'Selected {selected}, validation accuracy={combined_validation["accuracy"]:.2%}, '
          f'macro_f1={combined_validation["macro_f1"]:.4f}, total={report["total_seconds"]:.1f}s', flush=True)


if __name__ == '__main__':
    main()
