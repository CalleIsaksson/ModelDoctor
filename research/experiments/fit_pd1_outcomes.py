"""Fit and test early warnings on published PD1 training runs."""

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import tarfile

import numpy as np

from src.modeldoctor.inference.paired_inference import _load_local_dependencies


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "research/results/real_training_v1"
MODEL = ROOT / "models/modeldoctor_pd1_v1"
MEMBER = "pd1/pd1_unmatched_phase1_results.jsonl.gz"
SPLITS = {"train": ("cifar10", "fashion_mnist", "svhn_no_extra"),
          "development": ("cifar100", "mnist"), "reserved": ("imagenet", "lm1b")}
METRICS = ("train/ce_loss", "valid/ce_loss", "train/error_rate", "valid/error_rate")
NAMES = ("early_curves", "early_curves_and_settings", "early_validation_curves")
LATE_ERROR_GAP = .05


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")


def read_trials(archive, datasets):
    trials = defaultdict(list)
    seen = set()
    with tarfile.open(archive) as source, gzip.GzipFile(fileobj=source.extractfile(MEMBER)) as rows:
        for line in rows:
            row = json.loads(line)
            if row["dataset"] not in datasets or row["status"] != "done":
                continue
            steps = row["global_step"]
            values = [row[name] for name in METRICS]
            if not isinstance(steps, list) or len(steps) < 12 or any(a >= b for a, b in zip(steps, steps[1:])):
                continue
            prefix = len(steps) // 4
            early = [series[:prefix] if aligned(series, steps) and all(finite(value) for value in series[:prefix])
                     else None for series in values]
            if early[1] is None or early[3] is None:
                continue
            late = values[-1][-3:]
            if not all(finite(value) and 0 <= value <= 1 for val_errors in (early[3], late) for value in val_errors):
                continue
            if early[2] is not None and not all(0 <= value <= 1 for value in early[2]):
                early[2] = None
            params = row["hparams"]
            schedule, optimizer = params["lr_hparams"].copy(), params["opt_hparams"].copy()
            coordinates = (math.log(schedule.pop("initial_value")), schedule.pop("power"),
                           schedule.pop("decay_steps_factor"), optimizer.pop("momentum"))
            fixed = {**params, "lr_hparams": schedule, "opt_hparams": optimizer}
            group = (row["dataset"], row["model"], json.dumps(fixed, sort_keys=True), tuple(steps))
            trial = row["trial_dir"]
            if trial in seen:
                # The same archived trial must only contribute once.
                continue
            seen.add(trial)
            trials[group].append((trial, coordinates, early, float(np.mean(late))))
    return trials


def finite(value):
    return value is not None and math.isfinite(value)


def aligned(series, steps):
    return isinstance(series, list) and len(series) == len(steps)


def curve_features(target, reference):
    features = []
    for index, (a, b) in enumerate(zip(target, reference, strict=True)):
        if a is None or b is None:
            features.extend((None, None, None))
            continue
        for x, y in ((a[0], b[0]), (a[-1], b[-1]), (a[-1] - a[0], b[-1] - b[0])):
            delta = x - y
            if index < 2:
                delta /= abs(x) + abs(y) + 1e-8
            features.append(delta)
    return features


def make_pairs(groups):
    results = []
    for (dataset, model, _, steps), trials in sorted(groups.items()):
        if len(trials) < 2:
            continue
        # Use the logged settings and a stable ID ordering to form pairs before reading outcomes.
        trials = sorted(trials, key=lambda row: hashlib.sha256(row[0].encode()).digest())
        coords = np.asarray([row[1] for row in trials])
        available = np.ones(len(trials), dtype=bool)
        for index, target in enumerate(trials):
            if not available[index]:
                continue
            available[index] = False
            differences = coords - coords[index]
            nuisance = np.abs(differences[:, 1:]) / (.3, .15, .12)
            eligible = available & (np.abs(differences[:, 0]) >= math.log(2)) & (nuisance <= 1).all(axis=1)
            if not eligible.any():
                continue
            distance = np.where(eligible, np.linalg.norm(nuisance, axis=1), float("inf"))
            neighbor = int(distance.argmin())
            available[neighbor] = False
            reference = trials[neighbor]
            delta = target[3] - reference[3]
            results.append({"dataset": dataset, "model": model, "target": target[0], "reference": reference[0],
                            "features": curve_features(target[2], reference[2]),
                            "settings": (coords[index] - coords[neighbor]).tolist(),
                            "early_error_gap": target[2][-1][-1] - reference[2][-1][-1],
                            "late_error_gap": delta, "underperformed": delta >= LATE_ERROR_GAP,
                            "first_steps": len(steps) // 4, "total_steps": len(steps)})
    if not results or len({pair["underperformed"] for pair in results}) < 2:
        raise ValueError("Both outcomes are required.")
    all_ids = [pair[key] for pair in results for key in ("target", "reference")]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Each PD1 trial should appear at most once.")
    return results


def inputs(pairs, name):
    if name == NAMES[2]:
        return [pair["features"][3:6] + pair["features"][9:12] for pair in pairs]
    return [pair["features"] + (pair["settings"] if name == NAMES[1] else []) for pair in pairs]


def available_indices(pairs, name):
    if name in (NAMES[2], "early_error_baseline"):
        return np.ones(len(pairs), dtype=bool)
    return np.asarray([all(value is not None for value in row["features"]) for row in pairs])


def policy(scores, pairs, thresholds):
    labels = np.asarray([row["underperformed"] for row in pairs])
    for cutoff in thresholds:
        selected = scores >= cutoff
        if selected.sum() >= 30 and (selected & labels).sum() / selected.sum() >= .85:
            return cutoff
    return None


def metrics(scores, pairs, cutoff):
    from sklearn.metrics import roc_auc_score

    labels = np.asarray([row["underperformed"] for row in pairs])
    accepted = scores >= cutoff if cutoff is not None else np.zeros(len(labels), dtype=bool)
    correct = int((accepted & labels).sum())
    return {"pairs": len(pairs), "positives": int(labels.sum()), "warnings": int(accepted.sum()),
            "correct_warnings": correct, "precision": correct / int(accepted.sum()) if accepted.any() else None,
            "recall": correct / int(labels.sum()) if labels.any() else None,
            "roc_auc": float(roc_auc_score(labels, scores)) if len(set(labels)) == 2 else None,
            "cutoff": cutoff}


def fit(archive, classifier):
    if MODEL.exists() or (OUTPUT / "pd1_freeze.json").exists():
        raise FileExistsError("Use a fresh directory for this experiment.")
    splits = {key: make_pairs(read_trials(archive, SPLITS[key])) for key in ("train", "development")}
    train, dev = splits["train"], splits["development"]
    MODEL.mkdir(parents=True)
    configurations = {}
    existing_gap = np.asarray([pair["early_error_gap"] for pair in dev])
    cutoff = policy(existing_gap, dev, (.025, .04, .05, .06, .075, .10, .125, .15, .2))
    configurations["early_error_baseline"] = metrics(existing_gap, dev, cutoff)
    hashes = {}
    for name in NAMES:
        training = [pair for pair, include in zip(train, available_indices(train, name), strict=True) if include]
        validation = [pair for pair, include in zip(dev, available_indices(dev, name), strict=True) if include]
        labels = [int(pair["underperformed"]) for pair in training]
        model = classifier(iterations=350, depth=4, learning_rate=.035, random_seed=42, thread_count=4,
                           allow_writing_files=False, verbose=False).fit(inputs(training, name), labels)
        artifact = MODEL / f"{name}.cbm"
        model.save_model(str(artifact))
        hashes[name] = sha(artifact)
        scores = model.predict_proba(inputs(validation, name), thread_count=4)[:, 1]
        cutoff = policy(scores, validation, (.5, .55, .60, .65, .70, .75, .80, .85, .90, .95, .975))
        configurations[name] = metrics(scores, validation, cutoff)
    frozen = {"archive_sha256": sha(archive), "script_sha256": sha(Path(__file__)), "models": hashes,
              "datasets": SPLITS, "training_pairs": len(train), "development": configurations,
              "scope": "Predict a five-point later validation-error gap from the first quarter of matched logged checkpoints."}
    save(OUTPUT / "pd1_freeze.json", frozen)
    print(json.dumps(frozen, indent=2), flush=True)


def evaluate(archive, classifier):
    frozen = json.loads((OUTPUT / "pd1_freeze.json").read_text(encoding="utf-8"))
    if sha(archive) != frozen["archive_sha256"] or sha(Path(__file__)) != frozen["script_sha256"]:
        raise ValueError("The archived data or evaluation script changed after fitting.")
    for name in NAMES:
        if sha(MODEL / f"{name}.cbm") != frozen["models"][name]:
            raise ValueError("The frozen model changed.")
    pairs = make_pairs(read_trials(archive, SPLITS["reserved"]))
    predictions = {"early_error_baseline": np.asarray([pair["early_error_gap"] for pair in pairs])}
    for name in NAMES:
        model = classifier()
        model.load_model(str(MODEL / f"{name}.cbm"))
        available = available_indices(pairs, name)
        scores = np.full(len(pairs), np.nan)
        if available.any():
            eligible = [pair for pair, include in zip(pairs, available, strict=True) if include]
            scores[available] = model.predict_proba(inputs(eligible, name), thread_count=4)[:, 1]
        predictions[name] = scores
    by_dataset = {
        dataset: summarize(predictions, pairs, frozen, np.array([row["dataset"] == dataset for row in pairs]))
        for dataset in SPLITS["reserved"]
    }
    totals = summarize(predictions, pairs, frozen, np.ones(len(pairs), dtype=bool))
    output = {"freeze_sha256": sha(OUTPUT / "pd1_freeze.json"), "metrics": totals, "by_dataset": by_dataset,
              "predictions": [{key: value for key, value in pair.items() if key != "features"} |
                              {"scores": {name: float(scores[index]) if np.isfinite(scores[index]) else None
                                          for name, scores in predictions.items()}}
                              for index, pair in enumerate(pairs)]}
    save(OUTPUT / "pd1_reserved.json", output)
    print(json.dumps({"metrics": totals, "by_dataset": by_dataset}, indent=2), flush=True)


def summarize(predictions, rows, frozen, subset):
    result = {}
    for name, scores in predictions.items():
        present = subset & np.isfinite(scores)
        eligible = [row for row, include in zip(rows, present, strict=True) if include]
        result[name] = (metrics(scores[present], eligible, frozen["development"][name]["cutoff"])
                        if eligible else None)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "reserved"))
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    _, classifier = _load_local_dependencies()
    {"fit": fit, "reserved": evaluate}[args.phase](args.archive, classifier)
