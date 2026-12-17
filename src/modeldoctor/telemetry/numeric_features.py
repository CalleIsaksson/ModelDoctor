"""Portable numeric inputs for CatBoost."""
import json

from src.modeldoctor.telemetry.analysis_features import observed_features
from src.modeldoctor.telemetry.fault_data import CURVES


def numeric_features(row):
    """Expand measured curves without reading targets or source identifiers."""
    result = observed_features(row)
    for name in CURVES:
        values = json.loads(row[name])
        if not values or len(values) > 12:
            raise ValueError("Curves must contain 1–12 observed points.")
        for index in range(12):
            value = values[index] if index < len(values) else None
            result[f"{name}_point_{index:02d}"] = float(value) if value is not None else float("nan")
        first, last = values[0], values[-1]
        if first is not None and last is not None:
            result[f"{name}_relative_change"] = (last - first) / max(abs(first), abs(last), 1e-8)
        else:
            result[f"{name}_relative_change"] = float("nan")
    return result


def features_matrix(rows, keys=None):
    import numpy as np
    features = [numeric_features(row) for row in rows]
    if keys is None:
        keys = sorted(features[0])
    if any(set(row) != set(keys) for row in features):
        raise ValueError("Inconsistent observed feature schema.")
    matrix = np.asarray([[row[key] for key in keys] for row in features], dtype=np.float64)
    matrix[~np.isfinite(matrix)] = np.nan
    # Monotonic signed logarithms retain ordering and tame unusually large
    # gradient/loss values. Missing values remain missing for fitted imputation.
    matrix = np.sign(matrix) * np.log1p(np.abs(matrix))
    return matrix, keys
