
from pathlib import Path
import csv
import json
from typing import Dict, List, Protocol, TypedDict, Tuple

import numpy as np

try:
    from mlp.io import load_model
except ImportError:  # Allows direct package import style: from src.predictor import predict
    from src.mlp.io import load_model


class NormalizationStats(TypedDict):
    feature_mean: List[float]
    feature_std: List[float]
    label_mapping: Dict[str, int]
    label_inv_mapping: Dict[str, str]
    n_features: int
    n_classes: int


class PredictionResult(TypedDict):
    metadata: Dict[str, object]
    class_ids: np.ndarray
    labels: List[str]
    probabilities: np.ndarray
    normalized_input: bool


class PredictArgs(Protocol):
    model_dir: str
    input_path: str
    output_path: str | None


def _to_float(value: str) -> float:
    return float(value.strip())


def _all_float(values: List[str]) -> bool:
    try:
        for value in values:
            _to_float(value)
        return True
    except ValueError:
        return False


def _extract_feature_row(row: List[str], row_idx: int) -> List[float]:
    if len(row) == 30 and _all_float(row):
        return [_to_float(value) for value in row]

    if len(row) == 31 and _all_float(row[1:]):
        return [_to_float(value) for value in row[1:]]
    
    if len(row) == 32 and _all_float(row[2:]):
        return [_to_float(value) for value in row[2:]]
    

    raise ValueError(
        f"Invalid input format at row {row_idx}. "
    )

def _is_header_row(row: List[str]) -> bool:
    try:
        _extract_feature_row(row, 1)
        return False
    except ValueError:
        return True


def _load_input_features(input_path: str) -> np.ndarray:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    with open(path, "r", encoding="utf-8") as file:
        reader = csv.reader(file)
        rows = [row for row in reader if row]

    if not rows:
        raise ValueError(f"Input file is empty: {path}")

    start_idx = 1 if _is_header_row(rows[0]) else 0

    features = []
    for i, row in enumerate(rows[start_idx:], start=start_idx + 1):
        features.append(_extract_feature_row(row, i))

    if not features:
        raise ValueError("No valid data rows found in input file.")

    X = np.asarray(features, dtype=float)
    if X.shape[1] != 30:
        raise ValueError(f"Expected 30 feature columns, got {X.shape[1]}")
    return X


def _load_normalization_stats(path: str | Path) -> NormalizationStats:
    stats_path = Path(path)
    if not stats_path.exists():
        raise FileNotFoundError(f"Normalization stats file not found: {stats_path}")

    with open(stats_path, "r", encoding="utf-8") as file:
        return json.load(file)


def _should_normalize(X: np.ndarray) -> bool:
    # Raw breast-cancer features are typically much larger than z-scored inputs.
    return float(np.max(np.abs(X))) > 8.0


def _normalize_if_needed(X: np.ndarray, stats: NormalizationStats) -> Tuple[np.ndarray, bool]:
    if not _should_normalize(X):
        return X, False

    mean = np.asarray(stats["feature_mean"], dtype=float)
    std = np.asarray(stats["feature_std"], dtype=float)
    std[std == 0] = 1.0
    return (X - mean) / std, True


def _decode_labels(class_ids: np.ndarray, stats: NormalizationStats) -> List[str]:
    inv = stats.get("label_inv_mapping", {"0": "B", "1": "M"})
    return [inv.get(str(int(class_id)), str(int(class_id))) for class_id in class_ids]


def _save_predictions_csv(
    output_path: str,
    class_ids: np.ndarray,
    labels: List[str],
    probabilities: np.ndarray,
) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["predicted_label", "predicted_class_id", "prob_B", "prob_M"])
        for i in range(len(class_ids)):
            writer.writerow(
                [
                    labels[i],
                    int(class_ids[i]),
                    float(probabilities[i, 0]),
                    float(probabilities[i, 1]),
                ]
            )

    print(f"[INFO] Saved predictions to {path}")


def predict(args: PredictArgs) -> PredictionResult:
    model, metadata = load_model(args.model_dir)

    stats_path = metadata.get("normalization_stats_path")
    if not stats_path:
        stats_path = "output/data/normalization_stats.json"

    stats = _load_normalization_stats(stats_path)
    X = _load_input_features(args.input_path)
    X_processed, normalized = _normalize_if_needed(X, stats)

    probabilities = model.predict_proba(X_processed)
    class_ids = np.argmax(probabilities, axis=1)
    labels = _decode_labels(class_ids, stats)

    malignant_count = int(np.sum(class_ids == 1))
    benign_count = int(np.sum(class_ids == 0))
    print(
        f"[PREDICT] samples={len(class_ids)} benign={benign_count} malignant={malignant_count} "
        f"normalized_input={normalized}"
    )

    if args.output_path:
        _save_predictions_csv(args.output_path, class_ids, labels, probabilities)

    return {
        "metadata": metadata,
        "class_ids": class_ids,
        "labels": labels,
        "probabilities": probabilities,
        "normalized_input": normalized,
    }
