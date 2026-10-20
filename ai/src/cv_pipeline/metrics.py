from __future__ import annotations

import numpy as np


def confusion_matrix(truth: np.ndarray, predictions: np.ndarray, num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(matrix, (truth.astype(int), predictions.astype(int)), 1)
    return matrix


def metrics_from_confusion(matrix: np.ndarray) -> dict[str, object]:
    true_positive = np.diag(matrix).astype(np.float64)
    precision = true_positive / np.maximum(matrix.sum(axis=0), 1)
    recall = true_positive / np.maximum(matrix.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    total = int(matrix.sum())
    return {
        "accuracy": float(true_positive.sum() / max(total, 1)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "per_class_precision": precision.tolist(),
        "per_class_recall": recall.tolist(),
        "per_class_f1": f1.tolist(),
        "support": matrix.sum(axis=1).astype(int).tolist(),
    }


def expected_calibration_error(confidence: np.ndarray, correct: np.ndarray, bins: int = 15) -> tuple[float, list[dict[str, float]]]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    result: list[dict[str, float]] = []
    ece = 0.0
    for index in range(bins):
        included = (confidence > edges[index]) & (confidence <= edges[index + 1])
        count = int(included.sum())
        if count:
            mean_confidence = float(confidence[included].mean())
            accuracy = float(correct[included].mean())
            ece += count / max(len(confidence), 1) * abs(mean_confidence - accuracy)
        else:
            mean_confidence = accuracy = 0.0
        result.append({
            "lower": float(edges[index]), "upper": float(edges[index + 1]),
            "count": count, "mean_confidence": mean_confidence, "accuracy": accuracy,
        })
    return float(ece), result
