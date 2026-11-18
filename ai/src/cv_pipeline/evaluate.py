from __future__ import annotations

import argparse
import csv
import hashlib
import json
import resource
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from .dataset import NPZShardDataset
from .metrics import confusion_matrix, expected_calibration_error, metrics_from_confusion
from .model import load_model_from_checkpoint


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _group_rows(values: np.ndarray, truth: np.ndarray, predictions: np.ndarray, num_classes: int, field: str) -> list[dict[str, object]]:
    rows = []
    for value in sorted(set(str(item) for item in values)):
        selected = np.asarray([str(item) == value for item in values])
        metrics = metrics_from_confusion(confusion_matrix(truth[selected], predictions[selected], num_classes))
        rows.append({field: value, "samples": int(selected.sum()), "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"]})
    return rows


def _confusion_image(matrix: np.ndarray, path: Path) -> None:
    normalized = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    pixels = np.uint8(np.clip(normalized * 255, 0, 255))
    image = cv2.applyColorMap(pixels, cv2.COLORMAP_VIRIDIS)
    image = cv2.resize(image, (800, 800), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(path), image)


def run_evaluation(data_root: Path, checkpoint_path: Path, split: str, output: Path, batch_size: int = 128) -> dict[str, object]:
    dataset = NPZShardDataset(data_root, split)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint["labels"]["label_to_id"] != dataset.metadata["label_to_id"]:
        raise ValueError("checkpoint and data label maps differ")
    checkpoint_split = checkpoint["labels"].get("split_version")
    data_split = dataset.metadata.get("split_version")
    if checkpoint_split != data_split:
        raise ValueError(f"checkpoint split_version={checkpoint_split!r} != data split_version={data_split!r}")
    model = load_model_from_checkpoint(checkpoint)
    model.eval()

    arrays: dict[str, list[np.ndarray]] = defaultdict(list)
    for shard in dataset.shards:
        with np.load(shard, allow_pickle=False) as values:
            for key in ("features", "frame_mask", "labels", "signer_ids", "sample_ids", "word_ids", "angles"):
                arrays[key].append(values[key])
    merged = {key: np.concatenate(value) for key, value in arrays.items()}
    logits_parts = []
    loss_total = 0.0
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    with torch.inference_mode():
        for start in range(0, len(merged["labels"]), batch_size):
            end = start + batch_size
            features = torch.from_numpy(merged["features"][start:end])
            mask = torch.from_numpy(merged["frame_mask"][start:end]).bool()
            labels = torch.from_numpy(merged["labels"][start:end]).long()
            logits = model(features, mask)
            loss_total += float(loss_fn(logits, labels))
            logits_parts.append(logits.numpy())
    logits = np.concatenate(logits_parts)
    probabilities = torch.from_numpy(logits).softmax(dim=1).numpy()
    predictions = probabilities.argmax(axis=1)
    truth = merged["labels"].astype(int)
    matrix = confusion_matrix(truth, predictions, len(dataset.metadata["label_to_id"]))
    summary = metrics_from_confusion(matrix)
    confidence = probabilities.max(axis=1)
    ece, bins = expected_calibration_error(confidence, predictions == truth)
    summary.update({
        "loss": loss_total / len(truth), "samples": len(truth), "expected_calibration_error": ece,
        "model_name": str(checkpoint.get("model_name") or "bilstm"),
        "split_version": data_split,
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "checkpoint_epoch": int(checkpoint.get("epoch", 0)),
    })

    output.mkdir(parents=True, exist_ok=True)
    id_to_label = {value: key for key, value in dataset.metadata["label_to_id"].items()}
    per_class = [
        {
            "label_id": index, "label": id_to_label[index], "support": summary["support"][index],
            "precision": summary["per_class_precision"][index], "recall": summary["per_class_recall"][index],
            "f1": summary["per_class_f1"][index],
        }
        for index in range(len(id_to_label))
    ]
    _write_csv(output / "per_class.csv", per_class)
    _write_csv(output / "per_signer.csv", _group_rows(merged["signer_ids"], truth, predictions, len(id_to_label), "signer_id"))
    _write_csv(output / "per_angle.csv", _group_rows(merged["angles"], truth, predictions, len(id_to_label), "angle"))
    _write_csv(output / "per_word_id.csv", _group_rows(merged["word_ids"], truth, predictions, len(id_to_label), "word_id"))
    _write_csv(output / "predictions.csv", [
        {
            "sample_id": str(merged["sample_ids"][index]),
            "signer_id": str(merged["signer_ids"][index]),
            "word_id": str(merged["word_ids"][index]),
            "angle": str(merged["angles"][index]),
            "reference": id_to_label[int(reference)],
            "prediction": id_to_label[int(prediction)],
            "confidence": float(confidence[index]),
            "correct": int(reference == prediction),
        }
        for index, (reference, prediction) in enumerate(zip(truth, predictions))
    ])
    _write_csv(output / "per_word_id_target_recall.csv", [
        {
            "word_id": word_id,
            "label": id_to_label[int(truth[merged["word_ids"] == word_id][0])],
            "support": int(np.sum(merged["word_ids"] == word_id)),
            "target_recall": float(np.mean(predictions[merged["word_ids"] == word_id] == truth[merged["word_ids"] == word_id])),
        }
        for word_id in sorted(set(str(word_id) for word_id in merged["word_ids"]))
    ])
    np.savetxt(output / "confusion_matrix.csv", matrix, fmt="%d", delimiter=",")
    _confusion_image(matrix, output / "confusion_matrix.png")
    (output / "calibration.json").write_text(json.dumps({"ece": ece, "bins": bins}, indent=2), encoding="utf-8")

    sample = torch.from_numpy(merged["features"][:1])
    sample_mask = torch.from_numpy(merged["frame_mask"][:1]).bool()
    timings = []
    with torch.inference_mode():
        for _ in range(10):
            model(sample, sample_mask)
        for _ in range(100):
            start = time.perf_counter()
            model(sample, sample_mask)
            timings.append((time.perf_counter() - start) * 1000.0)
    latency = {
        "device": "cpu", "batch_size": 1,
        "p50_ms": float(np.percentile(timings, 50)), "p95_ms": float(np.percentile(timings, 95)),
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    }
    (output / "latency.json").write_text(json.dumps(latency, indent=2), encoding="utf-8")
    (output / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate one frozen checkpoint on one split")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    arguments = parser.parse_args()
    print(json.dumps(run_evaluation(arguments.data, arguments.checkpoint, arguments.split, arguments.output, arguments.batch_size), ensure_ascii=False))


if __name__ == "__main__":
    main()
