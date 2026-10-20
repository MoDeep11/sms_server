from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .sequence import (
    CTCSignRecognizer,
    SentenceFeatureDataset,
    collate_sentences,
    greedy_ctc_decode,
    sequence_metrics,
    text_translation_metrics,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate frozen CTC sentence recognition and optional Korean translation")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--korean-predictions", type=Path,
        help="optional JSON object mapping sample_id to downstream Korean prediction",
    )
    arguments = parser.parse_args()
    checkpoint = torch.load(arguments.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("task") != "continuous_sign_recognition_ctc":
        raise ValueError("checkpoint is not a continuous CTC model")
    gloss_to_id = {str(key): int(value) for key, value in checkpoint["gloss_to_id"].items()}
    id_to_gloss = {value: key for key, value in gloss_to_id.items()}
    dataset = SentenceFeatureDataset(arguments.manifest, arguments.split, gloss_to_id)
    loader = DataLoader(dataset, batch_size=16, shuffle=False, collate_fn=collate_sentences)
    model = CTCSignRecognizer(checkpoint["model_name"], checkpoint["model_args"], len(gloss_to_id))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    references: list[list[str]] = []
    hypotheses: list[list[str]] = []
    rows: list[dict[str, object]] = []
    with torch.inference_mode():
        for batch in loader:
            logits = model(batch["features"], batch["frame_mask"])
            decoded = greedy_ctc_decode(logits, batch["input_lengths"], id_to_gloss)
            references.extend(batch["glosses"])
            hypotheses.extend(decoded)
            rows.extend({
                "sample_id": sample_id, "reference_glosses": reference,
                "predicted_glosses": prediction, "korean_reference": korean,
            } for sample_id, reference, prediction, korean in zip(
                batch["sample_ids"], batch["glosses"], decoded, batch["korean_texts"]
            ))
    metrics: dict[str, object] = {
        **sequence_metrics(references, hypotheses),
        "model_name": checkpoint["model_name"], "split": arguments.split,
        "task": "continuous_sign_recognition_ctc",
    }
    if arguments.korean_predictions:
        predictions = json.loads(arguments.korean_predictions.read_text(encoding="utf-8"))
        if any(row["korean_reference"] is None for row in rows):
            raise ValueError("Korean references are missing from the sentence manifest")
        missing = [row["sample_id"] for row in rows if row["sample_id"] not in predictions]
        if missing:
            raise ValueError(f"missing Korean predictions: {missing[:5]}")
        korean_hypotheses = [str(predictions[row["sample_id"]]) for row in rows]
        metrics["translation"] = text_translation_metrics(
            [str(row["korean_reference"]) for row in rows], korean_hypotheses
        )
        for row, prediction in zip(rows, korean_hypotheses):
            row["korean_prediction"] = prediction
    arguments.output.mkdir(parents=True, exist_ok=True)
    (arguments.output / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (arguments.output / "predictions.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    main()
