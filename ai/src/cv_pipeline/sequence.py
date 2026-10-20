from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from .model import build_model, load_model_from_checkpoint


def edit_counts(reference: list[str], hypothesis: list[str]) -> dict[str, int]:
    rows, columns = len(reference) + 1, len(hypothesis) + 1
    cost = np.zeros((rows, columns), dtype=np.int32)
    operation = np.full((rows, columns), "", dtype=object)
    for index in range(1, rows):
        cost[index, 0], operation[index, 0] = index, "deletion"
    for index in range(1, columns):
        cost[0, index], operation[0, index] = index, "insertion"
    for row in range(1, rows):
        for column in range(1, columns):
            if reference[row - 1] == hypothesis[column - 1]:
                cost[row, column] = cost[row - 1, column - 1]
                operation[row, column] = "correct"
                continue
            candidates = (
                (cost[row - 1, column - 1] + 1, "substitution"),
                (cost[row - 1, column] + 1, "deletion"),
                (cost[row, column - 1] + 1, "insertion"),
            )
            cost[row, column], operation[row, column] = min(candidates, key=lambda item: item[0])
    counts = Counter(correct=0, substitution=0, deletion=0, insertion=0)
    row, column = len(reference), len(hypothesis)
    while row or column:
        choice = operation[row, column]
        counts[choice] += 1
        if choice in ("correct", "substitution"):
            row, column = row - 1, column - 1
        elif choice == "deletion":
            row -= 1
        else:
            column -= 1
    return dict(counts)


def sequence_metrics(references: list[list[str]], hypotheses: list[list[str]]) -> dict[str, float | int]:
    if len(references) != len(hypotheses) or not references:
        raise ValueError("references and hypotheses must be non-empty and aligned")
    totals = Counter(correct=0, substitution=0, deletion=0, insertion=0)
    exact = 0
    for reference, hypothesis in zip(references, hypotheses):
        totals.update(edit_counts(reference, hypothesis))
        exact += int(reference == hypothesis)
    reference_tokens = totals["correct"] + totals["substitution"] + totals["deletion"]
    errors = totals["substitution"] + totals["deletion"] + totals["insertion"]
    return {
        "wer": errors / max(reference_tokens, 1),
        "substitutions": totals["substitution"],
        "deletions": totals["deletion"],
        "insertions": totals["insertion"],
        "reference_tokens": reference_tokens,
        "sentence_exact_match": exact / len(references),
        "sentences": len(references),
    }


def _ngrams(tokens: list[str], order: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(tokens[index:index + order]) for index in range(len(tokens) - order + 1))


def text_translation_metrics(references: list[str], hypotheses: list[str]) -> dict[str, float]:
    ref_chars = [list("".join(text.split())) for text in references]
    hyp_chars = [list("".join(text.split())) for text in hypotheses]
    char_result = sequence_metrics(ref_chars, hyp_chars)
    clipped = [0] * 4
    totals = [0] * 4
    ref_length = hyp_length = 0
    for reference, hypothesis in zip(references, hypotheses):
        ref_tokens, hyp_tokens = reference.split(), hypothesis.split()
        ref_length += len(ref_tokens)
        hyp_length += len(hyp_tokens)
        for order in range(1, 5):
            ref_counts, hyp_counts = _ngrams(ref_tokens, order), _ngrams(hyp_tokens, order)
            clipped[order - 1] += sum(min(count, ref_counts[gram]) for gram, count in hyp_counts.items())
            totals[order - 1] += sum(hyp_counts.values())
    precisions = [(clipped[index] + 1.0) / (totals[index] + 1.0) for index in range(4)]
    brevity = 0.0 if hyp_length == 0 else min(1.0, math.exp(1.0 - ref_length / hyp_length))
    bleu4 = brevity * math.exp(sum(math.log(value) for value in precisions) / 4.0)
    return {
        "korean_cer": float(char_result["wer"]),
        "korean_exact_match": float(char_result["sentence_exact_match"]),
        "bleu4": bleu4,
    }


def read_gloss_vocabulary(path: Path) -> tuple[dict[str, int], dict[int, str]]:
    labels = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not labels or len(labels) != len(set(labels)):
        raise ValueError("gloss vocabulary must contain unique, non-empty labels")
    gloss_to_id = {label: index + 1 for index, label in enumerate(labels)}  # CTC blank is 0.
    return gloss_to_id, {index: label for label, index in gloss_to_id.items()}


def read_sentence_manifest(path: Path) -> list[dict[str, Any]]:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    required = {"sample_id", "signer_id", "split", "features_path", "glosses"}
    if not records or any(not required.issubset(record) for record in records):
        raise ValueError(f"sentence JSONL records require {sorted(required)}")
    if len({record["sample_id"] for record in records}) != len(records):
        raise ValueError("duplicate sentence sample_id")
    signer_sets = {
        split: {record["signer_id"] for record in records if record["split"] == split}
        for split in ("train", "val", "test")
    }
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = signer_sets[first] & signer_sets[second]
        if overlap:
            raise ValueError(f"sentence signer leakage between {first}/{second}: {sorted(overlap)}")
    return records


class SentenceFeatureDataset(Dataset[dict[str, Any]]):
    def __init__(self, manifest: Path, split: str, gloss_to_id: dict[str, int]) -> None:
        self.manifest = manifest
        self.records = [record for record in read_sentence_manifest(manifest) if record["split"] == split]
        self.gloss_to_id = gloss_to_id
        if not self.records:
            raise ValueError(f"no sentence samples for split={split}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        feature_path = Path(record["features_path"])
        if not feature_path.is_absolute():
            feature_path = self.manifest.parent / feature_path
        with np.load(feature_path, allow_pickle=False) as values:
            features = values["features"].astype(np.float32)
            frame_mask = values["frame_mask"].astype(bool)
        if features.ndim != 2 or frame_mask.shape != (len(features),):
            raise ValueError(f"{feature_path}: expected features [T,F] and frame_mask [T]")
        glosses = record["glosses"] if isinstance(record["glosses"], list) else str(record["glosses"]).split()
        unknown = [gloss for gloss in glosses if gloss not in self.gloss_to_id]
        if unknown:
            raise ValueError(f"{record['sample_id']}: unknown glosses {unknown}")
        targets = torch.tensor([self.gloss_to_id[gloss] for gloss in glosses], dtype=torch.long)
        if int(frame_mask.sum()) < len(targets):
            raise ValueError(f"{record['sample_id']}: CTC input is shorter than target")
        return {
            "features": torch.from_numpy(features), "frame_mask": torch.from_numpy(frame_mask),
            "targets": targets, "glosses": glosses, "sample_id": record["sample_id"],
            "korean_text": record.get("korean_text"),
        }


def collate_sentences(samples: list[dict[str, Any]]) -> dict[str, Any]:
    max_frames = max(len(sample["features"]) for sample in samples)
    feature_dim = samples[0]["features"].shape[1]
    features = torch.zeros(len(samples), max_frames, feature_dim, dtype=torch.float32)
    masks = torch.zeros(len(samples), max_frames, dtype=torch.bool)
    lengths = torch.zeros(len(samples), dtype=torch.long)
    for index, sample in enumerate(samples):
        frames = len(sample["features"])
        features[index, :frames] = sample["features"]
        masks[index, :frames] = sample["frame_mask"]
        lengths[index] = int(sample["frame_mask"].sum())
    return {
        "features": features, "frame_mask": masks, "input_lengths": lengths,
        "targets": torch.cat([sample["targets"] for sample in samples]),
        "target_lengths": torch.tensor([len(sample["targets"]) for sample in samples], dtype=torch.long),
        "glosses": [sample["glosses"] for sample in samples],
        "sample_ids": [sample["sample_id"] for sample in samples],
        "korean_texts": [sample["korean_text"] for sample in samples],
    }


class CTCSignRecognizer(nn.Module):
    def __init__(self, model_name: str, model_args: dict[str, Any], num_glosses: int) -> None:
        super().__init__()
        self.model_name = model_name
        self.model_args = dict(model_args)
        self.backbone = build_model(model_name, num_classes=num_glosses, **model_args)
        self.ctc_head = nn.Linear(int(self.backbone.output_size), num_glosses + 1)

    def forward(self, features: torch.Tensor, frame_mask: torch.Tensor) -> torch.Tensor:
        return self.ctc_head(self.backbone.encode(features, frame_mask))

    def encoder_parameters(self):
        return self.backbone.encoder_parameters()

    def load_isolated_encoder(self, checkpoint: dict[str, Any]) -> None:
        if str(checkpoint.get("model_name") or "bilstm") != self.model_name:
            raise ValueError("isolated checkpoint architecture differs from sentence model")
        pretrained = load_model_from_checkpoint(checkpoint)
        source = dict(pretrained.state_dict())
        target = self.backbone.state_dict()
        transferred = {
            key: value for key, value in source.items()
            if key in target and target[key].shape == value.shape and not key.startswith(("head.", "attention.", "pool."))
        }
        if not transferred:
            raise ValueError("isolated checkpoint has no compatible encoder parameters")
        target.update(transferred)
        self.backbone.load_state_dict(target)


def greedy_ctc_decode(logits: torch.Tensor, lengths: torch.Tensor, id_to_gloss: dict[int, str]) -> list[list[str]]:
    token_ids = logits.argmax(dim=-1).cpu()
    decoded: list[list[str]] = []
    for row, length in zip(token_ids, lengths.cpu()):
        output: list[str] = []
        previous = -1
        for value in row[: int(length)].tolist():
            if value != 0 and value != previous:
                output.append(id_to_gloss[value])
            previous = value
        decoded.append(output)
    return decoded
