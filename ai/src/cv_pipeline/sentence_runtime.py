"""Shared runtime contracts for the sentence BiLSTM workflow (no work on import)."""
from __future__ import annotations

import json
import platform
import random
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from torch.utils.data import Sampler

from .canonical_schema import FEATURE_VERSION, SCHEMA_VERSION
from .sequence import (
    CTCSignRecognizer, SENTENCE_PIPELINE_VERSION, TASK, SentenceFeatureDataset,
    feature_receipt, file_sha256, vocabulary_digest,
)

TRAIN_SIGNERS = {f"REAL{i:02d}" for i in range(1, 17)} - {"REAL06", "REAL08"}
OFFICIAL_SIGNERS = {"train": TRAIN_SIGNERS, "val": {"REAL06", "REAL08"}, "test": {"REAL17", "REAL18"}}


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def resolve_device(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; install a GPU PyTorch build or use --device cpu")
    return torch.device("cuda" if name == "cuda" or (name == "auto" and torch.cuda.is_available()) else "cpu")


def check_official_signers(records: list[dict[str, Any]]) -> None:
    for record in records:
        if record["signer_id"] not in OFFICIAL_SIGNERS[record["split"]]:
            raise ValueError(f"official signer split mismatch: {record['sample_id']}")


def preflight(dataset: SentenceFeatureDataset) -> dict[str, Any]:
    """Read every requested feature before an expensive run; never reads test implicitly."""
    lengths, support, sources = [], Counter(), Counter()
    fingerprint = []
    for index, record in enumerate(dataset.records):
        sample = dataset[index]  # dtype, finite, receipt hash, CTC length, padding checks
        length = int(sample["frame_mask"].sum())
        lengths.append(length)
        support.update(sample["glosses"])
        receipt = feature_receipt(dataset.manifest, record)
        sources.update([receipt["feature_source"]])
        fingerprint.append((record["sample_id"], receipt["feature_sha256"]))
    import hashlib
    return {
        "samples": len(lengths), "lengths": lengths,
        "max_frames": max(lengths), "min_frames": min(lengths),
        "feature_set_sha256": hashlib.sha256(json.dumps(sorted(fingerprint)).encode()).hexdigest(),
        "gloss_support": dict(support), "feature_sources": dict(sources),
        "single_gloss_samples": sum(len(r["glosses"]) == 1 for r in dataset.records),
        "multi_gloss_samples": sum(len(r["glosses"]) > 1 for r in dataset.records),
    }


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Epoch-seeded shuffle within local length buckets; all samples appear once."""
    def __init__(self, lengths: list[int], batch_size: int, seed: int, shuffle: bool = True) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.lengths, self.batch_size, self.seed, self.shuffle = lengths, batch_size, seed, shuffle
        self.epoch = 0

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(len(self.lengths)))
        if self.shuffle:
            rng.shuffle(indices)
        buckets = []
        for start in range(0, len(indices), self.batch_size * 50):
            ordered = sorted(indices[start:start + self.batch_size * 50], key=self.lengths.__getitem__)
            buckets.extend(ordered[i:i + self.batch_size] for i in range(0, len(ordered), self.batch_size))
        if self.shuffle:
            rng.shuffle(buckets)
        yield from buckets


def capture_rng() -> dict[str, Any]:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        if not torch.cuda.is_available() or len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("resume requires the saved CUDA device topology")
        torch.cuda.set_rng_state_all(state["cuda"])


def environment() -> dict[str, Any]:
    return {"python": platform.python_version(), "platform": platform.platform(),
            "torch": torch.__version__, "numpy": np.__version__, "cuda_build": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "cuda_devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}


def load_sentence_checkpoint(path: Path, device: torch.device) -> tuple[CTCSignRecognizer, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    name = checkpoint.get("model_name")
    from .sentence_tcn import MODEL_CONTRACT_VERSION
    supported = ((name == "bilstm" and checkpoint["model_args"].get("bidirectional"))
                 or (name == "tcn" and checkpoint["model_args"].get("model_contract_version") == MODEL_CONTRACT_VERSION)
                 or (name == "stgcn" and checkpoint["model_args"].get("model_contract_version") == "sms-stgcn-ctc-v1"))
    if checkpoint.get("task") != TASK or checkpoint.get("pipeline_version") != SENTENCE_PIPELINE_VERSION or not supported:
        raise ValueError("expected a compatible sentence BiLSTM, versioned TCN or ST-GCN checkpoint")
    vocabulary = checkpoint["gloss_to_id"]
    if sorted(vocabulary.values()) != list(range(1, len(vocabulary) + 1)):
        raise ValueError("checkpoint gloss IDs must be contiguous from 1 (blank=0)")
    model = CTCSignRecognizer(name, checkpoint["model_args"], len(vocabulary))
    expected_graph = model.backbone.neighbor.clone() if name == "stgcn" else None
    model.load_state_dict(checkpoint["model_state"], strict=True)
    if expected_graph is not None and not torch.equal(model.backbone.neighbor, expected_graph):
        raise ValueError("checkpoint graph buffer differs from its declared graph contract")
    return model.to(device).eval(), checkpoint


def initialize_encoder(model: CTCSignRecognizer, path: Path) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    metadata = checkpoint.get("labels", {})
    trained = set(metadata.get("train_signers", []))
    if not trained or not trained <= TRAIN_SIGNERS:
        raise ValueError("isolated encoder must prove it trained only on the 14 official train signers")
    if metadata.get("schema_version") != SCHEMA_VERSION or metadata.get("feature_version") != FEATURE_VERSION:
        raise ValueError("isolated encoder feature/schema differs")
    keys = model.load_isolated_encoder(checkpoint)
    return {"checkpoint": str(path.resolve()), "sha256": file_sha256(path),
            "train_signers": sorted(trained), "transferred_keys": keys,
            "source_labels": len(metadata["label_to_id"]), "mode": "encoder_only_new_ctc_head"}
