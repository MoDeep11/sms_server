from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info


METADATA_KEYS = ("schema_version", "feature_version", "target_frames", "feature_dim")


class NPZShardDataset(IterableDataset):
    def __init__(
        self,
        root: str | Path,
        split: str,
        shuffle: bool = False,
        seed: int = 42,
        augment: bool = False,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        self.split = split
        self.shards = sorted((self.root / split).glob("*-shard-*.npz"))
        if not self.shards:
            raise FileNotFoundError(f"no shards under {self.root / split}")
        self.metadata = json.loads((self.root / "metadata.json").read_text(encoding="utf-8"))
        self.shuffle = shuffle
        self.seed = seed
        self.augment = augment
        self.epoch = 0
        self.sample_count = 0
        self.class_counts: Counter[int] = Counter()
        self._validate_shards()

    def _validate_shards(self) -> None:
        seen_samples: set[str] = set()
        for path in self.shards:
            with np.load(path, allow_pickle=False) as data:
                count = len(data["labels"])
                if data["features"].shape != (
                    count, int(self.metadata["target_frames"]), int(self.metadata["feature_dim"])
                ):
                    raise ValueError(f"{path}: feature shape disagrees with metadata")
                for key in METADATA_KEYS:
                    value = data[key].item()
                    if value != self.metadata[key]:
                        raise ValueError(f"{path}: {key}={value!r} != metadata {self.metadata[key]!r}")
                if "split_version" in data:
                    if data["split_version"].item() != self.metadata.get("split_version"):
                        raise ValueError(f"{path}: split_version disagrees with metadata")
                elif self.metadata.get("split_version") != "real18-signer-12-3-3-v1":
                    raise ValueError(f"{path}: split_version is required for non-legacy shards")
                sample_ids = [str(value) for value in data["sample_ids"]]
                overlap = seen_samples & set(sample_ids)
                if overlap:
                    raise ValueError(f"duplicate sample IDs across shards: {sorted(overlap)[:5]}")
                seen_samples.update(sample_ids)
                self.sample_count += count
                self.class_counts.update(int(value) for value in data["labels"])

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    @staticmethod
    def _augment(features: np.ndarray, mask: np.ndarray, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
        output = features.copy()
        output_mask = mask.copy()
        frames = len(output)
        # Small coordinate jitter. Global xy + velocity occupy the first 296 dimensions.
        output[:, :296] += np.random.default_rng(rng.randrange(2**32)).normal(
            0.0, 0.008, size=output[:, :296].shape
        ).astype(np.float32)
        # Sparse and short contiguous frame dropout; do not alter sequence order.
        drop = {index for index in range(frames) if rng.random() < 0.025}
        if frames >= 12 and rng.random() < 0.25:
            start = rng.randrange(1, frames - 3)
            drop.update(range(start, min(start + rng.randint(1, 3), frames)))
        if drop and len(drop) <= frames - 5:
            indices = sorted(drop)
            output[indices] = 0.0
            output_mask[indices] = False
        return output, output_mask

    def __iter__(self):
        worker = get_worker_info()
        shards = self.shards[worker.id :: worker.num_workers] if worker else self.shards.copy()
        worker_id = worker.id if worker else 0
        rng = random.Random(self.seed + self.epoch * 1009 + worker_id)
        if self.shuffle:
            rng.shuffle(shards)
        for path in shards:
            with np.load(path, allow_pickle=False) as data:
                # NPZ members are compressed independently. Cache each member
                # once per shard; indexing data["features"] inside this loop
                # would decompress the full member for every sample.
                features_array = data["features"]
                masks_array = data["frame_mask"].astype(bool)
                labels_array = data["labels"]
                order = list(range(len(labels_array)))
                if self.shuffle:
                    rng.shuffle(order)
                for index in order:
                    features = features_array[index]
                    frame_mask = masks_array[index]
                    if self.augment:
                        features, frame_mask = self._augment(features, frame_mask, rng)
                    yield (
                        torch.from_numpy(features),
                        torch.from_numpy(frame_mask),
                        torch.tensor(labels_array[index], dtype=torch.long),
                    )
