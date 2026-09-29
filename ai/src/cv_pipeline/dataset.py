from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info


class NPZShardDataset(IterableDataset):
    def __init__(self, root: str | Path, split: str, shuffle: bool = False, seed: int = 42) -> None:
        super().__init__()
        self.shards = sorted((Path(root) / split).glob("*-shard-*.npz"))
        if not self.shards:
            raise FileNotFoundError(f"no shards under {Path(root) / split}")
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        worker = get_worker_info()
        shards = self.shards[worker.id :: worker.num_workers] if worker else self.shards.copy()
        rng = random.Random(self.seed + self.epoch + (worker.id if worker else 0))
        if self.shuffle:
            rng.shuffle(shards)
        for path in shards:
            with np.load(path, allow_pickle=False) as data:
                order = list(range(len(data["labels"])))
                if self.shuffle:
                    rng.shuffle(order)
                for index in order:
                    yield (
                        torch.from_numpy(data["features"][index]),
                        torch.from_numpy(data["frame_mask"][index]).bool(),
                        torch.tensor(data["labels"][index], dtype=torch.long),
                    )
