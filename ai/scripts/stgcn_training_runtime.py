"""Run the unchanged trainer with a bounded feature cache (CPU or CUDA).

Only storage policy changes: cache misses use the original receipt/hash checks.
Arguments and saved configuration remain those of cv_pipeline.train_sequence.
"""
from collections import OrderedDict
from pathlib import Path
import os
import sys

# Varying sentence lengths otherwise retain many CPU convolution primitives.
os.environ.setdefault("LRU_CACHE_CAPACITY", "16")
os.environ.setdefault("ONEDNN_PRIMITIVE_CACHE_CAPACITY", "16")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ai/src"))
CACHE_ITEMS = 128


class BoundedCache(OrderedDict):
    def __init__(self, limit=CACHE_ITEMS):
        super().__init__()
        if limit < 1:
            raise ValueError("cache limit must be positive")
        self.limit = limit

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self.move_to_end(key)
        while len(self) > self.limit:
            self.popitem(last=False)


def install_bounded_cache(trainer):
    original = trainer.SentenceFeatureDataset

    class BoundedDataset(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._cache = BoundedCache()

    trainer.SentenceFeatureDataset = BoundedDataset


def main():
    from cv_pipeline import train_sequence
    install_bounded_cache(train_sequence)
    train_sequence.main()


if __name__ == "__main__":
    main()
