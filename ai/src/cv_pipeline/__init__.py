"""Sign-language CV package with lazy public imports.

Keeping package import light is important for the container Health RPC probe: it
must not initialize torch merely to import generated protobuf modules.
"""

from __future__ import annotations

from typing import Any

__all__ = ["FEATURE_VERSION", "GlossLSTM", "build_model", "preprocess_sequence"]


def __getattr__(name: str) -> Any:
    if name in {"GlossLSTM", "build_model"}:
        from .model import GlossLSTM, build_model

        return {"GlossLSTM": GlossLSTM, "build_model": build_model}[name]
    if name in {"FEATURE_VERSION", "preprocess_sequence"}:
        from .preprocess import FEATURE_VERSION, preprocess_sequence

        return {"FEATURE_VERSION": FEATURE_VERSION, "preprocess_sequence": preprocess_sequence}[name]
    raise AttributeError(name)
