"""OpenAI LLM settings without importing the OpenAI SDK."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Mapping

DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_OPENAI_TIMEOUT_SECONDS = 8.0
DEFAULT_OPENAI_MAX_RETRIES = 1


@dataclass(frozen=True, slots=True)
class OpenAISettings:
    api_key: str
    model: str
    timeout: float
    max_retries: int

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> OpenAISettings:
        values = os.environ if environ is None else environ
        return cls(
            api_key=values.get("OPENAI_API_KEY", "").strip(),
            model=values.get("OPENAI_MODEL", "").strip() or DEFAULT_OPENAI_MODEL,
            timeout=_positive_float(values.get("OPENAI_TIMEOUT_SECONDS", ""), DEFAULT_OPENAI_TIMEOUT_SECONDS),
            max_retries=_nonnegative_int(values.get("OPENAI_MAX_RETRIES", ""), DEFAULT_OPENAI_MAX_RETRIES),
        )


def _positive_float(raw: str, default: float) -> float:
    normalized = raw.strip()
    try:
        value = float(normalized) if normalized else default
    except ValueError as exc:
        raise ValueError(f"OPENAI_TIMEOUT_SECONDS must be a finite positive number, got {raw!r}") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"OPENAI_TIMEOUT_SECONDS must be a finite positive number, got {raw!r}")
    return value


def _nonnegative_int(raw: str, default: int) -> int:
    normalized = raw.strip()
    try:
        value = int(normalized) if normalized else default
    except ValueError as exc:
        raise ValueError(f"OPENAI_MAX_RETRIES must be a non-negative integer, got {raw!r}") from exc
    if value < 0:
        raise ValueError(f"OPENAI_MAX_RETRIES must be a non-negative integer, got {raw!r}")
    return value
