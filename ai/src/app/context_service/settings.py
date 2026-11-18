"""Redis connection settings without creating a connection."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True, slots=True)
class RedisSettings:
    host: str
    port: int
    password: str | None
    ssl_enabled: bool

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> RedisSettings:
        values = os.environ if environ is None else environ
        return cls(
            host=values.get("REDIS_HOST", "").strip(),
            port=_port(values.get("REDIS_PORT", "")),
            password=values.get("REDIS_PASSWORD", "").strip() or None,
            ssl_enabled=_boolean(values.get("REDIS_SSL_ENABLED", "")),
        )


def _port(raw: str) -> int:
    normalized = raw.strip()
    try:
        value = int(normalized) if normalized else 6379
    except ValueError as exc:
        raise ValueError(f"REDIS_PORT must be an integer between 1 and 65535, got {raw!r}") from exc
    if not 1 <= value <= 65535:
        raise ValueError(f"REDIS_PORT must be an integer between 1 and 65535, got {raw!r}")
    return value


def _boolean(raw: str) -> bool:
    normalized = raw.strip().lower()
    if not normalized:
        return False
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ValueError(f"REDIS_SSL_ENABLED must be 'true' or 'false', got {raw!r}")
