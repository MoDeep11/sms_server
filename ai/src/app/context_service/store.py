"""Fail-open Redis-backed conversation context storage."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any

import redis
from redis.backoff import NoBackoff
from redis.retry import Retry

from app.context_service.settings import RedisSettings
from app.interfaces import ConversationTurn

LOGGER = logging.getLogger(__name__)
KEY_PREFIX = "sms:ai:context:"
MAX_HISTORY = 5
CONTEXT_TTL_SECONDS = 1800

_APPEND_SCRIPT = """
local entries = redis.call('LRANGE', KEYS[1], 0, -1)
for _, entry in ipairs(entries) do
    local ok, decoded = pcall(cjson.decode, entry)
    if ok and type(decoded) == 'table' and decoded['request_id'] == ARGV[1] then
        redis.call('EXPIRE', KEYS[1], ARGV[3])
        return 0
    end
end
redis.call('RPUSH', KEYS[1], ARGV[2])
redis.call('LTRIM', KEYS[1], -tonumber(ARGV[4]), -1)
redis.call('EXPIRE', KEYS[1], ARGV[3])
return 1
"""


class RedisContextStore:
    def __init__(
        self,
        settings: RedisSettings | None = None,
        *,
        client: Any | None = None,
        max_history: int = MAX_HISTORY,
        ttl_seconds: int = CONTEXT_TTL_SECONDS,
    ) -> None:
        if max_history < 1 or ttl_seconds < 1:
            raise ValueError("max_history and ttl_seconds must be positive")
        if client is None:
            settings = settings or RedisSettings.from_env()
            if not settings.host:
                raise ValueError("REDIS_HOST must not be empty for RedisContextStore")
            client = redis.Redis(
                host=settings.host,
                port=settings.port,
                password=settings.password,
                ssl=settings.ssl_enabled,
                decode_responses=True,
                socket_connect_timeout=0.5,
                socket_timeout=0.5,
                retry=Retry(NoBackoff(), 0),
            )
        self._client = client
        self._max_history = max_history
        self._ttl_seconds = ttl_seconds
        self._append_script = client.register_script(_APPEND_SCRIPT)

    def load(self, session_id: str) -> tuple[ConversationTurn, ...]:
        try:
            entries = self._client.lrange(self._key(session_id), 0, -1)
        except redis.RedisError as exc:
            self._redis_warning("load", session_id, None, exc)
            return ()

        turns: list[ConversationTurn] = []
        for entry in entries:
            try:
                turns.append(_deserialize(entry))
            except (TypeError, ValueError, KeyError, json.JSONDecodeError) as exc:
                LOGGER.warning(
                    "skipping invalid conversation context session_id=%s exception=%s",
                    session_id,
                    type(exc).__name__,
                )
        return tuple(turns[-self._max_history :])

    def append(self, session_id: str, turn: ConversationTurn) -> None:
        payload = json.dumps(
            {
                "request_id": turn.request_id,
                "glosses": turn.glosses,
                "sentence": turn.sentence,
                "timestamp": turn.timestamp.isoformat().replace("+00:00", "Z"),
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        try:
            self._append_script(
                keys=[self._key(session_id)],
                args=[turn.request_id, payload, self._ttl_seconds, self._max_history],
            )
        except redis.RedisError as exc:
            self._redis_warning("append", session_id, turn.request_id, exc)

    def clear(self, session_id: str) -> None:
        try:
            self._client.delete(self._key(session_id))
        except redis.RedisError as exc:
            self._redis_warning("clear", session_id, None, exc)

    @staticmethod
    def _key(session_id: str) -> str:
        return f"{KEY_PREFIX}{session_id}"

    @staticmethod
    def _redis_warning(operation: str, session_id: str, request_id: str | None, exc: Exception) -> None:
        LOGGER.warning(
            "conversation context Redis failure operation=%s session_id=%s request_id=%s exception=%s",
            operation,
            session_id,
            request_id,
            type(exc).__name__,
        )


def _deserialize(raw: str) -> ConversationTurn:
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("context entry must be an object")
    request_id = value["request_id"]
    glosses = value["glosses"]
    sentence = value["sentence"]
    timestamp = value["timestamp"]
    if not isinstance(request_id, str) or not isinstance(sentence, str):
        raise TypeError("context string fields are invalid")
    if not isinstance(glosses, list) or not all(isinstance(item, str) for item in glosses):
        raise TypeError("context glosses are invalid")
    if not isinstance(timestamp, str) or not timestamp.endswith("Z"):
        raise ValueError("context timestamp is invalid")
    parsed = datetime.fromisoformat(timestamp)
    return ConversationTurn(request_id, tuple(glosses), sentence, parsed)
