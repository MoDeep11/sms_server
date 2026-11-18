from __future__ import annotations

import logging
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from uuid import uuid4

import fakeredis
import pytest
import redis
from redis.backoff import NoBackoff

from app.context_service.settings import RedisSettings
from app.context_service.store import CONTEXT_TTL_SECONDS, KEY_PREFIX, RedisContextStore
from app.interfaces import ConversationTurn


def _turn(number: int, request_id: str | None = None) -> ConversationTurn:
    return ConversationTurn(
        request_id or f"request-{number}",
        (f"gloss-{number}",),
        f"sentence-{number}",
        datetime(2026, 11, 17, 0, number % 60, tzinfo=timezone.utc),
    )


@pytest.fixture
def redis_client():
    return fakeredis.FakeRedis(decode_responses=True)


@pytest.fixture
def store(redis_client):
    return RedisContextStore(client=redis_client)


def test_append_load_order_limit_and_ttl_refresh(store, redis_client) -> None:
    for number in range(1, 7):
        store.append("session", _turn(number))
    assert [turn.request_id for turn in store.load("session")] == [f"request-{n}" for n in range(2, 7)]
    key = f"{KEY_PREFIX}session"
    assert CONTEXT_TTL_SECONDS - 1 <= redis_client.ttl(key) <= CONTEXT_TTL_SECONDS
    redis_client.expire(key, 10)
    store.append("session", _turn(6, "duplicate"))
    assert redis_client.ttl(key) >= CONTEXT_TTL_SECONDS - 1


def test_duplicate_request_is_not_stored_twice(store) -> None:
    store.append("session", _turn(1))
    store.append("session", _turn(2, "request-1"))
    assert len(store.load("session")) == 1
    assert store.load("session")[0].sentence == "sentence-1"


def test_sessions_and_backend_prefix_are_isolated(store, redis_client) -> None:
    redis_client.set("translation:speech:x", "untouched")
    store.append("A", _turn(1))
    store.append("B", _turn(2))
    store.clear("A")
    assert store.load("A") == ()
    assert [turn.request_id for turn in store.load("B")] == ["request-2"]
    assert redis_client.get("translation:speech:x") == "untouched"
    assert set(redis_client.keys("*")) == {f"{KEY_PREFIX}B", "translation:speech:x"}


def test_concurrent_appends_remain_bounded_and_unique(store) -> None:
    turns = [_turn(number, f"request-{number % 8}") for number in range(32)]
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(lambda turn: store.append("session", turn), turns))
    loaded = store.load("session")
    request_ids = [turn.request_id for turn in loaded]
    assert len(loaded) <= 5
    assert len(request_ids) == len(set(request_ids))


def test_invalid_json_and_missing_fields_are_skipped(store, redis_client, caplog) -> None:
    key = f"{KEY_PREFIX}session"
    redis_client.rpush(key, "not-json", '{}')
    store.append("session", _turn(1))
    with caplog.at_level(logging.WARNING):
        loaded = store.load("session")
    assert [turn.request_id for turn in loaded] == ["request-1"]
    assert "not-json" not in caplog.text


def test_non_object_json_entries_do_not_break_append(store, redis_client) -> None:
    key = f"{KEY_PREFIX}session"
    redis_client.rpush(key, "5", '"x"', "null", "[]")
    store.append("session", _turn(1))
    store.append("session", _turn(1))
    assert [turn.request_id for turn in store.load("session")] == ["request-1"]
    assert 0 < redis_client.ttl(key) <= CONTEXT_TTL_SECONDS


class _BrokenRedis:
    def register_script(self, script):
        def run(*args, **kwargs):
            raise redis.ConnectionError("secret gloss sentence")
        return run

    def lrange(self, *args):
        raise redis.TimeoutError("secret gloss sentence")

    def delete(self, *args):
        raise redis.AuthenticationError("secret gloss sentence")


def test_redis_failures_are_fail_open_and_do_not_log_content(caplog) -> None:
    store = RedisContextStore(client=_BrokenRedis())
    turn = ConversationTurn("request", ("private-gloss",), "private-sentence", datetime.now(timezone.utc))
    with caplog.at_level(logging.WARNING):
        assert store.load("session") == ()
        store.append("session", turn)
        store.clear("session")
    assert "private-gloss" not in caplog.text
    assert "private-sentence" not in caplog.text
    assert "ConnectionError" in caplog.text


def test_created_client_disables_redis_retries() -> None:
    store = RedisContextStore(RedisSettings("127.0.0.1", 6379, None, False))
    retry = store._client.connection_pool.connection_kwargs["retry"]
    assert retry._retries == 0
    assert isinstance(retry._backoff, NoBackoff)


def test_closed_port_fails_open_without_retry_delay() -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    store = RedisContextStore(RedisSettings("127.0.0.1", port, None, False))
    started = time.perf_counter()
    assert store.load("session") == ()
    store.append("session", _turn(1))
    assert time.perf_counter() - started < 2.0


def test_settings_parsing() -> None:
    settings = RedisSettings.from_env(
        {"REDIS_HOST": " redis ", "REDIS_PORT": "6380", "REDIS_PASSWORD": " ", "REDIS_SSL_ENABLED": "TRUE"}
    )
    assert settings == RedisSettings("redis", 6380, None, True)
    assert RedisSettings.from_env({}) == RedisSettings("", 6379, None, False)


@pytest.mark.parametrize(("name", "value"), [("REDIS_PORT", "0"), ("REDIS_PORT", "x"), ("REDIS_SSL_ENABLED", "yes")])
def test_invalid_settings(name: str, value: str) -> None:
    with pytest.raises(ValueError, match=name):
        RedisSettings.from_env({name: value})


@pytest.mark.skipif(not __import__("os").getenv("REDIS_HOST"), reason="REDIS_HOST is not configured")
def test_real_redis_round_trip_when_configured() -> None:
    store = RedisContextStore(RedisSettings.from_env())
    session = f"integration-{uuid4()}"
    try:
        store.append(session, _turn(1))
        assert store.load(session) == (_turn(1),)
    finally:
        store.clear(session)
