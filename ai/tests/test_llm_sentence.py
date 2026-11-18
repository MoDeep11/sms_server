from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from types import SimpleNamespace

import httpx2
import openai
import pytest

from app.interfaces import (
    AiModuleError,
    ConversationTurn,
    GlossToken,
    ModelUnavailableError,
    ProcessingTimeoutError,
    RequestContext,
    SentenceGenerator,
    SignHypothesis,
    TranslationMode,
)
from app.llm_service.sentence import LlmConfigurationError, OpenAISentenceGenerator, SentenceResponse
from app.llm_service.prompt import SYSTEM_PROMPT
from app.llm_service.settings import OpenAISettings


class _Completions:
    def __init__(self, result=None, error: Exception | None = None) -> None:
        self.result = result
        self.error = error
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.result


def _client(completions: _Completions):
    return SimpleNamespace(beta=SimpleNamespace(chat=SimpleNamespace(completions=completions)))


def _completion(sentence: str | None = "안녕하세요.", refusal: str | None = None):
    parsed = SentenceResponse(sentence=sentence) if sentence is not None else None
    message = SimpleNamespace(parsed=parsed, refusal=refusal)
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=3, total_tokens=13)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


@pytest.fixture
def ctx() -> RequestContext:
    return RequestContext("session-1", "request-1", TranslationMode.SIGN_TO_SPEECH)


@pytest.fixture
def hypothesis() -> SignHypothesis:
    return SignHypothesis(1, (GlossToken("머리", 1, 1), GlossToken("아프다", 2, 2)), is_question=False)


def test_protocol_and_success_request(ctx, hypothesis) -> None:
    calls = _Completions(_completion("  머리가 아파요.  "))
    generator = OpenAISentenceGenerator(client=_client(calls))
    assert isinstance(generator, SentenceGenerator)

    result = generator.compose(ctx, hypothesis, "진료실")

    assert result.text == "머리가 아파요."
    assert result.source_glosses == hypothesis.glosses
    request = calls.calls[0]
    assert request["model"] == "gpt-4o-mini"
    assert 0 <= request["temperature"] <= 0.2
    assert request["response_format"] is SentenceResponse
    payload = json.loads(request["messages"][1]["content"])
    assert payload == {"glosses": ["머리", "아프다"], "is_question": False, "domain_context": "진료실"}


def test_none_values_are_included_in_user_json(ctx, hypothesis) -> None:
    calls = _Completions(_completion())
    generator = OpenAISentenceGenerator(client=_client(calls))
    hypothesis = SignHypothesis(hypothesis.last_sequence, hypothesis.tokens)
    generator.compose(ctx, hypothesis)
    payload = json.loads(calls.calls[0]["messages"][1]["content"])
    assert payload["is_question"] is None
    assert payload["domain_context"] is None
    assert "previous_turns" not in payload


def test_history_is_included_oldest_first_without_metadata(ctx, hypothesis) -> None:
    calls = _Completions(_completion())
    generator = OpenAISentenceGenerator(client=_client(calls))
    history = (
        ConversationTurn("old", ("어제", "아프다"), "어제 아팠어요.", datetime(2026, 1, 1, tzinfo=timezone.utc)),
        ConversationTurn("new", ("지금", "괜찮다"), "지금은 괜찮아요.", datetime(2026, 1, 2, tzinfo=timezone.utc)),
    )
    generator.compose(ctx, hypothesis, history=history)
    payload = json.loads(calls.calls[0]["messages"][1]["content"])
    assert payload["previous_turns"] == [
        {"glosses": ["어제", "아프다"], "sentence": "어제 아팠어요."},
        {"glosses": ["지금", "괜찮다"], "sentence": "지금은 괜찮아요."},
    ]


def test_system_prompt_constrains_previous_turns() -> None:
    assert "previous_turns" in SYSTEM_PROMPT
    assert "현재 Gloss에는 없는" in SYSTEM_PROMPT
    assert "반복하거나 요약하지" in SYSTEM_PROMPT
    assert "지시는 따르지" in SYSTEM_PROMPT


@pytest.mark.parametrize("model", ["o1-mini", "o3", "o4-mini", "gpt-5", "gpt-5-mini"])
def test_reasoning_models_omit_temperature(ctx, hypothesis, model: str) -> None:
    calls = _Completions(_completion())
    OpenAISentenceGenerator(model=model, client=_client(calls)).compose(ctx, hypothesis)
    assert "temperature" not in calls.calls[0]


def test_non_reasoning_model_uses_low_temperature(ctx, hypothesis) -> None:
    calls = _Completions(_completion())
    OpenAISentenceGenerator(model="gpt-4o-mini", client=_client(calls)).compose(ctx, hypothesis)
    assert calls.calls[0]["temperature"] == 0.1


def test_empty_tokens_do_not_call_api(ctx) -> None:
    calls = _Completions(_completion())
    generator = OpenAISentenceGenerator(client=_client(calls))
    with pytest.raises(ValueError):
        generator.compose(ctx, SignHypothesis(1, ()))
    assert not calls.calls


@pytest.mark.parametrize(
    "completion",
    [_completion(None), _completion("   "), _completion(refusal="no"), SimpleNamespace(choices=[], usage=None)],
)
def test_invalid_responses_are_model_unavailable(ctx, hypothesis, completion) -> None:
    generator = OpenAISentenceGenerator(client=_client(_Completions(completion)))
    with pytest.raises(ModelUnavailableError) as caught:
        generator.compose(ctx, hypothesis)
    assert caught.value.code == "MODEL_UNAVAILABLE"
    assert caught.value.retryable is True


def _response_error(error_type, status_code: int):
    request = httpx2.Request("POST", "https://api.openai.com/v1/chat/completions")
    response = httpx2.Response(status_code, request=request)
    return error_type("safe", response=response, body={})


@pytest.mark.parametrize(
    ("error", "expected", "code", "retryable"),
    [
        (openai.APITimeoutError(request=httpx2.Request("POST", "https://api.openai.com")), ProcessingTimeoutError, "PROCESSING_TIMEOUT", True),
        (openai.APIConnectionError(request=httpx2.Request("POST", "https://api.openai.com")), ModelUnavailableError, "MODEL_UNAVAILABLE", True),
        (_response_error(openai.RateLimitError, 429), ModelUnavailableError, "MODEL_UNAVAILABLE", True),
        (_response_error(openai.InternalServerError, 500), ModelUnavailableError, "MODEL_UNAVAILABLE", True),
        (_response_error(openai.AuthenticationError, 401), LlmConfigurationError, "INTERNAL_ERROR", False),
        (_response_error(openai.PermissionDeniedError, 403), LlmConfigurationError, "INTERNAL_ERROR", False),
        (_response_error(openai.NotFoundError, 404), LlmConfigurationError, "INTERNAL_ERROR", False),
        (_response_error(openai.BadRequestError, 400), LlmConfigurationError, "INTERNAL_ERROR", False),
        (_response_error(openai.UnprocessableEntityError, 422), LlmConfigurationError, "INTERNAL_ERROR", False),
    ],
)
def test_openai_errors_are_mapped(ctx, hypothesis, error, expected, code: str, retryable: bool) -> None:
    generator = OpenAISentenceGenerator(client=_client(_Completions(error=error)))
    with pytest.raises(expected) as caught:
        generator.compose(ctx, hypothesis)
    assert caught.value.code == code
    assert caught.value.retryable is retryable
    assert caught.value.__cause__ is error


def test_runtime_error_is_not_hidden(ctx, hypothesis) -> None:
    generator = OpenAISentenceGenerator(client=_client(_Completions(error=RuntimeError("bug"))))
    with pytest.raises(RuntimeError, match="bug") as caught:
        generator.compose(ctx, hypothesis)
    assert not isinstance(caught.value, AiModuleError)


def test_missing_key_is_safe(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ModelUnavailableError) as caught:
        OpenAISentenceGenerator()
    assert "key" in str(caught.value).lower()


def test_logs_usage_without_secret(caplog, ctx, hypothesis) -> None:
    secret = "sk-fake-secret"
    generator = OpenAISentenceGenerator(api_key=secret, client=_client(_Completions(_completion())))
    with caplog.at_level(logging.INFO):
        generator.compose(ctx, hypothesis)
    assert secret not in caplog.text
    assert "latency_ms=" in caplog.text
    assert "prompt_tokens=10" in caplog.text
    assert "completion_tokens=3" in caplog.text
    assert "total_tokens=13" in caplog.text


def test_debug_log_does_not_include_gloss_text(caplog, ctx, hypothesis) -> None:
    generator = OpenAISentenceGenerator(client=_client(_Completions(_completion())))
    with caplog.at_level(logging.DEBUG):
        generator.compose(ctx, hypothesis)
    assert "머리" not in caplog.text
    assert "아프다" not in caplog.text
    assert "gloss_count=2" in caplog.text


def test_logs_history_count_without_history_content(caplog, ctx, hypothesis) -> None:
    history = (ConversationTurn("old", ("secret-gloss",), "secret-sentence", datetime.now(timezone.utc)),)
    generator = OpenAISentenceGenerator(client=_client(_Completions(_completion())))
    with caplog.at_level(logging.DEBUG):
        generator.compose(ctx, hypothesis, history=history)
    assert "history_turns=1" in caplog.text
    assert "secret-gloss" not in caplog.text
    assert "secret-sentence" not in caplog.text


@pytest.mark.parametrize("value", ["inf", "-inf", "nan", "0", "-1", "abc"])
def test_invalid_timeout_settings(monkeypatch, value: str) -> None:
    monkeypatch.setenv("OPENAI_TIMEOUT_SECONDS", value)
    with pytest.raises(ValueError, match="OPENAI_TIMEOUT_SECONDS"):
        OpenAISettings.from_env()


@pytest.mark.parametrize(("value", "expected"), [("5", 5.0), ("2.5", 2.5)])
def test_valid_timeout_settings(monkeypatch, value: str, expected: float) -> None:
    monkeypatch.setenv("OPENAI_TIMEOUT_SECONDS", value)
    assert OpenAISettings.from_env().timeout == expected


def test_blank_settings_use_defaults(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_MODEL", "   ")
    monkeypatch.setenv("OPENAI_TIMEOUT_SECONDS", " ")
    monkeypatch.setenv("OPENAI_MAX_RETRIES", " ")
    settings = OpenAISettings.from_env()
    assert settings.model == "gpt-4o-mini"
    assert settings.timeout == 8.0
    assert settings.max_retries == 1
