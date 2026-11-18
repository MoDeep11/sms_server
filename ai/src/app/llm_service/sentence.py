"""Synchronous, thread-safe OpenAI sentence generator."""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Sequence

import openai
from pydantic import BaseModel, ValidationError

from app.interfaces import (
    AiModuleError,
    ConversationTurn,
    GeneratedSentence,
    ModelUnavailableError,
    ProcessingTimeoutError,
    RequestContext,
    SignHypothesis,
)
from app.llm_service.prompt import SYSTEM_PROMPT
from app.llm_service.settings import OpenAISettings

LOGGER = logging.getLogger(__name__)


class SentenceResponse(BaseModel):
    sentence: str


class LlmConfigurationError(AiModuleError):
    """Non-retryable OpenAI request or account configuration error."""

    code = "INTERNAL_ERROR"
    retryable = False


def _supports_temperature(model: str) -> bool:
    normalized = model.lower()
    return not (normalized.startswith("o") or normalized.startswith("gpt-5"))


class OpenAISentenceGenerator:
    """Convert glosses with one process-shared synchronous OpenAI client."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        client: Any | None = None,
    ) -> None:
        settings = OpenAISettings.from_env()
        self._model = model.strip() if model and model.strip() else settings.model
        self._timeout = settings.timeout if timeout is None else timeout
        self._max_retries = settings.max_retries if max_retries is None else max_retries
        if client is not None:
            self._client = client
            return
        key = api_key if api_key is not None else settings.api_key
        if not key:
            raise ModelUnavailableError("OpenAI API key is not configured")
        self._client = openai.OpenAI(
            api_key=key,
            timeout=self._timeout,
            max_retries=self._max_retries,
        )

    @property
    def model(self) -> str:
        return self._model

    def compose(
        self,
        ctx: RequestContext,
        hypothesis: SignHypothesis,
        domain_context: str | None = None,
        *,
        history: Sequence[ConversationTurn] = (),
    ) -> GeneratedSentence:
        if not hypothesis.tokens:
            raise ValueError("at least one gloss is required")

        input_data: dict[str, Any] = {
                "glosses": hypothesis.glosses,
                "is_question": hypothesis.is_question,
                "domain_context": domain_context,
        }
        if history:
            input_data["previous_turns"] = [
                {"glosses": turn.glosses, "sentence": turn.sentence} for turn in history
            ]
        payload = json.dumps(input_data, ensure_ascii=False)
        LOGGER.debug(
            "Gloss input gloss_count=%d history_turns=%d", len(hypothesis.glosses), len(history)
        )
        started = time.perf_counter()
        request = {
            "model": self._model,
            "messages": (
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": payload},
            ),
            "response_format": SentenceResponse,
        }
        if _supports_temperature(self._model):
            request["temperature"] = 0.1
        try:
            completion = self._client.beta.chat.completions.parse(**request)
        except openai.APITimeoutError as exc:
            raise ProcessingTimeoutError("OpenAI request timed out") from exc
        except (openai.LengthFinishReasonError, openai.ContentFilterFinishReasonError, ValidationError) as exc:
            raise ModelUnavailableError("OpenAI returned an invalid response") from exc
        except (openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError) as exc:
            raise ModelUnavailableError("OpenAI API request failed") from exc
        except openai.APIStatusError as exc:
            if 400 <= exc.status_code < 500:
                LOGGER.error(
                    "Non-retryable OpenAI API error status_code=%d exception=%s",
                    exc.status_code,
                    type(exc).__name__,
                )
                raise LlmConfigurationError("OpenAI request configuration failed") from exc
            raise ModelUnavailableError("OpenAI API request failed") from exc
        except openai.APIError as exc:
            raise ModelUnavailableError("OpenAI API request failed") from exc

        try:
            choice = completion.choices[0]
        except IndexError as exc:
            raise ModelUnavailableError("OpenAI returned an invalid response") from exc
        message = choice.message
        if getattr(message, "refusal", None):
            raise ModelUnavailableError("OpenAI refused sentence generation")
        parsed = getattr(message, "parsed", None)
        if parsed is None:
            raise ModelUnavailableError("OpenAI returned no sentence")
        sentence = parsed.sentence.strip()
        if not sentence:
            raise ModelUnavailableError("OpenAI returned no sentence")

        usage = getattr(completion, "usage", None)
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        LOGGER.info(
            "OpenAI sentence generated session_id=%s request_id=%s model=%s latency_ms=%.2f "
            "prompt_tokens=%s completion_tokens=%s total_tokens=%s",
            ctx.session_id,
            ctx.request_id,
            self._model,
            elapsed_ms,
            getattr(usage, "prompt_tokens", None),
            getattr(usage, "completion_tokens", None),
            getattr(usage, "total_tokens", None),
        )
        return GeneratedSentence(sentence, hypothesis.glosses)
