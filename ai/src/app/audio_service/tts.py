import io
import logging
import os
import wave
from typing import Any

from openai import OpenAI, APIError, APITimeoutError

from ..interfaces import (
    ModelUnavailableError,
    ProcessingTimeoutError,
    RequestContext,
    SpeechEncoding,
    SpeechSynthesizer,
    SynthesizedAudio,
)

LOGGER = logging.getLogger(__name__)


class OpenAISpeechSynthesizer(SpeechSynthesizer):
    """프로세스에서 공유하는 TTS 엔진."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        voice: str | None = None,
        *,
        client: Any | None = None,
        timeout: float = 60.0,
        max_retries: int = 0,
    ) -> None:
        key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")

        if client is None and not key:
            raise ModelUnavailableError(
                "OPENAI_API_KEY 환경변수가 설정되지 않았습니다."
            )

        self._client = client or OpenAI(api_key=key, timeout=timeout, max_retries=max_retries)
        self._model = model or os.getenv("OPENAI_TTS_MODEL", "").strip() or "gpt-4o-mini-tts"
        self._voice = voice or os.getenv("OPENAI_TTS_VOICE", "").strip() or "coral"

    def synthesize(
        self,
        ctx: RequestContext,
        text: str,
    ) -> SynthesizedAudio:
        if not text or not text.strip():
            raise ValueError("합성할 텍스트가 비어 있습니다.")

        try:
            with self._client.audio.speech.with_streaming_response.create(
                model=self._model,
                voice=self._voice,
                input=text.strip(),
                instructions=(
                    "한국어로 차분하고 명확하게 말하세요. "
                    "응급실 안내에 적합하도록 또박또박 읽으세요."
                ),
                response_format="wav",
            ) as response:
                audio = response.read()
        except APITimeoutError as exc:
            raise ProcessingTimeoutError(
                "TTS API 요청 시간이 초과되었습니다."
            ) from exc
        except APIError as exc:
            LOGGER.error(
                "OpenAI TTS request failed model=%s status_code=%s exception=%s",
                self._model,
                getattr(exc, "status_code", None),
                type(exc).__name__,
            )
            raise ModelUnavailableError(
                "TTS API 호출에 실패했습니다."
            ) from exc

        try:
            with wave.open(io.BytesIO(audio), "rb") as wav_file:
                sample_rate_hz = wav_file.getframerate()
                frame_count = wav_file.getnframes()

                if sample_rate_hz <= 0 or frame_count <= 0:
                    raise ValueError("비어 있는 WAV 응답입니다.")

                duration_ms = max(
                    1,
                    round(frame_count * 1000 / sample_rate_hz),
                )
        except (wave.Error, EOFError, ValueError) as exc:
            raise ModelUnavailableError(
                "TTS API가 유효한 PCM WAV를 반환하지 않았습니다."
            ) from exc

        return SynthesizedAudio(
            encoding=SpeechEncoding.WAV,
            audio=audio,
            sample_rate_hz=sample_rate_hz,
            duration_ms=duration_ms,
        )
