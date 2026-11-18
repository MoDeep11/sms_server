import io
import os
import threading
import wave
from typing import Any

from openai import OpenAI, APIError, APITimeoutError


from ..interfaces import (
    AudioChunkInput,
    AudioEncoding,
    InvalidInputError,
    InvalidStateError,
    ModelUnavailableError,
    ProcessingTimeoutError,
    RequestContext,
    SpeechRecognitionSession,
    SpeechRecognizer,
    Transcript,
    UnsupportedFormatError,
)


MEDICAL_PROMPT = (
    "응급실 접수 대화입니다. 머리, 배, 가슴, 허리, 다리, 팔, "
    "아프다, 통증, 두통, 복통, 흉통, 어지러움, 구토, 설사, 발열, "
    "기침, 호흡곤란, 숨이 차다, 골절, 출혈, 화상, 알레르기, "
    "약, 처방, 주사, 수술, 혈압, 당뇨, 천식, 임신"
)


class OpenAISpeechRecognizer(SpeechRecognizer):
    """프로세스에서 공유하는 STT 엔진."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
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
        self._model = model or os.getenv("OPENAI_STT_MODEL", "").strip() or "gpt-4o-transcribe"

    def open(
        self,
        ctx: RequestContext,
    ) -> SpeechRecognitionSession:
        return OpenAISpeechRecognitionSession(self)

    def transcribe(
        self,
        filename: str,
        audio: bytes,
        locale: str,
        domain_context: str | None,
    ) -> str:
        prompt = MEDICAL_PROMPT

        if domain_context:
            prompt += "\n대화 문맥: " + domain_context

        language = locale.replace("_", "-").split("-")[0].lower()

        try:
            result = self._client.audio.transcriptions.create(
                model=self._model,
                file=(filename, audio),
                language=language,
                prompt=prompt,
            )
        except APITimeoutError as exc:
            raise ProcessingTimeoutError(
                "STT API 요청 시간이 초과되었습니다."
            ) from exc
        except APIError as exc:
            # 외부 API 실패. 키나 음성 내용은 오류 메시지에 넣지 않는다.
            raise ModelUnavailableError(
                "STT API 호출에 실패했습니다."
            ) from exc

        return result.text.strip()


class OpenAISpeechRecognitionSession(SpeechRecognitionSession):
    """RPC 요청마다 별도로 생성되는 STT 세션."""

    def __init__(self, engine: OpenAISpeechRecognizer) -> None:
        self._engine = engine
        self._lock = threading.Lock()
        self._closed = False
        self._finalized = False

        self._buffer = bytearray()
        self._first_chunk: AudioChunkInput | None = None
        self._last_sequence = 0

        # 메모리 사용량 제한. 필요하면 팀 입력 제한에 맞춰 조정한다.
        self._max_bytes = 20 * 1024 * 1024

    def _require_active(self) -> None:
        if self._closed:
            raise InvalidStateError("이미 종료된 STT 세션입니다.")

        if self._finalized:
            raise InvalidStateError("이미 finalize된 STT 세션입니다.")

    def feed(self, chunk: AudioChunkInput) -> None:
        with self._lock:
            self._require_active()

            # WEBM_OPUS는 청크를 합친 뒤 하나의 WebM으로 보낸다.
            # 컨테이너 없는 OPUS는 별도의 디코더가 필요하므로 미지원.
            if chunk.encoding not in (
                AudioEncoding.WEBM_OPUS,
                AudioEncoding.PCM_S16LE,
            ):
                raise UnsupportedFormatError(
                    "현재 STT는 WEBM_OPUS와 PCM_S16LE만 지원합니다."
                )

            first = self._first_chunk

            if first is not None:
                if (
                    chunk.encoding != first.encoding
                    or chunk.sample_rate_hz != first.sample_rate_hz
                    or chunk.channels != first.channels
                ):
                    raise InvalidInputError(
                        "한 요청 안에서 음성 형식이 변경되었습니다."
                    )

            if len(self._buffer) + len(chunk.content) > self._max_bytes:
                raise InvalidInputError(
                    "STT 입력 음성 크기 제한을 초과했습니다."
                )

            if first is None:
                self._first_chunk = chunk

            self._buffer.extend(chunk.content)
            self._last_sequence = chunk.sequence

    def finalize(self) -> Transcript:
        with self._lock:
            self._require_active()

            if self._first_chunk is None:
                raise InvalidStateError("수신한 음성 청크가 없습니다.")

            self._finalized = True

            # close가 다른 스레드에서 버퍼를 비워도 안전하도록 복사한다.
            audio = bytes(self._buffer)
            first = self._first_chunk
            last_sequence = self._last_sequence

            self._buffer.clear()
            self._first_chunk = None

        if first.encoding is AudioEncoding.PCM_S16LE:
            frame_size = 2 * first.channels

            if len(audio) % frame_size != 0:
                raise InvalidInputError(
                    "PCM 데이터 크기가 채널·샘플 크기와 맞지 않습니다."
                )

            wav_buffer = io.BytesIO()

            with wave.open(wav_buffer, "wb") as wav_file:
                wav_file.setnchannels(first.channels)
                wav_file.setsampwidth(2)
                wav_file.setframerate(first.sample_rate_hz)
                wav_file.writeframes(audio)

            audio = wav_buffer.getvalue()
            filename = "input.wav"
        else:
            filename = "input.webm"

        # close가 이미 호출됐다면 API 요청을 시작하지 않는다.
        with self._lock:
            if self._closed:
                raise InvalidStateError("이미 종료된 STT 세션입니다.")

        # API 호출 중에는 세션 lock을 잡지 않는다.
        # 따라서 다른 스레드에서 close를 즉시 호출할 수 있다.
        text = self._engine.transcribe(
            filename=filename,
            audio=audio,
            locale=first.locale,
            domain_context=first.domain_context,
        )

        with self._lock:
            if self._closed:
                raise InvalidStateError("이미 종료된 STT 세션입니다.")

        return Transcript(
            last_sequence=last_sequence,
            text=text,
            confidence=None,
            calibrated=False,
        )

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._buffer.clear()
            self._first_chunk = None
