import os
from pathlib import Path

from .models import tts_model, tts_lock

# 기본값은 ai/assets/reference_voice.wav, 환경변수로 바꿀 수 있음
REFERENCE_VOICE = os.getenv(
    "TTS_REFERENCE_VOICE",
    str(Path(__file__).resolve().parents[3] / "assets" / "reference_voice.wav"),
)


def text_to_speech(text: str, output_path: str) -> str:
    if not os.path.exists(REFERENCE_VOICE):
        raise FileNotFoundError(f"레퍼런스 음성이 없습니다: {REFERENCE_VOICE}")
    with tts_lock:
        tts_model.tts_to_file(
            text=text,
            file_path=output_path,
            speaker_wav=[REFERENCE_VOICE],
            language="ko",
        )
    return output_path