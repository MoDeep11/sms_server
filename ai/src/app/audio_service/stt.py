from .models import stt_model, stt_lock

MEDICAL_PROMPT = (
    "응급실 접수 대화입니다. 머리, 배, 가슴, 허리, 다리, 팔, "
    "아프다, 통증, 두통, 복통, 흉통, 어지러움, 구토, 설사, 발열, 열, "
    "기침, 호흡곤란, 숨이 차다, 골절, 출혈, 화상, 알레르기, "
    "약, 처방, 주사, 수술, 혈압, 당뇨, 천식, 임신"
)


def speech_to_text(audio_path: str) -> str:
    with stt_lock:
        segments, _ = stt_model.transcribe(
            audio_path,
            beam_size=5,
            language="ko",
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500),
            initial_prompt=MEDICAL_PROMPT,
        )
        # segments는 제너레이터라 lock 안에서 끝까지 돌려야 함
        return " ".join(s.text.strip() for s in segments)