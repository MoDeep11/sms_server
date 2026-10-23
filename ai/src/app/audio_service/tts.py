from audio_service.models import tts_model


def text_to_speech(text: str, output_path: str = "output.wav") -> str:
    tts_model.tts_to_file(
        text=text,
        file_path=output_path,
        speaker_wav=["reference_voice.wav"],
        language="ko"
    )
    return output_path
