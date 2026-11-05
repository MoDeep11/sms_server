import threading

import torch
from faster_whisper import WhisperModel
from TTS.api import TTS

use_cuda = torch.cuda.is_available()

stt_model = WhisperModel(
    "small",
    device="cuda" if use_cuda else "cpu",
    compute_type="float16" if use_cuda else "int8",
)
tts_model = TTS("tts_models/multilingual/multi-dataset/xtts_v2", gpu=use_cuda)

# 모델 하나를 여러 요청이 동시에 쓰면 꼬일 수 있어서 한 번에 하나씩만 추론
stt_lock = threading.Lock()
tts_lock = threading.Lock()