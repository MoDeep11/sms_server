from faster_whisper import WhisperModel
from TTS.api import TTS
import torch

use_cuda = torch.cuda.is_available()

stt_model = WhisperModel(
    "small",
    device="cuda" if use_cuda else "cpu",
    compute_type="float16" if use_cuda else "int8",
)
tts_model = TTS("tts_models/multilingual/multi-dataset/xtts_v2", gpu=use_cuda)
