import os
import uuid
import shutil
from fastapi import FastAPI, UploadFile, BackgroundTasks
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from audio_service.stt import speech_to_text
from audio_service.tts import text_to_speech

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

TMP_DIR = "tmp"
os.makedirs(TMP_DIR, exist_ok=True)


class TTSRequest(BaseModel):
    text: str


@app.get("/")
async def root():
    return {"status": "ok"}


@app.post("/stt")
def stt_endpoint(file: UploadFile):
    ext = os.path.splitext(file.filename or "")[1] or ".webm"
    temp_path = os.path.join(TMP_DIR, f"{uuid.uuid4()}{ext}")
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    try:
        text = speech_to_text(temp_path)
    finally:
        os.remove(temp_path)
    return {"text": text}


@app.post("/tts")
def tts_endpoint(req: TTSRequest, background_tasks: BackgroundTasks):
    output_path = os.path.join(TMP_DIR, f"{uuid.uuid4()}.wav")
    text_to_speech(req.text, output_path)
    background_tasks.add_task(os.remove, output_path)
    return FileResponse(output_path, media_type="audio/wav")