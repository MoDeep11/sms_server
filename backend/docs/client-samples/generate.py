"""클라이언트 연동용 샘플 메시지 생성기.

서버(TranslationCommandDecoder) 검증을 통과하는 실제 JPEG / PCM 데이터로 JSON을 만든다.
    python generate.py            # 고정 requestId로 생성
    python generate.py --random   # 새 requestId로 생성
"""
import base64, io, json, math, struct, sys, uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).parent
REQUEST_ID = str(uuid.uuid4()) if "--random" in sys.argv else None
BASE = datetime(2026, 9, 30, 12, 0, 0, tzinfo=timezone.utc)

WIDTH, HEIGHT, FPS = 160, 120, 15
CHUNKS = 3  # 음성 청크 수 (1초씩)
SIGN_CHUNKS = 5  # 수어 청크 수
FRAMES_PER_CHUNK = 3  # 수어 청크 하나의 프레임 수
SIGN_INTERVAL_MS = 200  # 수어 청크 전송 간격
SAMPLE_RATE, CHANNELS = 16000, 1


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%S.") + f"{t.microsecond // 1000:03d}Z"


def write(path, obj):
    p = OUT / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def jpeg(frame_index):
    img = Image.new("RGB", (WIDTH, HEIGHT), (230, 230, 230))
    d = ImageDraw.Draw(img)
    x = 20 + (frame_index * 7) % (WIDTH - 60)  # 손이 움직이는 것처럼 사각형을 옮긴다
    d.rectangle([x, 40, x + 40, 90], fill=(200, 150, 120))
    d.text((5, 5), f"frame {frame_index}", fill=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=70)
    return base64.b64encode(buf.getvalue()).decode()


def pcm(seq, duration_ms=1000):
    n = SAMPLE_RATE * duration_ms // 1000
    freq = 220 * seq
    data = b"".join(
        struct.pack("<h", int(3000 * math.sin(2 * math.pi * freq * i / SAMPLE_RATE)))
        for i in range(n)
    )
    return base64.b64encode(data).decode()  # 32000 bytes → 2 x channels 배수


def commit(rid, t, last):
    return {
        "type": "COMMIT",
        "requestId": rid,
        "timestamp": iso(t),
        "input": {"lastSequence": last, "reason": "USER_FINISHED"},
    }


# ---------- SPEECH_TO_TEXT ----------
rid = REQUEST_ID or "11111111-1111-4111-8111-111111111111"
d = "speech-to-text"
write(f"{d}/00-ready.json", {})
for seq in range(1, CHUNKS + 1):
    t = BASE + timedelta(seconds=seq)
    write(f"{d}/{seq:02d}-audio-chunk.json", {
        "type": "AUDIO_CHUNK",
        "requestId": rid,
        "sequence": seq,
        "timestamp": iso(t),
        "input": {
            "capturedAt": iso(t - timedelta(seconds=1)),
            "encoding": "PCM_S16LE",
            "sampleRateHz": SAMPLE_RATE,
            "channels": CHANNELS,
            "durationMs": 1000,
            "contentBase64": pcm(seq),
            "locale": "ko-KR",
            "domainContext": "병원",
        },
    })
write(f"{d}/{CHUNKS + 1:02d}-commit.json", commit(rid, BASE + timedelta(seconds=CHUNKS, milliseconds=200), CHUNKS))

# ---------- SIGN_TO_SPEECH ----------
# 0.2초마다 프레임 3장씩 전송 (15fps 기준). 5번 보내면 1초 분량.
rid = REQUEST_ID or "22222222-2222-4222-8222-222222222222"
d = "sign-to-speech"
write(f"{d}/00-ready.json", {})
frame_index = 1
for seq in range(1, SIGN_CHUNKS + 1):
    start = BASE + timedelta(milliseconds=(seq - 1) * SIGN_INTERVAL_MS)
    frames = []
    for i in range(FRAMES_PER_CHUNK):
        frames.append({
            "frameIndex": frame_index,
            "capturedAt": iso(start + timedelta(milliseconds=i * 1000 // FPS)),
            "contentBase64": jpeg(frame_index),
        })
        frame_index += 1
    write(f"{d}/{seq:02d}-video-chunk.json", {
        "type": "VIDEO_CHUNK",
        "requestId": rid,
        "sequence": seq,
        "timestamp": iso(start + timedelta(milliseconds=SIGN_INTERVAL_MS)),
        "input": {
            "encoding": "JPEG",
            "width": WIDTH,
            "height": HEIGHT,
            "fps": FPS,
            "frames": frames,
            "nonManualFeaturesEnabled": True,
            "domainContext": "병원",
        },
    })
write(f"{d}/{SIGN_CHUNKS + 1:02d}-commit.json",
      commit(rid, BASE + timedelta(milliseconds=SIGN_CHUNKS * SIGN_INTERVAL_MS + 200), SIGN_CHUNKS))

# ---------- 에러 케이스 (SPEECH_TO_TEXT 연결 기준) ----------
rid = REQUEST_ID or "33333333-3333-4333-8333-333333333333"
t = BASE
audio = lambda **kw: {
    "type": "AUDIO_CHUNK", "requestId": rid, "sequence": 1, "timestamp": iso(t),
    "input": {"capturedAt": iso(t), "encoding": "PCM_S16LE", "sampleRateHz": 16000,
              "channels": 1, "durationMs": 1000, "contentBase64": "AAA=", **kw},
}
d = "errors"
write(f"{d}/invalid-message-missing-sequence.json",
      {k: v for k, v in audio().items() if k != "sequence"})
write(f"{d}/invalid-media-bad-base64.json", audio(contentBase64="!!!not-base64!!!"))
write(f"{d}/invalid-media-pcm-odd-length.json", audio(contentBase64="AAAA"))  # 3바이트 → 2의 배수 아님
write(f"{d}/unsupported-media-format.json", audio(encoding="MP3"))
write(f"{d}/invalid-message-unknown-type.json", {**audio(), "type": "HELLO"})
write(f"{d}/invalid-message-bad-commit-reason.json",
      {**commit(rid, t, 1), "input": {"lastSequence": 1, "reason": "CANCEL"}})
write(f"{d}/mode-input-mismatch-video-on-speech.json", {
    "type": "VIDEO_CHUNK", "requestId": rid, "sequence": 1, "timestamp": iso(t),
    "input": {"encoding": "JPEG", "width": WIDTH, "height": HEIGHT, "fps": FPS,
              "frames": [{"frameIndex": 1, "capturedAt": iso(t), "contentBase64": jpeg(1)}]},
})
print("done")
