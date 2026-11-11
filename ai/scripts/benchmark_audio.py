"""Run repeatable XTTS/Whisper validation through the production interfaces."""

from __future__ import annotations

import argparse
import json
import math
import platform
import re
import statistics
import sys
import time
import wave
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import numpy as np

AI_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI_DIR / "src"))

from app.audio_service.stt import WhisperSpeechRecognizer  # noqa: E402
from app.audio_service.tts import XttsSpeechSynthesizer  # noqa: E402
from app.interfaces import AudioChunkInput, AudioEncoding, RequestContext, TranslationMode  # noqa: E402


def normalize(text: str) -> str:
    return " ".join(re.sub(r"[^0-9A-Za-z가-힣\s]", " ", text).lower().split())


def edit_distance(left: list[str], right: list[str]) -> int:
    previous = list(range(len(right) + 1))
    for index, a in enumerate(left, 1):
        current = [index]
        for column, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[column] + 1, previous[column - 1] + (a != b)))
        previous = current
    return previous[-1]


def error_rates(reference: str, hypothesis: str) -> tuple[float, float]:
    ref, hyp = normalize(reference), normalize(hypothesis)
    ref_chars, hyp_chars = list(ref.replace(" ", "")), list(hyp.replace(" ", ""))
    ref_words, hyp_words = ref.split(), hyp.split()
    return (
        edit_distance(ref_chars, hyp_chars) / max(1, len(ref_chars)),
        edit_distance(ref_words, hyp_words) / max(1, len(ref_words)),
    )


def wav_pcm(wav_bytes: bytes) -> tuple[int, int, bytes]:
    with wave.open(BytesIO(wav_bytes), "rb") as source:
        if source.getsampwidth() != 2:
            raise ValueError("benchmark accepts 16-bit PCM WAV only")
        return source.getframerate(), source.getnchannels(), source.readframes(source.getnframes())


def pcm_wav(samples: np.ndarray, sample_rate: int = 16_000) -> bytes:
    output = BytesIO()
    with wave.open(output, "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(sample_rate)
        target.writeframes(np.asarray(samples, dtype="<i2").tobytes())
    return output.getvalue()


def read_audio_path(path: Path) -> bytes:
    """Normalize a benchmark WAV file to an in-memory WAV accepted by recognize."""
    data = path.read_bytes()
    # Validation happens here so a bad corpus entry is reported before inference.
    wav_pcm(data)
    return data


def recognize(engine, wav_bytes: bytes, row: dict) -> tuple[str, float, float]:
    rate, channels, pcm = wav_pcm(wav_bytes)
    ctx = RequestContext("benchmark", row["id"], TranslationMode.SPEECH_TO_TEXT)
    session = engine.open(ctx)
    bytes_per_chunk = max(2 * channels, rate * channels * 2 // 5)  # 200 ms
    try:
        feed_started = time.perf_counter()
        for sequence, offset in enumerate(range(0, len(pcm), bytes_per_chunk), 1):
            part = pcm[offset : offset + bytes_per_chunk]
            duration = max(1, round(len(part) / (rate * channels * 2) * 1000))
            session.feed(AudioChunkInput(sequence, datetime.now(timezone.utc), AudioEncoding.PCM_S16LE, rate, channels, duration, part, "ko-KR", row.get("domain_context")))
        feed_seconds = time.perf_counter() - feed_started
        started = time.perf_counter()
        result = session.finalize()
        return result.text, feed_seconds, time.perf_counter() - started
    finally:
        session.close()


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(len(ordered) * fraction) - 1)]


def summary(values: list[float]) -> dict:
    return {"mean": statistics.fmean(values), "p50": percentile(values, 0.5), "p95": percentile(values, 0.95)} if values else {}


def category_errors(records: list[dict]) -> dict:
    return {
        category: {
            "cer": statistics.fmean(record["cer"] for record in records if record["category"] == category),
            "wer": statistics.fmean(record["wer"] for record in records if record["category"] == category),
        }
        for category in sorted({record["category"] for record in records})
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sentences", type=Path, default=AI_DIR / "benchmarks/sentences.jsonl")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.sentences.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = rows[: args.limit] if args.limit else rows
    output_dir = AI_DIR / "benchmarks/out"
    results_dir = AI_DIR / "benchmarks/results"
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    stt = WhisperSpeechRecognizer()
    tts = XttsSpeechSynthesizer()
    records = []
    for index, row in enumerate(rows):
        audio_path = row.get("audio_path")
        started = time.perf_counter()
        synthesized = tts.synthesize(RequestContext("benchmark", row["id"], TranslationMode.SIGN_TO_SPEECH), row["text"])
        synthesis_seconds = time.perf_counter() - started
        output_path = output_dir / f"{row['id']}.wav"
        output_path.write_bytes(synthesized.audio)
        # Re-open to ensure every reported artifact is playable by the standard library.
        with wave.open(str(output_path), "rb") as check:
            check.getnframes()
        recognition_audio = read_audio_path((args.sentences.parent / audio_path).resolve()) if audio_path else synthesized.audio
        recognition_rate, recognition_channels, recognition_pcm = wav_pcm(recognition_audio)
        recognition_seconds = len(recognition_pcm) / (recognition_rate * recognition_channels * 2)
        transcript, feed_seconds, finalize_seconds = recognize(stt, recognition_audio, row)
        cer, wer = error_rates(row["text"], transcript)
        duration_seconds = synthesized.duration_ms / 1000
        records.append({**row, "source": "recorded" if audio_path else "tts-generated", "transcript": transcript, "cer": cer, "wer": wer, "tts_seconds": synthesis_seconds, "audio_seconds": duration_seconds, "tts_rtf": synthesis_seconds / duration_seconds, "stt_feed_seconds": feed_seconds, "stt_finalize_seconds": finalize_seconds, "stt_rtf": (feed_seconds + finalize_seconds) / max(recognition_seconds, 0.001), "warmup": index == 0})
        print(f"{row['id']:12} CER={cer:.3f} WER={wer:.3f} TTS_RTF={synthesis_seconds / duration_seconds:.3f} STT={finalize_seconds:.3f}s")

    measured = [record for record in records if not record["warmup"]]
    exception_results = []
    rng = np.random.default_rng(20)
    for case_id, samples in (
        ("silence-3s", np.zeros(48_000, dtype="<i2")),
        ("white-noise-3s", rng.integers(-500, 501, 48_000, dtype="<i2")),
        ("short-100ms", np.zeros(1_600, dtype="<i2")),
    ):
        try:
            transcript, feed_latency, finalize_latency = recognize(stt, pcm_wav(samples), {"id": case_id, "category": "exception"})
            exception_results.append({"id": case_id, "status": "ok", "transcript": transcript, "stt_feed_seconds": feed_latency, "stt_finalize_seconds": finalize_latency})
        except Exception as exc:  # Record rather than hide real-model edge-case failures.
            exception_results.append({"id": case_id, "status": "error", "error": f"{type(exc).__name__}: {exc}"})
    try:
        tts.synthesize(RequestContext("benchmark", "empty-text", TranslationMode.SIGN_TO_SPEECH), "")
        exception_results.append({"id": "empty-text", "status": "unexpected-success"})
    except ValueError as exc:
        exception_results.append({"id": "empty-text", "status": "expected-error", "error": str(exc)})
    try:
        long_started = time.perf_counter()
        long_audio = tts.synthesize(RequestContext("benchmark", "long-text", TranslationMode.SIGN_TO_SPEECH), "응급실 안내 방송입니다. " * 80)
        exception_results.append({"id": "long-text", "status": "ok", "tts_seconds": time.perf_counter() - long_started, "audio_seconds": long_audio.duration_ms / 1000})
    except Exception as exc:
        exception_results.append({"id": "long-text", "status": "error", "error": f"{type(exc).__name__}: {exc}"})

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "environment": {"os": platform.platform(), "python": platform.python_version(), "model_size": stt.model_size, "device": stt.device, "compute_type": stt.compute_type},
        "warmup": records[0] if records else None,
        "summary": {"tts_seconds": summary([r["tts_seconds"] for r in measured]), "tts_rtf": summary([r["tts_rtf"] for r in measured]), "stt_feed_seconds": summary([r["stt_feed_seconds"] for r in measured]), "stt_finalize_seconds": summary([r["stt_finalize_seconds"] for r in measured]), "stt_rtf": summary([r["stt_rtf"] for r in measured])},
        "category_errors": category_errors(records),
        "exception_inputs": exception_results,
        "records": records,
        "limitations": ["audio_path가 없는 문장은 동일 XTTS 출력으로 STT를 평가하므로 실제 화자 일반화 성능을 나타내지 않습니다."],
    }
    destination = results_dir / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"result: {destination}")


if __name__ == "__main__":
    main()
