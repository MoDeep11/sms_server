package modeep.backend.translation.docs

import modeep.backend.shared.TranslationMode
import modeep.backend.shared.TranslationStatus
import modeep.backend.translation.protocol.request.AudioInput
import modeep.backend.translation.protocol.request.CommitInput
import modeep.backend.translation.protocol.request.VideoFrame
import modeep.backend.translation.protocol.request.VideoInput
import modeep.backend.translation.protocol.response.AckData
import modeep.backend.translation.protocol.response.FallbackData
import modeep.backend.translation.protocol.response.FallbackResult
import modeep.backend.translation.protocol.response.FinalData
import modeep.backend.translation.protocol.response.FinalResult
import modeep.backend.translation.protocol.response.PartialData
import modeep.backend.translation.protocol.response.PartialResult
import modeep.backend.translation.protocol.response.ReadyData
import modeep.backend.translation.protocol.response.SpeechResult
import modeep.backend.translation.protocol.response.TranslationError
import java.time.Instant
import java.util.*

/** Swagger의 "Try it out"이 돌려주는 예시 메시지. 값은 문서용이며 실제 처리 결과와 무관하다. */
object TranslationDocsExamples {
    val REQUEST_ID: UUID = UUID.fromString("550e8400-e29b-41d4-a716-446655440000")

    val audioChunk = AudioChunkMessage(
        type = "AUDIO_CHUNK",
        requestId = REQUEST_ID,
        sequence = 1,
        timestamp = Instant.parse("2026-09-06T12:05:01.000Z"),
        input = AudioInput(
            capturedAt = Instant.parse("2026-09-06T12:05:00.000Z"),
            encoding = "PCM_S16LE",
            sampleRateHz = 16000,
            channels = 1,
            durationMs = 1000,
            contentBase64 = "AAA=",
        ),
    )

    val videoChunk = VideoChunkMessage(
        type = "VIDEO_CHUNK",
        requestId = REQUEST_ID,
        sequence = 1,
        timestamp = Instant.parse("2026-09-06T12:00:01.000Z"),
        input = VideoInput(
            encoding = "JPEG",
            width = 640,
            height = 480,
            fps = 15,
            frames = listOf(
                VideoFrame(
                    frameIndex = 1,
                    capturedAt = Instant.parse("2026-09-06T12:00:00.000Z"),
                    contentBase64 = "/9j/4AAQSkZJRg==",
                ),
            ),
        ),
    )

    val commit = CommitMessage(
        type = "COMMIT",
        requestId = REQUEST_ID,
        timestamp = Instant.parse("2026-09-06T12:05:03.200Z"),
        input = CommitInput(lastSequence = 3, reason = "USER_FINISHED"),
    )

    val ready = ReadyMessage(
        type = "READY",
        success = true,
        data = ReadyData(connectionId = "k3n1x9ab", mode = TranslationMode.SPEECH_TO_TEXT),
        error = null,
    )

    val ack = AckMessage(
        type = "ACK",
        requestId = REQUEST_ID,
        success = true,
        data = AckData(TranslationStatus.RECEIVING, acknowledgedSequence = 1, duplicate = false),
        error = null,
    )

    val commitAck = AckMessage(
        type = "ACK",
        requestId = REQUEST_ID,
        success = true,
        data = AckData(TranslationStatus.PROCESSING, acknowledgedSequence = 3, duplicate = false),
        error = null,
    )

    val partial = PartialMessage(
        type = "PARTIAL",
        requestId = REQUEST_ID,
        success = true,
        data = PartialData(
            mode = TranslationMode.SPEECH_TO_TEXT,
            status = TranslationStatus.RECEIVING,
            processedSequence = 2,
            result = PartialResult(partialText = "안녕하세요 오늘", confidence = 0.82),
        ),
        error = null,
    )

    /** 수어→음성 FINAL. 음성→텍스트에서는 result.speech가 없다. */
    val final = FinalMessage(
        type = "FINAL",
        requestId = REQUEST_ID,
        success = true,
        data = FinalData(
            mode = TranslationMode.SIGN_TO_SPEECH,
            result = FinalResult(
                text = "저는 내일 병원에 가고 싶습니다.",
                confidence = 0.95,
                speech = SpeechResult(
                    encoding = "MP3",
                    audioUrl = "https://example.com/mock/audio/$REQUEST_ID.mp3",
                    durationMs = 2400,
                ),
            ),
            processingLatencyMs = 320,
        ),
        error = null,
    )

    val fallback = FallbackMessage(
        type = "FALLBACK",
        requestId = REQUEST_ID,
        success = true,
        data = FallbackData(
            mode = TranslationMode.SPEECH_TO_TEXT,
            result = FallbackResult(observedConfidence = 0.42, threshold = 0.60),
        ),
        error = null,
    )

    val error = ErrorMessage(
        type = "ERROR",
        requestId = REQUEST_ID,
        success = false,
        data = null,
        error = TranslationError(
            code = "SEQUENCE_GAP",
            message = "저장되지 않은 sequence가 있어 최종 처리를 시작할 수 없습니다.",
            retryable = true,
            details = mapOf("missingSequences" to listOf(2)),
        ),
    )
}
