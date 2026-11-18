package modeep.backend.translation.ai

import com.google.protobuf.ByteString
import modeep.backend.shared.TranslationMode
import modeep.backend.translation.protocol.request.AudioChunk
import modeep.backend.translation.protocol.request.CommitCommand
import modeep.backend.translation.protocol.request.MediaChunk
import modeep.backend.translation.protocol.request.VideoChunk
import modeep.contracts.ai.v1.AudioEncoding
import modeep.contracts.ai.v1.Commit
import modeep.contracts.ai.v1.CommitReason
import modeep.contracts.ai.v1.StartRequest
import modeep.contracts.ai.v1.StreamRequest
import modeep.contracts.ai.v1.StreamResponse
import modeep.contracts.ai.v1.VideoFrame
import java.math.RoundingMode
import java.util.*
import modeep.contracts.ai.v1.AudioChunk as GrpcAudioChunk
import modeep.contracts.ai.v1.TranslationMode as GrpcTranslationMode
import modeep.contracts.ai.v1.VideoChunk as GrpcVideoChunk

/**
 * BE 요청 ↔ AI gRPC 메시지 변환.
 *
 * 생성 코드의 `VideoChunk`, `AudioChunk`, `TranslationMode` 등은 BE 클래스와 이름이 같아 alias로 가져온다.
 * 시각은 `Instant.toString()`이 Z로 끝나는 ISO 8601 UTC 문자열을 만들어 AI 검증과 맞는다.
 */
internal object AiMessages {

    fun start(sessionId: String, requestId: UUID, mode: TranslationMode): StreamRequest = envelope(sessionId, requestId)
        .setStartRequest(
            StartRequest.newBuilder().setMode(
                when (mode) {
                    TranslationMode.SIGN_TO_SPEECH -> GrpcTranslationMode.TRANSLATION_MODE_SIGN_TO_SPEECH
                    TranslationMode.SPEECH_TO_TEXT -> GrpcTranslationMode.TRANSLATION_MODE_SPEECH_TO_TEXT
                },
            ),
        )
        .build()

    fun chunk(sessionId: String, chunk: MediaChunk): StreamRequest = envelope(sessionId, chunk.requestId).also {
        when (chunk) {
            is AudioChunk -> it.setAudioChunk(audio(chunk))
            is VideoChunk -> it.setVideoChunk(video(chunk))
        }
    }.build()

    fun commit(sessionId: String, command: CommitCommand): StreamRequest = envelope(sessionId, command.requestId)
        .setCommit(
            Commit.newBuilder()
                .setLastSequence(command.input.lastSequence)
                .setReason(CommitReason.valueOf("COMMIT_REASON_${command.input.reason}")),
        )
        .build()

    /** AI 응답을 [AiResult]로 바꾼다. payload가 비어 있으면 계약 위반이므로 null이다. */
    fun result(requestId: UUID, response: StreamResponse): AiResult? = when (response.payloadCase) {
        StreamResponse.PayloadCase.FINAL_RESULT -> response.finalResult.let {
            AiResult.Final(
                requestId = requestId,
                text = it.text,
                confidence = if (it.hasConfidence()) round(it.confidence) else null,
                speech = if (it.hasSpeech()) AiResult.Speech(it.speech.audioData.toByteArray(), it.speech.durationMs) else null,
                processingLatencyMs = it.processingLatencyMs,
            )
        }
        StreamResponse.PayloadCase.FALLBACK_RESULT -> response.fallbackResult.let {
            AiResult.Fallback(
                requestId = requestId,
                reason = it.reason.name.removePrefix("FALLBACK_REASON_"),
                observedConfidence = if (it.hasObservedConfidence()) round(it.observedConfidence) else null,
                message = it.message,
                retryable = it.retryable,
            )
        }
        StreamResponse.PayloadCase.ERROR -> response.error.let {
            AiResult.Error(requestId, it.code, it.message, it.retryable)
        }
        StreamResponse.PayloadCase.PAYLOAD_NOT_SET, null -> null
    }

    private fun envelope(sessionId: String, requestId: UUID): StreamRequest.Builder = StreamRequest.newBuilder().setSessionId(sessionId).setRequestId(requestId.toString())

    private fun audio(chunk: AudioChunk): GrpcAudioChunk = chunk.input.let {
        GrpcAudioChunk.newBuilder()
            .setSequence(chunk.sequence)
            .setTimestamp(chunk.timestamp.toString())
            .setCapturedAt(it.capturedAt.toString())
            .setEncoding(AudioEncoding.valueOf("AUDIO_ENCODING_${it.encoding}"))
            .setSampleRateHz(it.sampleRateHz)
            .setChannels(it.channels)
            .setDurationMs(it.durationMs)
            .setAudioData(base64(it.contentBase64))
            .setLocale(it.locale)
            .setDomainContext(it.domainContext.orEmpty())
            .build()
    }

    private fun video(chunk: VideoChunk): GrpcVideoChunk = chunk.input.let { input ->
        GrpcVideoChunk.newBuilder()
            .setSequence(chunk.sequence)
            .setTimestamp(chunk.timestamp.toString())
            .setFps(input.fps)
            .setWidth(input.width)
            .setHeight(input.height)
            .addAllFrames(
                input.frames.map {
                    VideoFrame.newBuilder()
                        .setFrameIndex(it.frameIndex.toLong())
                        .setCapturedAt(it.capturedAt.toString())
                        .setJpegData(base64(it.contentBase64))
                        .build()
                },
            )
            .setNonManualFeaturesEnabled(input.nonManualFeaturesEnabled)
            .setDomainContext(input.domainContext.orEmpty())
            .build()
    }

    private fun base64(value: String): ByteString = ByteString.copyFrom(Base64.getDecoder().decode(value))

    /** float 0.95는 0.949999988…이 되므로 FE에 넘기기 전에 소수 셋째 자리로 맞춘다. */
    private fun round(value: Float): Double = value.toBigDecimal().setScale(3, RoundingMode.HALF_UP).toDouble()
}
