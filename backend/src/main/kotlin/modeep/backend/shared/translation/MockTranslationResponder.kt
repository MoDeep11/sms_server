package modeep.backend.shared.translation

import modeep.backend.shared.translation.dto.TranslationMode
import modeep.backend.shared.translation.dto.TranslationResponse
import modeep.backend.shared.translation.dto.TranslationStatus
import modeep.backend.shared.translation.dto.request.CommitCommand
import modeep.backend.shared.translation.dto.request.MediaChunk
import modeep.backend.shared.translation.dto.request.TranslationCommand
import modeep.backend.shared.translation.dto.response.AckData
import modeep.backend.shared.translation.dto.response.FinalData
import modeep.backend.shared.translation.dto.response.FinalResult
import modeep.backend.shared.translation.dto.response.PartialData
import modeep.backend.shared.translation.dto.response.PartialResult
import modeep.backend.shared.translation.dto.response.SpeechResult
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty
import org.springframework.stereotype.Component
import java.util.UUID

/**
 * 클라이언트 연동용 가짜 응답 생성기. `translation.mock.enabled=true`일 때만 등록된다.
 *
 * 저장소·AI 서버 없이 검증을 통과한 요청마다 정해진 응답을 돌려준다. 상태를 갖지 않으므로
 * 결과는 청크 순번([MediaChunk.sequence])과 모드만으로 정해진다.
 *
 * - 미디어 청크: `ACK(RECEIVING)` → `PARTIAL` (순번이 커질수록 문장이 길어진다)
 * - COMMIT: `ACK(PROCESSING)` → `FINAL` (수어→음성 모드는 가짜 음성 URL 포함)
 */
@Component
@ConditionalOnProperty(name = ["translation.mock.enabled"], havingValue = "true")
class MockTranslationResponder {

    fun respond(command: TranslationCommand, mode: TranslationMode): List<TranslationResponse> =
        when (command) {
            is MediaChunk -> receiving(command, mode)
            is CommitCommand -> completed(command, mode)
        }

    private fun receiving(chunk: MediaChunk, mode: TranslationMode): List<TranslationResponse> {
        val words = wordsOf(mode)
        val count = minOf(chunk.sequence, words.size)
        return listOf(
            ack(chunk.requestId, TranslationStatus.RECEIVING, chunk.sequence),
            TranslationResponse(
                type = "PARTIAL",
                requestId = chunk.requestId,
                data = PartialData(
                    mode = mode,
                    status = TranslationStatus.RECEIVING,
                    processedSequence = chunk.sequence,
                    result = PartialResult(
                        partialText = words.take(count).joinToString(" "),
                        confidence = PARTIAL_CONFIDENCE,
                    ),
                ),
            ),
        )
    }

    private fun completed(command: CommitCommand, mode: TranslationMode): List<TranslationResponse> {
        val speech = if (mode == TranslationMode.SIGN_TO_SPEECH) {
            SpeechResult(
                encoding = "MP3",
                audioUrl = "https://example.com/mock/audio/${command.requestId}.mp3",
                durationMs = 2400,
            )
        } else {
            null
        }
        return listOf(
            ack(command.requestId, TranslationStatus.PROCESSING, command.input.lastSequence),
            TranslationResponse(
                type = "FINAL",
                requestId = command.requestId,
                data = FinalData(
                    mode = mode,
                    result = FinalResult(
                        text = wordsOf(mode).joinToString(" ") + ".",
                        confidence = FINAL_CONFIDENCE,
                        speech = speech,
                    ),
                    processingLatencyMs = 320,
                ),
            ),
        )
    }

    private fun ack(requestId: UUID, status: TranslationStatus, sequence: Int) =
        TranslationResponse(
            type = "ACK",
            requestId = requestId,
            data = AckData(status, sequence, duplicate = false),
        )

    private fun wordsOf(mode: TranslationMode): List<String> =
        when (mode) {
            TranslationMode.SPEECH_TO_TEXT -> SPEECH_WORDS
            TranslationMode.SIGN_TO_SPEECH -> SIGN_WORDS
        }

    private companion object {
        const val PARTIAL_CONFIDENCE = 0.82
        const val FINAL_CONFIDENCE = 0.95

        val SPEECH_WORDS = listOf("안녕하세요", "오늘", "날씨가", "정말", "좋네요")
        val SIGN_WORDS = listOf("저는", "병원에", "가고", "싶습니다")
    }
}
