package modeep.backend.reliability.experiment

import modeep.backend.speech.SpeechAudioChunk
import modeep.backend.speech.SpeechAudioSaveResult
import modeep.backend.speech.SpeechAudioService
import modeep.backend.speech.repository.SpeechAudioChunkRepository
import modeep.backend.speech.repository.SpeechTranslationRepository
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty
import org.springframework.context.annotation.Primary
import org.springframework.data.redis.connection.RedisConnectionFactory
import org.springframework.stereotype.Service
import org.springframework.transaction.annotation.Propagation
import org.springframework.transaction.annotation.Transactional
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap

/*
 * 저장소 비교 실험(StorageComparisonTests)용 대안 구현. 테스트 소스에만 있다.
 * translation.storage.type 을 지정한 경우에만 등록되어 기본(PostgreSQL) 동작에는 영향이 없다.
 * ACK 규칙은 같다: save()가 끝나야(= 저장소가 받아들여야) ACK를 보낸다.
 */

private fun contiguousEnd(stored: Set<Int>): Int {
    var last = 0
    while (last + 1 in stored) last++
    return last
}

private fun missing(stored: Set<Int>, lastSequence: Int) = (1..lastSequence).asSequence().filterNot { it in stored }.take(20).toList()

/** 전략 A: 애플리케이션 메모리(ConcurrentHashMap)에만 보관. */
@Service
@Primary
@ConditionalOnProperty(name = ["translation.storage.type"], havingValue = "memory")
class InMemorySpeechAudioService(
    translations: SpeechTranslationRepository,
    chunks: SpeechAudioChunkRepository,
) : SpeechAudioService(translations, chunks, 24) {
    private val store = ConcurrentHashMap<UUID, ConcurrentHashMap<Int, ByteArray>>()

    @Transactional(propagation = Propagation.NOT_SUPPORTED)
    override fun save(chunk: SpeechAudioChunk, audio: ByteArray): SpeechAudioSaveResult {
        val sequences = store.computeIfAbsent(chunk.requestId) { ConcurrentHashMap() }
        val duplicate = sequences.putIfAbsent(chunk.sequence, audio) != null
        return SpeechAudioSaveResult(duplicate, contiguousEnd(sequences.keys))
    }

    @Transactional(propagation = Propagation.NOT_SUPPORTED)
    override fun commit(requestId: UUID, lastSequence: Int): List<Int> = missing(store[requestId]?.keys.orEmpty(), lastSequence)
}

/** 전략 C: Redis 해시(speech:{requestId} → sequence → 음성). 영속성은 redis-server 옵션으로 바꾼다. */
@Service
@Primary
@ConditionalOnProperty(name = ["translation.storage.type"], havingValue = "redis")
class RedisSpeechAudioService(
    translations: SpeechTranslationRepository,
    chunks: SpeechAudioChunkRepository,
    private val redis: RedisConnectionFactory,
) : SpeechAudioService(translations, chunks, 24) {
    private fun key(requestId: UUID) = "speech:$requestId".toByteArray()

    private fun storedSequences(requestId: UUID): Set<Int> = redis.connection.use { connection ->
        connection.hashCommands().hKeys(key(requestId)).orEmpty().map { String(it).toInt() }.toSet()
    }

    @Transactional(propagation = Propagation.NOT_SUPPORTED)
    override fun save(chunk: SpeechAudioChunk, audio: ByteArray): SpeechAudioSaveResult {
        val added = redis.connection.use { connection ->
            val key = key(chunk.requestId)
            connection.hashCommands().hSetNX(key, chunk.sequence.toString().toByteArray(), audio).also {
                connection.keyCommands().expire(key, 24 * 3600)
            }
        }
        return SpeechAudioSaveResult(added != true, contiguousEnd(storedSequences(chunk.requestId)))
    }

    @Transactional(propagation = Propagation.NOT_SUPPORTED)
    override fun commit(requestId: UUID, lastSequence: Int): List<Int> = missing(storedSequences(requestId), lastSequence)
}
