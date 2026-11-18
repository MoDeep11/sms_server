package modeep.backend.translation

import org.springframework.beans.factory.annotation.Value
import org.springframework.data.redis.connection.RedisConnectionFactory
import org.springframework.data.redis.core.RedisTemplate
import org.springframework.data.redis.serializer.RedisSerializer
import org.springframework.stereotype.Component
import java.time.Duration
import java.util.*

/**
 * AI가 합성한 수어→음성 결과(WAV)를 Redis에 [ttl] 동안 두고, FE가 받아 갈 임시 URL을 만든다.
 *
 * 만료는 Redis TTL이 맡으므로 서버 재시작이나 여러 인스턴스에서도 같은 URL로 받을 수 있다.
 * 계약상 FE는 FINAL을 받은 즉시 URL을 사용하므로 짧은 TTL로 충분하다.
 */
@Component
class SynthesizedSpeechStore(
    connectionFactory: RedisConnectionFactory,
    @Value("\${translation.speech.public-base-url:http://localhost:8080}") private val publicBaseUrl: String,
    @Value("\${translation.speech.ttl:10m}") private val ttl: Duration,
) {
    private val redis = RedisTemplate<String, ByteArray>().apply {
        this.connectionFactory = connectionFactory
        keySerializer = RedisSerializer.string()
        valueSerializer = RedisSerializer.byteArray()
        afterPropertiesSet()
    }

    /** [wav]를 보관하고 내려받을 URL을 돌려준다. 같은 요청으로 다시 저장하면 덮어쓰고 TTL도 새로 잡는다. */
    fun save(requestId: UUID, wav: ByteArray): String {
        redis.opsForValue().set(key(requestId), wav, ttl)
        return "${publicBaseUrl.trimEnd('/')}$PATH_PREFIX/$requestId/speech"
    }

    /** 만료되지 않은 WAV. 없거나 만료됐으면 null이다. */
    fun find(requestId: UUID): ByteArray? = redis.opsForValue().get(key(requestId))

    private fun key(requestId: UUID) = "$KEY_PREFIX$requestId"

    companion object {
        const val PATH_PREFIX = "/api/v1/translations"
        private const val KEY_PREFIX = "translation:speech:"
    }
}
