package modeep.backend.translation

import modeep.backend.support.RequiresTestServices
import modeep.backend.support.TestRedis
import org.junit.jupiter.api.AfterAll
import org.junit.jupiter.api.BeforeAll
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.TestInstance
import org.junit.jupiter.api.extension.ExtendWith
import org.springframework.data.redis.connection.RedisStandaloneConfiguration
import org.springframework.data.redis.connection.lettuce.LettuceConnectionFactory
import java.time.Duration
import java.util.*
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** 실제 Redis(Docker)에 WAV를 넣고 꺼내 본다. Docker가 없으면 skip. */
@TestInstance(TestInstance.Lifecycle.PER_CLASS)
@ExtendWith(RequiresTestServices::class)
class SynthesizedSpeechStoreTests {
    private val redis = TestRedis(emptyList())
    private lateinit var connectionFactory: LettuceConnectionFactory

    @BeforeAll
    fun start() {
        redis.start()
        connectionFactory = LettuceConnectionFactory(RedisStandaloneConfiguration("127.0.0.1", redis.port)).apply {
            afterPropertiesSet()
            start()
        }
    }

    @AfterAll
    fun stop() {
        connectionFactory.destroy()
        redis.close()
    }

    private fun store(ttl: Duration = Duration.ofMinutes(1)) = SynthesizedSpeechStore(connectionFactory, "https://api.example.com/", ttl)

    @Test
    fun `저장한 WAV를 그대로 돌려주고 받을 URL을 만든다`() {
        val requestId = UUID.randomUUID()
        val wav = byteArrayOf(0x52, 0x49, 0x46, 0x46, 0, -1, 127, -128)

        val url = store().save(requestId, wav)

        assertEquals("https://api.example.com/api/v1/translations/$requestId/speech", url)
        assertTrue(store().find(requestId)!!.contentEquals(wav))
    }

    @Test
    fun `TTL이 지나면 Redis에서 사라진다`() {
        val requestId = UUID.randomUUID()

        store(ttl = Duration.ofSeconds(1)).save(requestId, byteArrayOf(1))
        val ttlMs = redis.command("PTTL", "translation:speech:$requestId").trim().removePrefix(":").toLong()

        assertTrue(ttlMs in 1..1000, "PTTL=$ttlMs")
        Thread.sleep(1_500)
        assertNull(store().find(requestId))
    }

    @Test
    fun `없는 요청은 null이다`() {
        assertNull(store().find(UUID.randomUUID()))
    }
}
