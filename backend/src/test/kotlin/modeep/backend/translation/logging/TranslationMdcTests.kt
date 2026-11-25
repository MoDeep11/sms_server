package modeep.backend.translation.logging

import org.junit.jupiter.api.AfterEach
import org.junit.jupiter.api.Test
import org.slf4j.MDC
import java.util.*
import kotlin.test.assertEquals
import kotlin.test.assertNull

class TranslationMdcTests {
    private val requestId = UUID.fromString("11111111-1111-1111-1111-111111111111")

    @AfterEach
    fun clear() = MDC.clear()

    @Test
    fun `블록 안에서만 sessionId와 requestId를 넣고 끝나면 지운다`() {
        withTranslationMdc("session-1", requestId) {
            assertEquals("session-1", MDC.get(TranslationMdc.SESSION_ID))
            assertEquals(requestId.toString(), MDC.get(TranslationMdc.REQUEST_ID))
        }

        assertNull(MDC.get(TranslationMdc.SESSION_ID))
        assertNull(MDC.get(TranslationMdc.REQUEST_ID))
    }

    @Test
    fun `안쪽 블록은 requestId만 더하고 예외가 나도 바깥 값을 되돌린다`() {
        withTranslationMdc(sessionId = "session-1") {
            runCatching { withTranslationMdc(requestId = requestId) { error("boom") } }

            assertEquals("session-1", MDC.get(TranslationMdc.SESSION_ID))
            assertNull(MDC.get(TranslationMdc.REQUEST_ID))
        }
    }
}
