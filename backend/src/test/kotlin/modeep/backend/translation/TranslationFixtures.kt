package modeep.backend.translation

/** 번역 단위·통합 테스트가 같이 쓰는 요청 예시. */
internal const val REQUEST_ID = "550e8400-e29b-41d4-a716-446655440000"
internal const val SESSION_ID = "test-session"
internal fun audioJson(sequence: Int = 1) = """
    {"type":"AUDIO_CHUNK","requestId":"$REQUEST_ID","sequence":$sequence,
     "timestamp":"2026-09-06T12:05:01.000Z",
     "input":{"capturedAt":"2026-09-06T12:05:00.000Z","encoding":"PCM_S16LE",
       "sampleRateHz":16000,"channels":1,"durationMs":1000,"contentBase64":"AAA="}}
""".trimIndent()

internal fun commitJson(lastSequence: Int = 1) = """
    {"type":"COMMIT","requestId":"$REQUEST_ID","timestamp":"2026-09-06T12:05:03.200Z",
     "input":{"lastSequence":$lastSequence,"reason":"USER_FINISHED"}}
""".trimIndent()
