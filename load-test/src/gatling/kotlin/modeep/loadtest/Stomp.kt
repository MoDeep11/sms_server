package modeep.loadtest

/**
 * 백엔드가 받는 STOMP 1.2 텍스트 프레임.
 *
 * 서버(Tomcat)는 WebSocket 메시지 하나를 통째로 버퍼에 담으므로, 큰 STOMP 프레임은 stompjs의 `splitLargeFrames`처럼
 * [WS_CHUNK_SIZE]씩 나눠 여러 WebSocket 메시지로 보낸다. Spring STOMP 디코더가 다시 합친다.
 */
object Stomp {
    const val WS_CHUNK_SIZE = 16 * 1024
    const val USER_QUEUE = "/user/queue/translations"
    const val READY_DESTINATION = "/app/translations/ready"
    const val TRANSLATION_DESTINATION = "/app/translations"

    private const val NUL = "\u0000"

    val connect = "CONNECT\naccept-version:1.2\nhost:localhost\nheart-beat:0,0\n\n$NUL"

    /** RECEIPT를 요청해 구독이 등록된 뒤에 READY를 보내도록 한다. */
    val subscribe = "SUBSCRIBE\nid:0\ndestination:$USER_QUEUE\nreceipt:subscribed\n\n$NUL"

    val disconnect = "DISCONNECT\nreceipt:bye\n\n$NUL"

    /** 본문은 ASCII JSON이라 문자 수 = 바이트 수다. */
    fun send(destination: String, json: String): String = "SEND\ndestination:$destination\ncontent-type:application/json\ncontent-length:${json.length}\n\n$json$NUL"

    fun split(frame: String): List<String> = frame.chunked(WS_CHUNK_SIZE)
}
