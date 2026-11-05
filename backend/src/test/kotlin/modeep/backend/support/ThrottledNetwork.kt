package modeep.backend.support

import java.net.ServerSocket
import java.net.Socket
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.LinkedBlockingQueue
import kotlin.concurrent.thread

/**
 * 와이파이·LTE 업로드를 흉내 내는 TCP 프록시. 방향마다 대역폭을 나눠 쓰고, 지연을 더한다.
 *
 * 보낸 바이트는 `대역폭`만큼 줄을 서서 나가고(직렬화 지연), 나간 뒤 [oneWayDelayMs] 뒤에 도착한다.
 * [cut]은 양쪽 연결을 RST로 끊는다 (공유기가 연결을 잊거나 IP가 바뀐 경우).
 */
class ThrottledNetwork(private val serverPort: Int, private val bitsPerSecond: Long, private val oneWayDelayMs: Long) : AutoCloseable {
    private val listener = ServerSocket(0)
    private val sockets = CopyOnWriteArrayList<Socket>()
    val port: Int get() = listener.localPort

    init {
        thread(isDaemon = true) {
            while (!listener.isClosed) {
                val client = runCatching { listener.accept() }.getOrNull() ?: break
                val server = Socket("127.0.0.1", serverPort)
                client.tcpNoDelay = true
                server.tcpNoDelay = true
                sockets += client
                sockets += server
                pipe(client, server)
                pipe(server, client)
            }
        }
    }

    fun cut() {
        sockets.forEach { socket ->
            runCatching {
                socket.setSoLinger(true, 0)
                socket.close()
            }
        }
        sockets.clear()
    }

    override fun close() {
        cut()
        listener.close()
    }

    private class Packet(val deliverAtNanos: Long, val bytes: ByteArray)

    private fun pipe(from: Socket, to: Socket) {
        val queue = LinkedBlockingQueue<Packet>()
        thread(isDaemon = true) {
            val buffer = ByteArray(16 * 1024)
            var lineFreeAt = System.nanoTime()
            runCatching {
                val input = from.getInputStream()
                while (true) {
                    val read = input.read(buffer)
                    if (read < 0) break
                    val now = System.nanoTime()
                    lineFreeAt = maxOf(lineFreeAt, now) + read * 8L * 1_000_000_000L / bitsPerSecond
                    queue.put(Packet(lineFreeAt + oneWayDelayMs * 1_000_000L, buffer.copyOf(read)))
                }
            }
            queue.put(Packet(0, ByteArray(0))) // 끝
        }
        thread(isDaemon = true) {
            runCatching {
                val output = to.getOutputStream()
                while (true) {
                    val packet = queue.take()
                    if (packet.bytes.isEmpty()) break
                    val waitNanos = packet.deliverAtNanos - System.nanoTime()
                    if (waitNanos > 0) Thread.sleep(waitNanos / 1_000_000, (waitNanos % 1_000_000).toInt())
                    output.write(packet.bytes)
                    output.flush()
                }
            }
            runCatching { to.close() }
        }
    }
}
