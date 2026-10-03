package modeep.backend.video

import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.time.Instant

/**
 * 프레임 묶음을 bytea 한 칸에 넣는 형식.
 * 프레임마다 `frameIndex(int) | capturedAt epoch ms(long) | JPEG 길이(int) | JPEG 바이트`를 이어 붙인다.
 */
object SignFramePacking {
    fun pack(frames: List<SignFrame>): ByteArray {
        val bytes = ByteArrayOutputStream(frames.sumOf { it.jpeg.size + 16 })
        DataOutputStream(bytes).use { out ->
            frames.forEach {
                out.writeInt(it.frameIndex)
                out.writeLong(it.capturedAt.toEpochMilli())
                out.writeInt(it.jpeg.size)
                out.write(it.jpeg)
            }
        }
        return bytes.toByteArray()
    }

    fun unpack(data: ByteArray): List<SignFrame> = DataInputStream(ByteArrayInputStream(data)).use { input ->
        buildList {
            while (input.available() > 0) {
                val frameIndex = input.readInt()
                val capturedAt = Instant.ofEpochMilli(input.readLong())
                add(SignFrame(frameIndex, capturedAt, ByteArray(input.readInt()).also(input::readFully)))
            }
        }
    }
}
