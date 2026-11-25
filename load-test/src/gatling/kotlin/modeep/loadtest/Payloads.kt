package modeep.loadtest

import java.awt.Color
import java.awt.image.BufferedImage
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.time.Instant
import java.util.*
import javax.imageio.IIOImage
import javax.imageio.ImageIO
import javax.imageio.ImageWriteParam
import kotlin.math.PI
import kotlin.math.sin
import kotlin.random.Random

/**
 * 서버 검증(`TranslationCommandDecoder`)을 통과하는 AUDIO_CHUNK / VIDEO_CHUNK / COMMIT JSON.
 * 미디어는 시작할 때 한 번만 만들고, 메시지마다 requestId·sequence·시각만 바꾼다.
 */
class Payloads(
    private val width: Int,
    private val height: Int,
    jpegQuality: Float,
) {
    /** 16kHz mono PCM_S16LE 1초 = 32,000 bytes (실서비스 청크와 같은 크기). */
    private val audioBase64: String = run {
        val samples = AUDIO_SAMPLE_RATE * AUDIO_CHUNK_MS / 1000
        val buffer = ByteBuffer.allocate(samples * 2).order(ByteOrder.LITTLE_ENDIAN)
        repeat(samples) { buffer.putShort((sin(2 * PI * 440 * it / AUDIO_SAMPLE_RATE) * 3000).toInt().toShort()) }
        Base64.getEncoder().encodeToString(buffer.array())
    }

    /** 서로 다른 JPEG 프레임 [DISTINCT_FRAMES]장. 프레임마다 순환해서 쓴다. */
    private val jpegBase64: List<String> = List(DISTINCT_FRAMES) { jpeg(it, jpegQuality) }

    /** 평균 JPEG 크기(bytes). 리포트에 조건으로 남긴다. */
    val averageJpegBytes: Int = jpegBase64.sumOf { Base64.getDecoder().decode(it).size } / DISTINCT_FRAMES

    fun audioChunk(requestId: String, sequence: Int, startedAt: Instant): String {
        val capturedAt = startedAt.plusMillis((sequence - 1L) * AUDIO_CHUNK_MS)
        return """{"type":"AUDIO_CHUNK","requestId":"$requestId","sequence":$sequence,"timestamp":"${Instant.now()}",""" +
            """"input":{"capturedAt":"$capturedAt","encoding":"PCM_S16LE","sampleRateHz":$AUDIO_SAMPLE_RATE,"channels":1,""" +
            """"durationMs":$AUDIO_CHUNK_MS,"contentBase64":"$audioBase64"}}"""
    }

    fun videoChunk(requestId: String, sequence: Int, framesPerChunk: Int, fps: Int, startedAt: Instant): String {
        val frames = (0 until framesPerChunk).joinToString(",") { offset ->
            val frameIndex = (sequence - 1) * framesPerChunk + offset + 1
            val capturedAt = startedAt.plusMillis((frameIndex - 1L) * 1000 / fps)
            """{"frameIndex":$frameIndex,"capturedAt":"$capturedAt","contentBase64":"${jpegBase64[frameIndex % DISTINCT_FRAMES]}"}"""
        }
        return """{"type":"VIDEO_CHUNK","requestId":"$requestId","sequence":$sequence,"timestamp":"${Instant.now()}",""" +
            """"input":{"encoding":"JPEG","width":$width,"height":$height,"fps":$fps,"frames":[$frames]}}"""
    }

    fun commit(requestId: String, lastSequence: Int): String = """{"type":"COMMIT","requestId":"$requestId","timestamp":"${Instant.now()}",""" +
        """"input":{"lastSequence":$lastSequence,"reason":"USER_FINISHED"}}"""

    /** 그라데이션 + 잡음. 잡음이 있어야 실제 카메라 프레임처럼 JPEG 크기가 나온다. */
    private fun jpeg(seed: Int, quality: Float): String {
        val random = Random(seed)
        val image = BufferedImage(width, height, BufferedImage.TYPE_INT_RGB)
        for (y in 0 until height) {
            for (x in 0 until width) {
                val noise = random.nextInt(-40, 40)
                val r = (x * 255 / width + noise).coerceIn(0, 255)
                val g = (y * 255 / height + noise).coerceIn(0, 255)
                val b = ((seed * 37 + x + y) % 255 + noise).coerceIn(0, 255)
                image.setRGB(x, y, Color(r, g, b).rgb)
            }
        }
        val writer = ImageIO.getImageWritersByFormatName("jpeg").next()
        val bytes = ByteArrayOutputStream()
        ImageIO.createImageOutputStream(bytes).use { output ->
            writer.output = output
            val param = writer.defaultWriteParam.apply {
                compressionMode = ImageWriteParam.MODE_EXPLICIT
                compressionQuality = quality
            }
            writer.write(null, IIOImage(image, null, null), param)
        }
        writer.dispose()
        return Base64.getEncoder().encodeToString(bytes.toByteArray())
    }

    companion object {
        const val AUDIO_SAMPLE_RATE = 16_000
        const val AUDIO_CHUNK_MS = 1_000
        private const val DISTINCT_FRAMES = 15
    }
}
