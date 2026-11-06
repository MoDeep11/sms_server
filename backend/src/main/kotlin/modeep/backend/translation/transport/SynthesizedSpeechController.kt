package modeep.backend.translation.transport

import io.swagger.v3.oas.annotations.Operation
import io.swagger.v3.oas.annotations.tags.Tag
import modeep.backend.translation.SynthesizedSpeechStore
import org.springframework.http.MediaType
import org.springframework.http.ResponseEntity
import org.springframework.web.bind.annotation.GetMapping
import org.springframework.web.bind.annotation.PathVariable
import org.springframework.web.bind.annotation.RequestMapping
import org.springframework.web.bind.annotation.RestController
import java.util.*

/** FINAL의 `speech.audioUrl`이 가리키는 합성 음성(WAV)을 내려준다. */
@RestController
@RequestMapping(SynthesizedSpeechStore.PATH_PREFIX)
@Tag(name = "Translation Speech", description = "수어→음성 결과 음성 파일")
class SynthesizedSpeechController(
    private val store: SynthesizedSpeechStore,
) {
    @GetMapping("/{requestId}/speech", produces = ["audio/wav"])
    @Operation(summary = "합성 음성 받기", description = "FINAL을 받은 뒤 짧은 시간 동안만 받을 수 있다. 만료되면 404다.")
    fun speech(@PathVariable requestId: UUID): ResponseEntity<ByteArray> {
        val wav = store.find(requestId) ?: return ResponseEntity.notFound().build()
        return ResponseEntity.ok().contentType(MediaType.parseMediaType("audio/wav")).body(wav)
    }
}
