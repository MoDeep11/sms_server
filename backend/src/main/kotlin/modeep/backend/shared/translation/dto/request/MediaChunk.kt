package modeep.backend.shared.translation.dto.request

/** 미디어 청크(VIDEO_CHUNK / AUDIO_CHUNK)의 공통 필드. */
sealed class MediaChunk : TranslationCommand() {
    /** 청크 순번. 1부터 1씩 증가한다. */
    abstract val sequence: Int
    abstract val input: MediaInput
}
