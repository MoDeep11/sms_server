package modeep.backend.shared.translation.dto.request

/** 미디어 청크 input(영상 / 음성)의 공통 필드. */
sealed class MediaInput {
    abstract val encoding: String
    abstract val domainContext: String?
}
