package modeep.backend.shared

/**
 * 청크(음성 청크 / 수어 프레임 묶음) 저장 결과.
 *
 * @property duplicate true면 이미 저장돼 있던 sequence라 새 행을 만들지 않았다
 * @property lastStoredSequence 1부터 빠짐없이 저장된 마지막 순번. 1이 없으면 0
 */
data class ChunkSaveResult(
    val duplicate: Boolean,
    val lastStoredSequence: Int,
)
