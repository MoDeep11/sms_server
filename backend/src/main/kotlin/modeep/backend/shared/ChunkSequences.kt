package modeep.backend.shared

/** SEQUENCE_GAP 응답에 담는 누락 순번의 최대 개수. */
const val MAX_REPORTED_MISSING_SEQUENCES = 20

/** 1..[lastSequence] 중 [stored]에 없는 번호를 앞에서부터 최대 [MAX_REPORTED_MISSING_SEQUENCES]개 돌려준다. */
fun missingSequences(stored: Set<Int>, lastSequence: Int): List<Int> =
    (1..lastSequence).asSequence().filterNot { it in stored }.take(MAX_REPORTED_MISSING_SEQUENCES).toList()
