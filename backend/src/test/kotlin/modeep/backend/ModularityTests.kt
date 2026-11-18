package modeep.backend

import org.junit.jupiter.api.Test
import org.springframework.modulith.core.ApplicationModules

class ModularityTests {
    @Test
    fun `모듈 간 의존 규칙을 지킨다`() {
        ApplicationModules.of(BackendApplication::class.java).verify()
    }
}
