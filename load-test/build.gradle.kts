// 백엔드 STOMP WebSocket 부하 테스트 (Gatling).
// 백엔드 빌드와 분리한다: Spring dependency-management BOM이 Gatling의 Netty·Jackson 버전을 덮어쓰지 않게 하기 위해서다.
plugins {
    kotlin("jvm") version "2.3.21"
    id("io.gatling.gradle") version "3.16.1"
}

repositories {
    mavenCentral()
}

kotlin {
    jvmToolchain(21)
}

// `./gradlew gatlingRun -Plt.users=20` 처럼 넘긴 `lt.*` 프로젝트 속성을 시뮬레이션의 시스템 속성으로 넘긴다.
tasks.withType<io.gatling.gradle.GatlingRunTask>().configureEach {
    val forwarded = project.properties
        .filterKeys { it.startsWith("lt.") }
        .mapValues { it.value.toString() }
    systemProperties = forwarded
}
