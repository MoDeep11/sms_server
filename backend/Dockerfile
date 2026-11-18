FROM eclipse-temurin:21-jdk AS builder

WORKDIR /workspace

# Gradle wrapper / build 설정
COPY backend/gradlew ./backend/gradlew
COPY backend/gradle ./backend/gradle
COPY backend/build.gradle.kts ./backend/build.gradle.kts
COPY backend/settings.gradle.kts ./backend/settings.gradle.kts

# Shared protobuf contracts
COPY contracts ./contracts

RUN chmod +x ./backend/gradlew

# 소스
COPY backend/src ./backend/src

WORKDIR /workspace/backend

RUN ./gradlew bootJar --no-daemon


FROM eclipse-temurin:21-jre

WORKDIR /app

COPY --from=builder /workspace/backend/build/libs/*.jar app.jar

EXPOSE 8080

ENTRYPOINT ["java", "-jar", "app.jar"]