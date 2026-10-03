package modeep.backend.translation.docs

import io.swagger.v3.oas.models.media.Schema
import org.springdoc.core.customizers.OpenApiCustomizer
import org.springframework.context.annotation.Bean
import org.springframework.context.annotation.Configuration

@Configuration
class TranslationDocsConfig {

    /**
     * springdoc이 Kotlin의 non-null을 필수 필드로 표시하지 않아서 직접 채운다.
     * null을 허용하거나 기본값이 있는 필드는 선택, 나머지는 필수다.
     */
    @Bean
    fun requiredByNullability(): OpenApiCustomizer = OpenApiCustomizer { openApi ->
        openApi.components?.schemas?.values?.forEach { schema ->
            val required = schema.properties
                ?.filterValues { property -> !property.isNullable() && property.default == null }
                ?.keys
            if (!required.isNullOrEmpty()) {
                schema.required = required.toList()
            }
        }
    }

    private fun Schema<*>.isNullable(): Boolean =
        types?.contains("null") == true ||
                oneOf?.any { it.types?.contains("null") == true } == true
}
