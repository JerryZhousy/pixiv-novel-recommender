package com.shangyang.pnr.ui

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

// 配色直接取自网页报告（core/report.css.j2）的 token：
// 手机上看着跟电脑上那份报告是同一个东西，来回切换不用重新适应。

private val Light = lightColorScheme(
    primary = Color(0xFF1A73E8),
    onPrimary = Color(0xFFFFFFFF),
    primaryContainer = Color(0xFFEAF1FE),
    onPrimaryContainer = Color(0xFF1A56B8),
    secondary = Color(0xFF0F7B3F),
    onSecondary = Color(0xFFFFFFFF),
    secondaryContainer = Color(0xFFE7F6EC),
    onSecondaryContainer = Color(0xFF0F7B3F),
    background = Color(0xFFF4F6F9),
    onBackground = Color(0xFF16202B),
    surface = Color(0xFFFFFFFF),
    onSurface = Color(0xFF16202B),
    surfaceVariant = Color(0xFFEFF2F7),
    onSurfaceVariant = Color(0xFF5B6673),
    outline = Color(0xFFE4E8EF),
    outlineVariant = Color(0xFFEEF1F6),
    error = Color(0xFFB0322A),
    errorContainer = Color(0xFFFDECEB),
    onErrorContainer = Color(0xFFB0322A),
)

private val Dark = darkColorScheme(
    primary = Color(0xFF7AAEFF),
    onPrimary = Color(0xFF0B1220),
    primaryContainer = Color(0xFF1E2A3D),
    onPrimaryContainer = Color(0xFFA8C8FF),
    secondary = Color(0xFF5FCF8A),
    onSecondary = Color(0xFF0B1A12),
    secondaryContainer = Color(0xFF16281F),
    onSecondaryContainer = Color(0xFF5FCF8A),
    background = Color(0xFF12161C),
    onBackground = Color(0xFFE6EBF2),
    surface = Color(0xFF1A1F27),
    onSurface = Color(0xFFE6EBF2),
    surfaceVariant = Color(0xFF232A34),
    onSurfaceVariant = Color(0xFFA7B2C0),
    outline = Color(0xFF2B323C),
    outlineVariant = Color(0xFF242B34),
    error = Color(0xFFF08A80),
    errorContainer = Color(0xFF2E1A18),
    onErrorContainer = Color(0xFFF08A80),
)

@Composable
fun PnrTheme(dark: Boolean = isSystemInDarkTheme(), content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = if (dark) Dark else Light,
        content = content,
    )
}
