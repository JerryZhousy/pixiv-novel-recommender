package com.shangyang.pnr.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.shangyang.pnr.data.ReportItem
import com.shangyang.pnr.data.Verdict

/**
 * 一张作品卡：与网页报告（core/_card.j2）信息层级一致——
 * 名次/标题/元信息/档位 → 标签（命中优先）→ 四个打分键 + 🔖 + 🏷。
 */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ItemCard(
    item: ReportItem,
    verdict: String?,
    queued: Boolean,
    onScore: (String) -> Unit,
    onOpen: () -> Unit,
    onReadLater: () -> Unit,
    onBlockTag: (String) -> Unit,
    /** 来源视图里显示该通道自己的名次与档位（混排第 180 名在同好榜可能排第 3） */
    inSourceView: Boolean = false,
    /** 由列表注入的横向留白（筛选栏进列表后，contentPadding 只留纵向） */
    modifier: Modifier = Modifier,
) {
    var tagDialog by remember { mutableStateOf(false) }
    if (tagDialog) {
        TagBlockDialog(
            item = item,
            onDismiss = { tagDialog = false },
            onPick = { tag ->
                tagDialog = false
                onBlockTag(tag)
            },
        )
    }

    Card(
        modifier = modifier.fillMaxWidth(),
        shape = RoundedCornerShape(12.dp),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        elevation = CardDefaults.cardElevation(defaultElevation = 1.dp),
    ) {
        Column(Modifier.padding(13.dp)) {
            val shownRank = if (inSourceView && item.sourceRank > 0) item.sourceRank else item.rank
            val shownTier = if (inSourceView && item.sourceTier.isNotBlank()) item.sourceTier
            else item.tier
            Row(verticalAlignment = Alignment.Top) {
                Text(
                    text = if (shownRank > 0) shownRank.toString() else "·",
                    style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.width(22.dp).padding(top = 2.dp),
                )
                Column(Modifier.weight(1f)) {
                    Text(
                        text = item.displayTitle,
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.SemiBold,
                        color = MaterialTheme.colorScheme.primary,
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.clickable(onClick = onOpen),
                    )
                    Spacer(Modifier.height(3.dp))
                    Text(
                        text = item.metaLine(),
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
                Spacer(Modifier.width(8.dp))
                TierBadge(shownTier)
            }

            val shownTags = remember(item.novelId) {
                val hits = item.whyTags.filter { it in item.tags }
                (hits + item.tags.filter { it !in hits }).take(6)
            }
            if (shownTags.isNotEmpty()) {
                Spacer(Modifier.height(9.dp))
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(5.dp),
                    verticalArrangement = Arrangement.spacedBy(5.dp),
                ) {
                    shownTags.forEach { tag -> TagChip(tag, item, onClick = { tagDialog = true }) }
                    if (item.tags.size > shownTags.size) {
                        Text(
                            text = "+${item.tags.size - shownTags.size}",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier
                                .clip(RoundedCornerShape(6.dp))
                                .background(MaterialTheme.colorScheme.surfaceVariant)
                                .padding(horizontal = 6.dp, vertical = 2.dp)
                                .clickable { tagDialog = true },
                        )
                    }
                }
            }

            Spacer(Modifier.height(11.dp))
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                ScoreButton("👍", "喜欢", verdict == Verdict.LIKE, Modifier.weight(1f)) {
                    onScore(Verdict.LIKE)
                }
                ScoreButton("😐", "一般", verdict == Verdict.MID, Modifier.weight(1f)) {
                    onScore(Verdict.MID)
                }
                ScoreButton("👎", "不喜欢", verdict == Verdict.DISLIKE, Modifier.weight(1f)) {
                    onScore(Verdict.DISLIKE)
                }
                ScoreButton("🚫", "不感兴趣", verdict == Verdict.NOT_INTERESTED, Modifier.weight(1f)) {
                    onScore(Verdict.NOT_INTERESTED)
                }
                ToolButton("🔖", onReadLater)
                ToolButton("🏷") { tagDialog = true }
            }

            if (verdict != null) {
                Spacer(Modifier.height(7.dp))
                Text(
                    text = "已打分 ${Verdict.emoji(verdict)} ${Verdict.label(verdict)} · " +
                        if (queued) "待回传到电脑" else "已回传",
                    style = MaterialTheme.typography.labelSmall,
                    color = if (queued) MaterialTheme.colorScheme.secondary
                    else MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
    }
}

@Composable
private fun TierBadge(tier: String) {
    if (tier.isBlank()) return
    val bg: Color
    val fg: Color
    when (tier) {
        "强推" -> {
            bg = MaterialTheme.colorScheme.primaryContainer
            fg = MaterialTheme.colorScheme.onPrimaryContainer
        }
        "可看" -> {
            bg = MaterialTheme.colorScheme.secondaryContainer
            fg = MaterialTheme.colorScheme.onSecondaryContainer
        }
        else -> {
            bg = MaterialTheme.colorScheme.surfaceVariant
            fg = MaterialTheme.colorScheme.onSurfaceVariant
        }
    }
    Text(
        text = tier,
        style = MaterialTheme.typography.labelSmall,
        color = fg,
        modifier = Modifier
            .clip(RoundedCornerShape(6.dp))
            .background(bg)
            .padding(horizontal = 7.dp, vertical = 3.dp),
    )
}

@Composable
private fun TagChip(tag: String, item: ReportItem, onClick: () -> Unit) {
    val hit = tag in item.whyTags
    val boosted = tag in item.boostTags
    Text(
        text = if (boosted) "★ $tag" else tag,
        style = MaterialTheme.typography.labelSmall,
        color = if (hit) MaterialTheme.colorScheme.onPrimaryContainer
        else MaterialTheme.colorScheme.onSurfaceVariant,
        modifier = Modifier
            .clip(RoundedCornerShape(6.dp))
            .background(
                if (hit) MaterialTheme.colorScheme.primaryContainer
                else MaterialTheme.colorScheme.surfaceVariant
            )
            .padding(horizontal = 6.dp, vertical = 2.dp)
            .clickable(onClick = onClick),
    )
}

@Composable
private fun ScoreButton(
    emoji: String,
    label: String,
    selected: Boolean,
    modifier: Modifier = Modifier,
    onClick: () -> Unit,
) {
    val bg = if (selected) MaterialTheme.colorScheme.primaryContainer
    else MaterialTheme.colorScheme.surfaceVariant
    val fg = if (selected) MaterialTheme.colorScheme.onPrimaryContainer
    else MaterialTheme.colorScheme.onSurfaceVariant
    Column(
        modifier = modifier
            .height(42.dp)
            .clip(RoundedCornerShape(10.dp))
            .background(bg)
            .clickable(onClick = onClick),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center,
    ) {
        Text(emoji, fontSize = 14.sp, lineHeight = 16.sp)
        Text(label, fontSize = 9.sp, lineHeight = 11.sp, color = fg, maxLines = 1)
    }
}

@Composable
private fun ToolButton(emoji: String, onClick: () -> Unit) {
    Column(
        modifier = Modifier
            .size(38.dp)
            .clip(RoundedCornerShape(10.dp))
            .background(MaterialTheme.colorScheme.surfaceVariant)
            .clickable(onClick = onClick),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center,
    ) {
        Text(emoji, fontSize = 14.sp)
    }
}

/** 选一个标签加入屏蔽名单（与网页报告「🏷」弹窗同一件事）。 */
@Composable
private fun TagBlockDialog(
    item: ReportItem,
    onDismiss: () -> Unit,
    onPick: (String) -> Unit,
) {
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("屏蔽标签", style = MaterialTheme.typography.titleMedium) },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState())) {
                Text(
                    "点一个标签，之后不再出现在推荐里（与网页端共用同一份屏蔽名单）。",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Spacer(Modifier.height(8.dp))
                (item.tags + item.metaTags).distinct().forEach { tag ->
                    Text(
                        text = tag,
                        style = MaterialTheme.typography.bodyMedium,
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(8.dp))
                            .clickable { onPick(tag) }
                            .padding(vertical = 9.dp, horizontal = 6.dp),
                    )
                }
            }
        },
        confirmButton = {
            TextButton(onClick = onDismiss) { Text("取消") }
        },
    )
}
