package com.shangyang.pnr.ui

import android.content.ActivityNotFoundException
import android.content.Intent
import android.net.Uri
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.KeyboardArrowUp
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Search
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SmallFloatingActionButton
import androidx.compose.material3.SnackbarDuration
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.SnackbarResult
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.material3.Button
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.shangyang.pnr.data.OpKind
import com.shangyang.pnr.data.ReportItem
import com.shangyang.pnr.data.Repo
import com.shangyang.pnr.data.Snapshot
import com.shangyang.pnr.data.SourceFacet
import com.shangyang.pnr.data.UiState
import com.shangyang.pnr.data.Verdict
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * 主界面：一个列表 + 一条状态带。
 *
 * 离线优先体现在两处：
 *  - 打分/🔖/🏷 都是本地先落（立刻有反馈），有没有网都能用；
 *  - 顶部状态带永远显示"现在是不是连着电脑、攒了几条没回传"，
 *    用户不需要猜数据到底存哪儿了。
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun AppRoot() {
    val state by Repo.state.collectAsState()
    val snackbar = remember { SnackbarHostState() }
    val scope = rememberCoroutineScope()
    val context = LocalContext.current

    var showSettings by remember { mutableStateOf(false) }
    var query by remember { mutableStateOf("") }
    var tierFilter by remember { mutableStateOf("全部") }
    var tagFilter by remember { mutableStateOf<Set<String>>(emptySet()) }
    var showScored by remember { mutableStateOf(false) }
    // 来源视图：null = 混排；非 null = 只看该来源自己的榜单（按通道名次排）
    var sourceFilter by remember { mutableStateOf<String?>(null) }

    // 回顶按钮：滑过表头才出现（列表本来就不长时它不该一直挡着卡片）
    val listState = rememberLazyListState()
    val showBackToTop by remember {
        derivedStateOf { listState.firstVisibleItemIndex >= 2 }
    }

    // 冷启动先试一次（不强制：45 秒内刚同步过就跳过）
    LaunchedEffect(Unit) { Repo.syncAsync() }

    // 电脑上线就自动补传：离线且还有待回传时，每分钟静默试一次
    LaunchedEffect(state.online, state.queue.size) {
        while (!state.online && state.queue.isNotEmpty()) {
            delay(60_000)
            Repo.syncAsync(force = true)
        }
    }

    // 一次性提示（回传完成 / 清空缓存）
    LaunchedEffect(state.notice) {
        val msg = state.notice ?: return@LaunchedEffect
        Repo.consumeNotice()
        snackbar.showSnackbar(msg)
    }

    if (showSettings) {
        SettingsScreen(
            initial = state.settings,
            onClose = { showSettings = false },
            onSave = {
                Repo.saveSettings(it)
                showSettings = false
            },
            onClearCache = { Repo.clearCache() },
        )
        return
    }

    fun submitScore(item: ReportItem, verdict: String) {
        Repo.score(item, verdict)
        scope.launch {
            val result = snackbar.showSnackbar(
                message = "已记录 ${Verdict.emoji(verdict)}「${item.displayTitle.take(16)}」",
                actionLabel = "撤销",
                duration = SnackbarDuration.Short,
            )
            if (result == SnackbarResult.ActionPerformed) Repo.undoLast()
        }
    }

    fun openNovel(item: ReportItem) {
        // 点开＝"去读了"，回传后电脑端从这一刻开始算老化窗口
        Repo.clicked(item)
        val app = Intent(Intent.ACTION_VIEW, Uri.parse("pixiv://novels/${item.openNovelId}"))
            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        try {
            context.startActivity(app)
        } catch (e: ActivityNotFoundException) {
            val web = Intent(Intent.ACTION_VIEW, Uri.parse(item.openUrl))
                .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            try {
                context.startActivity(web)
            } catch (e2: ActivityNotFoundException) {
                scope.launch { snackbar.showSnackbar("没找到能打开 pixiv 的应用") }
            }
        }
    }

    fun blockTag(tag: String) {
        Repo.blockTag(tag)
        scope.launch {
            snackbar.showSnackbar("已屏蔽「$tag」：本机立即隐藏，回传后电脑端也不再推荐")
        }
    }

    Scaffold(
        snackbarHost = { SnackbarHost(snackbar) },
        containerColor = MaterialTheme.colorScheme.background,
        topBar = {
            TopAppBar(
                title = {
                    Column {
                        Text("小说推荐", style = MaterialTheme.typography.titleMedium)
                        Text(
                            text = subtitle(state),
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                },
                actions = {
                    if (state.syncing) {
                        CircularProgressIndicator(
                            modifier = Modifier.width(20.dp).padding(end = 2.dp),
                            strokeWidth = 2.dp,
                        )
                        Spacer(Modifier.width(12.dp))
                    } else {
                        IconButton(onClick = { Repo.syncAsync(force = true) }) {
                            Icon(Icons.Filled.Refresh, contentDescription = "立即同步")
                        }
                    }
                    IconButton(onClick = { showSettings = true }) {
                        Icon(Icons.Filled.Settings, contentDescription = "设置")
                    }
                },
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = MaterialTheme.colorScheme.surface,
                ),
            )
        },
        bottomBar = {
            if (state.pending > 0) {
                PendingBar(state) { Repo.syncAsync(force = true) }
            }
        },
        floatingActionButton = {
            if (showBackToTop) {
                SmallFloatingActionButton(
                    onClick = { scope.launch { listState.animateScrollToItem(0) } },
                    containerColor = MaterialTheme.colorScheme.secondaryContainer,
                    contentColor = MaterialTheme.colorScheme.onSecondaryContainer,
                ) {
                    Icon(Icons.Filled.KeyboardArrowUp, contentDescription = "回到顶部")
                }
            }
        },
    ) { padding ->
        Column(
            Modifier
                .padding(padding)
                .fillMaxSize()
        ) {
            StatusStrip(state)
            val snapshot = state.snapshot
            if (snapshot == null) {
                EmptyHint(state) { showSettings = true }
            } else {
                // remember/mutableStateOf 委托出来的属性不能智能转换，先取个局部值
                val activeSource = sourceFilter
                // 切换来源视图时回到顶部：从「混排第 50 位」直接切进 50 部的通道榜单，
                // 位置会落在列表末尾，看起来像"这条通道没东西"
                LaunchedEffect(activeSource) {
                    if (listState.firstVisibleItemIndex > 0) listState.scrollToItem(0)
                }
                val visible = remember(
                    snapshot.revision, state.verdicts, state.blocked,
                    query, tierFilter, tagFilter, showScored, activeSource,
                ) {
                    filterItems(snapshot, state, query, tierFilter, tagFilter,
                                showScored, activeSource)
                }
                // 筛选栏放进列表里当表头：往下翻时跟着滚走，把屏幕让给作品卡。
                // 横向留白因此从 contentPadding 挪到各 item 上——筛选栏自己内部已有
                // 12dp，只有卡片和文字需要缩进。
                LazyColumn(
                    modifier = Modifier.weight(1f),
                    state = listState,
                    contentPadding = PaddingValues(top = 4.dp, bottom = 16.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    item(key = "filters") {
                        FilterBar(
                            query = query,
                            onQuery = { query = it },
                            tier = tierFilter,
                            onTier = { tierFilter = it },
                            state = state,
                            tags = tagFilter,
                            onTags = { tagFilter = it },
                            showScored = showScored,
                            onToggleScored = { showScored = !showScored },
                            sources = snapshot.sourceFacets,
                            source = activeSource,
                            onSource = { sourceFilter = it },
                            // 标签 chip 跟着当前视图走：切到「同好收藏」榜单时，
                            // 推荐流的标签不该混进这批 chip 的计数
                            facetItems = if (activeSource == null) snapshot.items
                            else snapshot.sourceBoard(activeSource),
                        )
                    }
                    if (activeSource != null) {
                        item(key = "source-bar") {
                            SourceBoardBar(
                                facet = snapshot.sourceFacets
                                    .firstOrNull { it.source == activeSource },
                                source = activeSource,
                                shown = visible.size,
                                onBack = { sourceFilter = null },
                            )
                        }
                    }
                    item(key = "summary") {
                        Text(
                            text = summary(visible.size, snapshot),
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.padding(horizontal = 12.dp, vertical = 2.dp),
                        )
                    }
                    if (visible.isEmpty()) {
                        item(key = "empty") {
                            Column(
                                Modifier
                                    .fillMaxWidth()
                                    .padding(horizontal = 24.dp, vertical = 48.dp),
                                horizontalAlignment = Alignment.CenterHorizontally,
                            ) {
                                Text(
                                    if (snapshot.items.isEmpty()) "这次的报告里没有待处理作品"
                                    else "没有符合筛选条件的作品",
                                    style = MaterialTheme.typography.bodyMedium,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                            }
                        }
                    } else {
                        items(visible, key = { it.novelId }) { item ->
                            ItemCard(
                                item = item,
                                verdict = state.verdicts[item.novelId],
                                queued = state.queue.any {
                                    it.kind == OpKind.FEEDBACK && it.novelId == item.novelId
                                },
                                onScore = { submitScore(item, it) },
                                onOpen = { openNovel(item) },
                                onReadLater = {
                                    Repo.readLater(item)
                                    scope.launch { snackbar.showSnackbar("🔖 已排队：联网后加入 pixiv 标记") }
                                },
                                onBlockTag = { blockTag(it) },
                                inSourceView = activeSource != null,
                                modifier = Modifier.padding(horizontal = 12.dp),
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun subtitle(state: UiState): String {
    val snap = state.snapshot ?: return "离线可用 · 等待首次同步"
    // 只数混排里的：来源视图专用卡不算"待看"，否则数字会随视图漂移
    val left = snap.items.count { it.novelId !in state.verdicts }
    return "还剩 $left 部待看 · 缓存于 ${snap.generatedAt.ifBlank { "—" }}"
}

@Composable
private fun StatusStrip(state: UiState) {
    val container = when {
        state.syncing -> MaterialTheme.colorScheme.surfaceVariant
        state.online -> MaterialTheme.colorScheme.secondaryContainer
        else -> MaterialTheme.colorScheme.errorContainer
    }
    val content = when {
        state.syncing -> MaterialTheme.colorScheme.onSurfaceVariant
        state.online -> MaterialTheme.colorScheme.onSecondaryContainer
        else -> MaterialTheme.colorScheme.onErrorContainer
    }
    val line = when {
        state.syncing -> "正在和电脑同步…"
        state.online -> "已连接 · 上次同步 ${fmtTime(state.lastSyncAt)}"
        state.snapshot == null -> "未连接 · 还没有本地数据"
        else -> "离线模式 · 正在用本地缓存，打分先存在手机上"
    }
    Column(
        Modifier
            .fillMaxWidth()
            .background(container)
            .padding(horizontal = 14.dp, vertical = 7.dp)
    ) {
        Text(line, style = MaterialTheme.typography.labelMedium, color = content)
        val err = state.lastError
        if (err != null && !state.online) {
            Text(
                err,
                style = MaterialTheme.typography.labelSmall,
                color = content.copy(alpha = 0.9f),
            )
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun FilterBar(
    query: String,
    onQuery: (String) -> Unit,
    tier: String,
    onTier: (String) -> Unit,
    state: UiState,
    tags: Set<String>,
    onTags: (Set<String>) -> Unit,
    showScored: Boolean,
    onToggleScored: () -> Unit,
    sources: List<SourceFacet>,
    source: String?,
    onSource: (String?) -> Unit,
    facetItems: List<ReportItem>,
) {
    Column(Modifier.fillMaxWidth()) {
        OutlinedTextField(
            value = query,
            onValueChange = onQuery,
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 12.dp, vertical = 6.dp),
            placeholder = {
                Text("筛选标题 / 作者 / 标签", style = MaterialTheme.typography.bodySmall)
            },
            leadingIcon = { Icon(Icons.Filled.Search, contentDescription = null) },
            singleLine = true,
            shape = RoundedCornerShape(12.dp),
        )
        LazyRow(
            contentPadding = PaddingValues(horizontal = 12.dp),
            horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            items(listOf("全部", "强推", "可看", "略过")) { t ->
                FilterChip(
                    selected = tier == t,
                    onClick = { onTier(t) },
                    label = { Text(t) },
                )
            }
            item {
                FilterChip(
                    selected = showScored,
                    onClick = onToggleScored,
                    label = { Text("显示已打分(${state.verdicts.size})") },
                )
            }
        }
        // 来源 chip：混排 200 部里"同好收藏今天给了哪几部"靠肉眼找徽标基本找不到，
        // 一键切到该通道自己的榜单。数字是该来源榜单的条数（不是混排里的条数）。
        if (sources.isNotEmpty()) {
            LazyRow(
                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 2.dp),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                item {
                    Text(
                        "来源",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                items(sources, key = { it.source }) { f ->
                    FilterChip(
                        selected = source == f.source,
                        // 再点一次取消选中，回到混排（与网页 chip 的行为一致）
                        onClick = { onSource(if (source == f.source) null else f.source) },
                        label = { Text("${f.badge} ${f.n}") },
                    )
                }
            }
        }
        val facets = remember(state.snapshot?.revision, source) {
            topTags(facetItems)
        }
        if (facets.isNotEmpty()) {
            LazyRow(
                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                items(facets) { pair ->
                    val tag = pair.first
                    FilterChip(
                        selected = tag in tags,
                        onClick = { onTags(if (tag in tags) tags - tag else tags + tag) },
                        label = { Text("${pair.first} ${pair.second}") },
                    )
                }
            }
        }
    }
}

@Composable
private fun EmptyHint(state: UiState, onOpenSettings: () -> Unit) {
    Column(
        Modifier
            .fillMaxSize()
            .padding(28.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center,
    ) {
        Text("📚", fontSize = 42.sp)
        Spacer(Modifier.height(12.dp))
        Text("还没有可用的推荐数据", style = MaterialTheme.typography.titleMedium)
        Spacer(Modifier.height(8.dp))
        Text(
            "第一次用要先连上电脑拉一次报告：电脑上运行 python server.py，" +
                "手机和电脑连同一个 Wi-Fi，在设置里填电脑的局域网 IP 和登录密码。" +
                "拉过一次之后，电脑关机也能照常刷列表、打分，联网时自动回传。",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        Spacer(Modifier.height(18.dp))
        Button(onClick = onOpenSettings) { Text("去设置") }
        val err = state.lastError
        if (err != null) {
            Spacer(Modifier.height(14.dp))
            Text(
                err,
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.error,
            )
        }
    }
}

@Composable
private fun PendingBar(state: UiState, onSync: () -> Unit) {
    Surface(tonalElevation = 3.dp, color = MaterialTheme.colorScheme.surface) {
        Row(
            Modifier
                .fillMaxWidth()
                .navigationBarsPadding()
                .padding(horizontal = 16.dp, vertical = 6.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                "${state.pending} 条待回传",
                style = MaterialTheme.typography.labelMedium,
            )
            Spacer(Modifier.weight(1f))
            TextButton(onClick = onSync, enabled = !state.syncing) {
                Text(if (state.syncing) "同步中…" else "立即回传")
            }
        }
    }
}

private fun filterItems(
    snapshot: Snapshot,
    state: UiState,
    query: String,
    tier: String,
    tags: Set<String>,
    showScored: Boolean,
    source: String?,
): List<ReportItem> {
    val q = query.trim()
    // 来源视图：只留该来源榜单里的卡（source_rank > 0），按**该通道**的名次排。
    // 不能用"徽标等于该来源"来筛：混排里推荐流有 141 部，它的榜单只有 50 部，
    // 按徽标筛会多出一倍，和 chip 上的数字对不上。
    val base = if (source == null) snapshot.items else snapshot.sourceBoard(source)
    return base.filter { item ->
        if (item.tags.any { it in state.blocked }) return@filter false
        if (!showScored && item.novelId in state.verdicts) return@filter false
        // 档位跟着视图走：来源视图里用的是本通道重算的档位
        val itemTier = if (source != null) item.sourceTier.ifBlank { item.tier } else item.tier
        if (tier != "全部" && itemTier != tier) return@filter false
        if (tags.isNotEmpty() && item.tags.none { it in tags }) return@filter false
        if (q.isNotEmpty() &&
            !item.title.contains(q, ignoreCase = true) &&
            !item.author.contains(q, ignoreCase = true) &&
            item.tags.none { it.contains(q, ignoreCase = true) }
        ) {
            return@filter false
        }
        true
    }
}

/** 来源视图的标题条：说明"现在看的是哪条通道"，并给一个明显的出口。 */
@Composable
private fun SourceBoardBar(facet: SourceFacet?, source: String, shown: Int, onBack: () -> Unit) {
    val badge = facet?.badge ?: source
    val total = facet?.n ?: shown
    Surface(color = MaterialTheme.colorScheme.secondaryContainer) {
        Row(
            Modifier
                .fillMaxWidth()
                .padding(start = 14.dp, end = 4.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column(Modifier.weight(1f).padding(vertical = 6.dp)) {
                Text(
                    "「$badge」通道自己的榜单",
                    style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.onSecondaryContainer,
                )
                Text(
                    "$shown / $total 部 · 名次与档位按本通道重算",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSecondaryContainer.copy(alpha = 0.8f),
                )
            }
            TextButton(onClick = onBack) { Text("返回混排") }
        }
    }
}

private fun topTags(items: List<ReportItem>): List<Pair<String, Int>> {
    val counts = HashMap<String, Int>()
    items.forEach { item -> item.tags.forEach { t -> counts[t] = (counts[t] ?: 0) + 1 } }
    return counts.entries
        .filter { it.value >= 2 }
        .sortedByDescending { it.value }
        .take(20)
        .map { it.key to it.value }
}

private fun summary(shown: Int, snap: Snapshot): String {
    val parts = mutableListOf("$shown / ${snap.items.size} 部")
    snap.auc?.let { parts.add(String.format(Locale.US, "模型 AUC %.3f", it)) }
    if (snap.totalScored > 0) parts.add("本次新评分 ${snap.totalScored}")
    return parts.joinToString(" · ")
}

private fun fmtTime(ts: Long): String {
    if (ts <= 0) return "—"
    return SimpleDateFormat("MM-dd HH:mm", Locale.getDefault()).format(Date(ts))
}
