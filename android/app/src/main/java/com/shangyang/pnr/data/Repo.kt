package com.shangyang.pnr.data

import android.content.ActivityNotFoundException
import android.content.Context
import android.content.Intent
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.net.Uri
import androidx.core.content.FileProvider
import com.shangyang.pnr.BuildConfig
import com.shangyang.pnr.net.HttpException
import com.shangyang.pnr.net.SyncClient
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.net.ConnectException
import java.net.SocketTimeoutException
import java.net.UnknownHostException
import java.security.MessageDigest
import java.util.Locale
import java.util.UUID

/** 界面读的全部状态。UI 只订阅这一个对象，不做二次派生。 */
data class UiState(
    val ready: Boolean = false,
    val snapshot: Snapshot? = null,
    val verdicts: Map<Long, String> = emptyMap(),
    val queue: List<PendingOp> = emptyList(),
    val blocked: Set<String> = emptySet(),
    val online: Boolean = false,
    val syncing: Boolean = false,
    val lastSyncAt: Long = 0L,
    val lastError: String? = null,
    val settings: Settings = Settings(),
    val host: String = "",
    /** 一次性提示（Snackbar 消费后清空） */
    val notice: String? = null,
) {
    val pending: Int get() = queue.size
}

/** 电脑上那份 APK 的元数据（server.py 的 GET /api/app/version）。 */
data class UpdateInfo(
    val versionCode: Int,
    val versionName: String,
    val size: Long,
    val sha256: String,
    val builtAt: String,
)

/**
 * 检查更新的结论：一句给用户看的话，外加"要不要显示下载按钮"。
 *
 * 判断依据是 versionCode 而不是 versionName 字符串——名字只给人看，
 * 版本高低以整数为准（和系统的覆盖安装规则一致）。
 */
data class UpdateCheck(val message: String, val info: UpdateInfo? = null) {
    val newer: Boolean get() = info != null && info.versionCode > BuildConfig.VERSION_CODE
}

/**
 * 全部业务逻辑的唯一入口：打分/点击/🔖/屏蔽标签都先落本地队列，
 * 联网时才推给电脑。
 *
 * 关键约定（离线优先的核心）：
 *  1. **写本地先于写远端**：任何操作先写队列和本地标记，界面立刻响应；
 *     同步失败不影响用户继续用。
 *  2. **快照整体替换**：拉到新快照就整份换掉，不做增量合并。
 *  3. **本地标记以服务器为准回收**：服务器不再下发某部作品 = 那边已经标注过
 *     （网页上打了分/已收藏/老化转负），本地的"已打分"标记随之清掉。
 */
object Repo {

    private const val BATCH = 50
    private const val MIN_INTERVAL_MS = 45_000L

    private var store: Store? = null
    private var appContext: Context? = null
    private val client = SyncClient()
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val mutex = Mutex()

    private val _state = MutableStateFlow(UiState())
    val state: StateFlow<UiState> = _state.asStateFlow()

    private var verdicts: MutableMap<Long, String> = mutableMapOf()
    private var queue: MutableList<PendingOp> = mutableListOf()
    private var blocked: MutableSet<String> = mutableSetOf()

    fun init(ctx: Context) {
        if (store != null) return
        synchronized(this) {
            if (store != null) return
            val s = Store(ctx.applicationContext)
            appContext = ctx.applicationContext
            store = s
            verdicts = s.loadVerdicts()
            queue = s.loadQueue()
            blocked = s.loadBlocked()
            val snap = s.loadSnapshot()
            _state.value = UiState(
                ready = true,
                snapshot = snap,
                verdicts = verdicts.toMap(),
                queue = queue.toList(),
                blocked = blocked.toSet(),
                settings = s.loadSettings(),
                lastSyncAt = snap?.fetchedAt ?: 0L,
            )
        }
    }

    // ---------- 用户动作（离线也照做，只是进队列） ----------

    fun score(item: ReportItem, verdict: String) {
        enqueue(
            PendingOp(
                id = UUID.randomUUID().toString(),
                kind = OpKind.FEEDBACK,
                ts = System.currentTimeMillis(),
                novelId = item.novelId,
                verdict = verdict,
                note = item.displayTitle,
            )
        )
        synchronized(this) {
            verdicts[item.novelId] = verdict
            store?.saveVerdicts(verdicts)
        }
        publish()
    }

    /** 撤销最近一次**还没回传**的打分。已回传的不能撤（服务端没有 6 秒窗口了）。 */
    fun undoLast(): PendingOp? {
        val op = synchronized(this) {
            val idx = queue.indexOfLast { it.kind == OpKind.FEEDBACK }
            if (idx < 0) return null
            val removed = queue.removeAt(idx)
            verdicts.remove(removed.novelId)
            store?.saveQueue(queue)
            store?.saveVerdicts(verdicts)
            removed
        }
        publish()
        return op
    }

    fun readLater(item: ReportItem) {
        enqueue(
            PendingOp(
                id = UUID.randomUUID().toString(),
                kind = OpKind.READ_LATER,
                ts = System.currentTimeMillis(),
                novelId = item.novelId,
                note = item.displayTitle,
            )
        )
    }

    /** 点开作品去读：回传后电脑端会按**点击时刻**开始算老化窗口。 */
    fun clicked(item: ReportItem) {
        enqueue(
            PendingOp(
                id = UUID.randomUUID().toString(),
                kind = OpKind.CLICK,
                ts = System.currentTimeMillis(),
                novelId = item.novelId,
                note = item.displayTitle,
            )
        )
    }

    fun blockTag(tag: String) {
        if (tag.isBlank()) return
        synchronized(this) {
            blocked.add(tag)
            store?.saveBlocked(blocked)
        }
        enqueue(
            PendingOp(
                id = UUID.randomUUID().toString(),
                kind = OpKind.TAG_BLOCK,
                ts = System.currentTimeMillis(),
                add = listOf(tag),
                note = tag,
            )
        )
    }

    private fun enqueue(op: PendingOp) {
        synchronized(this) {
            queue.add(op)
            store?.saveQueue(queue)
        }
        publish()
        syncAsync()
    }

    // ---------- 同步 ----------

    fun syncAsync(force: Boolean = false) {
        scope.launch { runCatching { syncNow(force) } }
    }

    /**
     * 推队列 + 拉快照。返回是否成功连上电脑。
     *
     * 顺序不能反：先推后拉，才能保证拉回来的快照里不含"刚打完还没回传"的作品
     * （服务端会把这些作品过滤掉，本地标记也就顺势回收）。
     */
    suspend fun syncNow(force: Boolean = false): Boolean = mutex.withLock {
        val s = _state.value
        if (!s.ready) return false
        val settings = s.settings
        if (!force && !settings.autoSync) return false
        if (!force && System.currentTimeMillis() - s.lastSyncAt < MIN_INTERVAL_MS) return s.online
        if (settings.hostList().isEmpty()) {
            _state.update {
                it.copy(online = false, lastError = "还没填电脑地址：设置里填局域网 IP（如 192.168.178.10）")
            }
            return false
        }
        if (settings.wifiOnly && !onWifi()) {
            _state.update { it.copy(online = false, lastError = "设置了「仅 Wi-Fi 同步」，当前不是 Wi-Fi") }
            return false
        }

        _state.update { it.copy(syncing = true, lastError = null) }
        var ok = false
        try {
            val host = probe(settings)
                ?: throw IOException("找不到电脑：检查 IP/端口、电脑是否开机、是否同一个 Wi-Fi")
            val pushed = pushQueue(host, settings.password)
            val payload = client.snapshot(host, settings.password)
            val fetchedAt = System.currentTimeMillis()
            val snap = Snapshot.from(payload, fetchedAt)
            synchronized(this) {
                store?.saveSnapshot(payload, fetchedAt)
                // 服务器不再下发的作品＝那边已经标注过，本地的"已打分"标记可以回收。
                // 来源视图专用卡也要算进来：只在同好榜里出现的作品同样能打分，
                // 漏掉它会让刚打的分在下次同步时凭空消失（看起来像"没记住"）
                val alive = (snap.items + snap.sourceItems).map { it.novelId }.toSet()
                verdicts.keys.retainAll { it in alive }
                store?.saveVerdicts(verdicts)
                // 服务器已收录的屏蔽标签不必再在本地记一遍
                blocked.removeAll(snap.blockedTags.toSet())
                store?.saveBlocked(blocked)
            }
            _state.update {
                it.copy(
                    snapshot = snap, online = true, host = host,
                    lastSyncAt = fetchedAt, lastError = null,
                )
            }
            publish()
            if (pushed > 0) _state.update { it.copy(notice = "已回传 $pushed 条离线操作") }
            ok = true
        } catch (e: Exception) {
            _state.update { it.copy(online = false, lastError = friendly(e)) }
        } finally {
            _state.update { it.copy(syncing = false) }
        }
        ok
    }

    /** 把队列按批推上去；网络异常直接抛出（整批保留，下次重试）。返回成功条数。 */
    private fun pushQueue(host: String, password: String): Int {
        val pending = synchronized(this) { queue.toList() }
        if (pending.isEmpty()) return 0
        var applied = 0
        val remaining = mutableListOf<PendingOp>()
        for (chunk in pending.chunked(BATCH)) {
            val resp = client.push(host, password, chunk)
            val results = resp.optJSONArray("results")
            val handled = mutableSetOf<String>()
            if (results != null) {
                for (i in 0 until results.length()) {
                    val r = results.optJSONObject(i) ?: continue
                    val id = r.optString("id", "")
                    val oneOk = r.optBoolean("ok", false)
                    // permanent=True 表示重试一万次也一样（比如没配置 pixiv 登录），
                    // 留在队列里只会无限重试，直接丢掉并在提示里说明
                    val permanent = r.optBoolean("permanent", false)
                    if (oneOk || permanent) {
                        handled.add(id)
                        if (oneOk) applied++
                    }
                }
            }
            chunk.filter { it.id !in handled }.forEach { remaining.add(it) }
        }
        synchronized(this) {
            queue = remaining.toMutableList()
            store?.saveQueue(queue)
        }
        return applied
    }

    private fun probe(settings: Settings): String? {
        for (host in settings.hostList()) {
            if (client.ping(host) != null) return host
        }
        return null
    }

    private fun onWifi(): Boolean {
        val ctx = appContext ?: return true
        val cm = ctx.getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager
            ?: return true
        val net = cm.activeNetwork ?: return false
        val caps = cm.getNetworkCapabilities(net) ?: return false
        return caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) ||
            caps.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET)
    }

    private fun friendly(e: Throwable): String = when (e) {
        is HttpException -> when (e.code) {
            403 -> "密码不对（填网页登录用的那个密码）"
            // 服务端的错误 JSON 里有具体原因（例如「还没有报告快照，请先运行
            // python recommend.py」），比只报 HTTP 状态码有用得多
            else -> serverMessage(e) ?: "服务器返回 HTTP ${e.code}"
        }
        is SocketTimeoutException -> "连接超时：电脑可能关机/休眠，或不在同一 Wi-Fi"
        is ConnectException -> "连不上：检查 IP 和端口，或电脑防火墙没放行"
        is UnknownHostException -> "地址解析失败：这里要填局域网 IP，不是网址"
        else -> e.message ?: e.javaClass.simpleName
    }

    private fun serverMessage(e: HttpException): String? = try {
        JSONObject(e.body).optString("error", "").ifBlank { null }
    } catch (ignored: Exception) {
        null
    }

    // ---------- 设置 ----------

    fun saveSettings(s: Settings) {
        synchronized(this) {
            store?.saveSettings(s)
        }
        _state.update { it.copy(settings = s, lastError = null) }
        syncAsync(force = true)
    }

    suspend fun testConnection(s: Settings): String = withContext(Dispatchers.IO) {
        if (s.hostList().isEmpty()) return@withContext "先填一个地址，例如 192.168.178.10"
        val host = probe(s)
            ?: return@withContext "连不上 ${s.hostList().joinToString(" / ")}：确认电脑开着、在同一个 Wi-Fi"
        try {
            client.snapshot(host, s.password)
            "已连接 $host，密码正确"
        } catch (e: HttpException) {
            if (e.code == 403) "地址通了，但密码不对" else "地址通了，服务器返回 HTTP ${e.code}"
        } catch (e: Exception) {
            "地址通了，但读取失败：${e.message ?: e.javaClass.simpleName}"
        }
    }

    fun clearCache() {
        synchronized(this) {
            store?.clearCache()
            verdicts = mutableMapOf()
            queue = mutableListOf()
            blocked = mutableSetOf()
        }
        _state.update {
            it.copy(snapshot = null, verdicts = emptyMap(), queue = emptyList(),
                blocked = emptySet(), lastError = null, notice = "本地缓存已清空")
        }
    }

    fun consumeNotice() {
        _state.update { it.copy(notice = null) }
    }

    fun dismissError() {
        _state.update { it.copy(lastError = null) }
    }

    // ---------- 应用内更新（免重装 APK） ----------

    /** 当前装的版本，设置页直接显示。 */
    val appVersion: String get() = "${BuildConfig.VERSION_NAME} (${BuildConfig.VERSION_CODE})"

    /**
     * 问电脑上那份 APK 是哪个版本。
     *
     * 电脑侧由 `./gradlew exportApk` 生成 data/app/latest.json；没导出过就是 404，
     * 服务端的错误文案（「请先运行 ./gradlew exportApk」）会原样带上来。
     */
    suspend fun checkUpdate(s: Settings = _state.value.settings): UpdateCheck =
        withContext(Dispatchers.IO) {
            if (s.hostList().isEmpty()) return@withContext UpdateCheck("先填电脑地址")
            val host = probe(s)
                ?: return@withContext UpdateCheck(
                    "找不到电脑：检查 IP/端口、电脑是否开机、是否同一个 Wi-Fi")
            try {
                val o = client.appInfo(host, s.password)
                val info = UpdateInfo(
                    versionCode = o.optInt("version_code"),
                    versionName = o.optString("version_name"),
                    size = o.optLong("size"),
                    sha256 = o.optString("sha256"),
                    builtAt = o.optString("built_at"),
                )
                val cur = BuildConfig.VERSION_CODE
                val msg = when {
                    info.versionCode > cur ->
                        "发现新版本 ${info.versionName}（${sizeText(info.size)}）"
                    info.versionCode == cur -> "已是最新版本 ${BuildConfig.VERSION_NAME}"
                    else -> "手机上的 ${BuildConfig.VERSION_NAME} 比电脑上的新"
                }
                UpdateCheck(msg, info)
            } catch (e: Exception) {
                UpdateCheck(friendly(e))
            }
        }

    /**
     * 下载 APK 并交给系统安装器。返回给界面显示的一句话。
     *
     * 校验 sha256：走 Wi-Fi 传十几 MB，传坏了直接装会报「解析包出错」，
     * 不如在装上之前就拦下来。
     */
    suspend fun downloadAndInstall(info: UpdateInfo): String = withContext(Dispatchers.IO) {
        val s = _state.value.settings
        val ctx = appContext ?: return@withContext "应用还没初始化"
        if (s.hostList().isEmpty()) return@withContext "先填电脑地址"
        val host = probe(s)
            ?: return@withContext "找不到电脑：检查 IP/端口、电脑是否开机"
        try {
            val dir = File(ctx.cacheDir, "apk")
            // 缓存目录不该堆历史包：每次下载前清空（重试同一版本也走这条路）
            dir.listFiles()?.forEach { it.delete() }
            val file = File(dir, "pnr-${info.versionName}.apk")
            client.downloadApk(host, s.password, file)
            if (info.sha256.isNotBlank() &&
                !sha256(file).equals(info.sha256, ignoreCase = true)) {
                file.delete()
                return@withContext "下载的 APK 校验不通过（可能传输出错），请重试"
            }
            installApk(file) ?: "已下载 ${sizeText(file.length())}，正在打开安装器"
        } catch (e: Exception) {
            friendly(e)
        }
    }

    /** 打开系统安装器。返回 null 表示已经拉起，否则是要显示的错误。 */
    private fun installApk(file: File): String? {
        val ctx = appContext ?: return "应用还没初始化"
        // Android 8+ 装非商店来源的 APK 必须由用户显式授权，App 只能把开关页推过去
        if (!ctx.packageManager.canRequestPackageInstalls()) {
            runCatching {
                ctx.startActivity(
                    Intent(android.provider.Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES,
                        Uri.parse("package:${ctx.packageName}"))
                        .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
            }
            return "请先允许「安装未知应用」，回来再点一次「下载并安装」"
        }
        val uri = try {
            FileProvider.getUriForFile(ctx, "${ctx.packageName}.fileprovider", file)
        } catch (e: IllegalArgumentException) {
            return "安装包不在可共享的目录里（检查 res/xml/file_paths.xml）"
        }
        val intent = Intent(Intent.ACTION_VIEW).apply {
            setDataAndType(uri, "application/vnd.android.package-archive")
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        return try {
            ctx.startActivity(intent)
            null
        } catch (e: ActivityNotFoundException) {
            "系统里没有能安装 APK 的应用"
        }
    }

    private fun sha256(file: File): String {
        val md = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buf = ByteArray(64 * 1024)
            while (true) {
                val n = input.read(buf)
                if (n <= 0) break
                md.update(buf, 0, n)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }

    /** 人类可读的包大小。用 Locale.US 格式化：系统语言是德语时 "%.1f" 会写成 "9,6 MB"。 */
    private fun sizeText(bytes: Long): String =
        if (bytes >= 1 shl 20) String.format(Locale.US, "%.1f MB", bytes / 1048576.0)
        else "${(bytes + 1023) / 1024} KB"

    private fun publish() {
        _state.update {
            it.copy(verdicts = verdicts.toMap(), queue = queue.toList(), blocked = blocked.toSet())
        }
    }
}
