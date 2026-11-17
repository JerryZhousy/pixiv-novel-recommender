package com.shangyang.pnr.data

import org.json.JSONArray
import org.json.JSONObject
import java.util.Locale

/**
 * 一条待处理作品。字段与电脑端 core/report_json.py 的输出一一对应（snake_case）。
 *
 * 全部字段都是值类型：快照整体替换，不做增量合并，所以不需要 id 相等判断以外的东西。
 */
data class ReportItem(
    val novelId: Long,
    val title: String,
    val openTitle: String,
    val author: String,
    val url: String,
    val openUrl: String,
    val openNovelId: Long,
    val tags: List<String>,
    val metaTags: List<String>,
    val whyTags: List<String>,
    val boostTags: List<String>,
    val score: Double,
    val scorePct: Int,
    val tier: String,
    val rank: Int,
    val source: String,
    val sourceBadge: String,
    /** 该来源**自己榜单**里的名次（0 = 不在这个来源的 top N 里）；混排名次是 rank */
    val sourceRank: Int,
    /** 按该来源分数分布重算的档位：混排第 180 名在同好通道里可能是第 3 */
    val sourceTier: String,
    /** 只在点来源 chip 时出现（它没挤进混排 top N） */
    val sourceOnly: Boolean,
    val textLength: Int,
    val bookmarks: Int,
    val views: Int,
    val isSeries: Boolean,
    val seriesTitle: String,
    val chapterCount: Int,
    val r18: Boolean,
    val explore: Boolean,
) {
    /** 卡片上显示、点开时用的标题：系列作品是「第 1 章 …」 */
    val displayTitle: String get() = openTitle.ifBlank { title }

    /** 卡片上的一行元信息：作者 · 系列 · 字数 · 收藏 · 浏览 · 来源 */
    fun metaLine(): String {
        val parts = ArrayList<String>(8)
        if (author.isNotBlank()) parts.add(author)
        if (seriesTitle.isNotBlank()) {
            parts.add(if (chapterCount > 1) "系列《$seriesTitle》共$chapterCount 章" else "系列《$seriesTitle》")
        } else if (isSeries && chapterCount > 1) {
            parts.add("共 $chapterCount 章")
        }
        if (r18) parts.add("R-18")
        if (textLength > 0) parts.add(fmtCount(textLength) + "字")
        if (bookmarks > 0) parts.add("♥ " + fmtCount(bookmarks))
        if (views > 0) parts.add("👁 " + fmtCount(views))
        if (sourceBadge.isNotBlank()) parts.add(sourceBadge)
        if (explore) parts.add("🧪 探索")
        return parts.joinToString(" · ")
    }

    companion object {
        fun from(o: JSONObject): ReportItem {
            val id = o.optLong("novel_id")
            val fallbackUrl = "https://www.pixiv.net/novel/show.php?id=$id"
            return ReportItem(
                novelId = id,
                title = o.optString("title", ""),
                openTitle = o.optString("open_title", ""),
                author = o.optString("author", ""),
                url = o.optString("url", fallbackUrl).ifBlank { fallbackUrl },
                openUrl = o.optString("open_url", fallbackUrl).ifBlank { fallbackUrl },
                openNovelId = o.optLong("open_novel_id", id),
                tags = strList(o, "tags"),
                metaTags = strList(o, "meta_tags"),
                whyTags = strList(o, "why_tags"),
                boostTags = strList(o, "boost_tags"),
                score = o.optDouble("score", 0.0),
                scorePct = o.optInt("score_pct", 0),
                tier = o.optString("tier", ""),
                rank = o.optInt("rank", 0),
                source = o.optString("source", ""),
                sourceBadge = o.optString("source_badge", ""),
                sourceRank = o.optInt("source_rank", 0),
                sourceTier = o.optString("source_tier", ""),
                sourceOnly = o.optBoolean("source_only", false),
                textLength = o.optInt("text_length", 0),
                bookmarks = o.optInt("bookmarks", 0),
                views = o.optInt("views", 0),
                isSeries = o.optBoolean("is_series", false),
                seriesTitle = o.optString("series_title", ""),
                chapterCount = o.optInt("chapter_count", 0),
                r18 = o.optBoolean("r18", false),
                explore = o.optBoolean("explore", false),
            )
        }

        private fun strList(o: JSONObject, key: String): List<String> {
            val arr = o.optJSONArray(key) ?: return emptyList()
            val out = ArrayList<String>(arr.length())
            for (i in 0 until arr.length()) {
                val s = arr.optString(i, "")
                if (s.isNotEmpty()) out.add(s)
            }
            return out
        }
    }
}

/**
 * 来源筛选栏的一项。
 *
 * n 是**该来源自己榜单**的条数（= 点进去能看到的部数），不是混排里该来源有几部：
 * 推荐流在混排 200 部里占 141 部，但它的榜单只有 50 部，chip 上必须写 50——
 * 与网页报告一致，否则点进去"少了一半"会让人以为丢了数据。
 */
data class SourceFacet(
    val source: String,
    val badge: String,
    val n: Int,
)

/** 一次报告快照。revision 是内容指纹，用来判断"服务器那份和我缓存的是不是同一批"。 */
data class Snapshot(
    val generatedAt: String = "",
    val revision: String = "",
    val totalScored: Int = 0,
    val poolTotal: Int = 0,
    val auc: Double? = null,
    val blockedTags: List<String> = emptyList(),
    /** 混排主体（报告 top N 部）：默认列表只渲染这批 */
    val items: List<ReportItem> = emptyList(),
    /** 来源视图专用卡（没挤进混排的那部分），点来源 chip 才并进来 */
    val sourceItems: List<ReportItem> = emptyList(),
    val sourceFacets: List<SourceFacet> = emptyList(),
    val fetchedAt: Long = 0L,
) {
    /** 某个来源自己的榜单：两边合起来、只留该来源 top N 内的卡，按通道名次排。 */
    fun sourceBoard(source: String): List<ReportItem> =
        (items + sourceItems)
            .filter { it.source == source && it.sourceRank > 0 }
            .sortedBy { it.sourceRank }

    companion object {
        fun from(payload: JSONObject, fetchedAt: Long): Snapshot {
            // 按 novel_id 去重：LazyColumn 用 novel_id 作 key，重复 key 会直接崩。
            // 服务端本来就会去重，这里只是兜底（旧快照/手改数据不该让 App 打不开）。
            // 混排和来源视图共用一张 seen 表：同一部作品不该在两个列表里各出现一次。
            val seen = HashSet<Long>()
            val main = ArrayList<ReportItem>()
            val extra = ArrayList<ReportItem>()
            readItems(payload.optJSONArray("items"), main, seen)
            readItems(payload.optJSONArray("source_items"), extra, seen)
            return Snapshot(
                generatedAt = payload.optString("generated_at", ""),
                revision = payload.optString("revision", ""),
                totalScored = payload.optInt("total_scored", 0),
                poolTotal = payload.optInt("pool_total", 0),
                auc = if (payload.has("auc") && !payload.isNull("auc")) payload.optDouble("auc") else null,
                blockedTags = run {
                    val a = payload.optJSONArray("blocked_tags") ?: JSONArray()
                    (0 until a.length()).map { a.optString(it, "") }.filter { it.isNotEmpty() }
                },
                items = main,
                sourceItems = extra,
                sourceFacets = run {
                    val a = payload.optJSONArray("source_facets") ?: JSONArray()
                    (0 until a.length()).mapNotNull { i ->
                        val o = a.optJSONObject(i) ?: return@mapNotNull null
                        val src = o.optString("source", "")
                        if (src.isEmpty()) return@mapNotNull null
                        SourceFacet(
                            source = src,
                            badge = o.optString("badge", "").ifBlank { src },
                            n = o.optInt("n", 0),
                        )
                    }
                },
                fetchedAt = fetchedAt,
            )
        }

        private fun readItems(arr: JSONArray?, out: MutableList<ReportItem>, seen: MutableSet<Long>) {
            if (arr == null) return
            for (i in 0 until arr.length()) {
                val o = arr.optJSONObject(i) ?: continue
                val item = ReportItem.from(o)
                if (item.novelId > 0 && seen.add(item.novelId)) out.add(item)
            }
        }
    }
}

/** 断网期间排队的一条操作。id 由客户端生成，服务端靠它做幂等。 */
data class PendingOp(
    val id: String,
    val kind: String,
    val ts: Long,
    val novelId: Long = 0L,
    val verdict: String? = null,
    val add: List<String> = emptyList(),
    val remove: List<String> = emptyList(),
    /** 仅本地存档用：撤销提示里显示哪部作品/哪个标签 */
    val note: String = "",
) {
    fun toWire(): JSONObject {
        val o = JSONObject()
        o.put("id", id)
        o.put("kind", kind)
        o.put("ts", ts)
        if (novelId != 0L) o.put("novel_id", novelId)
        verdict?.let { o.put("verdict", it) }
        if (add.isNotEmpty()) o.put("add", JSONArray(add))
        if (remove.isNotEmpty()) o.put("remove", JSONArray(remove))
        return o
    }

    fun toJson(): JSONObject = toWire().put("note", note)

    companion object {
        fun from(o: JSONObject): PendingOp = PendingOp(
            id = o.optString("id", ""),
            kind = o.optString("kind", ""),
            ts = o.optLong("ts", 0L),
            novelId = o.optLong("novel_id", 0L),
            verdict = if (o.has("verdict") && !o.isNull("verdict")) o.optString("verdict") else null,
            add = strList(o, "add"),
            remove = strList(o, "remove"),
            note = o.optString("note", ""),
        )

        private fun strList(o: JSONObject, key: String): List<String> {
            val arr = o.optJSONArray(key) ?: return emptyList()
            return (0 until arr.length()).map { arr.optString(it, "") }.filter { it.isNotEmpty() }
        }
    }
}

object OpKind {
    const val FEEDBACK = "feedback"
    const val CLICK = "click"
    const val READ_LATER = "read_later"
    const val TAG_BLOCK = "tag_block"
}

/** 打分档位（与网页报告同一套语义：👍 正样本 / 😐 弱正 / 👎 强负 / 🚫 弱负）。 */
object Verdict {
    const val LIKE = "like"
    const val MID = "mid"
    const val DISLIKE = "dislike"
    const val NOT_INTERESTED = "not_interested"

    fun emoji(v: String?): String = when (v) {
        LIKE -> "👍"
        MID -> "😐"
        DISLIKE -> "👎"
        NOT_INTERESTED -> "🚫"
        else -> ""
    }

    fun label(v: String?): String = when (v) {
        LIKE -> "喜欢"
        MID -> "一般"
        DISLIKE -> "不喜欢"
        NOT_INTERESTED -> "不感兴趣"
        else -> ""
    }
}

/**
 * 连接设置。hosts 允许填多个候选地址（电脑换了 DHCP 地址时不用改配置，
 * 挨个探测直到有一个回话）。
 */
data class Settings(
    val hosts: String = "",
    val password: String = "",
    val port: Int = 8765,
    val autoSync: Boolean = true,
    val wifiOnly: Boolean = false,
) {
    fun hostList(): List<String> = hosts
        .split(',', '\n', ';', ' ')
        .map { it.trim() }
        .filter { it.isNotEmpty() }
        .map { normalize(it) }
        .distinct()

    private fun normalize(raw: String): String {
        var s = raw.trim().trimEnd('/')
        if (!s.startsWith("http://") && !s.startsWith("https://")) s = "http://$s"
        val rest = s.substringAfter("://")
        val hasPort = rest.contains(':')
        if (!hasPort) s = "$s:$port"
        return s
    }
}

/** 数字缩写：与网页卡片一致（过万换「万」）。 */
fun fmtCount(n: Int): String =
    if (n >= 10000) String.format(Locale.US, "%.1f万", n / 10000.0) else n.toString()
