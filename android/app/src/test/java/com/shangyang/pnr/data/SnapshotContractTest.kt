package com.shangyang.pnr.data

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * 客户端与电脑端的 JSON 契约测试。
 *
 * 样本 `snapshot_fixture.json` 由服务端 `core/report_json.build()` 真实生成
 * （不是手写的），所以这些断言同时验证了两件事：
 *   1. 服务端改了字段名，这里会红；
 *   2. 客户端解析中文标签、系列第一章、R-18、缺失字段时不会崩。
 */
class SnapshotContractTest {

    private fun fixture(): String =
        javaClass.classLoader!!.getResourceAsStream("snapshot_fixture.json")!!
            .bufferedReader(Charsets.UTF_8).use { it.readText() }

    @Test
    fun parses_server_snapshot() {
        val snap = Snapshot.from(JSONObject(fixture()), fetchedAt = 1000L)

        assertEquals("2026-10-29 23:00", snap.generatedAt)
        assertEquals("e70a624a02775c6c", snap.revision)
        assertEquals(12, snap.totalScored)
        assertEquals(480, snap.poolTotal)
        assertEquals(0.8312, snap.auc!!, 1e-9)
        assertEquals(listOf("催眠", "排泄"), snap.blockedTags)
        // 混排主体与来源视图专用卡分开下发：混排条数不能被来源视图撑大
        assertEquals(3, snap.items.size)
        assertEquals(1, snap.sourceItems.size)
        assertEquals(21000004L, snap.sourceItems[0].novelId)
        assertTrue(snap.sourceItems[0].sourceOnly)
        assertEquals(1000L, snap.fetchedAt)
    }

    @Test
    fun source_facets_carry_channel_sizes() {
        val snap = Snapshot.from(JSONObject(fixture()), 0L)
        // n 是该来源自己榜单的条数（推荐流 3 部），不是混排里的条数
        assertEquals(
            listOf(
                SourceFacet("series_recent", "系列续章", 1),
                SourceFacet("peer_recent", "同好收藏", 2),
                SourceFacet("recommended_recent", "推荐流", 3),
                SourceFacet("new_recent", "新作采样", 1),
            ),
            snap.sourceFacets,
        )
    }

    @Test
    fun source_board_uses_channel_ranking() {
        val snap = Snapshot.from(JSONObject(fixture()), 0L)

        // 推荐流：混排里排第 2 的那部，在自己的通道里排第 3 —— 视图必须按 3 显示
        val board = snap.sourceBoard("recommended_recent")
        assertEquals(listOf(21000002L), board.map { it.novelId })
        assertEquals(3, board[0].sourceRank)
        assertEquals("略过", board[0].sourceTier)   // 通道档位，不是混排的「可看」

        // 来源视图专用卡也要能进榜（它不在混排里，靠 source_items 带过来）
        val peer = snap.sourceBoard("peer_recent")
        assertEquals(listOf(21000004L), peer.map { it.novelId })
        assertEquals(2, peer[0].sourceRank)

        // source_rank = 0 表示不在该通道 top N 里，点了 chip 也不该出现
        assertEquals(emptyList<ReportItem>(), snap.sourceBoard("new_recent"))
    }

    @Test
    fun old_snapshot_without_source_view_still_parses() {
        // 老版本快照没有 source_items / source_facets，App 不该因此崩或显示空列表
        val snap = Snapshot.from(JSONObject("""{"items": [{"novel_id": 1, "title": "甲"}]}"""), 0L)
        assertEquals(1, snap.items.size)
        assertEquals(emptyList<ReportItem>(), snap.sourceItems)
        assertEquals(emptyList<SourceFacet>(), snap.sourceFacets)
        assertEquals(emptyList<ReportItem>(), snap.sourceBoard("peer_recent"))
    }

    @Test
    fun series_item_keeps_first_chapter_target() {
        val item = Snapshot.from(JSONObject(fixture()), 0L).items[0]

        // 推荐命中的是第 3 章，但卡片显示/打开的是第 1 章
        assertEquals("第 3 章 雨夜", item.title)
        assertEquals("第 1 章 序", item.displayTitle)
        assertEquals(21000001L, item.novelId)
        assertEquals(21000000L, item.openNovelId)
        assertTrue(item.openUrl.endsWith("id=21000000"))
        assertEquals(16, item.chapterCount)
        assertEquals("雨夜物语", item.seriesTitle)
        assertTrue(item.r18)
        assertEquals(listOf("奇幻", "战斗"), item.whyTags)
        assertEquals(0.8123, item.score, 1e-9)
    }

    @Test
    fun meta_line_matches_web_card_shape() {
        val item = Snapshot.from(JSONObject(fixture()), 0L).items[0]
        val line = item.metaLine()
        assertTrue("作者", line.contains("作者甲"))
        assertTrue("系列名", line.contains("雨夜物语"))
        assertTrue("R-18", line.contains("R-18"))
        // 123456 字 → 12.3 万字（与网页卡片同一套量纲）
        assertTrue(line, line.contains("12.3万字"))
        assertTrue(line, line.contains("2.3万"))
    }

    @Test
    fun missing_fields_fall_back_to_sane_defaults() {
        // 老版本快照/异常数据不该让 App 崩：缺 url 时拼 pixiv 链接，缺 open_title 时用 title
        val raw = JSONObject("""{"novel_id": 42, "title": "只有标题"}""")
        val item = ReportItem.from(raw)
        assertEquals("只有标题", item.displayTitle)
        assertEquals(42L, item.openNovelId)
        assertTrue(item.url.contains("id=42"))
        assertEquals(emptyList<String>(), item.tags)
        assertFalse(item.r18)
        assertNull(Snapshot.from(JSONObject("""{"items": []}"""), 0L).auc)
    }

    @Test
    fun duplicate_items_are_dropped() {
        // 列表用 novel_id 作 LazyColumn 的 key，重复 key 会崩；解析时就该去重
        val snap = Snapshot.from(
            JSONObject("""{"items": [{"novel_id": 1, "title": "甲"}, {"novel_id": 1, "title": "甲2"}, {"novel_id": 2}]}"""),
            0L,
        )
        assertEquals(listOf(1L, 2L), snap.items.map { it.novelId })
        assertEquals("甲", snap.items[0].title)
    }

    @Test
    fun pending_op_wire_format_matches_server_contract() {
        val op = PendingOp(
            id = "9f2a", kind = OpKind.CLICK, ts = 1759000000000L, novelId = 21000001L,
        )
        val wire = op.toWire()
        // core/sync.py 只认这几个键；多出来的（note）只存在本地
        val allowed = setOf("id", "kind", "ts", "novel_id", "verdict", "add", "remove")
        assertTrue(wire.keys().asSequence().all { it in allowed })
        assertEquals("9f2a", wire.getString("id"))
        assertEquals("click", wire.getString("kind"))
        assertEquals(1759000000000L, wire.getLong("ts"))
        assertEquals(21000001L, wire.getLong("novel_id"))
        assertFalse(wire.has("note"))
    }

    @Test
    fun pending_op_round_trip_keeps_local_note() {
        val op = PendingOp(
            id = "b1", kind = OpKind.FEEDBACK, ts = 1L, novelId = 7L,
            verdict = Verdict.LIKE, note = "某部作品",
        )
        val back = PendingOp.from(op.toJson())
        assertEquals(op, back)
    }

    @Test
    fun tag_block_op_carries_list() {
        val op = PendingOp(id = "c1", kind = OpKind.TAG_BLOCK, ts = 1L, add = listOf("催眠"))
        assertEquals("催眠", op.toWire().getJSONArray("add").getString(0))
        assertFalse(op.toWire().has("remove"))
    }

    @Test
    fun host_list_normalizes_input() {
        assertEquals(
            listOf("http://192.168.178.10:8765"),
            Settings(hosts = "192.168.178.10").hostList(),
        )
        // 已带端口的原样保留；没带端口的补上设置里的端口；同一地址写两遍（一次带协议
        // 一次不带）归一化后应当去重
        assertEquals(
            listOf("http://192.168.178.10:9000", "https://pnr.lan:8765"),
            Settings(hosts = "http://192.168.178.10:9000\nhttps://pnr.lan\n192.168.178.10:9000")
                .hostList(),
        )
        assertEquals(emptyList<String>(), Settings(hosts = "  \n ").hostList())
    }
}
