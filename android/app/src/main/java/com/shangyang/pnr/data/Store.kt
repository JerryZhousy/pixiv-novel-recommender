package com.shangyang.pnr.data

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/**
 * 本地存储：快照缓存、待回传队列、已打分的本地标记、连接设置。
 *
 * 为什么不用 Room：这里的数据是"一份快照 + 一条队列"，没有查询需求，
 * 全部读进内存反而更快（几百部作品，一次解析几十毫秒）。少一个注解处理器，
 * 构建链少一处会炸的地方。
 *
 * 写文件一律"临时文件 + rename"：手机上随时可能被系统杀掉，
 * 直接覆盖写会把 JSON 截成半截，下次启动就读不出来了。
 */
class Store(context: Context) {

    private val root = File(context.filesDir, "pnr").apply { if (!exists()) mkdirs() }
    private val snapshotFile = File(root, "snapshot.json")
    private val queueFile = File(root, "queue.json")
    private val verdictFile = File(root, "verdicts.json")
    private val blockedFile = File(root, "blocked.json")
    private val prefs = context.getSharedPreferences("pnr_prefs", Context.MODE_PRIVATE)

    // ---------- 快照 ----------

    fun loadSnapshot(): Snapshot? {
        if (!snapshotFile.exists()) return null
        return try {
            val wrapper = JSONObject(snapshotFile.readText())
            val payload = wrapper.optJSONObject("payload") ?: return null
            Snapshot.from(payload, wrapper.optLong("fetched_at", 0L))
        } catch (e: Exception) {
            // 缓存坏了不是致命问题：下次同步会整份重写
            null
        }
    }

    fun saveSnapshot(payload: JSONObject, fetchedAt: Long) {
        val wrapper = JSONObject()
            .put("fetched_at", fetchedAt)
            .put("payload", payload)
        write(snapshotFile, wrapper.toString())
    }

    // ---------- 待回传队列 ----------

    fun loadQueue(): MutableList<PendingOp> {
        if (!queueFile.exists()) return mutableListOf()
        return try {
            val arr = JSONArray(queueFile.readText())
            val out = ArrayList<PendingOp>(arr.length())
            for (i in 0 until arr.length()) {
                arr.optJSONObject(i)?.let { out.add(PendingOp.from(it)) }
            }
            out
        } catch (e: Exception) {
            mutableListOf()
        }
    }

    fun saveQueue(ops: List<PendingOp>) {
        val arr = JSONArray()
        ops.forEach { arr.put(it.toJson()) }
        write(queueFile, arr.toString())
    }

    // ---------- 本地已打分标记 ----------

    fun loadVerdicts(): MutableMap<Long, String> {
        val out = mutableMapOf<Long, String>()
        if (!verdictFile.exists()) return out
        try {
            val o = JSONObject(verdictFile.readText())
            for (key in o.keys()) {
                key.toLongOrNull()?.let { out[it] = o.optString(key, "") }
            }
        } catch (e: Exception) {
            // 同上：坏文件当空处理
        }
        return out
    }

    fun saveVerdicts(map: Map<Long, String>) {
        val o = JSONObject()
        map.forEach { (k, v) -> o.put(k.toString(), v) }
        write(verdictFile, o.toString())
    }

    // ---------- 本地屏蔽标签（还没回传的那些） ----------

    fun loadBlocked(): MutableSet<String> {
        val out = mutableSetOf<String>()
        if (!blockedFile.exists()) return out
        try {
            val arr = JSONArray(blockedFile.readText())
            for (i in 0 until arr.length()) {
                arr.optString(i, "").takeIf { it.isNotEmpty() }?.let { out.add(it) }
            }
        } catch (e: Exception) {
        }
        return out
    }

    fun saveBlocked(tags: Set<String>) {
        write(blockedFile, JSONArray(tags.toList()).toString())
    }

    // ---------- 设置 ----------

    fun loadSettings(): Settings = Settings(
        hosts = prefs.getString("hosts", "") ?: "",
        password = prefs.getString("password", "") ?: "",
        port = prefs.getInt("port", 8765),
        autoSync = prefs.getBoolean("auto_sync", true),
        wifiOnly = prefs.getBoolean("wifi_only", false),
    )

    fun saveSettings(s: Settings) {
        prefs.edit()
            .putString("hosts", s.hosts)
            .putString("password", s.password)
            .putInt("port", s.port)
            .putBoolean("auto_sync", s.autoSync)
            .putBoolean("wifi_only", s.wifiOnly)
            .apply()
    }

    fun clearCache() {
        snapshotFile.delete()
        queueFile.delete()
        verdictFile.delete()
        blockedFile.delete()
    }

    // ---------- 内部 ----------

    private fun write(file: File, text: String) {
        val tmp = File(file.parentFile, file.name + ".tmp")
        tmp.writeText(text)
        if (!tmp.renameTo(file)) {
            file.delete()
            if (!tmp.renameTo(file)) {
                // 极端情况下 rename 失败（跨卷/权限）：退回直接写，至少不丢数据
                file.writeText(text)
                tmp.delete()
            }
        }
    }
}
