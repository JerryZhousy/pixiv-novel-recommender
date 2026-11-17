package com.shangyang.pnr.net

import com.shangyang.pnr.data.PendingOp
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL

/** 服务端返回非 2xx。body 是原始响应（截断），便于把真实原因带到界面上。 */
class HttpException(val code: Int, val body: String) : IOException("HTTP $code")

/**
 * 电脑端 server.py 的三个同步接口（见 server.py 顶部文档）。
 *
 * 只用 HttpURLConnection：请求就三个、都是同构的 JSON，引入 OkHttp 只会多一个依赖，
 * 而这个工程的定位是"能在任何一台装了 Android Studio 的机器上直接构建"。
 */
class SyncClient(
    private val connectTimeoutMs: Int = 2500,
    private val readTimeoutMs: Int = 20000,
) {

    /** 探测端点：不需要密码，只用来判断"这台电脑上线了没有"。 */
    fun ping(host: String): JSONObject? = try {
        val o = call("GET", "$host/api/sync/ping", null, null)
        if (o.optBoolean("ok") && o.optString("app") == "pixiv-novel-recommender") o else null
    } catch (e: Exception) {
        null
    }

    /** 拉整份报告快照（服务端已过滤掉标注过的作品）。 */
    fun snapshot(host: String, password: String): JSONObject =
        call("GET", "$host/api/sync/snapshot", password, null)

    /** 回传一批离线操作。服务端逐条返回结果（幂等，重发安全）。 */
    fun push(host: String, password: String, ops: List<PendingOp>): JSONObject {
        val arr = JSONArray()
        ops.forEach { arr.put(it.toWire()) }
        return call("POST", "$host/api/sync/push", password,
            JSONObject().put("ops", arr).toString())
    }

    /** 应用内更新：电脑上导出的 APK 元数据（版本号 / 大小 / sha256）。 */
    fun appInfo(host: String, password: String): JSONObject =
        call("GET", "$host/api/app/version", password, null)

    /**
     * 下载 APK 到 dest，返回字节数。
     *
     * 边读边写而不是先读进内存：APK 十几 MB，读超时也要给够（走 Wi-Fi 也得好几秒）。
     * 调用方负责校验 sha256——这里只管把字节落盘。
     */
    fun downloadApk(host: String, password: String, dest: File): Long {
        val conn = (URL("$host/api/app/download").openConnection() as HttpURLConnection).apply {
            requestMethod = "GET"
            connectTimeout = connectTimeoutMs
            readTimeout = 120_000
            useCaches = false
            instanceFollowRedirects = false
            if (password.isNotEmpty()) setRequestProperty("X-PNR-Password", password)
        }
        try {
            val code = conn.responseCode
            if (code !in 200..299) {
                val text = conn.errorStream?.bufferedReader(Charsets.UTF_8)
                    ?.use { it.readText() } ?: ""
                throw HttpException(code, text.take(300))
            }
            var total = 0L
            dest.parentFile?.mkdirs()
            conn.inputStream.use { input ->
                dest.outputStream().use { output ->
                    val buf = ByteArray(64 * 1024)
                    while (true) {
                        val n = input.read(buf)
                        if (n <= 0) break
                        output.write(buf, 0, n)
                        total += n
                    }
                }
            }
            return total
        } finally {
            conn.disconnect()
        }
    }

    private fun call(method: String, url: String, password: String?, body: String?): JSONObject {
        val conn = (URL(url).openConnection() as HttpURLConnection).apply {
            requestMethod = method
            connectTimeout = connectTimeoutMs
            readTimeout = readTimeoutMs
            useCaches = false
            instanceFollowRedirects = false
            setRequestProperty("Accept", "application/json")
            if (!password.isNullOrEmpty()) setRequestProperty("X-PNR-Password", password)
            if (body != null) {
                doOutput = true
                setRequestProperty("Content-Type", "application/json; charset=utf-8")
            }
        }
        try {
            if (body != null) {
                conn.outputStream.use { it.write(body.toByteArray(Charsets.UTF_8)) }
            }
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val text = stream?.bufferedReader(Charsets.UTF_8)?.use { it.readText() } ?: ""
            if (code !in 200..299) throw HttpException(code, text.take(300))
            return if (text.isBlank()) JSONObject() else JSONObject(text)
        } finally {
            conn.disconnect()
        }
    }
}
