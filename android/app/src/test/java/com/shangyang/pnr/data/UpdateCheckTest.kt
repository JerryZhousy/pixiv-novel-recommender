package com.shangyang.pnr.data

import com.shangyang.pnr.BuildConfig
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * 「要不要显示下载按钮」只看 versionCode。
 *
 * 这里锁住三种边界：同版本不该提示更新（否则每次同步都弹一个装不上的按钮）、
 * 服务器回退到旧版本时不该提示、没查到版本时更不该提示。
 */
class UpdateCheckTest {

    private fun info(code: Int, name: String = "x.y") =
        UpdateInfo(versionCode = code, versionName = name, size = 1L,
            sha256 = "", builtAt = "")

    @Test
    fun newer_when_server_code_is_higher() {
        assertTrue(UpdateCheck("", info(BuildConfig.VERSION_CODE + 1)).newer)
    }

    @Test
    fun not_newer_when_same_code() {
        // 同一份 APK 装两次没有意义：按钮不该出现
        assertFalse(UpdateCheck("", info(BuildConfig.VERSION_CODE)).newer)
    }

    @Test
    fun not_newer_when_server_is_older() {
        // 电脑上还是旧包（比如换了台机器），不该提示"降级"
        assertFalse(UpdateCheck("", info(BuildConfig.VERSION_CODE - 1)).newer)
    }

    @Test
    fun not_newer_without_info() {
        // 检查失败（404 / 连不上）时只有一句话，没有 info
        assertFalse(UpdateCheck("找不到电脑").newer)
    }
}
