package com.shangyang.pnr

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import com.shangyang.pnr.data.Repo
import com.shangyang.pnr.ui.AppRoot
import com.shangyang.pnr.ui.PnrTheme
import com.shangyang.pnr.work.SyncScheduler

/**
 * 单 Activity + Compose。没有导航图：就一个列表页 + 一个设置页，
 * 用一个布尔状态切换比引入 navigation-compose 更直接。
 */
class MainActivity : ComponentActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        Repo.init(applicationContext)
        setContent {
            PnrTheme {
                AppRoot()
            }
        }
        // 后台每 6 小时探一次电脑是否上线（KEEP：不会重复排队）
        SyncScheduler.schedule(this)
    }

    override fun onStart() {
        super.onStart()
        // 回到前台时补一次：可能刚走进家里的 Wi-Fi（45 秒内同步过会自动跳过）
        Repo.syncAsync()
    }
}
