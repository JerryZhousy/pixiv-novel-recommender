package com.shangyang.pnr.work

import android.content.Context
import androidx.work.BackoffPolicy
import androidx.work.Constraints
import androidx.work.CoroutineWorker
import androidx.work.ExistingPeriodicWorkPolicy
import androidx.work.ExistingWorkPolicy
import androidx.work.NetworkType
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.PeriodicWorkRequestBuilder
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import com.shangyang.pnr.data.Repo
import java.util.concurrent.TimeUnit

/**
 * 后台回传：App 不在前台时也要能把攒下的打分送出去。
 *
 * 电脑什么时候上线是随机的（晚上开机、白天关机），所以走"定期 + 失败退避"：
 * 每 6 小时醒一次，没连上且还有待回传就 Result.retry()，WorkManager 按指数退避重试。
 * 队列空了就没必要重试，直接 success。
 */
class SyncWorker(context: Context, params: WorkerParameters) :
    CoroutineWorker(context, params) {

    override suspend fun doWork(): Result {
        Repo.init(applicationContext)
        val before = Repo.state.value
        if (before.queue.isEmpty() && !before.settings.autoSync) return Result.success()
        if (before.settings.hostList().isEmpty()) return Result.success()

        val ok = Repo.syncNow(force = true)
        if (ok) return Result.success()
        return if (Repo.state.value.queue.isEmpty()) Result.success() else Result.retry()
    }
}

object SyncScheduler {

    private const val PERIODIC = "pnr-periodic-sync"
    private const val ONCE = "pnr-once-sync"

    /** 应用启动时调用；重复调用不会堆出多个任务。 */
    fun schedule(context: Context) {
        val constraints = Constraints.Builder()
            .setRequiredNetworkType(NetworkType.CONNECTED)
            .build()
        val request = PeriodicWorkRequestBuilder<SyncWorker>(6, TimeUnit.HOURS)
            .setConstraints(constraints)
            .setBackoffCriteria(BackoffPolicy.EXPONENTIAL, 15, TimeUnit.MINUTES)
            .build()
        WorkManager.getInstance(context).enqueueUniquePeriodicWork(
            PERIODIC, ExistingPeriodicWorkPolicy.KEEP, request
        )
    }

    /** 用户点「立即回传」时排一个一次性任务（App 被切走也能跑完）。 */
    fun runNow(context: Context) {
        val request = OneTimeWorkRequestBuilder<SyncWorker>()
            .setConstraints(
                Constraints.Builder().setRequiredNetworkType(NetworkType.CONNECTED).build()
            )
            .build()
        WorkManager.getInstance(context).enqueueUniqueWork(
            ONCE, ExistingWorkPolicy.REPLACE, request
        )
    }
}
