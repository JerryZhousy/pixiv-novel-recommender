package com.shangyang.pnr.ui

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import com.shangyang.pnr.data.Repo
import com.shangyang.pnr.data.Settings
import com.shangyang.pnr.data.UpdateCheck
import kotlinx.coroutines.launch

/**
 * 设置页：只有"怎么找到电脑"和"什么时候允许联网"两件事。
 *
 * 地址允许多个：家用路由器 DHCP 会把 IP 换来换去（尤其重启后），
 * 一次填几个历史地址，探测时挨个试，不用每次改。
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SettingsScreen(
    initial: Settings,
    onClose: () -> Unit,
    onSave: (Settings) -> Unit,
    onClearCache: () -> Unit,
) {
    var hosts by remember { mutableStateOf(initial.hosts) }
    var password by remember { mutableStateOf(initial.password) }
    var portText by remember { mutableStateOf(initial.port.toString()) }
    var autoSync by remember { mutableStateOf(initial.autoSync) }
    var wifiOnly by remember { mutableStateOf(initial.wifiOnly) }
    var testing by remember { mutableStateOf(false) }
    var testResult by remember { mutableStateOf<String?>(null) }
    var confirmClear by remember { mutableStateOf(false) }
    // 应用内更新：检查结果 / 提示语 / 下载中
    var check by remember { mutableStateOf<UpdateCheck?>(null) }
    var updateMsg by remember { mutableStateOf<String?>(null) }
    var checking by remember { mutableStateOf(false) }
    var installing by remember { mutableStateOf(false) }
    val scope = rememberCoroutineScope()

    fun current(): Settings = Settings(
        hosts = hosts.trim(),
        password = password,
        port = portText.toIntOrNull()?.takeIf { it in 1..65535 } ?: 8765,
        autoSync = autoSync,
        wifiOnly = wifiOnly,
    )

    BackHandler { onClose() }

    if (confirmClear) {
        AlertDialog(
            onDismissRequest = { confirmClear = false },
            title = { Text("清空本地缓存？") },
            text = {
                Text(
                    "会删掉本地快照和还没回传的操作。已经回传到电脑的数据不受影响，" +
                        "下次连上电脑会重新拉一份完整报告。",
                    style = MaterialTheme.typography.bodySmall,
                )
            },
            confirmButton = {
                TextButton(onClick = {
                    confirmClear = false
                    onClearCache()
                }) { Text("清空") }
            },
            dismissButton = {
                TextButton(onClick = { confirmClear = false }) { Text("取消") }
            },
        )
    }

    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,
        topBar = {
            TopAppBar(
                title = { Text("设置") },
                navigationIcon = {
                    TextButton(onClick = onClose) { Text("返回") }
                },
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = MaterialTheme.colorScheme.surface,
                ),
            )
        },
    ) { padding ->
        Column(
            Modifier
                .padding(padding)
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .imePadding()
                .padding(horizontal = 16.dp, vertical = 12.dp)
        ) {
            Text("电脑地址", style = MaterialTheme.typography.titleSmall)
            Spacer(Modifier.height(6.dp))
            OutlinedTextField(
                value = hosts,
                onValueChange = { hosts = it },
                modifier = Modifier.fillMaxWidth(),
                label = { Text("局域网 IP（可填多个，一行一个）") },
                placeholder = { Text("192.168.178.10") },
                minLines = 2,
                supportingText = {
                    Text(
                        "电脑上运行 python server.py，启动横幅里会打印「电脑版页面（局域网）」的地址。",
                        style = MaterialTheme.typography.labelSmall,
                    )
                },
            )
            Spacer(Modifier.height(10.dp))
            OutlinedTextField(
                value = portText,
                onValueChange = { portText = it.filter { c -> c.isDigit() }.take(5) },
                modifier = Modifier.fillMaxWidth(),
                label = { Text("端口") },
                singleLine = true,
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                supportingText = {
                    Text("默认 8765，与 config.yaml 的 output.serve_port 一致",
                        style = MaterialTheme.typography.labelSmall)
                },
            )
            Spacer(Modifier.height(10.dp))
            OutlinedTextField(
                value = password,
                onValueChange = { password = it },
                modifier = Modifier.fillMaxWidth(),
                label = { Text("登录密码") },
                singleLine = true,
                visualTransformation = PasswordVisualTransformation(),
                supportingText = {
                    Text("就是网页报告登录用的那个密码（config.yaml 的 output.password）",
                        style = MaterialTheme.typography.labelSmall)
                },
            )

            Spacer(Modifier.height(18.dp))
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text("自动同步", style = MaterialTheme.typography.bodyMedium)
                    Text(
                        "打开 App 时同步，后台每 6 小时探一次电脑是否在线",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                Switch(checked = autoSync, onCheckedChange = { autoSync = it })
            }
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text("仅 Wi-Fi 同步", style = MaterialTheme.typography.bodyMedium)
                    Text(
                        "用移动网络时不自动回传（数据本来就在局域网里）",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                Switch(checked = wifiOnly, onCheckedChange = { wifiOnly = it })
            }

            Spacer(Modifier.height(16.dp))
            Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                Button(
                    onClick = { onSave(current()) },
                    modifier = Modifier.weight(1f),
                ) { Text("保存并同步") }
                OutlinedButton(
                    onClick = {
                        testing = true
                        testResult = null
                        scope.launch {
                            testResult = Repo.testConnection(current())
                            testing = false
                        }
                    },
                    enabled = !testing,
                    modifier = Modifier.weight(1f),
                ) { Text(if (testing) "测试中…" else "测试连接") }
            }
            testResult?.let {
                Spacer(Modifier.height(8.dp))
                Text(
                    it,
                    style = MaterialTheme.typography.labelMedium,
                    color = if (it.startsWith("已连接")) MaterialTheme.colorScheme.secondary
                    else MaterialTheme.colorScheme.error,
                )
            }

            Spacer(Modifier.height(22.dp))
            HorizontalDivider()
            Spacer(Modifier.height(14.dp))

            // 版本更新：电脑上跑一次 ./gradlew exportApk，手机上点两下就装好，
            // 不用再插数据线 adb install（详见 README「应用内更新」）
            Text("版本更新", style = MaterialTheme.typography.titleSmall)
            Spacer(Modifier.height(4.dp))
            Text(
                "当前版本 ${Repo.appVersion}",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Spacer(Modifier.height(8.dp))
            Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                OutlinedButton(
                    onClick = {
                        checking = true
                        updateMsg = null
                        scope.launch {
                            val r = Repo.checkUpdate(current())
                            check = r
                            updateMsg = r.message
                            checking = false
                        }
                    },
                    enabled = !checking && !installing,
                    modifier = Modifier.weight(1f),
                ) { Text(if (checking) "检查中…" else "检查更新") }
                val info = check?.takeIf { it.newer }?.info
                if (info != null) {
                    Button(
                        onClick = {
                            installing = true
                            updateMsg = "正在下载 ${info.versionName}…"
                            scope.launch {
                                updateMsg = Repo.downloadAndInstall(info)
                                installing = false
                            }
                        },
                        enabled = !installing && !checking,
                        modifier = Modifier.weight(1f),
                    ) { Text(if (installing) "下载中…" else "下载并安装") }
                }
            }
            updateMsg?.let {
                Spacer(Modifier.height(8.dp))
                Text(
                    it,
                    style = MaterialTheme.typography.labelMedium,
                    color = when {
                        it.startsWith("发现新版本") || it.startsWith("已下载") ->
                            MaterialTheme.colorScheme.secondary
                        it.startsWith("已是最新") || it.startsWith("正在下载") ->
                            MaterialTheme.colorScheme.onSurfaceVariant
                        else -> MaterialTheme.colorScheme.error
                    },
                )
            }
            Spacer(Modifier.height(6.dp))
            Text(
                "电脑上运行 ./gradlew exportApk 生成新版本，这里就能直接装——" +
                    "APK 走局域网下载并校验 sha256，装的时候系统仍会弹确认框。",
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )

            Spacer(Modifier.height(18.dp))
            HorizontalDivider()
            Spacer(Modifier.height(14.dp))
            Text("离线是怎么工作的", style = MaterialTheme.typography.titleSmall)
            Spacer(Modifier.height(6.dp))
            Text(
                "· 连上电脑时：拉一份报告快照存到手机上（几百部作品，几百 KB）。\n" +
                    "· 电脑关机/不在同一网络时：列表、筛选、打分全部照常，操作先存在本地队列里。\n" +
                    "· 电脑再上线：自动把队列推回电脑（每条带唯一 id，重复推送也只生效一次），" +
                    "点击时间按你当时点的那一刻记，不会因为晚回传而重新计时。\n" +
                    "· 回传后电脑端会把这些作品从下一次报告里去掉，手机端同步时就看不到了。",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )

            Spacer(Modifier.height(18.dp))
            TextButton(onClick = { confirmClear = true }) {
                Text("清空本地缓存", color = MaterialTheme.colorScheme.error)
            }
            Spacer(Modifier.height(24.dp))
        }
    }
}
