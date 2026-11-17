// 脚本里 `java` 会被 project.java（JavaPluginExtension）抢走，所以这几个包必须 import
import java.io.FileFilter
import java.security.MessageDigest
import java.time.Instant
import java.util.Properties

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

// 版本号放在 android/version.properties：exportApk 导出一份 APK 后自动 +1，
// 免得每次发版都要手改两个字段（改漏 versionCode 会导致"装了新版仍是旧号"）
val versionFile = rootProject.file("version.properties")
val versionProps = Properties().apply {
    if (versionFile.isFile) versionFile.inputStream().use { load(it) }
}
val appVersionCode = (versionProps.getProperty("versionCode") ?: "1").trim().toInt()
val appVersionName = (versionProps.getProperty("versionName") ?: "1.0").trim()

android {
    namespace = "com.shangyang.pnr"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.shangyang.pnr"
        // minSdk 26：自适应图标、WorkManager、java.time 都不用再写兼容分支
        minSdk = 26
        targetSdk = 35
        versionCode = appVersionCode
        versionName = appVersionName
    }

    buildTypes {
        release {
            // 单机自用的小工具，不开混淆：出问题看堆栈更直接
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
    buildFeatures {
        compose = true
        // 设置页要显示"当前版本"：BuildConfig.VERSION_CODE / VERSION_NAME
        buildConfig = true
    }
    packaging {
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
        }
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")
    implementation("androidx.activity:activity-compose:1.9.3")

    implementation(platform("androidx.compose:compose-bom:2024.10.01"))
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-graphics")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-core")

    // 后台回传：电脑上线时 App 可能没在前台，靠 WorkManager 定期探一次
    implementation("androidx.work:work-runtime-ktx:2.10.0")

    debugImplementation("androidx.compose.ui:ui-tooling")

    // 单元测试跑在 JVM 上，android.jar 里的 org.json 只是空壳（调用即抛
    // "not mocked"），用官方实现替代，才能验证客户端与服务端的 JSON 契约
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20240303")
}

// ---------------------------------------------------------------------------
// 应用内更新：导出 APK 到仓库的 data/app/，并写一份 latest.json 给 server.py 下发
//
//   ./gradlew exportApk
//
// 之后手机在「设置 → 版本更新」里点「检查更新」就能看到新版本，点「下载并安装」
// 直接进系统安装器——不用再插数据线跑 adb install。
// 用 debug 包而不是 release：release 没配签名（装不上），而且和手机上已装的
// 那一份必须是同一个签名，否则系统会拒绝覆盖安装。
// ---------------------------------------------------------------------------
tasks.register("exportApk") {
    group = "distribution"
    description = "导出 APK 到 ../data/app/ 并写 latest.json（应用内更新用）"
    dependsOn("assembleDebug")

    // 目标文件名带版本号，所以每次版本变了它自然就"过期"，不需要 up-to-date 判断
    val outName = "pnr-$appVersionName.apk"
    outputs.file(rootProject.file("../data/app/$outName"))

    doLast {
        val src = layout.buildDirectory.file("outputs/apk/debug/app-debug.apk")
            .get().asFile
        if (!src.isFile) throw GradleException("找不到 $src（assembleDebug 没产出 APK）")

        val outDir = rootProject.file("../data/app").canonicalFile
        outDir.mkdirs()
        // 旧版本 APK 只留最近一份：手机上可能还停在上一版，回滚时要下得回来
        outDir.listFiles(FileFilter { f ->
            f.name.startsWith("pnr-") && f.name.endsWith(".apk") && f.name != outName
        })
            ?.sortedByDescending { it.lastModified() }
            ?.drop(1)
            ?.forEach { it.delete() }

        val out = outDir.resolve(outName)
        src.copyTo(out, overwrite = true)

        val sha = MessageDigest.getInstance("SHA-256")
            .digest(out.readBytes())
            .joinToString("") { "%02x".format(it) }
        val builtAt = Instant.now().toString()

        // 字段都是数字/ASCII，直接拼 JSON 比引 Groovy JsonBuilder 更清楚
        outDir.resolve("latest.json").writeText(
            """
            {
              "app": "pixiv-novel-recommender",
              "version_code": $appVersionCode,
              "version_name": "$appVersionName",
              "file": "$outName",
              "size": ${out.length()},
              "sha256": "$sha",
              "built_at": "$builtAt"
            }
            """.trimIndent() + "\n"
        )

        // 导完就 +1：下次 exportApk 天然是新版本，手机端才会认为"有更新"
        val nextName = appVersionName.split(".")
            .let { parts ->
                val last = parts.lastOrNull()?.toIntOrNull()
                if (last == null) "$appVersionName.1"
                else (parts.dropLast(1) + (last + 1)).joinToString(".")
            }
        versionFile.writeText(
            "versionCode=${appVersionCode + 1}\nversionName=$nextName\n"
        )

        logger.lifecycle("已导出 ${out.path}（${out.length() / 1024} KB）")
        logger.lifecycle("latest.json 版本 $appVersionName ($appVersionCode)，" +
                         "下一个版本号 $nextName (${appVersionCode + 1})")
    }
}
