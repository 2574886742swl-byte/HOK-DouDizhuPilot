# HokDDZHelper Pro · Android 2.5.0

HOK-DouDizhuPilot 的原生 Android 版本。无需连接 Windows 或 ADB，基于 Android 屏幕捕获和本地 ONNX 推理识别牌面并给出出牌建议；浮窗用于显示结果，可选的无障碍服务用于手势操作。Android 端与 Windows 控制台独立发布，版本号不同。这是非官方研究项目，与腾讯及游戏官方无关。

## 安装与隐私

- **平台：** Android 8.0 (API 26) 起，ARM64 或 ARMv7；应用 ID `com.ddz.helper.pro`，版本号 `2.5.0` / `250`。
- **安装：** 从[本仓库 Releases](https://github.com/2574886742swl-byte/HOK-DouDizhuPilot/releases/tag/android-v2.5.0) 下载 HOK-DouDizhuPilot-Android-2.5.0.apk，然后在设备上安装。不是 Google Play 商店应用。同一包名升级需要同一签名；签名冲突时请先备份应用数据，不要为安装直接卸载。
- **权限：** 屏幕捕获需要系统确认；悬浮窗用于浮层；有意使用手势功能时才需要无障碍权限。可随时到系统设置撤销。截图、导出的诊断和对局记录可能包含可识别信息，分享前请检查。
- 建议只在受控测试、学习或离线复盘环境使用。正式联机对局中的屏幕识别和自动操作可能违反游戏规则并导致账号处罚。开源授权不涵盖游戏、商标和第三方素材。

## 从完整源码构建

1. 在 Android Studio 中 **Open** 本仓库的 `android/` 目录，安装 Android SDK 35，使用 JDK 17。
2. 等待 Gradle 同步。工程使用 Gradle 8.9、Android Gradle Plugin 8.7.3、Kotlin 2.0.21，预置手机端模型和模板，无需从 PC 工程另行导出即可构建。
3. 在本目录运行相应命令（Windows）：

```powershell
.\gradlew.bat :app:testDebugUnitTest :app:assembleDebug
```

构建的调试包位于 `app/build/outputs/apk/debug/`。个人发布包可使用 Android Studio 的 **Build → Generate Signed App Bundle or APK → APK → release** 自行签名；没有在仓库中存放签名密钥与密码。图片回归用例需自备授权的测试样本，通过环境变量 `DDZ_CASES` 指定；缺少样本时相应测试按项目逻辑跳过。

## 工程结构

| 路径 | 内容 |
| --- | --- |
| `app/src/main/java/` | Kotlin 主界面、屏幕采集/识别、出牌建议、状态统计和可选手势服务 |
| `app/src/main/assets/` | 视觉、叫牌和策略模型，模板与底牌数据 |
| `app/src/test/` | JVM 单元与样本回归测试 |
| `export_android_models.py` | 从桌面模型导出或复制 Android 资源的辅助脚本 |
| `licenses/` | Android 版所用开源库的许可与通知；见[资源来源记录](ASSETS.md) |

项目作者有权授权的 Android 代码沿用仓库 [AGPL-3.0-only](../LICENSE)；第三方模型、库、素材仍适用各自原始许可，见 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)、[MODEL_SOURCES.md](../MODEL_SOURCES.md)。
