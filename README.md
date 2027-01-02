# HOK-DouDizhuPilot · 王者荣耀斗地主 AI 助手

面向《王者荣耀》斗地主玩法开发的非官方跨平台 AI 助手。结合计算机视觉和斗地主博弈模型，提供实时牌面识别、叫牌与出牌决策、对局辅助、战绩记录及 AI 模型评测。

项目分为两个独立版本：**Windows 端连接 MuMu 模拟器**中的安卓游戏，**Android 端直接运行在手机上**。无需手动准备截图才能使用。

## 下载与版本

| 版本 | 运行方式 | 下载与源码 |
| --- | --- | --- |
| **Windows v65.32** | Windows 电脑 + MuMu 模拟器 | **[下载 Windows CPU 免安装 ZIP](https://github.com/2574886742swl-byte/HOK-DouDizhuPilot/releases/download/windows-v65.32/HOK-DouDizhuPilot-Windows-CPU-v65.32.zip)** · [源码 ZIP](https://github.com/2574886742swl-byte/HOK-DouDizhuPilot/archive/refs/heads/main.zip) |
| **Android 2.5.0** | Android 8.0+（ARM64 / ARMv7）手机独立运行 | **[下载 Android APK](https://github.com/2574886742swl-byte/HOK-DouDizhuPilot/releases/download/android-v2.5.0/HOK-DouDizhuPilot-Android-2.5.0.apk)** · [源码与构建指南](android/README.md) |

> 本项目与腾讯及王者荣耀官方无隶属关系。项目含可选自动操作功能，建议仅用于受控环境中的学习、算法测试和复盘。正式联机对局中的辅助识别和自动操作可能违反[腾讯游戏许可及服务协议](https://game.qq.com/contract.shtml)，并导致账号处罚。AI 输出不保证胜率。

## 主要功能

- **视觉识别：** 识别手牌、对手出牌区、地主身份和回合状态，支持 OpenCV 模板、YOLO11n 与可选 OCR。
- **AI 策略：** DouZero WP、ADP 和 ResNet 模型配合叫牌模型、合法牌型判断与残局搜索，提供决策建议。
- **对局辅助：** 根据实时画面提供辅助信息，含可选操作功能。模型判断和识别结果可能存在误差。
- **记录与复盘：** 记录对局数据和疑难样本，用于分析模型表现。
- **训练与评测（Windows）：** 支持视觉样本标注与训练、模型组合评测、叫牌与残局测试、隐藏手牌推断研究。

## Windows 版使用说明

Windows 版不是王者荣耀的原生 PC 客户端，而是在电脑上运行的图形控制台，通过 MuMu 模拟器和 Android 调试工具与安卓环境配合使用。

### 环境准备

- Windows 电脑、MuMu 模拟器。
- 免安装 ZIP 自带 Python 3.15.2 CPU 运行环境。系统需已装 [Microsoft Visual C++ x64 运行库](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist)，缺失时启动器会提示微软官网下载。只有自行从源码运行时才需单独安装 Python。
- [Android SDK Platform-Tools](https://developer.android.com/tools/releases/platform-tools) 提供的 ADB。仓库没有附带 ADB 可执行文件，请从可信来源自行安装。
- 基础识别依赖 NumPy、OpenCV；深度策略模型需要 PyTorch。YOLO 训练/推理、ONNX 和 OCR 可根据需要安装 Ultralytics、ONNX Runtime、RapidOCR；选择与 Python 版本兼容的依赖。

### 免安装版（推荐）

下载 CPU 免安装 ZIP 并完整解压，双击 **HOK-DouDizhuPilot.exe**。建议直接选择 Auto 或 CPU，不必安装 GPU 组件。GPU 增强由用户主动选择确认后下载约 2.63 GB 的官方 CUDA 扩展。常规 WP 与残局搜索不依赖 CUDA；GPU 可加速神经网络推理、训练和 ADP 前瞻。GPU 增强尚未实机安装测试。请保留 app、runtime、support 目录，此包不是单文件 EXE。MuMu 和官方 ADB 由用户自行准备，控制台配置对应路径。

### 从源码启动（开发者）

解压上方源码 ZIP，在项目根目录打开 PowerShell：

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy opencv-python
.\.venv\Scripts\python.exe hok_ddz_gui.pyw
```

基础依赖即可启动并进行模板识别测试；使用深度模型和训练功能时，再按上面的依赖说明安装对应库。在控制台的「路径与环境」中设置项目模型、模板及 ADB 路径。通过 MuMu 提供的安卓环境获取画面，不需要自己预先截屏。建议先在受控测试环境确认识别结果。

完整 Windows 打包源码和依赖：[packaging/windows](packaging/windows/README.md)。

## Android 版使用说明

Android 版（HokDDZHelper Pro）是原生安卓应用，不需要 Windows、MuMu、ADB 或 Python。

1. 下载上方 APK 并安装。系统要求 Android 8.0 及以上、ARM 架构。
2. 打开应用，按系统提示授权所需的屏幕捕获、悬浮窗权限。无障碍服务为可选权限，只有确有必要时才授权，可随时撤销。
3. 手机端在本地执行模型推理，通过悬浮窗展示结果和建议，无需另外准备截图。

同一包名覆盖安装需要一致的签名；如遇签名冲突，请先备份数据。完整 Kotlin 源码、Gradle 构建配置、运行模型和授权说明位于 [android/](android/README.md)，与 Windows 版独立。

## 项目结构

| 路径 | 内容 |
| --- | --- |
| `hok_ddz_gui.pyw` | Windows 图形控制台入口 |
| `core/` | Windows 识别、AI 决策、设备控制和视觉训练 |
| `tools/` | Windows 模型评测、复盘、校准及研究工具 |
| `models/`、`templates/` | Windows 模型和视觉模板 |
| `data/`、`yolo_dataset/` | Windows 数值训练数据与牌面标注 |
| `android/` | Android 独立工程，包括源码、模型、测试与构建说明 |
| `packaging/windows/` | Windows 便携启动器、固定依赖、构建和测试脚本 |

## 进阶：可选的离线识别测试

这不是第一次使用的必需步骤。需要单独检查识别算法时，可使用自己有权使用的横屏截图，完全离线测试，不需要连接设备或启动游戏：

```powershell
.\.venv\Scripts\python.exe core\hok_ddz_auto.py --test-image "你的截图.jpg" --templates .\templates
```

项目包含 1,135 份训练标注和 65 份验证标注，不含完整训练图像。复现训练可自行准备有权使用的对应图片，详细选项见 `core/train_yolo_ddz.py --help`。整屏截图、运行日志、设备与推送配置、签名密钥、历史打包件均不随仓库分发。

## 开源许可与模型来源

项目贡献者有权授权的代码使用 [AGPL-3.0-only](LICENSE)。第三方代码、模型、库、素材继续受其原许可约束；项目开源不代表获得游戏内容或商标的授权。

- [第三方许可及作者归属](THIRD_PARTY_NOTICES.md)
- [模型来源、哈希和复现记录](MODEL_SOURCES.md)
- [上游原始许可证](LICENSES/)
- [Android 资源来源与依赖许可](android/ASSETS.md)

相关记录保留了仍待确认的模型权重再分发许可及历史训练材料。请遵守第三方许可证及适用规则。
