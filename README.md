# HOK-DouDizhuPilot · 王者荣耀斗地主 AI 助手

**HOK-DouDizhuPilot** 是面向《王者荣耀》（Honor of Kings，简称 HOK）斗地主玩法的非官方项目，与游戏官方无隶属关系。它把一张斗地主牌桌截图变成可检查的牌面识别结果和候选出牌建议。它面向 Windows，用 Tkinter 把截图识别、策略选择、训练样本采集和离线评测放在同一个控制台。当前源码版本为 **v65.29**。


## Windows 和 Android 选哪个？

| 平台 | 入口 | 用途 |
| --- | --- | --- |
| Windows v65.29 | [桌面控制台](hok_ddz_gui.pyw) · 见下方截图试跑 | 在电脑上识别、复盘、训练和离线评测 |
| Android 2.5.0 | [完整 Android 源码及构建指南](android/README.md) · [下载 Android 2.5.0 APK](https://github.com/2574886742swl-byte/HOK-DouDizhuPilot/releases/download/android-v2.5.0/HOK-DouDizhuPilot-Android-2.5.0.apk) | Android 8.0+ 的 ARM 手机上本地识别牌面、显示悬浮建议，无需 Windows 或 ADB |

## 第一次使用：先跑一张截图

首次下载时，打开[项目仓库](https://github.com/2574886742swl-byte/HOK-DouDizhuPilot)并克隆或下载 ZIP。已有本地副本可直接在其根目录打开 PowerShell。需要 Python 3（包含 Tkinter）和一张自己的横屏斗地主截图；这一步不需要手机、ADB 或游戏账号。

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy opencv-python
.\.venv\Scripts\python.exe core\hok_ddz_auto.py --test-image "你的截图.jpg" --templates .\templates
```

打开桌面控制台：

```powershell
.\.venv\Scripts\python.exe hok_ddz_gui.pyw
```

在“路径与环境”设置里选择自己的截图来源、模板和模型目录。需要从已授权的安卓设备实时取图时，请另行安装 [Android SDK Platform-Tools](https://developer.android.com/tools/releases/platform-tools)，配置 `adb.exe`，再用 `adb devices` 确认设备。想先看识别和策略输出、不点击屏幕时，在根目录运行：

```powershell
.\.venv\Scripts\python.exe core\hok_ddz_auto.py --templates .\templates --dry-run
```

## 主要功能

- **识别牌桌：** 检测手牌、上下家出牌区和回合提示；使用 OpenCV 模板，可选 YOLO 和 OCR。画面比例、主题和游戏版本会影响准确度。
- **选择策略：** 提供启发式规则与可选的 DouZero WP/ADP、ResNet 等模型。建议是模型评估，不保证胜率。
- **训练与复盘：** 从自己的截图采集 YOLO 样本、检查标注和疑难样例；使用工具脚本评估叫牌、残局、模型组合及隐藏手牌推断。
- **按需装依赖：** 基础识别使用 NumPy、OpenCV；PyTorch 用于深度策略模型，Ultralytics 用于 YOLO 训练/推理，部分 ONNX 推理和 OCR 路径分别需要 ONNX Runtime、RapidOCR。只做基础截图测试无需全部安装。

## 目录

| 路径 | 内容 |
| --- | --- |
| `hok_ddz_gui.pyw` | Windows 图形控制台 |
| `core/` | 识别、出牌策略、ADB 控制和 YOLO 训练脚本 |
| `tools/` | 模型评测、胜率校准、样本生成、疑难样例检查等工具 |
| `models/` | 出牌、叫牌、视觉、隐藏手牌推断模型及校准参数 |
| `templates/` | 供 OpenCV 匹配的牌面数字与点数小图 |
| `data/` | 隐藏手牌推断用的数值训练与测试样本 |
| `yolo_dataset/` | 15 类牌面类别定义、数据清单和数字标注；不含原始整屏图 |

## 数据和使用边界

仓库保留 **1,135 份训练标注和 65 份验证标注**。它们记录牌面类别与归一化位置，不是完整的 YOLO 训练集。复现训练时，请把自己的同名授权图片放在 `yolo_dataset/images/train` 和 `images/val`，或重新采集并生成匹配的图像与标签。可运行 `core/train_yolo_ddz.py --help` 查看选项。

设备和推送配置、签名密钥、运行日志、整屏截图、历史打包件及 ADB 可执行文件不随仓库分发。请仅加载可信的模型文件；使用第三方模型和设备工具时遵循其各自的许可。建议用于个人离线复盘和受控环境研究；在联网游戏中使用自动操作可能违反游戏规则。

## 开源许可与模型来源

本项目贡献者有权授权的代码采用 **AGPL-3.0-only**：[项目许可全文](LICENSE)。第三方模型和改编代码继续受其原许可证约束。请参阅 [第三方许可与作者归属](THIRD_PARTY_NOTICES.md)、[模型来源、哈希与复现记录](MODEL_SOURCES.md) 和 [上游原始许可证](LICENSES/)。其中列明仍待确认的再分发许可及历史训练材料；公开仓库不等同于对所有第三方材料重新授权。
