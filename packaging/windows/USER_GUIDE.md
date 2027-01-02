# HOK-DouDizhuPilot · Windows v65.32 CPU 免安装版

解压完整 ZIP，再双击 **HOK-DouDizhuPilot.exe**。请保留同级 app、runtime 和 support 目录。适用于 Windows 10/11 x64；无需单独安装 Python，若缺 Microsoft Visual C++ x64 运行库，启动器会提供[微软官方下载说明](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist)。

- **Auto（推荐）**：不强制下载 GPU；GPU 已装且可用才使用，否则自动用 CPU。
- **CPU（通用）**：内置 PyTorch CPU。常规 WP 与残局搜索无需 CUDA。
- **GPU（可选增强）**：可加速模型推理、训练和 ADP 前瞻。用户确认后才下载安装约 2.63 GB 官方 CUDA 轮子，额外运行环境约4–5 GB，安装与缓存需要至少12 GiB可用磁盘；此发布版尚未实机安装验证 GPU。

Windows 端连接 MuMu 模拟器，需要用户自行获得官方 [Android SDK Platform-Tools](https://developer.android.com/tools/releases/platform-tools) 并配置 ADB 和 MuMu 路径。正常使用不用另备截图。建议仅用于受控环境学习、测试和复盘；联机辅助自动化可能违反游戏规则。本项目与腾讯及游戏官方无关。

本机已验证缺 VC 组件模拟、CPU/Auto/GPU 未装检查、Tkinter GUI、WP/ResNet 3+3 权重、叫牌模型和 YOLO 离线推理及三个工作脚本；未在另外一台全新 Windows 完整测试，未执行联机游戏操作、GPU 实机安装或训练。训练需要用户有授权的图片；OCR/ONNX Runtime 为可选依赖，叫牌使用 OpenCV DNN。

[对应源码](https://github.com/2574886742swl-byte/HOK-DouDizhuPilot/tree/windows-v65.32) · [许可](support/LICENSE) · [第三方声明](support/THIRD_PARTY_NOTICES.md) · [运行时来源](support/RUNTIME_NOTICES.md)
