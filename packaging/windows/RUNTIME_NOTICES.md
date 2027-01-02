# Windows v65.32 第三方运行时出处与许可

各 Python 包原许可证与通知保留在 runtime/cpu/Lib/site-packages 的 dist-info 及包目录。requirements-lock.json 记录 43 项依赖的确切官方分发文件、SHA-256、对应源码地址以及可用的源码包哈希。

- CPython 3.15.2：PSF 与第三方许可见 runtime/cpu/LICENSE.txt、[官方第三方许可资料](https://github.com/python/cpython/blob/v3.15.2/Doc/license.rst) 和 [对应源码](https://github.com/python/cpython/tree/v3.15.2)。原始 Windows 发行版及构建依赖见官方 Python 发布页和 [PCbuild](https://github.com/python/cpython/tree/v3.15.2/PCbuild)。
- PyTorch 2.14.1+cpu 与 torchvision 0.29.1+cpu：原始官方 wheel，保留所有原始许可与通知；源码见 [PyTorch](https://github.com/pytorch/pytorch/tree/v2.14.1)、[torchvision](https://github.com/pytorch/vision/tree/v0.29.1)。
- Ultralytics、ultralytics-platform、ultralytics-thop（AGPL-3.0）及 certifi（MPL-2.0）：原始 Python 源码、许可和通知保持不变，确切对应上游源码 tar.gz 及校验值列于依赖锁。
- OpenCV Python 5.1.0.95：保留原 LICENSE 和 LICENSE-3RD-PARTY，锁文件记录源码。项目不使用的独立视频解码 FFmpeg DLL 不随包分发；图像识别已在剔除后复测。
- nvidia-ml-py 是 BSD 许可 Python 绑定（版权与条款保留在 pynvml.py 头部），不是 CUDA 运行库。
- Microsoft Visual C++ Runtime 与 .NET Framework 由目标电脑自行取得，Microsoft DLL 不随 ZIP 分发。启动器验证本机 Microsoft 运行库版本与来源，并在自身目录准备 NumPy/ONNX 所需的别名，不修改系统。仅在缺失时从[微软官方下载说明](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist)安装或更新。ADB、CUDA 扩展也不随包分发。

项目自有代码仍采用 AGPL-3.0-only，第三方原许可证继续有效。模型权重、游戏素材和单独再分发授权的不确定性以根目录 THIRD_PARTY_NOTICES / MODEL_SOURCES 为准。
