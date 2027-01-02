# 第三方许可与归属 / Third-party notices

本项目代码中**贡献者有权授权的部分**，以 [GNU AGPL-3.0-only](LICENSE) 方式许可。第三方原件、修改或转换而来的组件依其适用的原许可证及归属要求处理，不能因本仓库的项目级许可而重新授权他人的作品。本文件不是模型再授权书，也不代表已获得全部模型/训练数据的单独再分发许可。

## 随仓库分发的第三方材料

| 上游 | 归属及许可资料 | 本仓库涉及的文件 |
|---|---|---|
| [DouZero / kwai](https://github.com/kwai/DouZero/tree/718a5c920bf3361e34178a38f3b80458e176b351) | DouZero authors/contributors；源代码 [Apache-2.0 原文](LICENSES/DouZero-Apache-2.0.txt) | `models/wp/`、`models/adp/` 的 6 个权重；`core/hok_ddz_auto.py` 中兼容 DouZero 的内嵌推理和特征编码 |
| [DouZero_Resnet / Vincentzyx](https://github.com/Vincentzyx/Douzero_Resnet/tree/7f8c1c0cb6187b9698c9d23ba33ac50dc31b949e) | EdwardPooh（ResNet 实现）、Vincentzyx（训练框架改进）；[Apache-2.0 原文](LICENSES/Douzero-Resnet-Apache-2.0.txt) | `core/hok_ddz_auto.py` 中 ResNet 兼容实现的架构及上游渊源；非独立打包完整训练框架 |
| [AlphaDou / RuBP17](https://github.com/RuBP17/AlphaDou/tree/13e740c08c3b653c2bef6ca345fc8fa6adc7d362) | AlphaDou upstream contributors；[GPL-3.0 原文](LICENSES/AlphaDou-GPL-3.0.txt)；叫牌源文件明确标注 `Created by: Vincentzyx` | `models/resnet/` 3 个原始权重；`models/bid/bid_sl.onnx` 为该项目 SLModel 权重的转换版本 |
| [douzero-resnet-2.0 / EdwardPooh](https://github.com/EdwardPooh/douzero-resnet-2.0/tree/85afd773abd01c411f543d6ade5b99a4fde327d2) | EdwardPooh、Vincentzyx；[GPL-3.0 原文](LICENSES/Douzero-ResNet-2.0-GPL-3.0.txt) | `models/resnet/` 的三个权重亦分别与该仓库 `Douzero_Resnet/baseline/best/` 文件逐字节一致 |
| [Ultralytics](https://github.com/ultralytics/ultralytics/tree/v8.4.220) | Ultralytics authors/contributors；[AGPL-3.0 原文](LICENSES/Ultralytics-AGPL-3.0.txt)；[官方许可说明](https://www.ultralytics.com/license) | `models/yolo/ddz_yolo.pt` 和 `models/yolo/ddz_yolo.onnx` 的内部元数据均明确标注 AGPL-3.0；`core/train_yolo_ddz.py` 使用 Ultralytics 训练/导出接口 |

DouZero 原作者署名（见[项目 README](https://github.com/kwai/DouZero/blob/718a5c920bf3361e34178a38f3b80458e176b351/README.md)）：Daochen Zha、Jingru Xie、Wenye Ma、Sheng Zhang、Xiangru Lian、Xia Hu、Ji Liu。论文为 [DouZero: Mastering DouDizhu with Self-Play Deep Reinforcement Learning](https://arxiv.org/abs/2106.06135)。该项目也感谢社区贡献者 Vincentzyx，并注明实现受到 TorchBeast 的启发。本仓库不是这些项目的官方发布。

AlphaDou 说明其框架基于 DouZero ResNet；[AlphaDou 的 README](https://github.com/RuBP17/AlphaDou/blob/13e740c08c3b653c2bef6ca345fc8fa6adc7d362/README.md) 及 [原始叫牌源码](https://github.com/RuBP17/AlphaDou/blob/13e740c08c3b653c2bef6ca345fc8fa6adc7d362/baseline/SLModel/BidModel.py)
可供查阅。上述上游固定提交的文件树未发现独立顶层 NOTICE；如所用确切原始发行包中另外附有版权或 NOTICE，应一并保留。许可原件见 `LICENSES/`，不得删改其中的版权和法律声明。

### 变更及相应源码

- 本项目提供本地屏幕识别、ADB 输入接口、出牌整合及控制台。在 `core/hok_ddz_auto.py` 中加入了兼容上游权重的网络、特征处理与推理；不是上游代码的完整原样副本。其原创部分依 AGPL-3.0-only，第三方改编部分仍受原许可及适用的组合/发布条款约束。
- AlphaDou 原始叫牌权重转换为 ONNX（历史转换脚本未在现有目录中找到）；发布副本只清理了 ONNX 的调试 metadata 中的本机路径，未更改权重。新增重现脚本见 [MODEL_SOURCES.md](MODEL_SOURCES.md)，链接该确切原始源码。
- YOLO11n 的训练/导出入口在本仓库，模型元数据中的作者和许可证保持不变。视觉训练原始输入照片不随仓库分发；现有标注与训练脚本不等同于完整的历史训练材料。
- [GPL-3.0](https://www.gnu.org/licenses/gpl-3.0.html) 与 [AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.html) 具有相应源码提供义务，适用时应包含必要的修改、构建/安装脚本、所需的对应源文件等。其第 13 节设有 GPLv3/AGPLv3 组合的专门规则；不是对 GPL 部分一概改许可证的授权。[Apache-2.0 第 4 节](https://www.apache.org/licenses/LICENSE-2.0) 要求分发时保留适用版权声明及许可证、标注改动并保留适用的上游 NOTICE。 
- [MODEL_SOURCES.md](MODEL_SOURCES.md) 提供固定上游源码获取方式、模型核验及复现缺口。分发者需持续确保相应源码可获取；上游链接本身不代表已履行一切义务。

## 外部依赖（按需单独安装）

Python/Tkinter、NumPy、OpenCV、PyTorch、ONNX、ONNX Runtime、RapidOCR、Android SDK Platform-Tools 等通过外部渠道使用；本仓库没有将这些工具的完整包、安装器、ADB 可执行文件或 DLL 直接再分发。使用和另行打包它们时请遵守对应版本的许可。官方来源：[Python](https://docs.python.org/3/license.html)、[NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt)、[OpenCV](https://opencv.org/license/)、[PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE)、[ONNX](https://github.com/onnx/onnx/blob/main/LICENSE)、[ONNX Runtime](https://github.com/microsoft/onnxruntime/blob/main/LICENSE)、[RapidOCR](https://github.com/RapidAI/RapidOCR)、[Android Platform-Tools](https://developer.android.com/tools/releases/platform-tools)。

本项目不声称取得游戏官方或其他未明确授权的商标、数据、素材权益；这些权利不因代码许可证而转让。

## Windows v65.32 便携 CPU 版

Windows 第三方运行环境保留各自许可与通知。固定版本、下载和对应源代码见 [运行时通知](packaging/windows/RUNTIME_NOTICES.md)、[依赖锁](packaging/windows/requirements-lock.json)。启动器与构建脚本采用 AGPL-3.0-only，见 [打包文档](packaging/windows/README.md)。本包不附加 CUDA、ADB、独立 Microsoft VC DLL 或未使用的 FFmpeg DLL。原模型再分发不确定性声明保持有效。
