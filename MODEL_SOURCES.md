# 模型来源、核验与复现 / Model sources

审计对象：公开仓库 HOK-DouDizhuPilot（v65.29，首次完整发布提交 `66f85b835c9158d2498320ef2987930aa5b0edb2`）。下列 Git blob SHA-1 可用 `git hash-object --no-filters <path>` 验证，它不同于普通文件 SHA-1；二者不可混用。许可与证据说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 1. DouZero WP / ADP：6 个权重

[官方 DouZero 源码固定版本](https://github.com/kwai/DouZero/tree/718a5c920bf3361e34178a38f3b80458e176b351) · [源码 ZIP](https://github.com/kwai/DouZero/archive/718a5c920bf3361e34178a38f3b80458e176b351.zip) · [官方预训练模型说明及下载链接](https://github.com/kwai/DouZero/blob/718a5c920bf3361e34178a38f3b80458e176b351/README.md#step-1-generate-evaluation-data)。

六个本地权重的 SHA-256 与 [palemoky/douzero-baselines](https://huggingface.co/palemoky/douzero-baselines/tree/main/checkpoints) 中对应 WP/ADP 权重的 LFS 内容哈希全部匹配。该镜像自述为 DouZero 基线镜像，声明 Apache-2.0；官方代码也为 Apache-2.0。**已找到对应内容及强出处证据，但镜像声明不是权利人的独立明确授权。** 目前未核实官方网盘每个原文件的哈希及其单独的权重再分发条款，不能把所有权重当然视为已明确授权。官方模型包若带附加条款，应以权利人的原文为准。取得进一步许可证明前，不应把镜像声明当作完整权利清查结果。

| 本仓库路径 | 镜像原路径（`checkpoints/` 下） | SHA-256 |
|---|---|---|
| `models/wp/landlord.ckpt` | douzero_WP/landlord.ckpt | `132e26479fcb69f457ddbf1ad32a7bdc3aa73cde80a28cc91f29a62c6075955a` |
| `models/wp/landlord_up.ckpt` | douzero_WP/landlord_up.ckpt | `b849ea518e66f088d635d3a29956da880f7b5ca89fabc5f70fc356c106ca6a15` |
| `models/wp/landlord_down.ckpt` | douzero_WP/landlord_down.ckpt | `964720faf583f4905662c94aaf73b1a97352b76ae3686fcc949beabbacdd95d1` |
| `models/adp/landlord.ckpt` | douzero_ADP/landlord.ckpt | `6f2971813495e9c509cbd4a101213c49587472942fa0f018d04c139a6a647c2d` |
| `models/adp/landlord_up.ckpt` | douzero_ADP/landlord_up.ckpt | `7fb7c495ff095db2ddadd8f9f8fd53cad840211578dabc83bbcc8d75085f843e` |
| `models/adp/landlord_down.ckpt` | douzero_ADP/landlord_down.ckpt | `c173dbe30258f19b6392c30ab1e330b6b3090bbd9ccdc89a9b18123a6ab6e2d9` |

## 2. DouZero-ResNet：3 个权重

下列 Git blob SHA-1 与 [AlphaDou baseline/best](https://github.com/RuBP17/AlphaDou/tree/13e740c08c3b653c2bef6ca345fc8fa6adc7d362/baseline/best) 和 [EdwardPooh/douzero-resnet-2.0 的同名目录](https://github.com/EdwardPooh/douzero-resnet-2.0/tree/85afd773abd01c411f543d6ade5b99a4fde327d2/Douzero_Resnet/baseline/best) 完全一致，两仓库均发布 GPL-3.0 许可文本。本项目不声明自己训练了这些权重。按照该上游许可处理；尚未验证其历史训练种子、运行配置以及是否存在附加权重许可。

| 本仓库路径 | Git blob SHA-1 |
|---|---|
| `models/resnet/landlord.ckpt` | `b63e0cc0f0a4fec9a3b318d457ff6f58fadbce21` |
| `models/resnet/landlord_up.ckpt` | `6556b884a5253518c0fa4dacb7b142f99ba74818` |
| `models/resnet/landlord_down.ckpt` | `81693023e54f36731f697f2e089c16e7c411bad7` |

对应上游源码获取：[AlphaDou 源码 ZIP](https://github.com/RuBP17/AlphaDou/archive/13e740c08c3b653c2bef6ca345fc8fa6adc7d362.zip) · [EdwardPooh 源码 ZIP](https://github.com/EdwardPooh/douzero-resnet-2.0/archive/85afd773abd01c411f543d6ade5b99a4fde327d2.zip) · [Vincentzyx 源码 ZIP](https://github.com/Vincentzyx/Douzero_Resnet/archive/7f8c1c0cb6187b9698c9d23ba33ac50dc31b949e.zip)。兼容推理的本地实现见 `core/hok_ddz_auto.py`；上游训练源码在这些固定来源中，不将这些链接描述成已经完整复现所有历史训练。

## 3. AlphaDou SLModel 调用模型：1 个转换权重

- 本仓库文件 `models/bid/bid_sl.onnx`：Git blob `8037d359ea84d2dfaeae2ad2b3d00b3473475995`。
- 原始来源：[AlphaDou SLModel](https://github.com/RuBP17/AlphaDou/tree/13e740c08c3b653c2bef6ca345fc8fa6adc7d362/baseline/SLModel)，`bid_weights_new.pkl` Git blob `955beab580925b281149d2a80bb5094feab5dbb9`，GPL-3.0 上游。
- 原始网络：[BidModel.py / Net2（含 Vincentzyx 署名）](https://github.com/RuBP17/AlphaDou/blob/13e740c08c3b653c2bef6ca345fc8fa6adc7d362/baseline/SLModel/BidModel.py)，源码 blob `e12e39aa7e6beaeebce20d23a4c4e11bdb3e01bb`。
- 证据：从上游原始 pkl 以 PyTorch 安全的 `weights_only=True` 模式读取 12 个参数张量，与现有 ONNX 的逐元素数值全部精确一致。历史 ONNX 记录 PyTorch 2.15.0+cpu、opset 18，输入 x 为 batch×60，输出 values 为 batch×1；上传版本清理了六处调试元数据本机路径，没有修改模型算子、参数或输出定义。
- 现存项目目录中未找到历史转换程序 `export_alphadou_onnx.py`；新增工具 [tools/export_bid_model_onnx.py](tools/export_bid_model_onnx.py) 是按已核对的上游 `Net2` 重新编写的**复现程序**，自身代码按 AGPL-3.0-only，调用的上游源码及权重保留 GPL-3.0。它校验原文件哈希，不覆盖已有模型；生成的 ONNX 序列化/调试信息可能不同，但参数和推理语义应等价。

从本仓库根目录执行（需要 PyTorch、ONNX 和 Git；仅加载已经校验的上游文件）：

```powershell
git clone https://github.com/RuBP17/AlphaDou.git AlphaDou-source
git -C AlphaDou-source checkout 13e740c08c3b653c2bef6ca345fc8fa6adc7d362
python -m pip install torch onnx numpy
python tools/export_bid_model_onnx.py --upstream AlphaDou-source --output bid_sl.reproduced.onnx
```

验证：在独立临时目录实际运行新工具，ONNX 结构检查通过，12 个上游参数张量完全一致，并与原模型对 10 组确定性随机测试输入比较，最大输出绝对差为 0.0。此项只证明转换复现，不证明完整历史训练过程已复现。

## 4. YOLO11n 牌面视觉模型：2 个权重

| 文件 | Git blob SHA-1 |
|---|---|
| `models/yolo/ddz_yolo.pt` | `aa8923920327acfd0ba2e9e4d5b5558ec744a172` |
| `models/yolo/ddz_yolo.onnx` | `57882baf022800d8b62c6ef848f6c4b699d8183d` |

两个模型文件内嵌 Ultralytics/AGPL-3.0、Ultralytics v8.4.220 元数据，ONNX 为 YOLO11n 训练结果的导出模型。<https://github.com/ultralytics/ultralytics/tree/v8.4.220> · [该版本源码 ZIP](https://github.com/ultralytics/ultralytics/archive/refs/tags/v8.4.220.zip) · [官方模型许可说明](https://www.ultralytics.com/license)。

本项目训练入口为 `core/train_yolo_ddz.py`（YOLO、训练、ONNX 导出），含数据配置 `yolo_dataset/data.yaml`、1200 份数字框标注及类别定义。整屏原图及用户设备信息未发布；现有仓库不具备逐像素复现历史检查点的完整训练输入、全部原始配置和日志。公开模型的再分发仍应依适用的 AGPL-3.0 义务处理，原始训练数据权利需另行核实，不属于本文件的授权范围。

## 5. 暗牌信念网络 / 自博弈数值数据

根据仓库中 `tools/gen_belief_data.py`、`tools/train_belief.py`、`tools/calibrate_platt.py` 的设计，下列为项目自博弈训练及评估所用的数据、信念模型及校准参数。未发现完整第三方训练数据库或运行日志随这些文件分发。现有生成/训练程序可供复现新的样本；尚未独立证明所有历史数据、权重和训练参数的完整可追溯性。

| 文件 | Git blob SHA-1 |
|---|---|
| `models/belief/belief_net.pt` | `5f3d3b9690bc46041eaf91e2001d65181786c9d9` |
| `models/belief/belief_net_v2.pt` | `7184dc18bd174c273c59924aae71096ea4a30f53` |
| `models/platt_calib.json` | `a7277029a024e5cb04d006256230a9ae6965fe21` |
| `data/belief_10k.npz` | `ceb88986171b848a0b692fd6107f2f7da76bd374` |
| `data/belief_test.npz` | `79cf25c0347f5579a7077fcc243d4a85cd0bc599` |

项目贡献者有权授权的生成/训练工具源代码采用 AGPL-3.0-only；上游模型和数据的权利不会因此消失。

## 未完成的权利核验

1. 向权利人原始下载说明或原始发行包核实 WP/ADP 权重的单独再分发许可；如无法核实，应停止单独随项目发布这些权重，改为从合法上游获取，并处理仍含模型的公开历史。
2. 对 AlphaDou/ResNet 的原始权重许可和全部相应源码材料、YOLO 的适用相应源码及训练材料继续检查。不能仅凭上游链接、目录哈希相同或项目已采用 AGPL 就保证所有合规义务全部履行。
3. 项目保留现有功能；本次未删除权重、改写历史、公开私有训练原图或个人配置。公开代码许可不授予第三方素材、商标或数据使用权。

## Windows v65.32 发布补记

Windows 叫牌 ONNX 现采用与 Android 2.5.0 相同的脱敏文件：Git blob 34ffbbad70bb5e31842d50cd5916cff402f413cd，SHA-256 edc58ff4babcb068cf0ca05c65c4254c4b7b5fe796e1d9c0059e836a41ca35bd。仅移除六处调试路径，参数、图和十组推理结果不变；原 GPL-3.0 许可不变。新增 templates/bottom_ranks.npz 包含16项底牌数值特征，不含整屏截图（SHA-256 bbd2bc448102e08cbd859a09ab06bc4a713eeac535bd1c04b6ee7caf081061ca），不改变游戏素材原权利。其余原有模型及1,200份标注不变。
