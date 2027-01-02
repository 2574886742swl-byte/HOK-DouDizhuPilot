# Android 运行时资源与第三方通知

此记录针对 Android 2.5.0 的实际资源。Android 的 ONNX 导出副本和桌面 checkpoint不是同一文件，应按下表校验，不要混用两套哈希。转换流程参见 [export_android_models.py](export_android_models.py)；原始作者、原始模型、源码与尚待确认事项见 [仓库模型来源](../MODEL_SOURCES.md) 和 [第三方通知](../THIRD_PARTY_NOTICES.md)。

- `wp/`、`adp/`：来自 DouZero 方案的三角色 ONNX 导出。原项目代码采用 Apache-2.0，原作者对外链权重单独再分发的适用范围尚无独立确认；转换不创造新的授权。
- `resnet/`、`bid_sl.onnx`：AlphaDou / DouZero-ResNet 系模型和转换所得副本，保留相应的 GPL-3.0 上游许可。叫牌模型仅移除了六处导出时的本机调试路径，图运算、14 项初始化张量及常量未变。
- `yolo/ddz_yolo.onnx`：YOLO 识别模型导出，沿用 Ultralytics AGPL-3.0 及根目录的模型来源说明，不为游戏素材或训练数据重新授权。
- `templates/` 底下是牌面模板，`bottom_ranks.bin` 是底牌数据，未单独向使用者授予第三方游戏内容的权利。

## 随 Android 版本提供的库

[ONNX Runtime Android 1.22.0](https://github.com/microsoft/onnxruntime/tree/v1.22.0) 使用 MIT 许可，见 [MIT 原文](licenses/ONNX-Runtime-LICENSE.txt) 及其[第三方通知](licenses/ONNX-Runtime-ThirdPartyNotices.txt)。Kotlin、AndroidX 与 Gradle Wrapper 含依各自 Apache-2.0 许可提供的组件，附 [Apache-2.0 全文](licenses/Apache-2.0.txt)；完整依赖版本参见 Gradle 构建文件。本仓库的 AGPL 许可不替代它们的原有许可。

## 资源 SHA-256

| 文件（相对于 `app/src/main/assets/`） | SHA-256 |
| --- | --- |
| `adp/landlord.onnx` | `53efb976e4c7d5744c910a0e2835a449d8f73477483782efa303cdb29f87915e` |
| `adp/landlord_down.onnx` | `f682c472470f511ce6f7374e2ecfcc0e6737cd856f81f75522710efb496c6a13` |
| `adp/landlord_up.onnx` | `dd2056bdfbd8d96ffc642f3986f720ec50779700472c795d981c0411c5de09af` |
| `bid_sl.onnx` | `edc58ff4babcb068cf0ca05c65c4254c4b7b5fe796e1d9c0059e836a41ca35bd` |
| `bottom_ranks.bin` | `85d7d385316d6dd35348dd5f25bd8e2757a08a50cb905ae0434ad1836c1b73e2` |
| `resnet/landlord.onnx` | `e77f8d4d214c5209dd76bc5835ce0d37a608294ee18c58318430cb2099a280df` |
| `resnet/landlord_down.onnx` | `3e68cf8557811e1927ae8784699b28df13a2c6c3a8d351efa7034d8d2a052547` |
| `resnet/landlord_up.onnx` | `3b879243c143fbbd90b1d0f37e0443544153004a992c922cdf83f8b116174c4d` |
| `wp/landlord.onnx` | `ea26179c7131bea592fbc982dbb6f4a3ffdd1eb7bb259a81b7eac2a951cc3cf0` |
| `wp/landlord_down.onnx` | `a1a3e4053eb1e13b4c949a886277eaa6d00fd2f719fc96c939ce9698eb23464b` |
| `wp/landlord_up.onnx` | `0ae5cea05bed55f649968d790cc3aa2fa5ffde5621c80e29632831578b809227` |
| `yolo/ddz_yolo.onnx` | `eb76f99ae3b62f883767281859de890a1730f0ce3c699ee88497e099901fac6f` |
