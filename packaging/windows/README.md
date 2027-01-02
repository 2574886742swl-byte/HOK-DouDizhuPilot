# Windows 便携 CPU 版构建

版本 v65.32，Windows x64，CPython 3.15.2。目录提供对应的 C# 启动器、GPU 可选安装器、固定依赖与源码构建脚本。

普通用户推荐下载 Release ZIP。开发者准备 [官方 CPython 3.15.2 Windows 完整安装](https://www.python.org/downloads/release/python-3152/)（含 Tkinter）、.NET Framework C# 编译器、Microsoft VC x64 运行库，在仓库根目录运行：

    py -3.15 packaging/windows/build_portable.py --python-base "Python 3.15.2 安装目录" --output ".\windows-build" --cache ".\wheel-cache"

requirements-lock.json 指定精确的官方发行文件、SHA-256 和源码地址。脚本构建独立 app、runtime/cpu、support 和 EXE；不修改系统 Python。发布包使用已查证的安装库文件与官方 CPU PyTorch wheel 构建；没有声称重新编译能逐字节一致。

测试启动器可使用 --probe auto、--probe cpu、--probe gpu（未安装 GPU 则退出失败）。当前发布版已在本机离线验证。完整运行时许可见 RUNTIME_NOTICES.md、根目录第三方声明。
