# eyolo · YOLO视觉检测（易语言 x86 支持库）

这是易语言 32 位旧版支持库的维护仓库，内置 C/C++ ONNX 推理引擎，支持库对易语言提供 `视觉_` 系列命令。此仓库不包含后续的 `YOLO_x64` 跨进程工程，不需要 ONNX Runtime 或 OpenCV。可选 GPU 路径通过 Windows DirectML/D3D12 运行；没有合适的 DirectML 后端时用 CPU。是否支持某个模型取决于算子、输入输出及任务类型，不等同于通用 ONNX 运行时。

## NVIDIA GPU 兼容性说明

作者没有 NVIDIA 显卡，**没有在 NVIDIA 显卡上完成实际测试**。GPU 后端只做过基础适配；已完成的显卡实测使用的是 Intel Arc（I 卡）。因此，不能保证 NVIDIA 显卡能够直接使用，也不能保证其驱动、DirectML/D3D12 路径或不同模型都兼容。请将 NVIDIA GPU 支持视为**未经验证**，不要把基本适配当成已通过 NVIDIA 实机验证。CPU 路径单独提供，但 NVIDIA 设备上的具体行为仍需自行测试。

## 安装 Release

| 文件 | 放置位置 |
|---|---|
| `YOLO视觉检测.fne` | 易语言 `lib\` |
| `YOLO视觉检测_static.lib` | 使用 VC98 链接器时，原名放易语言 `static_lib\` |
| `YOLO视觉检测_static_modern.lib` | 使用较新的 MSVC 链接器时，复制并改名为 `YOLO视觉检测_static.lib`，再放入易语言 `static_lib\` |

先备份已有文件，退出易语言再替换；两种静态库二选一。重开 IDE 后在「支持库配置」启用。已有工程需重新编译，旧的静态 EXE 不会更新。文件名及库接口文本沿用旧版 GBK，建议在 ANSI 代码页为 936 的 Windows 上使用。Release 不带应用、测试图片、模型或第三方 DLL。模型权重请从有授权的来源另行获取。

## 从源码重新构建

需要 **Python 3.9+、MSVC x86 工具链、带 `DirectML.h` 的 Windows SDK、易语言 5.95 随附 C++ EDK**。已验证 MSVC 19.52.36725 / Windows SDK 10.0.28000.0。EDK 指向易语言安装目录下 `sdk\cpp\elib`，不要用项目旧副本。仓库不再分发 EDK 原文件、MSVC 或 Windows SDK；`tools/edk-compat.json` 包含本项目对 EDK 的适配差异，脚本自动在 `build/edk/` 生成并核对适配后的文件。原版 EDK 文件校验不匹配时脚本会停止，不会修改安装目录。

在 **x86 Native Tools Command Prompt for VS** 打开仓库目录：

```bat
python build.py all --edk "C:\你的易语言安装路径\sdk\cpp\elib"
python build.py smoke --vc98 "C:\你的易语言安装路径\linker\VC98linker"
python build.py tests
build\tests\test_ops.exe
build\tests\test_post_decode.exe
build\tests\test_detect.exe "C:\模型\yolo11n.onnx" "C:\图片\样本.jpg"
```

便携 MSVC 可给构建命令加 `--msvc "J:\msvc\vctools" --sdk "J:\Windows Kits\10" --sdk-version 10.0.28000.0`，替换为实际路径。`smoke` 不带 `--vc98` 时只验动态库和现代静态库。`all` 等价于顺序运行 `prepare` → `dynamic-a/b/c` → `fne` → `static-a/b/c` → `libs`。产物在 `output/`；仅需重新打包时也应完整重建，避免混入旧 `.obj`。`tests` 另外构建算子、后处理和 CPU 模型台架。不安装支持库也能运行这些台架。

## 维护入口

| 路径 | 用途 |
|---|---|
| `src/lib/yolo_lib.c` | 易语言命令、类型、常量、调用和错误处理；变更命令时保持描述表与函数表同序 |
| `src/lib/stdafx.h`、`deffile` | 库标识、版本、GBK 元数据和 `GetNewInf` 导出 |
| `src/engine/ymodel.c`、`yonnx.c` | 图加载、形状推导和调度；算子见 `yops_*`，结果解码见 `ypost.c` |
| `src/engine/ybackend_dml.cpp`、`ygpu.cpp` | 可选 DirectML/D3D12 路径；新增算子不能只改 GPU 或只改 CPU 后就宣称两条路线都支持 |
| `src/engine/e_crt_*`、`v98_math.c` | 两种静态库的 CRT/数学兼容代码；改动后分别链接并运行台架 |
| `tests/fne_smoke.c` | 动态加载、40 条命令元数据计数、两类静态链接及 `视觉_取版本` 冒烟 |

旧源码包含 GBK 文件和保留原样的 UTF-8 文件；不批量转码，不改库 GUID 和已有命令索引。整理版的代码改动限于去除机器专属的调试落盘、补齐函数声明和修正 DirectML 诊断格式参数。构建脚本不依赖原桌面源码，也不安装或替换系统里的库。测试只覆盖本次实际执行的路径：CPU 算子/后处理、单个真实 YOLO 模型推理及 ABI 冒烟；未重新验证全部模型、GPU 路径和易语言 IDE 全功能回归。旧源码仍有编译警告，请勿将它称为零警告构建。

## 许可

本项目新增及自有源码按 [MIT](LICENSE) 发布。移植自 [QiuMr/tiny-yolo-cpp](https://github.com/QiuMr/tiny-yolo-cpp) 的部分保留 [上游 MIT 声明](THIRD-PARTY-LICENSES/tiny-yolo-cpp.txt)；stb 头文件保留其内嵌双许可。易语言 EDK 和 Windows SDK 是外部构建依赖，遵循各自授权，不纳入本项目 MIT 授权。没有随仓库分发第三方模型、照片、运行库安装包或 x64 工程。
