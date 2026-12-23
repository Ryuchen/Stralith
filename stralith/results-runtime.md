# 独立运行库回归 · 2026-12-15

主引擎和 Loop 使用岩核目录内独立的 MSVC、Windows SDK、CUDA 编译器、CMake 和 Ninja，从全新构建目录编译。通用工具链来自原有本机开发文件的独立副本。模型仍位于 `G:\Basalt\models`；Loop 适配器已迁至 `F:\LoRA\qwen4-loop-7b08957d`，ZhStyle 适配器已迁至 `F:\LoRA\zhstyle-adapter`（LoRA 辅助切片仍在 `G:\Stralith\models\zhstyle\base`）。官方发布包只用于另行运行的历史对照。

## 运行库

[构建脚本](toolchain.ps1) 按 [NVIDIA CUDA 13.0.1 清单](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.0.1.json) 核验 Windows x86-64 归档。使用 cuBLAS 13.0.2.14 和 CUDA Runtime 13.0.88 的开发文件。主程序静态链接 CUDA Runtime，动态加载 cuBLAS。旧版两份 cuBLAS DLL 与官方下载文件的 SHA-256 相同。旧版使用的 cuBLAS 头文件为 13.1.0.3，这次与运行库统一。

## 本机实测

RTX 5070 Ti 16 GiB，300 W，Ryzen 7 9700X，32 GiB RAM。Qwen4-35B-A3B Official ZhStyle NVFP4，MTP 8，NVFP4 KV，6 个专家线程，显存 5600 个专家槽，内存预算 9 GiB，未溢出到 SSD。两版都开启投影融合和 NVFP4 短分块。下表为引擎 tok/s，按未舍入数值计算两次均值差。

| 任务 | 旧 A1 | 新 B1 | 新 B2 | 旧 A2 | 旧均值 | 新均值 | 变化 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 对话 | 337.85 | 337.65 | 336.12 | 336.00 | 336.92 | 336.89 | −0.01% |
| 结构化 | 691.48 | 689.45 | 688.97 | 686.38 | 688.93 | 689.21 | +0.04% |
| 散文 | 289.68 | 288.72 | 286.96 | 282.13 | 285.90 | 287.84 | +0.68% |
| 2,110 token 预填充 | 5,509.14 | 5,538.06 | 5,523.56 | 5,523.56 | 5,516.35 | 5,530.81 | +0.26% |
| 16,676 token 预填充 | 12,472.70 | 12,538.30 | 12,510.10 | 12,463.40 | 12,468.05 | 12,524.20 | +0.45% |

三个生成任务分别输出 993、7,230、750 个 token。同一任务四轮的 token ID 哈希完全一致。两段预填充都没有命中前缀缓存。散文旧版两次相差 7.55 tok/s，大于两版均值之差。每个版本只跑两轮，数据未显示明显回退，也不足以证明提速。

## 复测条件

- A 为切换前保留的岩核构建，B 为本次重编译的岩核。两版分别放置 DLL，使用同一份 `data/profiles/qwen4exp-40x256.prof`。首次尝试因对照目录缺少这份文件而在 READY 前退出，补齐后重新开始四轮测试。
- 使用新编译的 `basalt-bench.exe` 和 [perf.native_args](perf.py)，保留预填充，附加 `--engine <对应引擎> --logs <独立目录> --exp stralith_proj=1,stralith_nvfp4=1`。每轮重启，PATH 仅含对应引擎目录及 Windows 系统目录。四轮均从进程模块列表核实两份 cuBLAS 的路径。
- [逐轮输出、配置和二进制哈希](runtime-regression.json) 中 `a` 对应旧版，`b` 对应新版。构建标识带有 dirty 后缀，复核时以 SHA-256 为准。

## 功能验收

76 项 Python 测试、Loop 的 5 项 CTest 均通过。清除 PATH 中 Strata、Basalt、CUDA 与岩核路径后，分别执行 `stralith.cmd test --combined`、`stralith.cmd test --loop 2 --drafter mtp`、`stralith.cmd test --lora zhstyle` 对应的 Python 入口，三次都通过。覆盖聊天、Responses、Messages、图片、视频、工具参数、SSE、八客户端请求和多轮回忆。每次验收后自动关闭测试服务。
