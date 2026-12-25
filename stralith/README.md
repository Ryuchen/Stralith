# Stralith 岩核 v0.6.0

这份 Windows 本机版以上游提交 `04090743e` 为基础，只编译 `qwen4exp` 和 CUDA SM120。默认模型由 [qwen4.json](qwen4.json) 指定，面向 RTX 5070 Ti 16 GiB、Ryzen 7 9700X 和 32 GiB RAM。保留原版服务、接口和模型别名，默认使用 v0.1 推理核心。

[v0.6 与上游 v0.7.3 实测](results-v0.6-official.md) · [原始数据](baseline-v0.6-official.json) · 用 `.\.venv\Scripts\python.exe -X utf8 -m stralith.official` 核验本机官方包并复测原生引擎与 API。

[v0.6 超连接与路由实测](results-v0.6-hc.md) · [原始数据](baseline-v0.6-hc.json) · 用 `.\stralith.cmd baseline --compare-hc` 对比 v0.5、联合版与叠加路由实验的联合版。

[v0.6 联合优化瓶颈分析](results-v0.6-stages.md) · [计时数据](stages-v0.6-combined.json) · 用 `.\stralith.cmd baseline --profile-combined` 分别测量正常解码和分阶段耗时。

[v0.6 投影融合与 NVFP4 联合实测](results-v0.6-combined.md) · [原始数据](baseline-v0.6-combined.json) · 用 `.\stralith.cmd serve --combined` 同时启用两项优化，用 `.\stralith.cmd baseline --compare-combined` 复测五种配置。普通启动保持原配置。

[v0.6 NVFP4 显存专家内核](results-v0.6-nvfp4.md) · [原始数据](baseline-v0.6-nvfp4.json) · 单独测试请用 `.\stralith.cmd baseline --compare-nvfp4`。

[v0.6 QKV 与输出投影融合](results-v0.6-proj.md) · [原始数据](baseline-v0.6-proj.json) · 单独测试请用 `.\stralith.cmd baseline --compare-proj`。

[v0.6 MoE 调度与回传](results-v0.6-moe.md) · [原始数据](baseline-v0.6-moe.json) · 单独测试请用 `.\stralith.cmd baseline --compare-moe`。

[v0.6 MTP 自适应窗口实测](results-v0.6.md) · [原始数据](baseline-v0.6.json) · 默认沿用 v0.5 的窗口策略。

[v0.5 本机性能基线与瓶颈分析](results-v0.5.md) · [原始数据](baseline-v0.5.json)

## 启动

在 PowerShell 里执行

```powershell
Set-Location G:\Stralith
.\stralith.cmd doctor
.\stralith.cmd serve
```

也可以直接双击 [stralith.cmd](../stralith.cmd)。前台窗口按 Ctrl+C 停止。端口被占用时直接退出，不会关闭其他服务。

- 管理页面为 [127.0.0.1:8080](http://127.0.0.1:8080/)，接口说明在 [/docs](http://127.0.0.1:8080/docs)。
- OpenAI 客户端的 Base URL 填 `http://127.0.0.1:8080/v1`，模型填 `Qwen4-35B-A3B`。Anthropic Messages 使用 `/v1/messages`。
- 首次启动生成独立密钥，保存在 `%LOCALAPPDATA%\Stralith\api-key.txt`。用 `Get-Content "$env:LOCALAPPDATA\Stralith\api-key.txt" | Set-Clipboard` 复制给客户端。密钥不提交到仓库。
- 监听地址和端口统一由 `qwen4.json` 的 `server.host` / `server.port` 决定，当前为 `0.0.0.0:8080`（局域网可访问并始终要求密钥）。改为 `127.0.0.1` 即仅本机访问；`.\stralith.cmd serve --lan` 可临时强制监听所有 IPv4 网卡。没有自动添加防火墙例外。
- 另开终端运行 `.\stralith.cmd status` 查询服务。运行 `.\stralith.cmd bench` 会在当前实例上发出测试请求，空闲时再执行。

## LoRA

默认命令继续使用已合并的 Official ZhStyle，不开放切换。要在同一个 API 服务中切换，先用下面的命令启动未合并的官方底模。也可以直接用 `serve --lora zhstyle` 启动并加载强度 1 的适配器。

~~~powershell
.\stralith.cmd serve --lora off
~~~

在 G:\Stralith 另开一个 PowerShell 窗口，按需执行以下命令。

~~~powershell
.\stralith.cmd switch                                  # 查看当前配置
.\stralith.cmd switch --lora zhstyle                   # 启用 ZhStyle
.\stralith.cmd switch --lora zhstyle --lora-scale 0.8  # 调低强度
.\stralith.cmd switch --lora off                       # 回到未合并底模
~~~

切换时 API 进程、端口、密钥、模型别名和视觉服务保留。推理进程会重新加载，期间需要等待，内存中的 KV 缓存会清空。重复选择同一配置不会重载。正在生成或排队时返回 HTTP 409，请等请求结束再切换。加载失败会尝试恢复原配置。重启后以启动命令为准。

切换接口仅接受本机 127.0.0.1 和现有 API 密钥。命令行在本地校验并准备权重，接口只接收摘要和配置。服务每次使用一个适配器，不能同时使用 --loop。关闭适配器用 off，可以省去强度 0 的缓存和计算。

自定义 PEFT 目录可替换命令中的 zhstyle，目录内需要 adapter_config.json 和 adapter_model.safetensors。通用路径仅支持第 3、7、…、39 层 self_attn 的 q/k/v/o_proj，统一 rank 1–64，支持 FP16、BF16、FP32，拒绝不支持的层和不完整的矩阵对。

显式 LoRA 使用仓库本地的 `models/Qwen4-35B-A3B-Official-header-repaired.basalt`，以及 `models/zhstyle/base/` 中的 `model.safetensors.index.json` 和 BF16 范围分片。原始 ZhStyle 适配器的 `adapter_config.json` 和 `adapter_model.safetensors` 已迁至 `F:\LoRA\zhstyle-adapter/`（原 `models/zhstyle/adapter/` 已移除）；迁移后为独立副本，请勿原地改写权重。默认合并版与其余 `.basalt` 模型统一位于 `G:\Stralith\models`。

- ZhStyle 的 40 组 QSA 在预填充和解码阶段通过 CUDA 计算增量。QSA 没有再次量化，因此强度 1 也可能与离线合并版输出不同。
- 其余 190 组按本机 ZhStyle 校验值启用。首次启动从 BF16 分片生成 30 组 GDN、120 组共享专家和 40 组路由器的权重缓存。原模型文件保持不变。每个强度和草稿器组合在 %LOCALAPPDATA%\Stralith 下约占 1.5 GiB，另计提示缓存。
- 运行 .\stralith.cmd test --lora zhstyle 验证加载记录及 API。运行 .\stralith.cmd test 验证默认服务。运行 .\.venv\Scripts\python.exe -X utf8 -m stralith.verify_switch 进行实机切换测试，覆盖重复选择、生成中拒绝切换、调整强度和切回底模。测试结束后自动退出。

## Loop 2 与草稿器

在 G:\Stralith 中，每次只运行下面一条命令，切换前先用 Ctrl+C 停止原来的进程。

| PowerShell 命令 | 用途 |
| --- | --- |
| `.\stralith.cmd serve` | 默认使用原引擎和 MTP |
| `.\stralith.cmd serve --loop 2 --drafter mtp` | 中间 16 层计算两次，使用 MTP |
| `.\stralith.cmd serve --loop 2 --drafter dflash2` | 中间 16 层计算两次，使用 DFlash 2 |
| `.\stralith.cmd serve --loop 1 --drafter mtp` | 用同一 Loop 后端跑单次计算作对照，可换用 dflash2 |

把 `serve` 改成 `doctor` 可检查权重、引擎参数和硬件。改成 `test` 后会临时启服，验收完成自动退出。后者会从本次引擎日志核对适配器次数、草稿器加载和三条中文请求的草稿接受数。服务已经启动时，`bench` 只检查 API，不从客户端切换推理模式。

Loop 后端使用 [Ryuchen/Stralith 的集成提交 8220aeb6](https://github.com/Ryuchen/Stralith/commit/8220aeb66458df70e1ebe563a994609d6fd36035)，来自 [上游 PR 1845](https://github.com/jesdga95/basalt/pull/1845)。本机构建产物为 `bin/stralith-loop.exe`。默认后端继续使用 `bin/stralith.exe`。二者共用 Stralith 的 Python 服务、视觉程序、模型别名、端口与 API 密钥。只有一个推理后端运行。原版的后续内核更新不会自动应用到 Loop 后端。

适配器来自 `F:/LoRA/qwen4-loop-7b08957d/ckpt_best_alesha_v3.safetensors` 和同名 JSON（原 `G:/Basalt/models/adapters/qwen4-loop-7b08957d/`，已迁移）。启动时校验两份文件的 SHA-256，不加载 Strata 的 dual_coda 文件。校验失败会停止启动。这个检查点的 202 对 LoRA 都是零更新，v0.2 未实现通用 LoRA。

每个组合在 `%LOCALAPPDATA%\Stralith\loop-次数-草稿器\.cache\stralith` 下独立保存日志和会话缓存。切换会重新加载权重，客户端需要重发对话内容。两次循环共执行 56 层次，共用原始 40 层的权重，但增加了 KV 和递归状态，剩余专家槽可能变少。256K 是配置上限，未验证满长。启动时的循环设置作用于所有请求，包括关闭思考的请求。

## 配置与验证

[qwen4.json](qwen4.json) 是本机唯一的模型与服务配置文件，直接读取 G 盘已有权重。当前默认最大上下文 262144、最多 4 路、DFlash2 草稿（窗口上限 8）、int8 KV、CPU 视觉、视频预算 12288、监听 0.0.0.0:8080。模型参数和网络端口只改这一个文件，不再生成 `service-runtime.json` 等整份副本，也不使用 `service.json` 覆盖端口。KV 池为多路共享，不能据此推断每路都能同时用满 256K。显存预留 1024 MiB，RAM 预留 3072 MiB，常驻专家预算 9 GiB。运行缓存放在 `%LOCALAPPDATA%\Stralith\.cache\stralith`。

服务关闭时运行 `.\stralith.cmd test`，执行环境检查、临时启服、真实请求和退出。验收检查未授权拒绝、管理页、OpenAPI 文档、模型列表、聊天算术题、Responses、Messages、工具参数、图片颜色、视频颜色顺序，三次中文 SSE 和 8 个客户端同时提交的算术请求。工具只核对 JSON，不会执行。视频样本需要带 libx264 的 ffmpeg 命令，服务解码需要 FFmpeg 共享库。

结果写入 `logs/acceptance-*.json`。首字按客户端收到首段非空文本计算。近似生成速度取完成 token 数减一除以首末文本事件间隔，受分块影响。单用户、热模型、关闭思考、每题上限 128 token，输出长度可能变化。不能直接与冷启动、八路总吞吐或开启思考的任务比较。

## 重建

```powershell
pwsh -NoProfile -File .\stralith\compile.ps1
```

[工具链脚本](toolchain.ps1) 使用仓库根目录下的 `build-independent/dev/`，不从其他推理软件寻找库。这个目录只在本机保留。新安装需准备以下开发组件。

| 目录 | 内容 |
|---|---|
| `tools/bin`、`tools/share` | CMake、CTest、Ninja 和 CMake 配套文件 |
| `VC/Tools/MSVC/14.44.35207` | MSVC x64 编译器、头文件和链接库 |
| `sdk` | Windows SDK 10.0.22621.0 的 bin、Include 和 Lib |
| `cuda` | CUDA 13.0 的 nvcc 13.0.88、NVVM、驱动导入库、CCCL 和开发头文件 |

Python 环境首次由 uv 按 uv.lock 建立。运行库版本固定在 [NVIDIA CUDA 13.0.1 发布清单](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.0.1.json)。没有本地缓存时从 NVIDIA 下载。离线构建可将对应的 Windows x86-64 ZIP 放入 `build-independent/`，脚本按 SHA-256 验证，校验失败会终止构建。

| 缓存文件 | 官方组件 |
|---|---|
| `blas-official.zip` | [cuBLAS 13.0.2.14](https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64/libcublas-windows-x86_64-13.0.2.14-archive.zip) |
| `cudart-official.zip` | [CUDA Runtime 13.0.88](https://developer.download.nvidia.com/compute/cuda/redist/cuda_cudart/windows-x86_64/cuda_cudart-windows-x86_64-13.0.88-archive.zip) |

主引擎和可选的 Loop 后端共用这套开发文件。主引擎静态链接 CUDA Runtime，加载 `bin` 中的 `cublas64_13.dll` 和 `cublasLt64_13.dll`。构建时也会复制配套的 `cudart64_13.dll`。运行仍需兼容的 NVIDIA 驱动、Python 环境和视觉服务所需的 FFmpeg。换机器请同步所用模型和适配器，并调整配置里的路径。官方版对照才需要额外准备 `build-independent/reference/basalt-v0.7.3-windows-x64.zip`。构建产物、第三方运行库及权重不纳入 Git。许可证见 [LICENSE](../LICENSE) 和 [第三方声明](../THIRD_PARTY_LICENSES)。

重建默认版本后，运行 `pwsh -NoProfile -File .\stralith\compile-loop.ps1` 构建可选后端。脚本优先使用本地 Git 已保存的源码对象，缺失时从标签 `v0.7.3-loop.8220aeb6` 拉取，核对提交后导出。源码与构建目录在 `build-independent/loop-8220aeb6` 下。运行 [Loop 参数与日志测试](test_loop.py) 可用 `.\.venv\Scripts\python.exe -m pytest stralith/test_loop.py -q`。

[查看 v0.2 验收与同后端对照](results-v0.2.md)。

## v0.1 本机验收（2026-12-15）

[最终一次验收记录](baseline-v0.1.json)使用上述配置。服务报告权重加载 9.7 秒，GPU 12.3 GiB、RAM 7.6 GiB，规划时文件层专家为 0 GiB。此前两轮加载用时 15.9 和 11.1 秒，未清空系统缓存。专家未落入文件层不代表完全没有磁盘读取。

| 中文短请求 | 首段文本 | 近似生成 tok/s |
| --- | ---: | ---: |
| 二分查找 | 140 ms | 204.02 |
| 归并排序 | 105 ms | 270.09 |
| 哈希冲突 | 75 ms | 280.64 |

绿色图片与先红后蓝的视频均返回预期答案。8 个客户端同时发出的短算术题均正确，未测试 8 路持续吞吐或满长上下文。测试在回环地址完成，没有打开局域网监听。服务回归测试 2306 项通过、56 项跳过，另有 3389 个子测试通过。Windows 下使用可用信号、标准路径格式和确定性计时，另检查 faulthandler 已启用，POSIX 崩溃信号测试仅在支持的平台运行。控制请求体超限测试重复 50 次通过。

本机复测服务层可用以下命令，需先停止当前验收任务以免争用端口。

```powershell
& "$env:USERPROFILE/.local/bin/uv.exe" sync --frozen --group test
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m pytest serve/tests -n 6 --dist worksteal -q --tb=short -W error::pytest.PytestUnhandledThreadExceptionWarning
```
