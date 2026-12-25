# Stralith · 岩核

**从将引擎更名为 Stralith 的这次提交起，Stralith 正式成为 [Basalt](https://github.com/jesdga95/basalt) 的硬分叉（hard fork）。** 项目基于上游 [04090743e](https://github.com/jesdga95/basalt/commit/04090743ef1f2478bc07256d438972e8b463f09f) 开发，今后独立演进，按需移植上游修复。

主程序改为 `stralith`，服务标识改为 `stralith`，监控指标使用 `stralith_` 前缀。模型文件继续使用原有的 `.basalt` 格式，无需改名或转换。

这台机器有一张 16 GiB 的 RTX 5070 Ti、Ryzen 7 9700X 和 32 GiB 内存。目标是让一份约 33.83 GB 的多模态 MoE 权重在这台机器上运行，同时保留长上下文、工具调用和现有客户端。

[下载模型](https://huggingface.co/Ryuchen/Qwen4-35B-A3B-NVIDIA-NVFP4-IQ4_NL-Basalt) · [构建与启动](#构建与启动) · [API](#api) · [性能对比](#性能对比) · [实验与限制](#实验与限制)

## 我改了什么

| 部分 | 本机方案 |
|---|---|
| 编译和运行库 | 默认构建 Qwen4 的 `qwen4exp`、Nemotron-H 的 `nemotron_h` 和 Muse-Glimmer 的 `museglimmer` 后端，目标为 Blackwell SM120。自带 NVIDIA CUDA 和 cuBLAS 运行库，可独立安装运行。 |
| MoE 专家 | 用显存缓存专家，CPU 与 GPU 分担计算。按剩余显存调整专家驻留量，在 KV 缓存扩缩后恢复专家映射。 |
| 生成 | 使用模型自带的 MTP，窗口上限 8。`--combined` 同时启用投影融合和 NVFP4 短窗口专家内核。 |
| 上下文与多模态 | 使用 NVFP4 KV 共享池、前缀缓存和检查点。图片与视频默认由 CPU 处理视觉输入，给专家缓存留出显存。 |
| 服务与适配器 | 保留 OpenAI、Anthropic 兼容接口、SSE、工具调用和鉴权。增加本机启动器、LoRA 切换、独立 Loop 后端与对照测试。 |

## 模型下载

[Qwen4-35B-A3B-NVIDIA-NVFP4-IQ4_NL.basalt](https://huggingface.co/Ryuchen/Qwen4-35B-A3B-NVIDIA-NVFP4-IQ4_NL-Basalt/resolve/main/Qwen4-35B-A3B-NVIDIA-NVFP4-IQ4_NL.basalt) 是我从 [NVIDIA NVFP4 权重](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) 转换的社区版本。转换时将 PLE 从 FP8 重新量化为 IQ4_NL，再封装为 `.basalt` 单文件。没有合并 ZhStyle 或其他 LoRA。PLE 转换有损，尚未量化它相对源模型的精度损失。

使用 PowerShell 7、Git 和 uv。模型需要约 34 GB 可用空间，编译及缓存另计。首次使用先获取源码。

```powershell
git clone --branch develop https://github.com/Ryuchen/Stralith.git
Set-Location Stralith
```

在仓库根目录下载单文件并核对 SHA-256。

```powershell
uvx --from huggingface_hub hf download Ryuchen/Qwen4-35B-A3B-NVIDIA-NVFP4-IQ4_NL-Basalt Qwen4-35B-A3B-NVIDIA-NVFP4-IQ4_NL.basalt --local-dir .\models
$model = (Resolve-Path .\models\Qwen4-35B-A3B-NVIDIA-NVFP4-IQ4_NL.basalt).Path
if ((Get-FileHash $model -Algorithm SHA256).Hash -ne 'b05d7a62781d839a7f7244c4bf42aa3e8742aca4afce9942fba48efe4fe9ef65') {
    throw '模型 SHA-256 校验失败'
}
```

[仓库配置](stralith/qwen4.json) 使用本机绝对路径。要使用上面的 NVIDIA 包，请在同一窗口更新模型和日志路径。以下命令使用 PowerShell 7，保留其余设置。

```powershell
$path = '.\stralith\qwen4.json'
$config = Get-Content $path -Raw | ConvertFrom-Json
$config.models[0].model = $model
$config.server.'totals-file' = Join-Path $PWD 'logs\totals.json'
$config | ConvertTo-Json -Depth 20 | Set-Content $path -Encoding utf8NoBOM
```

## 构建与启动

Windows 用户可以用 [Stralith 桌面启动器](launcher/README.md) 选择模型、调整参数、启停服务和查看日志。它和命令行共用 [qwen4.json](stralith/qwen4.json) 和本机服务设置。

本仓库使用本机工具链布局。先按[重建说明](stralith/README.md#重建)准备 `build-independent/dev/` 下的 MSVC、Windows SDK、CUDA 13、CMake 和 Ninja。还需要兼容的 NVIDIA 驱动、PowerShell 7、uv 和 Python 3.12。视频解码需要 FFmpeg 共享库，视频测试另需带 libx264 的 ffmpeg 命令。

在仓库中完成[模型下载](#模型下载)与工具链准备后执行。已有编译产物和 Python 环境时可跳过第一行。

```powershell
pwsh -NoProfile -File .\stralith\compile.ps1
.\stralith.cmd doctor
.\stralith.cmd serve --combined
```

首次构建会创建 Python 环境并校验 NVIDIA 运行库。只运行 `.\stralith.cmd serve` 可以关闭联合优化做对照。切换前用 Ctrl+C 停止当前实例。

## API

模型与服务参数统一维护在 [stralith/qwen4.json](stralith/qwen4.json) 这一个文件里，当前默认监听 `0.0.0.0:8080`（本机客户端用 `http://127.0.0.1:8080` 即可）。首次启动生成密钥到 `%LOCALAPPDATA%\Stralith\api-key.txt`。另开 PowerShell 窗口运行 `.\stralith.cmd status`，等 `loaded` 为 `true` 后发送请求。

```powershell
$key = (Get-Content "$env:LOCALAPPDATA\Stralith\api-key.txt" -Raw).Trim()
$headers = @{ Authorization = "Bearer $key" }
$body = @{
    model = 'Qwen4-35B-A3B'
    messages = @(@{ role = 'user'; content = '用一句话解释 MoE。' })
    max_tokens = 512
} | ConvertTo-Json -Depth 5
$result = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8080/v1/chat/completions -Headers $headers -ContentType 'application/json; charset=utf-8' -Body $body
$result.choices[0].message.content
```

- **请求端参数覆盖**：`temperature`、`top_p`、`top_k`、`min_p`、`repetition_penalty`、`presence_penalty`、`frequency_penalty`、`penalty_last_n`、`seed`、`stop`、`max_tokens` 等采样参数都可以直接放在请求里，优先于服务默认值。当前 `stralith/qwen4.json` 开启了 `more-samplers`，因此 `tfs`、`typical`、`top_a`、`xtc_probability`/`xtc_threshold`、`dynatemp_min`/`dynatemp_max`/`dynatemp_exponent`、`smoothing_factor`/`smoothing_curve` 也可按请求传入（需 `top_k` 1..64）。
- **推理强度**：用 `reasoning_effort`（当前 Qwen4 支持 `max` / `high` / `low` / `none`；`xhigh` 是 `max` 的别名）和 `reasoning_budget_tokens` 控制；`enable_thinking: false` 或 `reasoning_effort: "none"` 关闭思考。请求不传时使用 `stralith/qwen4.json` 的默认 `reasoning-effort: high` / `reasoning-budget-tokens: 16384`。例如把 `reasoning_effort = 'xhigh'`、`reasoning_budget_tokens = 4096`、`temperature = 0.2`、`top_p = 0.9` 放进上面的 `$body` 即可覆盖。
- OpenAI 客户端使用 `http://127.0.0.1:8080/v1`，支持 `/v1/models`、`/v1/chat/completions` 和 `/v1/responses`。Anthropic 客户端可用 `/v1/messages`。
- [管理页](http://127.0.0.1:8080/) 和 [接口文档](http://127.0.0.1:8080/docs) 随服务启动。模型返回工具名称和参数，由客户端执行工具。
- 监听地址和端口改 `qwen4.json` 的 `server.host` / `server.port`（仅本机访问改为 `127.0.0.1`），`.\stralith.cmd serve --lan` 会临时强制监听 `0.0.0.0`。绑定非回环地址时始终要求 API 密钥鉴权，请限制防火墙访问范围；自定义端口后请同步修改客户端。

## 性能对比

2026-12-16 在上述机器上，用同一个基准程序和同一份 NVIDIA 转换包测试本机安装的 上游 v0.8.0 与岩核。固定 MTP 8、NVFP4 KV、上下文上限 262144、5600 个专家缓存槽、6 个 CPU 工作线程。每组独立启动两次，第二轮顺序相反。表中是原生引擎平均吞吐，单位 tok/s。

| 任务 | 上游 v0.8.0 | 岩核同参数 | 岩核联合优化 | 同参数相对官方 | 联合优化相对官方 |
|---|---:|---:|---:|---:|---:|
| 对话生成 | 274.26 | 275.64 | 281.00 | +0.50% | +2.45% |
| 结构化生成 | 375.78 | 377.50 | 387.27 | +0.46% | +3.06% |
| 散文生成 | 253.71 | 252.51 | 262.44 | −0.47% | +3.44% |
| 2,110 token 预填充 | 5362.84 | 5403.34 | 5417.28 | +0.76% | +1.02% |
| 16,676 token 预填充 | 12366.70 | 12389.65 | 12384.80 | +0.19% | +0.15% |

对话与结构化输出的 token 序列在八轮中分别一致。散文输出有差异，该行速度仅供参考。日常服务自动分配专家缓存，实际吞吐会随负载和可用显存变化。

与同样启用联合优化的旧版岩核相比，本轮五批移植后对话吞吐提高 0.21%，结构化吞吐提高 0.66%。每组仅测两次，小幅变化可能来自运行波动。旧版数据及每轮输出哈希见[对比报告](stralith/results-upstream-nv4.md)和[逐轮 JSON](stralith/results-upstream-nv4.json)。

## 实验与限制

- **模型范围**　主要验证 Qwen4-35B-A3B 的 NVIDIA NVFP4 转换包及 ZhStyle 合并包；另含 Nemotron-Labs-Cascade-3-30B-A3B 的 `nemotron_h` first-light 原生后端，以及 Muse-Glimmer 1.5-30B 的 `museglimmer` 文本 first-light 后端（vision/DFlash 未构建；STQ dense 文本内核的 CPU 参考和 GPU parity 测试已补，真实 STQ 包尚未端到端验证）。默认构建包含 `qwen4exp`、`nemotron_h` 与 `museglimmer`。
- **上下文**　262144 token 与 4 个运行槽是当前配置。已测试约 36K token 的检索、连续工具调用、图片识别与流式响应，未验证 4 路同时达到最大长度。
- **草稿模型 / 当前 profile**　5 个 Qwen4 `.basalt` 已统一附加 RadixArk DFlash2（`dflash2` 段 421,022,208 B）；MTP 也已统一：`mtp/dense`、`mtp/dense.index`、`mtp/experts` 取自 Official-ZhStyle，`mtp/draft_vocab`（96,000 B）取自 Swift。当前默认服务模型为 `Swift-Qwen4-35B-A3B-Heretic-Cyber-NVFP4-Q8PLE-Multilingual-Fix.basalt`；`stralith/qwen4.json` 现为 `drafter: dflash2`、`max-running: 4`、`max-context: 262144`、`reasoning-effort: high`、`reasoning-budget-tokens: 16384`、`temperature: 0.2`、`top-p: 0.9`、`top-k: 40`、`min-p: 0.03`、`repetition-penalty: 1.02`、`penalty-last-n: 128`；启动器运行态配置已同步。联合优化要求标准后端和 MTP。
- **LoRA**　[适配器操作](stralith/README.md)需要准备指定底模、适配器和本机缓存。通用 PEFT 路径限 QSA 的 Q/K/V/O 投影，统一 rank 1–64。一次加载一个，切换会重载引擎并清空 KV。已合并的 ZhStyle 不应重复叠加。
- **Loop**　[独立后端](stralith/results-v0.2.md)需要单独构建，与在线 LoRA 互斥。它用于对照重复执行中间层的效果。
- **复测**　服务运行时用 `.\stralith.cmd bench` 测接口。停服后用 `.\stralith.cmd test` 做独立验收。CPU/GPU 负载、生成内容和预填充缓存都会影响结果。

[早期 v0.5 基线](stralith/results-v0.5.md) · [投影融合](stralith/results-v0.6-proj.md) · [NVFP4 专家](stralith/results-v0.6-nvfp4.md) · [阶段耗时](stralith/results-v0.6-stages.md) · [上游 v0.7.3 历史对照](stralith/results-v0.6-official.md) · [八项实验](stralith/results-v0.7.md) · [运行库回归](stralith/results-runtime.md)

## 来源与许可

感谢 [Basalt](https://github.com/jesdga95/basalt) 的作者与贡献者。Stralith 是个人维护的独立分支，保留上游版权声明。代码沿用 [MIT 许可](LICENSE)，第三方组件见[许可清单](THIRD_PARTY_LICENSES)。模型权重和适配器分别遵循各自的许可，NVIDIA 转换包随附 [Apache 2.0 许可](https://huggingface.co/Ryuchen/Qwen4-35B-A3B-NVIDIA-NVFP4-IQ4_NL-Basalt/blob/main/LICENSE)。

[本机启动器](stralith/) · [Qwen4 实现](src/models/qwen4exp/) · [CUDA 内核](src/kernels/cuda/) · [API 服务](serve/)
