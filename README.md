# Stralith · 岩核

面向单机 Qwen4-35B-A3B 的个人推理引擎。C++ 和 CUDA 负责推理，Python 提供兼容 OpenAI、Anthropic 的本地服务。当前版本 v0.6，开发分支为 `develop`。

[快速启动](#快速启动) · [模型与功能](#模型与功能) · [API](#api) · [性能与复测](#性能与复测) · [详细操作手册](stralith/README.md)

## 快速启动

本机已经有权重、Python 环境和编译产物时，在 PowerShell 里运行以下命令。

```powershell
Set-Location G:\Stralith
.\stralith.cmd doctor
.\stralith.cmd serve --combined
```

`--combined` 同时开启投影融合与 NVFP4 短窗口专家内核，适合单用户试用。直接运行 `.\stralith.cmd serve` 使用默认配置。两者共用端口，切换前按 Ctrl+C 停止当前实例。启动失败时先检查权重路径、显存和端口占用。

- [管理页](http://127.0.0.1:8181/) 和 [接口文档](http://127.0.0.1:8181/docs) 随服务启动。
- 在另一窗口运行 `.\stralith.cmd status` 查看状态，运行 `.\stralith.cmd bench` 测当前服务。
- 默认只监听本机。首次启动生成 API 密钥，保存在 `%LOCALAPPDATA%\Stralith\api-key.txt`。需要局域网访问时再加 `--lan`，请自行限制网络访问范围。

### 从源码构建

这是针对 Windows 11、RTX 5070 Ti 16 GiB、Ryzen 7 9700X、32 GiB 内存的配置。[构建脚本](stralith/compile.ps1) 只编译 `qwen4exp` 和 SM120。仓库不分发权重、适配器、密钥、工具链或可执行文件。

1. 准备 PowerShell 7、Git、uv、Python 3.12、MSVC、CMake、Ninja、CUDA 13 和对应运行库。视频需要 FFmpeg 共享库，视频测试还用到支持 libx264 的命令行程序。
2. 核对 [qwen4.json](stralith/qwen4.json) 的模型与日志路径。仅保留 `G:\Basalt\models` 作为现有权重目录。构建和启动都不需要安装 Strata 或 Basalt。按[本机工具链说明](stralith/README.md#重建)准备编译器、SDK 和 CUDA 开发文件。首次构建会校验并安装 NVIDIA 官方 cuBLAS 与 CUDA Runtime。
3. 在仓库根目录执行以下命令。Loop 单独构建，普通启动可跳过第二行。

```powershell
pwsh -NoProfile -File .\stralith\compile.ps1
pwsh -NoProfile -File .\stralith\compile-loop.ps1
.\stralith.cmd doctor
```

## 模型与功能

| 范围 | 已验证内容 | 限制 |
|---|---|---|
| 权重 | Qwen4-35B-A3B Official ZhStyle NVFP4，未合并官方底模配合 LoRA | 普通 NVFP4 与 MXFP8 通过短文本冒烟测试，其他衍生权重需单独验收 |
| 多模态 | 文本、图片颜色识别、视频帧顺序识别 | 视觉默认在 CPU 执行，视频预算 12,288 token |
| MoE | 显存与内存分层放置专家，CPU 与 GPU 协作 | 可用显存会影响专家驻留 |
| 上下文 | NVFP4 KV、共享缓存池、前缀缓存和检查点 | 262,144 token 和 8 路是配置上限，未验证八路同时满长 |
| 推测解码 | 默认 MTP，窗口上限 8，另有 DFlash 2 | 联合优化要求标准后端与 MTP |
| 服务 | SSE 流式响应、工具参数、鉴权、管理页 | 工具由客户端执行 |

### LoRA 与 Loop

默认模型已合入 ZhStyle。需要对比原始底模和适配器时，使用未合并底模启动，另开窗口执行切换命令。

```powershell
.\stralith.cmd serve --lora off
# 在另一窗口执行
.\stralith.cmd switch --lora zhstyle --lora-scale 0.8
.\stralith.cmd switch --lora off
```

ZhStyle 支持 230 组目标，其中 40 组 QSA 在 CUDA 上计算增量，另外 190 组依赖本机权重缓存。通用 PEFT 仅支持 QSA 的 Q/K/V/O 投影，统一 rank 1–64。每次加载一个适配器。切换保留 API 进程和端口，重载推理进程并清空 KV。忙时返回 HTTP 409。

Loop 使用独立程序，`.\stralith.cmd serve --loop 2 --drafter mtp` 重复执行中间 16 层。可将次数改为 1 做对照，或将草稿器改为 `dflash2`。Loop 与在线 LoRA 互斥。[Loop 验收记录](stralith/results-v0.2.md)

## API

模型别名为 `Qwen4-35B-A3B`。OpenAI 客户端使用 `http://127.0.0.1:8181/v1`，支持 `/v1/models`、`/v1/chat/completions` 和 `/v1/responses`。Anthropic Messages 使用 `/v1/messages`。

```powershell
$key = (Get-Content "$env:LOCALAPPDATA\Stralith\api-key.txt" -Raw).Trim()
$headers = @{ Authorization = "Bearer $key" }
$body = @{
    model = 'Qwen4-35B-A3B'
    messages = @(@{ role = 'user'; content = '用一句话解释 MoE。' })
    max_tokens = 512
} | ConvertTo-Json -Depth 5
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8181/v1/chat/completions -Headers $headers -ContentType 'application/json; charset=utf-8' -Body $body
```

## 性能与复测

本机已用 NVIDIA 官方 cuBLAS 独立构建。与旧岩核相比，三项生成任务的 token 序列一致，五项吞吐变化为 −0.01% 至 +0.68%。[运行库回归报告](stralith/results-runtime.md) · [逐轮数据](stralith/runtime-regression.json)

### Basalt v0.8.0 对照 · 2026-12-16

在 RTX 5070 Ti 16 GiB 和 Ryzen 7 9700X 上，使用同一份 Qwen4-35B-A3B NVIDIA NVFP4 权重（PLE 转为 IQ4_NL）。固定 MTP 8、NVFP4 KV、262144 上下文和 5600 个专家缓存槽。四组各启动两次，第二轮倒序执行。下表为原生引擎平均吞吐，单位 tok/s。

| 任务 | Basalt v0.8.0 | 岩核同参数 | 岩核联合优化 | 同参数相对官方 | 联合优化相对官方 |
|---|---:|---:|---:|---:|---:|
| 对话生成 | 274.26 | 275.64 | 281.00 | +0.50% | +2.45% |
| 结构化生成 | 375.78 | 377.50 | 387.27 | +0.46% | +3.06% |
| 散文生成 | 253.71 | 252.51 | 262.44 | −0.47% | +3.44% |
| 2,110 token 预填充 | 5362.84 | 5403.34 | 5417.28 | +0.76% | +1.02% |
| 16,676 token 预填充 | 12366.70 | 12389.65 | 12384.80 | +0.19% | +0.15% |

对话和结构化生成的 token 序列在八轮中分别一致。散文输出有差异，速度仅供参考。联合优化开启投影融合和 NVFP4 专家内核。与同样开启联合优化的旧版岩核相比，本次五批更新后对话吞吐提高 0.21%，结构化吞吐提高 0.66%。每组只有两次测量，小幅变化可能来自运行波动。

[四组完整对比与测试限制](stralith/results-upstream-nv4.md) · [逐轮参数、吞吐与哈希](stralith/results-upstream-nv4.json)

### 历史对照与复测

[与 Basalt v0.7.3 的本机对照](stralith/results-v0.6-official.md) 使用同一份 ZhStyle NVFP4 权重、300 W 功率上限和 MTP 8。以下为两次启动的均值，单位 tok/s。

| 任务 | 官方 | 岩核联合 | 变化 |
|---|---:|---:|---:|
| 结构化生成，同一组 7,230 个 token | 663.2 | 693.2 | +4.52% |
| 16,676 token 预填充 | 11,869 | 12,385 | +4.35% |
| API 数字序列，同文本 | 500.3 | 507.4 | +1.41% |
| API 订单抄录，同文本 | 460.1 | 603.6 | +31.19% |
| API 四路中文，总吞吐 | 395.5 | 388.8 | −1.69% |

抄录含大量重复片段，不能据此推断自由写作速度。四路中文的输出不同，首字中位数从 491.9 ms 升到 557.6 ms。小幅变化可能受机器负载影响。[原始结果与程序哈希](stralith/baseline-v0.6-official.json)

停掉服务后按需运行。基线对照需要保留历史二进制，下方的 v0.7.3 官方对照单独使用 `build-independent/reference/basalt-v0.7.3-windows-x64.zip`，校验后解压，无需安装。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m pytest stralith serve/tests -q
.\stralith.cmd test
.\stralith.cmd baseline --compare-combined
.\stralith.cmd baseline --profile-combined
.\.venv\Scripts\python.exe -X utf8 -m stralith.official
```

### 实验记录

- [v0.5 基线](stralith/results-v0.5.md) · [MTP 窗口](stralith/results-v0.6.md) · [MoE 回传](stralith/results-v0.6-moe.md)
- [投影融合](stralith/results-v0.6-proj.md) · [NVFP4 专家](stralith/results-v0.6-nvfp4.md) · [联合对照](stralith/results-v0.6-combined.md)
- [阶段计时](stralith/results-v0.6-stages.md) · [超连接与路由](stralith/results-v0.6-hc.md)

## v0.7 专项研究 · 2026-12-15

单用户继续推荐 `.\stralith.cmd serve --combined`，保留 MTP 8、6 个专家线程和短输入阈值 64。本轮比较已有路径与配置，没有修改推理默认值。共完成 10 次原生解码、10 次 API 启动和 4 次独立阶段分析。以下比较基准为本机岩核，官方版对照见上文。

| 方向 | 本机结果 | 建议 |
|---|---|---|
| MTP 验证 | 结构化生成相同的 7,230 个 token，窗口上限从 8 调至 4 后，吞吐从 691.1 降至 521.2 tok/s | 关注每个输出 token 的验证成本 |
| 超连接与路由 | 追加预取和门控量化后，三项任务的两轮变化均反向 | 暂不默认开启 `--hc-router` |
| NVFP4 专家 | 在投影融合上加短分块，结构化吞吐均值提升 0.83% | 保留联合模式 |
| CPU/GPU 协作 | 专家线程减至 5 个，对话与结构化均值变化不足 0.2% | 保留 6 个线程 |
| MXFP8 | 两种权重均可生成。MXFP8 约 14.3 GiB 专家落在 SSD，首字 1,366 ms，NVFP4 为 217 ms | 本机优先 NVFP4 |
| 四路并发 | 关闭短输入窗口后，首字慢约 20 ms，总吞吐低 1.85%，输出不同 | 保留阈值 64 |
| LoRA | 缓存已备好时切入约 17.15 s，切回约 15.19 s。重复选择只需 9.24 ms | 跨配置仍需重载 |
| Loop | 标准版、Loop 1 和 Loop 2 通过同一 API 请求，256 token 文本一致。旧分支直接合并涉及 31 个冲突文件 | 共用服务，分开构建 |

[完整实验、限制与复测命令](stralith/results-v0.7.md) · [逐轮数据](stralith/baseline-v0.7.json) · [复测程序](stralith/research.py)

## 源码与许可

[启动和实验](stralith/) · [Qwen4 引擎](src/models/qwen4exp/) · [CUDA 内核](src/kernels/cuda/) · [API 服务](serve/) · [贡献指南](CONTRIBUTING.md)

岩核从 [Basalt](https://github.com/jesdga95/basalt) 的 `04090743e` 开始独立开发。仓库中保留的其他模型源码不代表本机构建支持这些架构。历史通用说明见 [原版 README](https://github.com/Ryuchen/Stralith/blob/04090743ef1f2478bc07256d438972e8b463f09f/README.md)。代码沿用 [MIT 许可](LICENSE)，另见 [第三方声明](THIRD_PARTY_LICENSES)。模型和适配器按各自许可使用。
