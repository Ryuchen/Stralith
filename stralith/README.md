# Stralith 岩核 v0.1.0

这份 Windows 本机版以 Basalt `04090743e` 为基础，只编译 `qwen4exp` 和 CUDA SM120。默认运行 Qwen4-35B-A3B Official ZhStyle NVFP4，面向 RTX 5070 Ti 16 GiB、Ryzen 7 9700X 和 32 GiB RAM。保留原版服务、接口和模型别名，当前以建立基线为目标。

## 启动

在 PowerShell 里执行

```powershell
Set-Location G:\Stralith
.\stralith.cmd doctor
.\stralith.cmd serve
```

也可以直接双击 [stralith.cmd](../stralith.cmd)。前台窗口按 Ctrl+C 停止。端口被占用时直接退出，不会关闭其他服务。

- 管理页面为 [127.0.0.1:8181](http://127.0.0.1:8181/)，接口说明在 [/docs](http://127.0.0.1:8181/docs)。
- OpenAI 客户端的 Base URL 填 `http://127.0.0.1:8181/v1`，模型填 `Qwen4-35B-A3B`。Anthropic Messages 使用 `/v1/messages`。
- 首次启动生成独立密钥，保存在 `%LOCALAPPDATA%\Stralith\api-key.txt`。用 `Get-Content "$env:LOCALAPPDATA\Stralith\api-key.txt" | Set-Clipboard` 复制给客户端。密钥不提交到仓库。
- 默认仅本机访问。只有明确需要局域网时才运行 `.\stralith.cmd serve --lan`，它会监听所有 IPv4 网卡并要求密钥。没有自动添加防火墙例外。
- 另开终端运行 `.\stralith.cmd status` 查询服务。运行 `.\stralith.cmd bench` 会在当前实例上发出测试请求，空闲时再执行。

## 配置与验证

[独立配置](qwen4.json)直接读取 G 盘已有权重。默认最大上下文 262144、最多 8 路、MTP 上限 8、NVFP4 KV、CPU 视觉、视频预算 12288。KV 池为多路共享，不能据此推断每路都能同时用满 256K。显存预留 1024 MiB，RAM 预留 3072 MiB，常驻专家预算 9 GiB。运行缓存放在 `%LOCALAPPDATA%\Stralith\.cache\basalt`。

服务关闭时运行 `.\stralith.cmd test`，执行环境检查、临时启服、真实请求和退出。验收检查未授权拒绝、管理页、OpenAPI 文档、模型列表、聊天算术题、Responses、Messages、工具参数、图片颜色、视频颜色顺序，三次中文 SSE 和 8 个客户端同时提交的算术请求。工具只核对 JSON，不会执行。视频样本需要带 libx264 的 ffmpeg 命令，服务解码需要 FFmpeg 共享库。

结果写入 `logs/acceptance-*.json`。首字按客户端收到首段非空文本计算。近似生成速度取完成 token 数减一除以首末文本事件间隔，受分块影响。单用户、热模型、关闭思考、每题上限 128 token，输出长度可能变化。不能直接与冷启动、八路总吞吐或开启思考的任务比较。

## 重建

```powershell
pwsh -NoProfile -File .\stralith\compile.ps1
```

脚本使用本机 G:\Basalt\experiments\mxfp8 下的便携工具链和 with-dev.ps1，首次建环境使用 uv 和 uv.lock，构建时从本机 CUDA 13 与 Strata 安装读取运行库并复制到 bin。运行时无需启动 Strata 或原 Basalt 服务。更换机器需要重新设置工具链和权重路径。构建产物和权重均不纳入 Git。许可证见 [LICENSE](../LICENSE) 和 [第三方声明](../THIRD_PARTY_LICENSES)。

本版保留 Basalt 的版本标识与服务协议。Loop、LoRA、Zen 5 专门内核和专家调度改动留待后续验证。

## 2026-12-15 本机验收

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
