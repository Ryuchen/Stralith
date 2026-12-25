# Stralith 岩核启动器

双击仓库根目录的「Stralith 启动器」快捷方式，或运行 `launcher\Stralith-Launcher.exe`。确认模型文件名和监听地址后点击「启动服务」。模型加载完成后，可在底栏复制 API 地址。

- 默认读取 [stralith/qwen4.json](../stralith/qwen4.json)。「启动配置」中可以另选 v2 配置。
- 监听地址和端口直接取所选配置的 `server.host` / `server.port`（当前 `0.0.0.0:8080`），不再读取 `%LOCALAPPDATA%\Stralith\service.json`。设置页的「局域网访问」开关可在启动前临时切换本次监听地址（不修改配置文件）。
- 密钥文件固定为 `%LOCALAPPDATA%\Stralith\api-key.txt`（默认配置下不存在时由 `python -m stralith` 首次启动自动生成），通过 `--api-key-file` 命令行参数传给服务，不写入配置 JSON。开启局域网访问时必须有非空密钥文件。
- Qwen4 MTP 配置未指定 `exp` 时，启动器在临时配置中启用与 `--combined` 相同的两项优化。
- 「模型参数」支持采样、思考与视觉、上下文、性能和高级选项。四档预设只修改思考强度与预算。保存后重启服务生效，原文件备份到配置目录下的 `backups/config/launcher/`。
- 「模型参数」顶部显示识别到的主机硬件：CPU 型号、物理核心/线程、内存、各 GPU 型号与显存。「应用推荐」会按最大单卡显存与系统内存填入上下文、KV 精度、并发槽位、预留显存/内存和 CPU 工作线程；每个页签的「常用参数选项」可快速填入该页常见取值。推荐和选项只会填入编辑框，仍需检查并点击「保存参数」后才写入配置。
- 完整日志在仓库的 `logs/serve/`。关闭窗口会停止本次启动的服务。外部服务由原进程管理。手动开始评测后，启动器会请求加载所选模型并发送题目。

## 界面

窗口由 GPUI Kit 绘制，内嵌 MiSans Regular 和 Bold。侧栏底部切换简体中文和英文，偏好保存在 `%LOCALAPPDATA%\Stralith\language`。服务日志、文档及原始字段名保留来源语言。

- 「总览」显示最近 60 个采样点、槽位、KV 池和专家分布。点击槽位查看详情，专家矩阵可点选单组或切换环形图。上次预填充速度仅统计未复用输入至少 512 tokens 的请求。
- 「硬件」优先使用服务上报的数据。服务未启动时，Windows 通过系统接口和 NVIDIA 驱动自带的 nvidia-smi 查询本机信息。
- 「统计」显示用量、费用、缓存和历史请求。「请求」按需读取单次请求的输入、输出和工具调用。注意保护请求内容。
- 「接口数据」将状态、模型、运行配置和其他只读数据按字段分页，支持搜索服务文档。状态使用 /api/state/stream，断流后临时读取 /metrics 和 /slots。日志页读取最近 300 条服务日志。
- 点击「模型参数」在表格中修改配置。只读监测值来自服务，不能改写。关闭或取消编辑不会保存草稿。

## 模型目录与切换

在「启动配置」中选择模型目录。默认扫描自带配置中权重所在的目录，手动选择的路径保存在 `%LOCALAPPDATA%\Stralith\model-directory`。启动和重新读取时，启动器检查该目录顶层的 `.basalt` 文件、分卷、架构及所需的 MTP、DFlash 或视觉组件。当前目录发现功能面向本机引擎的 `qwen4exp` 架构。扫描不会把权重载入显存，最终以服务启动检查为准。

原配置中的模型保留。新发现的权重以文件名为别名，复用第一个模型的参数，仅加入临时运行配置。编辑这些模型的共享参数会更新首个模型的设置。启动前点击模型设为本次首选。启动后点击「切换加载」通过 `/v1/load` 换模型，自动发现多模型时只驻留一个，关闭 RAM 停放。更换目录需要先停止本启动器管理的服务。

## 顶部监控

切页、滚动和编辑参数时，顶部始终显示 Prefill、Decode、CPU、GPU、显存、内存和专家或权重分布。点击资源区进入硬件页，点击在线专家分布返回总览查看大图。分布图按存储位置着色，亮度表示当前访问强度，图例按分组计数。可折叠左侧导航，底部的辅助功能图标可减少动效。

速度卡片左侧大字显示实时速度或上次有效请求速度。点击任一卡片的时钟可同步切换最近 10、30 或 60 秒，默认 60 秒。最大、最小和平均值取窗口内有效秒样本，空闲零值和缺失值不参与统计。服务每秒采样一次，短阶段若漏采则按最近请求的阶段结束时间补入，未缓存输入不足 512 tokens 的请求不补算 Prefill。同秒多次补算先取平均。窗口内无样本时显示横线，上次请求读数独立保留。

## 模型评测

在「模型评测」选择 CMMLU、MMLU、ARC-Challenge 或 GSM8K，勾选一个或多个模型，再选题量和思考强度。可先离线预览首题。服务启动后以 `/v1/models` 返回的可用模型和共同支持的思考档位为准。默认关闭思考。评测时优先使用这次选择的档位，不修改模型参数。

勾选顺序决定加载顺序。启动器只抽一次题，先调用 `/v1/load` 切换到目标模型，再逐题发送请求。每个模型完成整组题目后再加载下一个，结束时保留最后加载的模型。运行期间可切页或取消，取消会停止后续请求，已发出的加载操作可能仍会在服务端完成。

对比表列出各模型进度、正确率、平均每题耗时和累计思考 token 数。耗时不含模型加载。点击模型行查看明细，再点击题目查看标准答案和实际回答。可复制单个模型或全部模型的 TSV 明细，包含思考档位、预算和实际用量。窗口仅保留当前一轮成绩，服务自己的请求记录遵守引擎配置。

题库使用 [oMLX 的测试数据](https://github.com/jundot/omlx/tree/ac72c2f80a8d4d4888c8d7765382e117b39c8361/omlx/eval/data)，各数据集遵循各自的许可。新机器在仓库根目录运行 `pwsh -NoProfile -File .\launcher\scripts\install-benchmarks.ps1`。脚本固定版本并校验 SHA-256，文件保存在 `%LOCALAPPDATA%\Stralith\benchmarks`，也可用 `-SourceDirectory` 从已有目录安装。启动器不会自动联网下载题库。

本地评测使用固定排列、零样本提示、温度 0，串行调用本机 `/v1/chat/completions`。关闭思考时，选择题限 32 tokens，GSM8K 限 768 tokens。开启思考会增加思考预算和 128 tokens 余量。最低、低、中、高、很高和最高分别使用 512、1024、4096、8192、16384、24576 tokens 的预算。选择题按字母判分，GSM8K 按末尾 `####` 后的整数或单独的整数判分。只评最终答案。无法解析的回答计错，加载或请求失败会标记该模型中断并继续下一个。正确率只统计已返回的题目，比较时请核对完成进度。提示、抽样和评分与 oMLX 的部分标准流程不同。

## 代码组织

启动器在主仓库内用一个 Cargo 包维护。`src/lib.rs` 提供不依赖 GPUI 的功能，`src/main.rs` 启动桌面界面。

| 目录 | 负责的内容 |
| --- | --- |
| `src/app` | 窗口初始化、页面状态、服务生命周期、后台刷新和评测进度 |
| `src/core` | 模型配置、参数校验和保存、服务进程与日志 |
| `src/api` | 本机 HTTP 请求、接口路径、状态流和响应类型。动态字段保留原始值供表格查看 |
| `src/telemetry` | Prefill 和 Decode 速度、滑动窗口、资源统计和专家分布 |
| `src/platform` | Windows 硬件信息采集 |
| `src/benchmark` | 读取题库、逐题执行、判分和导出 |
| `src/ui` | `layout` 管理窗口、侧栏和顶部监控，`pages` 存放各页，`components` 和 `charts` 提供共用控件与图表 |
| `src/ui/theme` | 配色、字号、4 像素间距、圆角、图标和动效 |
| `src/i18n`、`locales` | 语言偏好、中英文文案。构建时检查两份词表的键名并编入程序 |
| `assets`、`presets`、`scripts` | 内嵌字体和图标、对话参数预设、构建及题库安装脚本 |

## 构建

先按[主仓库说明](../README.md)构建引擎并准备 Python 环境。启动器使用 Rust 2024 和 GPUI Kit 0.13.0。Windows 常规构建需要稳定版 Rust、MSVC 和带 fxc.exe 的 Windows SDK。在仓库根目录运行

```powershell
pwsh -NoProfile -File .\launcher\scripts\build-windows.ps1
```

便携工具链可用 `STRALITH_BUILD_HOME` 指定包含 rustup、cargo、llvm-mingw 和 shaders 的目录。脚本会运行测试并将发布版复制到启动器目录。

## 验证

在 `launcher` 目录运行以下命令，无需加载模型。

```powershell
cargo fmt --check
cargo clippy --locked --all-targets --no-deps -- -D warnings
cargo test --locked --release
cargo test --locked --no-default-features
```

GitHub Actions 在 Ubuntu 上检查不含桌面依赖的库，在 Windows 上编译并测试桌面版。真实模型和本机硬件测试单独运行。

在本机设置 `STRALITH_CONFIG` 为模型配置的绝对路径，准备好四个题库和空闲显存后，可运行 `cargo test --locked --release --test stralith local_benchmark -- --ignored --nocapture`。测试用临时配置和空闲回环端口启动服务，每个题库执行一题，检查接口、硬件、专家与请求耗时，结束后关闭服务。

[GPUI Kit 许可](LICENSE-GPUI-KIT) · [Lucide 图标许可](LICENSE-LUCIDE) · [Microsoft Fluent System Icons](https://github.com/microsoft/fluentui-system-icons)（@fluentui/svg-icons 1.1.348，[MIT](assets/icons/LICENSE.txt)，[声明](assets/icons/NOTICE.txt)）

可用 `cargo test --locked --release --test catalog switch_local_models -- --ignored --nocapture` 在临时端口验证目录扫描、加载切换、单模型驻留和两模型同题评测。需要空闲显卡、两个兼容的 Qwen4 权重和 CMMLU 题库。
