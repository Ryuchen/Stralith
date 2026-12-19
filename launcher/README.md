# Stralith 岩核启动器

双击仓库根目录的「Stralith 启动器」快捷方式，或运行 `launcher\Stralith-Launcher.exe`。确认模型文件名和监听地址后点击「启动服务」。模型加载完成后，可在底栏复制 API 地址。

- 默认读取 [stralith/qwen4.json](../stralith/qwen4.json)。「启动配置」中可以另选 v2 配置。
- 默认配置优先使用 `%LOCALAPPDATA%\Stralith\service.json` 的端口、监听地址和密钥路径。没有该文件时使用模型配置的端口，默认仅限本机。开启局域网访问需要密钥文件。
- Qwen4 MTP 配置未指定 `exp` 时，启动器在临时配置中启用与 `--combined` 相同的两项优化。
- 「模型参数」支持采样、思考与视觉、上下文、性能和高级选项。四档预设只修改思考强度与预算。保存后重启服务生效，原文件备份到配置目录下的 `backups/config/launcher/`。
- 完整日志在仓库的 `logs/serve/`。关闭窗口会停止本次启动的服务。对外部服务只做监测，手动开始评测后会向当前本机服务提交推理请求。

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

在「模型评测」选择 CMMLU、MMLU、ARC-Challenge 或 GSM8K。可先离线预览首题，加载模型后选择 5、25、100 题或全部。运行期间可以切换页面或取消评测。点击成绩行查看题目、标准答案和原始回答。「复制结果」可将制表符分隔的成绩粘贴到表格中。仅在窗口内保留当前一轮成绩，重新开始会替换成绩。服务自身的请求记录仍按引擎配置处理。

题库使用 [oMLX 的测试数据](https://github.com/jundot/omlx/tree/ac72c2f80a8d4d4888c8d7765382e117b39c8361/omlx/eval/data)，各数据集遵循各自的许可。新机器在仓库根目录运行 `pwsh -NoProfile -File .\launcher\scripts\install-benchmarks.ps1`。脚本固定版本并校验 SHA-256，文件保存在 `%LOCALAPPDATA%\Stralith\benchmarks`，也可用 `-SourceDirectory` 从已有目录安装。启动器不会自动联网下载题库。

本地评测使用固定排列、零样本提示、温度 0、关闭思考，串行调用本机 `/v1/chat/completions`。选择题按字母判分，限 32 tokens。GSM8K 按末尾 `####` 后的整数或单独的整数判分，限 768 tokens。无法解析的回答计错，传输失败中断评测，正确率仅统计已返回的题目。提示、抽样和评分策略与 oMLX 的部分标准流程不同，适合在相同条件下做本机对比。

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
