# 岩核上游合并计划

第 1 节第 3、4 项已完成移植和本地验证。性能基线和实验待执行。目标机器为 Windows、RTX 5070 Ti 16 GiB、Ryzen 7 9700X、32 GiB RAM。保留现有 OpenAI 和 Anthropic 接口、鉴权、视觉、工具调用、LoRA 隔离及独立 NVIDIA 运行库。服务配置和模型目录不随本计划迁移。

以岩核 `dc2e204eb` 为起点，限定 [Basalt 分叉点至 v0.8.0](https://github.com/jesdga95/basalt/compare/04090743ef1f2478bc07256d438972e8b463f09f...v0.8.0) 和 [Strata v0.2.31 至 v0.2.32](https://github.com/Niko1221/Strata/compare/v0.2.31...v0.2.32)。Basalt 按提交挑选，Strata 按机制在现有实现上验证。每步可单独撤回，失败时保留原路径。先检查重复工作、来源和许可证，保留原作者信息。

## 1. 先补基线与兼容性

1. 保存当前启动参数、二进制及模型 SHA-256、来源提交、未提交差异和工具链版本。保留现有本地启动器修改。基准使用独立端口与配置，独占显卡时安排停服窗口，结束后恢复原服务并验证鉴权和流式请求。
2. 同机测官方 Basalt v0.8.0 与岩核独立运行库联合版。使用同一 ZhStyle NVFP4、NVFP4 KV、MTP 8、5600 专家槽、9 GiB RAM 预算、6 个专家线程、300 W、种子 42。核对两边实际专家驻留、模板、上下文和采样参数。无法一致的项目单列。保留 [v0.7.3 历史对照](results-v0.6-official.md)，本轮改动收益统一相对本轮岩核基线计算。Strata 的 GGUF 跑分不作 NVFP4 对照。
3. 独立移入 Basalt [MSVC 半精度舍入修正](https://github.com/jesdga95/basalt/commit/489a12c08)，验证 MSVC 全新编译、临界值、非有限值和模型输出。[锁页预算日志](https://github.com/jesdga95/basalt/commit/9a64e15fb) 仅在自动预算时有价值，手动 9 GiB 也要测试，不能误报 45% 上限。两者分别提交。
4. 优先移入 [模型推理强度声明](https://github.com/jesdga95/basalt/commit/e4e569dcf)，按实际模板推导 `reasoning.supported_efforts` 和 `default_effort`，同步 OpenAPI 与测试。核对 ZhStyle 默认值、关闭思考、未知模板、模型切换后的缓存失效。加入 [异常 UTF-8](https://github.com/jesdga95/basalt/commit/1ab02d308) 和 [休眠拒绝](https://github.com/jesdga95/basalt/commit/b03084745) 回归用例，这两项上游只增加测试。保留本地启动测试差异，检查未授权访问、流式、工具、图片及原有客户端。

### 本地移植验证

独立构建的 Windows 主引擎已通过链接和参数枚举。MSVC 检查覆盖全部 65536 种半精度位模式及舍入边界，NaN 按类别比较。专家文件测试通过，另用小型合成专家分别测试自动预算和手动 9 GiB 预算，仅前者输出 45% 上限。

隔离 HTTP 测试使用模拟引擎和 Qwen4 模板，配置 `xhigh` 时 `/v1/models` 报告 `max`、`high`、`low`、`none`，默认值为 `max`。针对 Windows 调整了可执行文件后缀和休眠测试时间戳。未重启在线服务，未跑真实权重性能对照。

## 2. 首个性能实验围绕专家调度

[Strata #8859](https://github.com/Niko1221/Strata/pull/8859) 在高速链路上尝试减少 CPU 线程池唤醒。[本机历史探针](results-v0.5.md) 为 28.9 GB/s，[联合版诊断](results-v0.7.md) 中对话、结构化、散文的 CPU 晚到分别为 0.912、0.042、0.107 ms/窗口。优先看对话。历史结果只用于选题。

[调度入口](../src/models/qwen4exp/decode/expert_dispatch.cpp) 和 [bus_by_rows](../include/stralith/core/expert_tier.hpp) 显示，当前单卡验证路径中 `pcie_num` 取 1 至 255 时，未命中份额按 CPU 耗时除以 CPU 与传输耗时之和估算，再按行数挑选。启动记录的 0.55 不能当作实测搬运比例。当前 CLI 没有可直接使用的 `--pcie-frac`。先用测试入口隔离验证阶段，保持预填充策略不变，不复用会同时改动预填充的诊断模式。

| 组别 | 未命中专家策略 | 用途 |
|---|---|---|
| A | 现有动态分配 | 每个实验的对照 |
| B | 关闭未命中专家的 PCIe 分流 | 测 CPU 路径成本 |
| C | 对可搬运专家优先走 GPU | 测唤醒与等待能否减少 |

逐层记录总未命中、可搬运、实际搬运、CPU 回退、分组容量、传输字节及 CPU 晚到。非锁页、缺少权重地址、布局限制、暂存空间不足时保留原回退。测 0、1、多个未命中和满容量边界，避免把 C 组等同于完全禁用 CPU。先确认分组确有变化，再测 A/B 和 A/C。

仅在 C 有可复现收益时研究自适应切换。参考 [Strata 规则](https://github.com/Niko1221/Strata/blob/v0.2.32/engine/include/strata/core/pcie_share_rule.hpp) 的 20 GB/s 起点与 CPU 专家池吞吐 75% 条件。用实测专家处理速率统一单位，不能代入系统 RAM 带宽。探测失效或收益不稳时保留 A，不新增持久配置。

## 3. 独立验证的候选

| 顺序 | 来源和本地位置 | 验证与取舍 |
|---|---|---|
| 1 | [Strata #9728](https://github.com/Niko1221/Strata/pull/9728) · [Web 历史消息](../serve/web/chat.js) | 当前普通助手历史仅回传正文。先复现开启思考后追问的前缀失配，再仅在同页面、模型、适配器和推理强度相同，完整且未编辑、无工具的轮次复用已有字段。不得新增持久化、日志或跨会话复用。比较第二、三轮复用 token、实际预填充量和首字延迟。远程 API 单测客户端带与不带字段，服务端不自行补齐历史。无失配则停止。 |
| 2 | [Basalt 739f1159d](https://github.com/jesdga95/basalt/commit/739f1159d) · [映射内存复制](../src/kernels/cuda/elementwise.cu) | 只测试线程块上限从 64 到 16。先统计每次复制大小，按 256 线程、每线程 4 个 float，至多 16384 个 float 的调用不受影响。重点检查 Qwen4 验证输入、PLE 和 QSA。大复制不在耗时路径上则停止。 |
| 3 | [Strata #9141](https://github.com/Niko1221/Strata/pull/9141) · [编译期栈检查](../cmake/check_kernel_stack.cmake) 与 [启动设置](../src/program/cli/gpu.cpp) | 先核对生成值、实际 CUDA 栈限制和加载前后显存。仅追踪能增加常驻专家或降低回退的重复分配。验证 262144 上下文配置、并发 1/4/8、视觉和 LoRA 切换峰值。禁止用降低安全余量冒充回收。 |
| 4 | [Strata #8806](https://github.com/Niko1221/Strata/pull/8806) · [草稿器选择](./__main__.py) | 当前联合优化使用 MTP，DFlash2 单独立项。先确认特征层、草稿权重和模板兼容，再在双方可用的相同配置下测接受率、每窗口保留量、吞吐与峰值显存。保留 MTP 默认值。 |

不移入 Q8 Gather 和多卡归并。当前单卡 Qwen4 未找到相关 Gather 调用，改动集中于其他模型及 PeerShare。跳过多卡锁页策略、其他模型、模型迁移器和前端整体替换。已继承的 NVFP4 长提示注意力及单卡内存借用修复不再重复移植。

## 4. 合并与回退

- 每项单独对照。原生测试覆盖对话、结构化、散文及 4K/16K/64K 预填充。远程场景另测首字 p50/p95、总吞吐、错误率及缓存命中。固定并发进入顺序，区分冷、热缓存。正常跑分与计时诊断分开。
- 同场交替运行 ABBA，每轮独立重启。保存命令、配置、二进制哈希、实际功率上限、驻留分布、逐轮输出和 token ID 哈希。建议至少两组 ABBA，主指标同向且超过基线波动，其余负载无可复现退化，才考虑默认开启。样本不足时继续复测。
- 保持数值路径的改动检验逐 token 一致性。CPU/GPU 换算路径、舍入或归约变化按[贡献规范](../CONTRIBUTING.md)执行配对 BF16 全量质量测试，记录 KLD、Top-1、PPL 比值和误差。缺少对应参考权重时不作无损结论，不默认启用。
- 最后将通过的改动合并复测，对照原始岩核联合版和官方 v0.8.0。汇总实际叠加结果，不相加单项百分比。更新 README 与研究记录，按兼容性、API、独立性能实验和最终复测分批提交。未通过的实验保留记录，撤回代码或关闭实验入口。
