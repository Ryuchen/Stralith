//! Per-model overrides. Empty fields inherit from the shared engine or Stralith.
use crate::config::Profile;
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::{fs, io::Write, path::PathBuf};
use tempfile::Builder;

pub const GROUPS: [&str; 5] = ["采样", "思考与视觉", "上下文", "性能", "高级"];

#[derive(Debug)]
pub struct Preset {
    pub title: &'static str,
    pub effort: String,
    pub budget: u64,
    pub output: u64,
}

impl Preset {
    pub fn load(profile: &Profile) -> Result<Vec<Self>> {
        let path = profile.root().join("presets/qwen4-chat.json");
        let text = if path.try_exists()? {
            fs::read_to_string(path)?
        } else {
            include_str!("../../presets/qwen4-chat.json").to_owned()
        };
        let data: Value = serde_json::from_str(text.trim_start_matches('\u{feff}'))?;
        let mut presets: Vec<Self> = vec![];
        for (key, title) in [
            ("main", "主 Agent"),
            ("code", "日常编程"),
            ("agent", "并行子任务"),
            ("quick", "简单问答"),
        ] {
            let p = &data[key];
            let effort = p["reasoning_effort"].as_str().context("缺少思考强度")?;
            let budget = p["reasoning_budget_tokens"]
                .as_u64()
                .context("缺少思考预算")?;
            let output = p["max_tokens"].as_u64().context("缺少输出上限")?;
            ensure!(
                budget > 0 && budget < output && output <= i32::MAX as u64,
                "{title} 的预算无效"
            );
            ensure!(
                !presets
                    .iter()
                    .any(|v| v.effort == effort && v.budget == budget),
                "预设的强度和预算重复"
            );
            let preset = Self {
                title,
                effort: effort.into(),
                budget,
                output,
            };
            for (name, value) in preset.edits() {
                FIELDS
                    .iter()
                    .flat_map(|group| group.iter())
                    .find(|f| f.key == name)
                    .context("缺少预设字段")?
                    .parse(&value)?;
            }
            presets.push(preset);
        }
        Ok(presets)
    }

    pub fn edits(&self) -> [(&'static str, String); 2] {
        [
            ("reasoning-effort", self.effort.clone()),
            ("reasoning-budget-tokens", self.budget.to_string()),
        ]
    }

    pub fn request(&self, alias: &str) -> Value {
        serde_json::json!({"model":alias, "reasoning_effort":self.effort,
            "reasoning_budget_tokens":self.budget, "max_tokens":self.output})
    }
}

#[derive(Clone, Copy)]
pub enum Kind {
    Int(i64, i64),
    Float,
    Choice(&'static [&'static str]),
    Flag,
    Auto,
    Prefill,
    Vision,
    Gpu,
    GpuShare,
    Relaxed,
    Text,
    Pair,
    ControlScaled,
    CvecDir,
}
use Kind::*;
const COUNT: Kind = Int(0, i32::MAX as i64);
#[derive(Clone, Copy)]
pub struct Field {
    pub key: &'static str,
    pub title: &'static str,
    pub hint: &'static str,
    pub kind: Kind,
}
const fn field(key: &'static str, title: &'static str, hint: &'static str, kind: Kind) -> Field {
    Field {
        key,
        title,
        hint,
        kind,
    }
}

pub const FIELDS: [&[Field]; 5] = [
    &[
        field("temperature", "温度", "0 为贪心采样", Float),
        field("top-p", "Top P", "大于 0，最多 1", Float),
        field("top-k", "Top K", "0 或 -1 关闭", Int(-1, i32::MAX as i64)),
        field("min-p", "Min P", "0 至 1", Float),
        field("presence-penalty", "存在惩罚", "按是否出现", Float),
        field("frequency-penalty", "频率惩罚", "按出现次数", Float),
        field("repetition-penalty", "重复惩罚", "1 关闭", Float),
        field(
            "penalty-last-n",
            "惩罚窗口",
            "0 至 4096 tokens",
            Int(0, 4096),
        ),
    ],
    &[
        field(
            "reasoning-effort",
            "思考强度",
            "none 关闭",
            Choice(&["none", "low", "medium", "high", "xhigh", "max"]),
        ),
        field("reasoning-budget-tokens", "思考预算", "tokens", COUNT),
        field("thinking-loop-tokens", "连续重复上限", "0 关闭", COUNT),
        field("thinking-max-codeblocks", "思考代码块上限", "0 关闭", COUNT),
        field("answer-room", "回答预留", "auto 或 tokens", Auto),
        field("fit-max-tokens", "适配输出上限", "", Flag),
        field("grammar", "语法约束", "", Flag),
        field(
            "script-filter",
            "文字过滤",
            "",
            Choice(&["off", "auto", "ban-cjk", "ban-latin"]),
        ),
        field(
            "vision",
            "视觉处理",
            "cpu / dynamic / off / GPU 编号",
            Vision,
        ),
        field(
            "video-max-tokens",
            "视频预算",
            "64 至 262144",
            Int(64, 262144),
        ),
    ],
    &[
        field("max-context", "上下文上限", "tokens", Int(1, 2_147_483_639)),
        field("max-running", "并发槽位", "1 至 64", Int(1, 64)),
        field(
            "kv",
            "KV 缓存精度",
            "按模型支持情况选择",
            Choice(&["fp16", "int8", "nvfp4", "k8v4", "k8v5"]),
        ),
        field("kv-pool", "共享 KV 池", "", Flag),
        field("kv-resident", "常驻 KV 单元", "0 为全部常驻", COUNT),
        field("checkpoint-pool-mib", "检查点内存池", "MiB", COUNT),
        field("prompt-cache", "提示缓存数量", "", COUNT),
        field("prompt-cache-every", "检查点间隔", "tokens", COUNT),
        field("prompt-cache-root", "首轮缓存阈值", "tokens", COUNT),
        field(
            "turn-token",
            "轮次起始 token",
            "默认使用模型定义",
            Int(-1, i32::MAX as i64),
        ),
        field(
            "tail-role-token",
            "尾部角色 token",
            "-1 关闭",
            Int(-1, i32::MAX as i64),
        ),
        field(
            "image-pad-id",
            "图像占位 token",
            "-1 使用模型定义",
            Int(-1, i32::MAX as i64),
        ),
        field(
            "conversation-cache-mib",
            "对话缓存上限",
            "MiB，0 关闭",
            COUNT,
        ),
        field(
            "conversation-cache-prefault-mib",
            "对话缓存预取",
            "MiB，0 关闭",
            COUNT,
        ),
        field("conversation-cache-slots", "静默对话槽位数", "", COUNT),
        field(
            "conversation-cache-min-free-mib",
            "缓存最低空闲内存",
            "MiB",
            COUNT,
        ),
        field(
            "conversation-cache-min-tokens",
            "最小缓存 tokens",
            "",
            COUNT,
        ),
        field(
            "conversation-cache-disk-min-tokens",
            "磁盘缓存最小 tokens",
            "0 不限制",
            COUNT,
        ),
        field(
            "conversation-cache-disk-mib",
            "磁盘对话缓存",
            "MiB，0 关闭",
            COUNT,
        ),
        field(
            "conversation-cache-disk-queue-mib",
            "磁盘写入队列",
            "MiB",
            COUNT,
        ),
        field(
            "conversation-cache-eviction",
            "对话缓存淘汰策略",
            "",
            Choice(&["lru", "value"]),
        ),
        field(
            "conversation-cache-dir",
            "磁盘缓存目录",
            "留空使用模型目录",
            Text,
        ),
    ],
    &[
        field("gpu", "GPU 编号", "例如 0、0,1 或 all", Gpu),
        field(
            "pool-workers",
            "CPU 工作线程",
            "0 自动",
            Int(0, i32::MAX as i64),
        ),
        field("vram-reserve-mib", "预留显存", "MiB", COUNT),
        field("ram-reserve-mib", "预留内存", "MiB", COUNT),
        field(
            "resident-budget-gib",
            "专家常驻内存上限",
            "GiB，留空自动",
            Float,
        ),
        field("prefill", "预填充分块", "auto / auto:N / 正整数", Prefill),
        field("prefill-cpu-share", "CPU 预填充比例", "0 至 1", Float),
        field("expert-cache", "专家缓存", "auto 或数量", Auto),
        field("short-read", "短输入阈值", "tokens", COUNT),
        field(
            "drafter",
            "草稿模型",
            "",
            Choice(&["mtp", "dflash2", "dmtp"]),
        ),
        field("spec", "推测解码窗口", "0 或 1 关闭", Int(0, 256)),
        field(
            "gpu-mode",
            "多 GPU 模式",
            "peer 或 split",
            Choice(&["peer", "split"]),
        ),
        field("gpu-share", "GPU 份额", "例如 3,1", GpuShare),
        field("mtp-window", "MTP 窗口", "cells，0 为全部", COUNT),
        field("mtp-max-t", "MTP 最大窗口", "0 跟随 --spec", COUNT),
        field("suffix-draft", "后缀草稿长度", "tokens，0 关闭", COUNT),
        field(
            "dmtp-weights",
            "DMTP 权重格式",
            "",
            Choice(&["bf16", "nvfp4"]),
        ),
        field(
            "more-samplers",
            "更多采样器",
            "on 或 off",
            Choice(&["on", "off"]),
        ),
        field("vram-elastic", "弹性显存", "", Flag),
        field(
            "vram-segment-mib",
            "显存分段大小",
            "MiB，至少 64",
            Int(64, i32::MAX as i64),
        ),
        field("expert-profile", "专家配置", "专家放置配置文件", Text),
        field("expert-profile-save", "保存专家配置", "文件路径", Text),
        field(
            "expert-profile-save-every",
            "保存间隔",
            "分钟，0 仅退出时",
            Float,
        ),
        field("peer-exclusive", "peer 独占专家", "", Flag),
        field("peer-reserve-mib", "peer 预留显存", "MiB", COUNT),
        field("adapt-every", "自适应周期", "窗口数，0 关闭", COUNT),
        field("adapt-decay", "自适应衰减", "(0, 1]", Float),
        field("adapt-swaps", "自适应交换数", "0 关闭", COUNT),
        field(
            "peer-adapt-swaps",
            "peer 自适应交换数",
            "-1 跟随主卡",
            Int(-1, i32::MAX as i64),
        ),
        field(
            "pool-affinity",
            "CPU 池亲和性",
            "",
            Choice(&["auto", "p-cores", "all"]),
        ),
        field("mmap-experts", "专家文件映射", "", Flag),
        field("shared-expert-arena", "共享专家映射文件", "文件路径", Text),
        field("resident-cpu-experts", "RAM 专家副本", "", Flag),
        field("resident-experts", "常驻专家模式", "", Flag),
    ],
    &[
        field("stall-seconds", "无响应超时", "秒", COUNT),
        field(
            "relaxed-drafting",
            "宽松推测解码",
            "false 关闭，或 (0, 1]",
            Relaxed,
        ),
        field("route-prior", "路由先验", "", Flag),
        field("route-tail-skip", "跳过尾部专家", "", Flag),
        field("ple-io", "PLE 读取方式", "", Choice(&["direct", "ram"])),
        field("ple-inflight", "PLE 并发读取数", "", Int(1, 1024)),
        field("ple-row-cache", "PLE 行缓存", "行", COUNT),
        field(
            "vision-external",
            "外部视觉编码器",
            "使用 stralith-vision",
            Flag,
        ),
        field(
            "rope-scaling",
            "RoPE 缩放",
            "none / linear / yarn",
            Choice(&["none", "linear", "yarn"]),
        ),
        field("rope-scale", "RoPE 缩放因子", "linear/yarn 的因子", Float),
        field("rope-freq-base", "RoPE 频率基数", "0 为模型默认", Float),
        field("rope-freq-scale", "RoPE 频率缩放", "0 自动", Float),
        field("yarn-orig-ctx", "YaRN 原始上下文", "0 为模型默认", Float),
        field("yarn-ext-factor", "YaRN 外推因子", "", Float),
        field("yarn-attn-factor", "YaRN 注意力因子", "", Float),
        field("yarn-beta-fast", "YaRN beta fast", "", Float),
        field("yarn-beta-slow", "YaRN beta slow", "", Float),
        field("control-vector", "控制向量", "文件路径", Text),
        field(
            "control-vector-scaled",
            "控制向量与缩放",
            "FILE:SCALE[,...]",
            ControlScaled,
        ),
        field(
            "control-vector-layer-range",
            "控制向量层范围",
            "A B 或 [A,B]",
            Pair,
        ),
        field("cvec-mode", "控制向量模式", "", Choice(&["add", "project"])),
        field("cvec-dir", "控制向量方向", "per-layer 或 single:L", CvecDir),
    ],
];

fn display(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        _ => v.to_string(),
    }
}

impl Field {
    pub fn parse(&self, s: &str) -> Result<Value> {
        let s = s.trim();
        let int = |lo: i64, hi: i64| -> Result<Value> {
            let v = s.parse::<i64>().context("请输入整数")?;
            ensure!((lo..=hi).contains(&v), "允许范围为 {lo} 至 {hi}");
            Ok(v.into())
        };
        match self.kind {
            Flag => match s {
                "true" => Ok(true.into()),
                "false" => Ok(false.into()),
                _ => bail!("请选择开启或关闭"),
            },
            Choice(options) => {
                ensure!(options.contains(&s), "参数值不在可选范围内");
                Ok(s.into())
            }
            Int(lo, hi) => int(lo, hi),
            Auto if s == "auto" => Ok(s.into()),
            Auto => int(0, i32::MAX as i64),
            Prefill if matches!(s, "auto" | "auto:8192" | "auto:16384" | "auto:32768") => {
                Ok(s.into())
            }
            Prefill => {
                int(1, i32::MAX as i64).context("请输入正整数、auto 或 auto:8192 / 16384 / 32768")
            }
            Vision => {
                ensure!(
                    matches!(s, "cpu" | "dynamic" | "off") || s.parse::<u32>().is_ok(),
                    "请输入 cpu、dynamic、off 或 GPU 编号"
                );
                Ok(s.into())
            }
            Gpu => {
                if s == "all" {
                    return Ok(s.into());
                }
                let mut ids = Vec::new();
                for n in s.split(',') {
                    let id = n
                        .trim()
                        .parse::<u32>()
                        .context("请用英文逗号分隔 GPU 编号")?;
                    ensure!(!ids.contains(&id), "GPU 编号不能重复");
                    ids.push(id);
                }
                ensure!(!ids.is_empty() && ids.len() <= 8, "最多 8 个 GPU 编号");
                Ok(s.into())
            }
            GpuShare => {
                let weights: Vec<&str> = s.split(',').map(str::trim).collect();
                ensure!(
                    (2..=8).contains(&weights.len())
                        && weights
                            .iter()
                            .all(|n| n.parse::<f64>().is_ok_and(|v| v.is_finite() && v > 0.0)),
                    "请填写 2 至 8 个以英文逗号分隔的正数份额，例如 3,1"
                );
                Ok(s.into())
            }
            Text => {
                ensure!(!s.is_empty(), "请输入取值");
                Ok(s.into())
            }
            Pair => {
                let clean = s.trim().trim_start_matches('[').trim_end_matches(']');
                let values: Vec<&str> = clean
                    .split(|c: char| c == ',' || c.is_whitespace())
                    .filter(|v| !v.is_empty())
                    .collect();
                ensure!(values.len() == 2, "请输入两个整数，例如 1 39");
                let a = values[0].parse::<i64>().context("请输入整数")?;
                let b = values[1].parse::<i64>().context("请输入整数")?;
                ensure!(
                    (i32::MIN as i64..=i32::MAX as i64).contains(&a)
                        && (i32::MIN as i64..=i32::MAX as i64).contains(&b),
                    "超出 int32 范围"
                );
                ensure!(a <= 0 || b <= 0 || a <= b, "起始层不能大于结束层");
                Ok(serde_json::json!([a, b]))
            }
            ControlScaled => {
                ensure!(!s.is_empty(), "请输入 FILE:SCALE");
                for item in s.split(',') {
                    let item = item.trim();
                    let colon = item.rfind(':').context("应为 FILE:SCALE")?;
                    ensure!(colon > 0 && colon + 1 < item.len(), "应为 FILE:SCALE");
                    let path = item[..colon].trim();
                    let scale = item[colon + 1..]
                        .trim()
                        .parse::<f32>()
                        .context("缩放值应为有限数字")?;
                    ensure!(!path.is_empty() && scale.is_finite(), "应为 FILE:SCALE");
                }
                Ok(s.into())
            }
            CvecDir => {
                if s == "per-layer" {
                    return Ok(s.into());
                }
                let layer = s
                    .strip_prefix("single:")
                    .context("请输入 per-layer 或 single:L")?;
                let layer = layer.parse::<i64>().context("层号应为整数")?;
                ensure!((0..=i32::MAX as i64).contains(&layer), "层号超出范围");
                Ok(s.into())
            }
            Relaxed if matches!(s, "false" | "true") => Ok((s == "true").into()),
            Float | Relaxed => {
                let v = s.parse::<f64>().context("请输入数字")?;
                ensure!(v.is_finite(), "请输入有限数值");
                match self.key {
                    "temperature" => {
                        ensure!(v >= 0., "不能小于 0");
                        ensure!(v <= f32::MAX as f64, "不能超出 float32 范围");
                    }
                    "top-p" => {
                        ensure!(v > 0. && v <= 1., "应大于 0 且不超过 1");
                        ensure!((v as f32) > 0.0, "数值过小，超出 float32 范围");
                    }
                    "relaxed-drafting" => {
                        ensure!(v > 0. && v <= 1., "应大于 0 且不超过 1")
                    }
                    "min-p" | "prefill-cpu-share" => {
                        ensure!((0.0..=1.0).contains(&v), "允许范围为 0 至 1")
                    }
                    "repetition-penalty" => ensure!(v > 0., "应大于 0"),
                    "resident-budget-gib" => ensure!(
                        v > 0. && v <= (u64::MAX >> 30) as f64,
                        "应大于 0 且不超过 17179869183"
                    ),
                    "adapt-decay" => ensure!(v > 0. && v <= 1., "应大于 0 且不超过 1"),
                    "expert-profile-save-every" => ensure!(v >= 0., "不能小于 0"),
                    "rope-scale" | "yarn-orig-ctx" => {
                        ensure!(v == 0. || v >= 1., "应为 0 或不小于 1")
                    }
                    "rope-freq-base" => ensure!(v == 0. || v > 1., "应为 0 或大于 1"),
                    "rope-freq-scale" => ensure!(v >= 0., "不能小于 0"),
                    "yarn-ext-factor" => ensure!(v >= -1., "不能小于 -1"),
                    "yarn-attn-factor" | "yarn-beta-fast" | "yarn-beta-slow" => {
                        ensure!(v > 0., "应大于 0")
                    }
                    _ => {}
                }
                Ok(v.into())
            }
        }
    }
}

pub(crate) fn existing_key<'a>(entry: &'a Value, key: &'a str) -> &'a str {
    entry
        .as_object()
        .and_then(|o| {
            o.keys().find(|k| {
                k.trim()
                    .trim_start_matches("--")
                    .replace('_', "-")
                    .eq_ignore_ascii_case(key)
            })
        })
        .map(String::as_str)
        .unwrap_or(key)
}

impl Profile {
    pub fn overrides(&self, index: usize, key: &str) -> (String, String) {
        let index = if self.models[index].discovered {
            0
        } else {
            index
        };
        let entry = &self.raw["models"][index];
        let shared = &self.raw["engine"];
        (
            display(&entry[existing_key(entry, key)]),
            display(&shared[existing_key(shared, key)]),
        )
    }

    /// Validate the complete change set before creating any files.
    pub fn save_parameters(
        &self,
        index: usize,
        changes: &[(&str, String)],
    ) -> Result<Option<PathBuf>> {
        let index = if self.models.get(index).context("模型不存在")?.discovered {
            0
        } else {
            index
        };
        let mut next = self.raw.clone();
        let entry = next["models"].get_mut(index).context("模型不存在")?;
        for (key, s) in changes {
            let field = FIELDS
                .iter()
                .flat_map(|g| g.iter())
                .find(|f| f.key == *key)
                .context("不支持修改此参数")?;
            let actual = existing_key(entry, key).to_owned();
            let text = s.trim();
            if text == display(&entry[&actual]) {
                continue;
            }
            if text.is_empty() {
                entry.as_object_mut().unwrap().shift_remove(&actual);
            } else {
                entry[&actual] = field.parse(text).with_context(|| field.title)?;
            }
        }
        if next == self.raw {
            return Ok(None);
        }
        let entry = &next["models"][index];
        let effective = |key: &str| {
            let shared = &next["engine"];
            entry
                .get(existing_key(entry, key))
                .unwrap_or(&shared[existing_key(shared, key)])
        };
        if changes
            .iter()
            .any(|(key, _)| matches!(*key, "max-running" | "kv-pool"))
            && effective("kv-pool") == false
        {
            ensure!(
                display(effective("max-running"))
                    .parse::<u64>()
                    .unwrap_or(1)
                    >= 2,
                "关闭共享 KV 池需要至少 2 个并发槽位"
            );
        }
        if changes
            .iter()
            .any(|(k, _)| matches!(*k, "kv" | "kv-resident"))
            && effective("kv-resident").as_u64().unwrap_or(0) > 0
        {
            ensure!(
                !matches!(effective("kv").as_str(), Some("k8v4" | "k8v5" | "nvfp4")),
                "此 KV 精度不支持流式缓存，请将常驻 KV 单元设为 0"
            );
        }
        if changes
            .iter()
            .any(|(k, _)| matches!(*k, "gpu" | "gpu-mode" | "gpu-share"))
        {
            let gpu = display(effective("gpu"));
            let mode = display(effective("gpu-mode"));
            let share = display(effective("gpu-share"));
            if gpu != "all" {
                let count = if gpu.is_empty() {
                    1
                } else {
                    gpu.split(',').filter(|s| !s.trim().is_empty()).count()
                };
                if count == 1 {
                    ensure!(mode.is_empty(), "单 GPU 不能设置 gpu-mode");
                    ensure!(share.is_empty(), "单 GPU 不能设置 gpu-share");
                } else {
                    ensure!(!mode.is_empty(), "多个 GPU 需要选择 gpu-mode");
                    ensure!(count <= 8, "最多 8 个 GPU 编号");
                    if mode == "peer" {
                        ensure!(count <= 4, "gpu-mode peer 最多支持 4 个 GPU");
                    }
                    if mode == "split" {
                        ensure!(count <= 8, "gpu-mode split 最多支持 8 个 GPU");
                    }
                    if !share.is_empty() {
                        ensure!(
                            share.split(',').count() == count,
                            "GPU 份额数量必须与 GPU 数量一致"
                        );
                    }
                }
            }
        }
        ensure!(
            !self.path.symlink_metadata()?.file_type().is_symlink(),
            "配置是符号链接，请直接打开原文件编辑"
        );
        let text = fs::read_to_string(&self.path)?;
        let current: Value = serde_json::from_str(text.trim_start_matches('\u{feff}'))?;
        ensure!(
            current == self.raw,
            "配置已被其他程序修改，请取消编辑并刷新后再试"
        );
        let dir = self.root().join("backups/config/launcher");
        fs::create_dir_all(&dir)?;
        let mut backup = Builder::new()
            .prefix(&format!(
                "{}-{}-",
                self.path.file_stem().unwrap().to_string_lossy(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)?
                    .as_millis()
            ))
            .suffix(".json")
            .tempfile_in(&dir)?;
        backup.write_all(text.as_bytes())?;
        backup.as_file().sync_all()?;
        let (_, backup_path) = backup.keep()?;
        let mut tmp = Builder::new()
            .prefix(".stralith-edit-")
            .tempfile_in(self.root())?;
        if text.starts_with('\u{feff}') {
            tmp.write_all(b"\xef\xbb\xbf")?;
        }
        let pretty = serde_json::to_string_pretty(&next)?;
        if text.contains("\r\n") {
            write!(tmp, "{}\r\n", pretty.replace('\n', "\r\n"))?
        } else {
            writeln!(tmp, "{pretty}")?
        }
        tmp.as_file()
            .set_permissions(self.path.metadata()?.permissions())?;
        tmp.as_file().sync_all()?;
        ensure!(
            fs::read_to_string(&self.path)? == text,
            "配置已发生变化，请取消编辑并刷新"
        );
        tmp.persist(&self.path)
            .context("无法替换配置，请检查写入权限")?;
        Ok(Some(backup_path))
    }
}
