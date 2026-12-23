//! Host hardware facts -> conservative run settings for Qwen4-35B-A3B, plus common quick-pick values.
//!
//! The facts come from the launcher's pre-start hardware sample (`hardware` / `hardware_static` in
//! `platform::sample`). Recommendations only set ordinary, reversible launcher fields; the caller fills the
//! editor and the user still reviews and saves them.
use serde_json::Value;

const MIB: u64 = 1024 * 1024;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HostGpu {
    pub index: u64,
    pub name: String,
    pub vram_bytes: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HostSpec {
    pub cpu_name: String,
    pub physical_cores: Option<u32>,
    pub threads: Option<u32>,
    pub ram_bytes: u64,
    pub gpus: Vec<HostGpu>,
}

impl HostSpec {
    /// Read the launcher's hardware sample. `None` when no hardware fact was collected (e.g. a non-Windows host).
    pub fn from_details(details: &Value) -> Option<Self> {
        let hw = &details["hardware"];
        let st = &details["hardware_static"];
        if !hw.is_object() && !st.is_object() {
            return None;
        }
        let cpu_name = st["cpu_name"]
            .as_str()
            .unwrap_or_default()
            .trim()
            .to_owned();
        let u32_of = |key: &str| {
            st[key]
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .filter(|v| *v > 0)
        };
        let physical_cores = u32_of("cores");
        let threads = u32_of("threads");
        let ram_bytes = hw["ram_total"]
            .as_u64()
            .or_else(|| st["ram_total"].as_u64())
            .unwrap_or(0);
        let mut gpus = Vec::new();
        if let Some(list) = st["gpus"].as_array() {
            for gpu in list {
                let Some(index) = gpu["index"].as_u64() else {
                    continue;
                };
                let vram_bytes = hw["gpus"]
                    .as_array()
                    .and_then(|live| live.iter().find(|g| g["index"].as_u64() == Some(index)))
                    .and_then(|g| g["mem_total"].as_u64())
                    .unwrap_or(0);
                gpus.push(HostGpu {
                    index,
                    name: gpu["name"].as_str().unwrap_or("GPU").trim().to_owned(),
                    vram_bytes,
                });
            }
        } else if let Some(list) = hw["gpus"].as_array() {
            for gpu in list {
                let Some(index) = gpu["index"].as_u64() else {
                    continue;
                };
                gpus.push(HostGpu {
                    index,
                    name: "GPU".to_owned(),
                    vram_bytes: gpu["mem_total"].as_u64().unwrap_or(0),
                });
            }
        }
        gpus.sort_by_key(|g| g.index);
        let any = !cpu_name.is_empty() || ram_bytes > 0 || !gpus.is_empty();
        any.then_some(Self {
            cpu_name,
            physical_cores,
            threads,
            ram_bytes,
            gpus,
        })
    }

    pub fn ram_mib(&self) -> u64 {
        self.ram_bytes / MIB
    }

    /// The largest single card's VRAM: the main card is what bounds a one-card run.
    pub fn main_vram_mib(&self) -> u64 {
        self.gpus.iter().map(|g| g.vram_bytes).max().unwrap_or(0) / MIB
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Recommendation {
    pub key: &'static str,
    pub value: String,
}

fn round_up_to(value: u64, step: u64) -> u64 {
    value.div_ceil(step) * step
}

/// Conservative settings derived from total system RAM and the largest card's VRAM. Empty until both are known.
/// The tiers match the shipped Qwen4-35B-A3B configuration on a 16 GiB card + 32 GiB RAM; larger hosts get more
/// context, never a value outside the launcher's allowed ranges.
pub fn recommend(host: &HostSpec) -> Vec<Recommendation> {
    let vram = host.main_vram_mib();
    let ram = host.ram_mib();
    if vram == 0 || ram == 0 {
        return Vec::new();
    }
    let context: u64 = if vram >= 32_000 && ram >= 64_000 {
        1_048_576
    } else if vram >= 24_000 && ram >= 48_000 {
        524_288
    } else if vram >= 16_000 && ram >= 32_000 {
        262_144
    } else if vram >= 12_000 && ram >= 24_000 {
        131_072
    } else {
        65_536
    };
    // nvfp4 keeps long contexts inside smaller cards (and the 1M tier on a 32 GiB card); int8 is the measured
    // middle ground where both VRAM and context are comfortable.
    let kv = if context >= 524_288 || vram < 24_000 {
        "nvfp4"
    } else {
        "int8"
    };
    let running: u64 = if context >= 1_048_576 {
        4
    } else if vram >= 16_000 && ram >= 32_000 {
        8
    } else if vram >= 12_000 && ram >= 24_000 {
        4
    } else if vram >= 8_000 && ram >= 16_000 {
        2
    } else {
        1
    };
    let vram_reserve = round_up_to(vram / 16, 256).clamp(768, 4096);
    let ram_reserve = (ram / 10 / 256 * 256).clamp(2048, 16_384);
    let mut out = vec![
        Recommendation {
            key: "max-context",
            value: context.to_string(),
        },
        Recommendation {
            key: "kv",
            value: kv.to_owned(),
        },
        Recommendation {
            key: "max-running",
            value: running.to_string(),
        },
        Recommendation {
            key: "vram-reserve-mib",
            value: vram_reserve.to_string(),
        },
        Recommendation {
            key: "ram-reserve-mib",
            value: ram_reserve.to_string(),
        },
    ];
    // Leave two physical cores to the desktop and the serving thread; clearing the field returns to the engine's
    // own measured choice.
    if let Some(cores) = host.physical_cores {
        out.push(Recommendation {
            key: "pool-workers",
            value: cores.saturating_sub(2).max(1).to_string(),
        });
    }
    out
}

/// One field's common values: `(literal value, short display label)`. An empty value means "use the default".
pub struct CommonOption {
    pub key: &'static str,
    pub values: &'static [(&'static str, &'static str)],
}

pub const COMMON_OPTIONS: &[CommonOption] = &[
    CommonOption {
        key: "temperature",
        values: &[("0", "0"), ("0.6", "0.6"), ("0.8", "0.8"), ("1", "1")],
    },
    CommonOption {
        key: "top-p",
        values: &[("0.9", "0.9"), ("0.95", "0.95"), ("1", "1")],
    },
    CommonOption {
        key: "top-k",
        values: &[("0", "关闭"), ("20", "20"), ("40", "40")],
    },
    CommonOption {
        key: "max-context",
        values: &[
            ("32768", "32K"),
            ("65536", "64K"),
            ("131072", "128K"),
            ("262144", "256K"),
            ("524288", "512K"),
            ("1048576", "1M"),
        ],
    },
    CommonOption {
        key: "max-running",
        values: &[
            ("1", "1"),
            ("2", "2"),
            ("4", "4"),
            ("8", "8"),
            ("16", "16"),
            ("32", "32"),
        ],
    },
    CommonOption {
        key: "kv",
        values: &[
            ("fp16", "fp16"),
            ("int8", "int8"),
            ("nvfp4", "nvfp4"),
            ("k8v4", "k8v4"),
            ("k8v5", "k8v5"),
        ],
    },
    CommonOption {
        key: "kv-resident",
        values: &[("0", "0"), ("32768", "32K"), ("65536", "64K")],
    },
    CommonOption {
        key: "vram-reserve-mib",
        values: &[
            ("512", "512"),
            ("1024", "1024"),
            ("2048", "2048"),
            ("4096", "4096"),
        ],
    },
    CommonOption {
        key: "ram-reserve-mib",
        values: &[
            ("2048", "2048"),
            ("4096", "4096"),
            ("8192", "8192"),
            ("16384", "16384"),
        ],
    },
    CommonOption {
        key: "pool-workers",
        values: &[
            ("", "自动"),
            ("4", "4"),
            ("6", "6"),
            ("8", "8"),
            ("16", "16"),
        ],
    },
    CommonOption {
        key: "prefill",
        values: &[
            ("auto", "auto"),
            ("auto:8192", "8192"),
            ("auto:16384", "16384"),
            ("auto:32768", "32768"),
        ],
    },
    CommonOption {
        key: "spec",
        values: &[("0", "关闭"), ("4", "4"), ("6", "6"), ("8", "8")],
    },
    CommonOption {
        key: "drafter",
        values: &[("mtp", "MTP"), ("dflash2", "DFlash 2"), ("dmtp", "DMTP")],
    },
    CommonOption {
        key: "short-read",
        values: &[("0", "关闭"), ("32", "32"), ("64", "64"), ("128", "128")],
    },
    CommonOption {
        key: "mtp-window",
        values: &[("0", "全部"), ("32768", "32K"), ("65536", "64K")],
    },
];

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::HashMap;

    fn host(vram_gib: u64, ram_gib: u64) -> HostSpec {
        let gib = 1024 * MIB;
        HostSpec {
            cpu_name: "Test CPU".into(),
            physical_cores: Some(8),
            threads: Some(16),
            ram_bytes: ram_gib * gib,
            gpus: vec![HostGpu {
                index: 0,
                name: "Test GPU".into(),
                vram_bytes: vram_gib * gib,
            }],
        }
    }

    fn values(host: &HostSpec) -> HashMap<&'static str, String> {
        recommend(host)
            .into_iter()
            .map(|r| (r.key, r.value))
            .collect()
    }

    #[test]
    fn reads_the_hardware_sample() {
        let gib = 1024 * MIB;
        let details = json!({
            "hardware": {
                "ram_total": 32 * gib,
                "gpus": [{"index": 0, "mem_total": 16 * gib}]
            },
            "hardware_static": {
                "cpu_name": "AMD Ryzen 7 9700X 8-Core Processor",
                "cores": 8,
                "threads": 16,
                "gpus": [{"index": 0, "name": "NVIDIA GeForce RTX 5070 Ti"}]
            }
        });
        let got = HostSpec::from_details(&details).unwrap();
        assert_eq!(got.cpu_name, "AMD Ryzen 7 9700X 8-Core Processor");
        assert_eq!(got.physical_cores, Some(8));
        assert_eq!(got.threads, Some(16));
        assert_eq!(got.ram_mib(), 32768);
        assert_eq!(got.gpus[0].name, "NVIDIA GeForce RTX 5070 Ti");
        assert_eq!(got.main_vram_mib(), 16384);
        assert_eq!(HostSpec::from_details(&Value::Null), None);
    }

    #[test]
    fn tiers_follow_vram_and_ram() {
        let baseline = values(&host(16, 32));
        assert_eq!(baseline["max-context"], "262144");
        assert_eq!(baseline["kv"], "nvfp4");
        assert_eq!(baseline["max-running"], "8");
        assert_eq!(baseline["vram-reserve-mib"], "1024");
        assert_eq!(baseline["ram-reserve-mib"], "3072");
        assert_eq!(baseline["pool-workers"], "6");

        let small = values(&host(12, 24));
        assert_eq!(small["max-context"], "131072");
        assert_eq!(small["kv"], "nvfp4");
        assert_eq!(small["max-running"], "4");
        assert_eq!(small["vram-reserve-mib"], "768");
        assert_eq!(small["ram-reserve-mib"], "2304");

        let large = values(&host(32, 64));
        assert_eq!(large["max-context"], "1048576");
        assert_eq!(large["kv"], "nvfp4");
        assert_eq!(large["max-running"], "4");
        assert_eq!(large["vram-reserve-mib"], "2048");
        assert_eq!(large["ram-reserve-mib"], "6400");

        let medium = values(&host(24, 48));
        assert_eq!(medium["max-context"], "524288");
        assert_eq!(medium["kv"], "nvfp4");
        assert_eq!(medium["max-running"], "8");
        assert_eq!(medium["vram-reserve-mib"], "1536");
        assert_eq!(medium["ram-reserve-mib"], "4864");
    }

    #[test]
    fn missing_gpu_or_ram_means_no_recommendation() {
        let mut h = host(16, 32);
        h.gpus.clear();
        assert!(recommend(&h).is_empty());
        let mut h = host(16, 32);
        h.ram_bytes = 0;
        assert!(recommend(&h).is_empty());
    }
}
