use crate::api::types::{Gpu, Hardware};
use serde::Deserialize;
use serde_json::Value;

/// The raw adapter details are also available to the hardware inspector.
#[derive(Default)]
pub struct Machine {
    pub details: Value,
    pub hardware: Hardware,
}
impl Machine {
    pub fn sample(cpu: &mut Option<(u64, u64)>) -> Self {
        let details = crate::platform::sample(cpu);
        let hardware = Hardware::deserialize(&details["hardware"]).unwrap_or_default();
        Self { details, hardware }
    }
}
#[derive(Debug, Clone, Copy)]
pub struct Usage {
    pub ratio: Option<f64>,
    pub bytes: Option<u64>,
}
impl Usage {
    fn load(percent: Option<f64>) -> Self {
        Self {
            ratio: percent.map(|p| p / 100.),
            bytes: None,
        }
    }
    fn memory(used: Option<u64>, total: Option<u64>) -> Self {
        Self {
            ratio: used
                .zip(total)
                .filter(|(_, t)| *t > 0)
                .map(|(u, t)| u as f64 / t as f64),
            bytes: used,
        }
    }
}
impl Hardware {
    pub fn usage(&self) -> [Usage; 4] {
        let empty = Gpu::default();
        let gpu = self.gpus.first().unwrap_or(&empty);
        [
            Usage::load(self.cpu),
            Usage::load(gpu.util),
            Usage::memory(gpu.mem_used, gpu.mem_total),
            Usage::memory(self.ram_used, self.ram_total),
        ]
    }
}
#[test]
fn missing_adapter_keeps_cpu_metrics() {
    let hw = Hardware {
        cpu: Some(40.),
        ram_used: Some(20),
        ram_total: Some(0),
        ..Default::default()
    };
    let [cpu, gpu, _, ram] = hw.usage();
    assert_eq!(cpu.ratio, Some(0.4));
    assert_eq!(gpu.ratio, None);
    assert_eq!(ram.ratio, None);
}
