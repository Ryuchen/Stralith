//! Wire fields consumed by the launcher. The data explorer retains the original payload.
use serde::Deserialize;
#[derive(Clone, Debug, PartialEq, Default)]
pub enum Health {
    #[default]
    Offline,
    Occupied,
    Loading(String),
    Ready(String),
    Idle(String),
}

#[derive(Deserialize)]
pub(super) struct HealthResponse {
    service: String,
    model: Option<String>,
    loaded: Option<bool>,
    loading: Option<bool>,
    status: Option<String>,
    api_key: Option<bool>,
    percent: Option<f64>,
}
impl HealthResponse {
    pub fn classify(self) -> (Health, bool) {
        if self.service != "stralith" {
            return (Health::Occupied, false);
        }
        let name = self.model.unwrap_or_default();
        let status = if self.loaded == Some(true) {
            Health::Ready(name)
        } else if self.loading == Some(true)
            || matches!(self.status.as_deref(), Some("starting" | "loading"))
        {
            Health::Loading(self.percent.map(|p| format!("{p:.0}%")).unwrap_or_default())
        } else {
            Health::Idle(name)
        };
        (status, self.api_key.unwrap_or_default())
    }
}
#[derive(Deserialize)]
pub(super) struct Completion {
    pub choices: Vec<Choice>,
}
#[derive(Deserialize)]
pub(super) struct Choice {
    pub message: Message,
}
#[derive(Deserialize)]
pub(super) struct Message {
    pub content: Option<String>,
}

#[derive(Default, Deserialize, Debug)]
pub struct Live {
    pub state: Option<String>,
    pub tok_s: Option<f64>,
    pub prefill_tok_s_mean: Option<f64>,
}
#[derive(Default, Deserialize, Debug)]
pub struct Timing {
    pub time: Option<f64>,
    pub ttft_s: Option<f64>,
    pub duration_s: Option<f64>,
    pub prompt_tokens: Option<f64>,
    pub reused: Option<f64>,
    pub prompt_ms: Option<f64>,
    pub decode_tok_s: Option<f64>,
}
#[derive(Default, Deserialize, Debug)]
#[serde(default)]
pub struct History {
    pub tok_s: Vec<Option<f64>>,
    pub prefill_tok_s_mean: Vec<Option<f64>>,
}
#[derive(Default, Deserialize, Debug)]
#[serde(default)]
pub struct Experts {
    pub kind: Option<String>,
    pub total: Option<u64>,
    pub tier: Vec<Option<u8>>,
    pub routed: Vec<Option<f64>>,
    pub recent: Vec<Option<f64>>,
}
#[derive(Default, Deserialize, Debug)]
pub struct Gpu {
    pub index: Option<u32>,
    pub util: Option<f64>,
    pub mem_used: Option<u64>,
    pub mem_total: Option<u64>,
    pub temp: Option<f64>,
}
#[derive(Default, Deserialize, Debug)]
#[serde(default)]
pub struct Hardware {
    pub cpu: Option<f64>,
    pub ram_used: Option<u64>,
    pub ram_total: Option<u64>,
    pub gpus: Vec<Gpu>,
}
#[derive(Default, Debug)]
pub struct Metrics {
    pub live: Live,
    pub requests: Vec<Timing>,
    pub history: History,
    pub experts: Experts,
    pub hardware: Option<Hardware>,
}
impl Metrics {
    pub fn decode(state: &serde_json::Value) -> Self {
        // Fields and sections may be absent while the engine is loading.
        Self {
            live: Live::deserialize(&state["live"]).unwrap_or_default(),
            requests: state["requests"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|r| Timing::deserialize(r).ok())
                .collect(),
            history: History::deserialize(&state["history"]).unwrap_or_default(),
            experts: Experts::deserialize(&state["experts_map"]).unwrap_or_default(),
            hardware: Hardware::deserialize(&state["hardware"]).ok(),
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn partial_frame_preserves_good_sections() {
        let m = Metrics::decode(
            &json!({"live":{"state":"generating","tok_s":23.1},"requests":[{"time":"invalid"},{"prompt_tokens":80}],"experts_map":null,"hardware":{"gpus":[{"mem_used":12345}]},"unknown":true}),
        );
        assert_eq!(m.live.tok_s, Some(23.1));
        assert_eq!(m.requests.len(), 1);
        assert!(m.experts.tier.is_empty());
        assert_eq!(m.hardware.unwrap().gpus[0].mem_used, Some(12345));
    }
    #[test]
    fn only_stralith_can_request_credentials() {
        let input = json!({"service":"other","api_key":true,"loaded":true});
        assert_eq!(
            serde_json::from_value::<HealthResponse>(input)
                .unwrap()
                .classify(),
            (Health::Occupied, false)
        );
    }
}
