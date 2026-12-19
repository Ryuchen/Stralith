use serde_json::{Value, json};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Effort {
    #[default]
    Off,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
}
impl Effort {
    pub const ALL: [Self; 7] = [
        Self::Off,
        Self::Minimal,
        Self::Low,
        Self::Medium,
        Self::High,
        Self::XHigh,
        Self::Max,
    ];
    pub fn id(self) -> &'static str {
        match self {
            Self::Off => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
        }
    }
    pub fn budget(self) -> u32 {
        match self {
            Self::Off => 0,
            Self::Minimal => 512,
            Self::Low => 1024,
            Self::Medium => 4096,
            Self::High => 8192,
            Self::XHigh => 16384,
            Self::Max => 24576,
        }
    }
    pub fn supported(self, models: &[String], rows: &[Value]) -> bool {
        self == Self::Off
            || (!models.is_empty()
                && models.iter().all(|model| {
                    rows.iter()
                        .find(|r| r["id"] == *model)
                        .and_then(|r| r["reasoning"]["supported_efforts"].as_array())
                        .is_some_and(|tiers| tiers.iter().any(|tier| tier == self.id()))
                }))
    }

    pub(super) fn request(self, model: &str, prompt: &str, answer_limit: u32) -> Value {
        let enabled = self != Self::Off;
        let mut req = json!({"model":model,"messages":[{"role":"user","content":prompt}],
            "temperature":0,"stream":false,
            "max_tokens":answer_limit+self.budget()+if enabled {128}else{0},
            "chat_template_kwargs":{"enable_thinking":enabled}});
        if enabled {
            req["reasoning_effort"] = self.id().into();
            req["reasoning_budget_tokens"] = self.budget().into();
        }
        req
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shared_tiers_only() {
        let models = vec!["a".into(), "b".into()];
        let rows = json!([{"id":"a","reasoning":{"supported_efforts":["high","low","none"]}},
            {"id":"b","reasoning":{"supported_efforts":["max","low","none"]}}]);
        let rows = rows.as_array().unwrap();
        assert!(Effort::Low.supported(&models, rows));
        assert!(!Effort::High.supported(&models, rows));
        assert!(!Effort::Low.supported(&models, &rows[..1]));
        assert!(Effort::Off.supported(&models, &[]));
    }
    #[test]
    fn thinking_reserves_room_for_the_answer() {
        let plain = Effort::Off.request("a", "?", 32);
        assert_eq!(plain["max_tokens"], 32);
        assert_eq!(plain["chat_template_kwargs"]["enable_thinking"], false);
        assert!(plain.get("reasoning_effort").is_none());
        for level in Effort::ALL.into_iter().skip(1) {
            let req = level.request("b", "?", 768);
            assert_eq!(req["model"], "b");
            assert_eq!(req["chat_template_kwargs"]["enable_thinking"], true);
            assert_eq!(req["reasoning_effort"], level.id());
            assert_eq!(req["reasoning_budget_tokens"], level.budget());
            assert!(req["max_tokens"].as_u64().unwrap() >= level.budget() as u64 + 768);
        }
    }
}
