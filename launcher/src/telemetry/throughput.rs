use crate::api::types::{Metrics, Timing};

#[derive(Clone, Copy)]
pub enum Phase {
    Prefill,
    Decode,
}
impl Phase {
    pub fn current(self, m: &Metrics) -> (Option<f64>, bool) {
        let (state, value) = match self {
            Self::Prefill => ("reading", m.live.prefill_tok_s_mean),
            Self::Decode => ("generating", m.live.tok_s),
        };
        if m.live.state.as_deref() == Some(state)
            && let Some(rate) = value.filter(|n| *n > 0.)
        {
            return (Some(rate), true);
        }
        (m.requests.iter().find_map(|r| self.completed(r)), false)
    }
    pub(super) fn completed(self, r: &Timing) -> Option<f64> {
        match self {
            Self::Decode => r.decode_tok_s.filter(|n| *n > 0.),
            Self::Prefill => {
                let read = r.prompt_tokens? - r.reused.unwrap_or_default();
                let ms = r.prompt_ms?;
                (read >= 512. && ms > 0.).then_some(read * 1000. / ms)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn live_and_completed_rates_exclude_cached_tokens() {
        let mut m = Metrics::decode(
            &serde_json::json!({"live":{"state":"idle","tok_s":90},"requests":[{"prompt_tokens":800,"reused":799,"prompt_ms":1,"decode_tok_s":43},{"prompt_tokens":812,"reused":300,"prompt_ms":500}]}),
        );
        assert_eq!(Phase::Prefill.current(&m), (Some(1024.), false));
        assert_eq!(Phase::Decode.current(&m), (Some(43.), false));
        m.live.state = Some("generating".into());
        assert_eq!(Phase::Decode.current(&m), (Some(90.), true))
    }
}
