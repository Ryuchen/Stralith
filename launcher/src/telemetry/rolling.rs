use super::throughput::Phase;
use crate::api::types::Metrics;
// The server's telemetry deques advance once per second, independently of
// the SSE repaint rate. Trim before removing idle samples so they age out.
#[derive(Debug, PartialEq)]
pub struct Stats {
    pub min: f64,
    pub max: f64,
    pub avg: f64,
}
pub fn rolling(series: &[Option<f64>], span: usize) -> Option<Stats> {
    let mut values = series
        .iter()
        .rev()
        .take(span)
        .flatten()
        .copied()
        .filter(|n| n.is_finite() && *n > 0.);
    let first = values.next()?;
    let mut stats = Stats {
        min: first,
        max: first,
        avg: first,
    };
    for (i, n) in values.enumerate() {
        stats.min = stats.min.min(n);
        stats.max = stats.max.max(n);
        stats.avg += (n - stats.avg) / (i + 2) as f64;
    }
    Some(stats)
}

// Very short phases can begin and end between telemetry ticks. Use the
// request timing only for a phase without an observed positive rate. Each
// second has equal weight, even if several requests finish in that second.
pub fn sampled_rates(m: &Metrics, phase: Phase, now: f64) -> [Option<f64>; 60] {
    let history = match phase {
        Phase::Prefill => &m.history.prefill_tok_s_mean,
        Phase::Decode => &m.history.tok_s,
    };
    let mut slots = [None; 60];
    for (dst, src) in slots.iter_mut().rev().zip(history.iter().rev()) {
        *dst = *src
    }
    let mut missing = [(0., 0usize); 60];
    for r in &m.requests {
        let (Some(start), Some(speed)) = (r.time, phase.completed(r)) else {
            continue;
        };
        let first = r
            .ttft_s
            .or_else(|| r.prompt_ms.map(|ms| ms / 1000.))
            .unwrap_or(0.);
        let (begin, end) = if matches!(phase, Phase::Prefill) {
            (start, start + first)
        } else {
            (start + first, start + r.duration_s.unwrap_or(first))
        };
        let age = now - end;
        if !(-0.1..60.).contains(&age) {
            continue;
        }
        let index = 59 - age.max(0.) as usize;
        let left = 59 - (now - begin).clamp(0., 59.) as usize;
        if slots[left.min(index)..=index]
            .iter()
            .any(|v| v.is_some_and(|n| n > 0.))
        {
            continue;
        }
        missing[index].0 += speed;
        missing[index].1 += 1;
    }
    for (slot, (sum, count)) in slots.iter_mut().zip(missing) {
        if count > 0 {
            *slot = Some(sum / count as f64)
        }
    }
    slots
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn short_phases_are_counted_once_and_expire() {
        let mut m = serde_json::json!({"history":{"prefill_tok_s_mean":[0,0,0],"tok_s":[0,5,0]},"requests":[{"time":98.1,"ttft_s":0.3,"prompt_tokens":1124,"reused":100,"prompt_ms":250,"decode_tok_s":8,"duration_s":0.9}]});
        let rates = super::sampled_rates(&Metrics::decode(&m), Phase::Prefill, 100.);
        assert_eq!(rolling(&rates, 10).unwrap().avg, 4096.);
        assert_eq!(
            rolling(
                &super::sampled_rates(&Metrics::decode(&m), Phase::Decode, 100.),
                10
            )
            .unwrap()
            .avg,
            5.
        );
        assert_eq!(
            rolling(
                &super::sampled_rates(&Metrics::decode(&m), Phase::Prefill, 108.5),
                10
            ),
            None
        );
        m["history"]["prefill_tok_s_mean"] = serde_json::json!([0, 4000, 0]);
        assert_eq!(
            rolling(
                &super::sampled_rates(&Metrics::decode(&m), Phase::Prefill, 100.),
                10
            )
            .unwrap()
            .avg,
            4000.
        );
    }
    #[test]
    fn rolling_drops_old_and_idle_samples_before_averaging() {
        let data = [Some(999.), Some(2.), Some(0.), Some(4.), None, Some(9.)];
        assert_eq!(
            rolling(&data, 5),
            Some(Stats {
                min: 2.,
                max: 9.,
                avg: 5.
            })
        );
        assert_eq!(
            rolling(&data, 2),
            Some(Stats {
                min: 9.,
                max: 9.,
                avg: 9.
            })
        );
        assert_eq!(rolling(&[Some(10.), Some(0.), None, Some(0.)], 3), None);
        assert_eq!(rolling(&[], 60), None);
    }
}
