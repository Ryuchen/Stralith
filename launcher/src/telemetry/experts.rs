use crate::api::types::Experts;
#[derive(Default, Debug, PartialEq)]
pub struct Distribution {
    pub counts: [usize; 4],
    pub active: usize,
    pub peak: f64,
    pub total: f64,
    pub weights: bool,
}
impl Experts {
    pub fn distribution(&self) -> Distribution {
        let mut result = Distribution {
            weights: self.kind.as_deref() == Some("weights"),
            ..Default::default()
        };
        for &id in self.tier.iter().flatten() {
            if let Some(n) = result.counts.get_mut(id as usize) {
                *n += 1
            }
        }
        for &n in self.routed.iter().flatten().filter(|&&n| n > 0.) {
            result.active += 1;
            result.peak = result.peak.max(n);
            result.total += n;
        }
        result
    }
}
#[test]
fn unknown_tiers_are_not_attributed() {
    let map = Experts {
        tier: vec![Some(0), Some(2), Some(5), None],
        routed: vec![Some(2.), None, Some(0.), Some(7.)],
        ..Default::default()
    };
    let d = map.distribution();
    assert_eq!(d.counts, [1, 0, 1, 0]);
    assert_eq!(d.active, 2);
    assert_eq!(d.total, 9.);
    assert_eq!(d.peak, 7.);
}
