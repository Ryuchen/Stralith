use gpui_kit::*;
use std::time::Duration;
pub const PAGE_ENTER: u64 = 260;
pub const EDITOR_ENTER: u64 = 280;
pub const DETAIL_ENTER: u64 = 200;

pub fn selection() -> Animation {
    Animation::new(Duration::from_millis(200))
}
pub fn stagger(index: usize) -> Animation {
    Animation::new(Duration::from_millis(200 + 48 * index as u64))
}

pub fn spring(to: f32) -> SpringAnimation<f32> {
    SpringAnimation::new(SpringConfig::new(480., 42., 1.)).to(to)
}
pub fn enter(d: Div, id: impl Into<ElementId>, ms: u64) -> impl IntoElement {
    d.with_animation(
        id,
        Animation::new(Duration::from_millis(ms)).with_easing(|x| 1. - (1. - x).powi(4)),
        |d, t| d.relative().top(px(12. * (1. - t))).opacity(0.3 + 0.7 * t),
    )
}
