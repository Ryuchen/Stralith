use crate::ui::prelude::*;
mod format;
pub(crate) use format::*;
pub(crate) mod table;
mod text;
pub(crate) use text::*;
pub(crate) fn gradient(a: u32, b: u32) -> Background {
    linear_gradient(
        132.,
        linear_color_stop(rgb(a), 0.),
        linear_color_stop(rgb(b), 1.),
    )
}
pub(crate) fn panel() -> Div {
    v_flex()
        .w_full()
        .flex_shrink_0()
        .gap(space::GROUP)
        .p(space::CARD)
        .rounded(shape::PANEL)
        .border_1()
        .border_color(rgb(LINE))
        .bg(gradient(PANEL_TOP, PANEL_BASE))
}
pub(crate) fn title(s: impl Into<SharedString>) -> Div {
    label(s, FG, HEADING).font_weight(FontWeight::SEMIBOLD)
}
pub(crate) fn pair(k: impl Into<SharedString>, v: impl Into<SharedString>) -> Div {
    v_flex()
        .flex_1()
        .min_w_0()
        .gap(space::LABEL)
        .child(label(k, DIM, CAPTION).truncate())
        .child(
            label(v, FG, VALUE)
                .font_weight(FontWeight::SEMIBOLD)
                .truncate(),
        )
}
pub(crate) fn rule() -> Div {
    div().w_full().h(px(1.)).bg(rgb(LINE)).flex_shrink_0()
}
pub(crate) fn meter(a: &Value, b: &Value, color: u32) -> Div {
    let f = ratio(a, b).unwrap_or_default().clamp(0., 1.) as f32;
    div()
        .flex_1()
        .h(px(4.))
        .bg(rgb(TRACK))
        .rounded_full()
        .child(div().h_full().rounded_full().bg(rgb(color)).with_spring(
            "capacity",
            spring(f).from(0.),
            |d, t| d.w(relative(t.clamp(0., 1.))),
        ))
}
