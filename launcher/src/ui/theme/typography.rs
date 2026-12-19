use gpui_kit::{Div, ParentElement, SharedString, Styled, div, px, rgb};
pub(crate) const FAMILY: &str = "MiSans";
pub(crate) const CAPTION: f32 = 12.;
pub(crate) const TABLE_TEXT: f32 = 13.;
pub(crate) const BODY: f32 = 14.;
pub(crate) const VALUE: f32 = 15.;
pub(crate) const HEADING: f32 = 16.;

pub(crate) fn label(s: impl Into<SharedString>, color: u32, size: f32) -> Div {
    div()
        .text_size(px(size))
        .text_color(rgb(color))
        .child(s.into())
}
