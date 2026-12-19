use gpui_kit::{
    Styled,
    component::{Icon, IconName, Sizable},
    px, rgb,
};

pub(crate) const ICON_ACTION: f32 = 16.;
pub(crate) const ICON_SECTION: f32 = 19.;

pub fn symbol(bytes: &'static [u8], color: u32, size: f32) -> Icon {
    Icon::default()
        .data(bytes)
        .with_size(px(size))
        .text_color(rgb(color))
}
pub(crate) fn ico(name: IconName, tint: u32) -> Icon {
    Icon::new(name)
        .with_size(px(ICON_ACTION))
        .text_color(rgb(tint))
}
