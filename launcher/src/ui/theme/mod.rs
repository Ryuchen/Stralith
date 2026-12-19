pub(crate) mod colors;
pub(crate) mod icons;
pub(crate) mod motion;
pub(crate) mod shape;
pub(crate) mod spacing;
pub(crate) mod typography;
use colors::*;
use gpui_kit::{
    App, Window,
    component::{Theme, ThemeMode},
    rgb,
};
pub(crate) fn load_fonts(cx: &App) {
    cx.text_system()
        .add_fonts(vec![
            std::borrow::Cow::Borrowed(include_bytes!("../../../assets/fonts/MiSans-Regular.ttf")),
            std::borrow::Cow::Borrowed(include_bytes!("../../../assets/fonts/MiSans-Bold.ttf")),
        ])
        .expect("MiSans");
}
pub(crate) fn apply(window: &mut Window, cx: &mut App) {
    Theme::change(ThemeMode::Dark, Some(window), cx);
    let theme = Theme::global_mut(cx);
    theme.font_family = typography::FAMILY.into();
    theme.mono_font_family = typography::FAMILY.into();
    theme.colors.button_primary = rgb(BLUE).into();
    theme.colors.button_primary_foreground = rgb(ON_PRIMARY).into();
    theme.colors.button_primary_hover = rgb(PRIMARY_HOVER).into();
    theme.colors.button_primary_active = rgb(PRIMARY_ACTIVE).into();
    theme.tokens.button_primary = theme.colors.button_primary.into();
    theme.tokens.button_primary_foreground = theme.colors.button_primary_foreground.into();
    theme.tokens.button_primary_hover = theme.colors.button_primary_hover.into();
    theme.tokens.button_primary_active = theme.colors.button_primary_active.into();
}
