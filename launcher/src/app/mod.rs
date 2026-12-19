mod evaluation;
mod lifecycle;
mod models;
mod navigation;
mod state;
mod subscriptions;
use crate::ui::{layout, theme};
use gpui_kit::{component::TitleBar, *};
pub(crate) use navigation::Page;
pub(crate) use state::Launcher;
use stralith_launcher::i18n::{self, english, t};
pub(crate) fn run() {
    gpui_kit::application()
        .with_assets(gpui_kit::assets::Assets)
        .run(|cx| {
            i18n::load();
            if let Some(path) = layout::motion_path()
                && let Ok(s) = std::fs::read_to_string(path)
            {
                cx.set_reduce_motion(s == "1");
            }
            theme::load_fonts(cx);
            gpui_kit::init(cx);
            gpui_kit::component::set_locale(if english() { "en" } else { "zh-CN" });
            cx.on_window_closed(|cx, _| {
                if cx.windows().is_empty() {
                    cx.quit()
                }
            })
            .detach();
            let opts = WindowOptions {
                window_bounds: Some(WindowBounds::centered(None, size(px(1200.), px(858.)), cx)),
                window_min_size: Some(size(px(1000.), px(630.))),
                ..TitleBar::window_options()
            };
            gpui_kit::open_window(opts, cx, |window, cx| {
                theme::apply(window, cx);
                window.set_window_title(t("Stralith · 岩核启动器"));
                window.activate_window();
                cx.new(|cx| Launcher::new(window, cx))
            })
            .detach_and_log_err(cx);
        });
}

pub(crate) use evaluation::SIZES;
