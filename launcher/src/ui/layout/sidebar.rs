use super::motion_path;
use crate::ui::prelude::*;
impl Page {
    pub(crate) fn info(self) -> (&'static str, &'static [u8], &'static [u8]) {
        match self {
            Self::Overview => (t("总览"), glyph!("home"), glyph!("home_filled")),
            Self::Hardware => (
                t("硬件信息"),
                glyph!("desktop_pulse"),
                glyph!("desktop_pulse_filled"),
            ),
            Self::Slots => (t("运行槽位"), glyph!("server"), glyph!("server_filled")),
            Self::Stats => (
                t("用量统计"),
                glyph!("chart_multiple"),
                glyph!("chart_multiple_filled"),
            ),
            Self::Requests => (
                t("API 请求"),
                glyph!("arrow_swap"),
                glyph!("arrow_swap_filled"),
            ),
            Self::Logs => (
                t("运行日志"),
                glyph!("document_bullet_list"),
                glyph!("document_bullet_list_filled"),
            ),
            Self::Api => (
                t("接口数据"),
                glyph!("plug_connected"),
                glyph!("plug_connected_filled"),
            ),
            Self::Config => (t("启动配置"), glyph!("settings"), glyph!("settings_filled")),
            Self::Bench => (t("模型评测"), glyph!("beaker"), glyph!("beaker_filled")),
        }
    }
}
impl Launcher {
    fn nav_item(
        &self,
        p: Page,
        compact: bool,
        short: bool,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let (name, outline, filled) = p.info();
        let selected = self.nav.page == p;
        let hover = self.nav.hovered == Some(p);
        let icon = symbol(
            if selected { filled } else { outline },
            if selected { BLUE } else { FG },
            21.,
        );
        let row = h_flex()
            .id(("nav", p as usize))
            .w_full()
            .h(px(if short { 32. } else { 40. }))
            .rounded(shape::CONTROL)
            .relative()
            .flex_shrink_0()
            .when(selected, |d| {
                d.bg(gradient(NAV_ACTIVE_TOP, NAV_ACTIVE_BASE)).child(
                    div()
                        .absolute()
                        .left_0()
                        .w(px(3.))
                        .rounded_full()
                        .bg(rgb(BLUE))
                        .with_animation(("indicator", p as usize), selection(), |e, t| {
                            e.h(px(5. + 15. * (1. - (1. - t).powi(3))))
                        }),
                )
            })
            .cursor_pointer()
            .hover(|s| s.bg(rgba(NAV_HOVER)))
            .active(|s| s.bg(rgba(NAV_PRESSED)))
            .on_hover(cx.listener(move |v, over: &bool, _, cx| {
                if *over {
                    v.nav.hovered = Some(p)
                } else if v.nav.hovered == Some(p) {
                    v.nav.hovered = None
                }
                cx.notify()
            }))
            .on_click(cx.listener(move |v, _, _, cx| v.go(p, cx)))
            .child(
                h_flex()
                    .w(px(44.))
                    .flex_shrink_0()
                    .justify_center()
                    .child(icon)
                    .with_spring("lift", spring(if hover { 2.5 } else { 0. }), |d, x| {
                        d.relative().left(px(x))
                    }),
            )
            .when(!compact, |d| {
                d.child(
                    label(name, if selected { NAV_SELECTED } else { NAV_TEXT }, 14.)
                        .when(selected, |d| d.font_weight(FontWeight::SEMIBOLD))
                        .whitespace_nowrap(),
                )
            })
            .when(compact, |d| {
                d.tooltip(move |w, cx| {
                    gpui_kit::component::tooltip::Tooltip::new(name).build(w, cx)
                })
            });
        row.when(p == Page::Bench && self.bench.running, |d| {
            d.child(
                div()
                    .ml_auto()
                    .mr(space::INLINE)
                    .size(px(6.))
                    .rounded_full()
                    .bg(rgb(MINT)),
            )
        })
    }
    pub(crate) fn sidebar(
        &self,
        small: bool,
        short: bool,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let compact = small || self.nav.compact;
        let reduced = cx.reduce_motion();
        let motion = if reduced {
            t("开启动效")
        } else {
            t("减少动效")
        };
        let language = if english() { "简体中文" } else { "English" };
        let mut bar = v_flex()
            .h_full()
            .px(space::INLINE)
            .py(space::INLINE)
            .flex_shrink_0()
            .overflow_hidden()
            .gap(space::LABEL)
            .bg(gradient(NAV_TOP, NAV_BASE));
        let collapse = Button::new("collapse")
            .ghost()
            .small()
            .icon(symbol(
                if compact {
                    glyph!("panel_left_expand")
                } else {
                    glyph!("panel_left_contract")
                },
                DIM,
                18.,
            ))
            .tooltip(t("切换导航栏"))
            .on_click(cx.listener(|v, _, _, cx| {
                v.nav.compact = !v.nav.compact;
                cx.notify()
            }));
        if !compact {
            bar = bar.child(
                h_flex()
                    .h(px(32.))
                    .px(space::INLINE)
                    .justify_between()
                    .child(label(t("工作区"), DIM, CAPTION).whitespace_nowrap())
                    .child(collapse),
            )
        } else if !small {
            bar = bar.child(h_flex().justify_center().child(collapse))
        }
        for p in [
            Page::Overview,
            Page::Hardware,
            Page::Bench,
            Page::Slots,
            Page::Stats,
            Page::Requests,
            Page::Logs,
            Page::Api,
        ] {
            if p == Page::Slots {
                bar = bar.child(rule().my(space::LABEL));
                if !compact {
                    bar = bar.child(
                        label(t("运行监控"), DIM, CAPTION)
                            .pl(space::INLINE)
                            .h(px(if short { 20. } else { 28. }))
                            .pt(space::LABEL)
                            .whitespace_nowrap(),
                    )
                }
            }
            bar = bar.child(self.nav_item(p, compact, short, cx))
        }
        let motion = Button::new("motion")
            .ghost()
            .w(px(36.))
            .icon(symbol(
                glyph!("accessibility"),
                if reduced { AMBER } else { BLUE },
                19.,
            ))
            .tooltip(motion)
            .on_click(cx.listener(move |_, _, _, cx| {
                cx.set_reduce_motion(!reduced);
                if let Some(path) = motion_path() {
                    if let Some(dir) = path.parent() {
                        let _ = std::fs::create_dir_all(dir);
                    }
                    let _ = std::fs::write(path, if reduced { "0" } else { "1" });
                }
                cx.notify()
            }));
        let language = Button::new("language")
            .ghost()
            .when(compact, |b| b.w(px(36.)))
            .when(!compact, |b| b.flex_1())
            .icon(symbol(glyph!("translate"), DIM, ICON_SECTION))
            .tooltip(language)
            .when(!compact, |b| b.label(language))
            .on_click(cx.listener(|v, _, window, cx| {
                i18n::toggle();
                gpui_kit::component::set_locale(if english() { "en" } else { "zh-CN" });
                window.set_window_title(t("Stralith · 岩核启动器"));
                let current = v.nav.query.read(cx).value();
                v.nav.query = cx.new(|cx| {
                    InputState::new(window, cx)
                        .placeholder(t("搜索服务文档"))
                        .default_value(current)
                });
                cx.notify();
            }));
        bar.child(div().flex_1())
            .child(self.nav_item(Page::Config, compact, short, cx))
            .child(rule().my(space::LABEL))
            .child(
                h_flex()
                    .w_full()
                    .gap(space::LABEL)
                    .when(compact, |d| d.flex_col())
                    .child(language)
                    .child(motion),
            )
            .with_spring(
                "sidebar",
                spring(if compact { 60. } else { 184. }),
                |d, w| d.w(px(w)),
            )
    }
}
