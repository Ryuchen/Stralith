use crate::ui::prelude::*;
use gpui_kit::component::TitleBar;
use std::path::PathBuf;
const MARK:&[u8]=br#"<svg xmlns="http://www.w3.org/2000/svg" width="36" height="36" viewBox="0 0 36 36"><path fill="black" d="M18 1 32 9 18 17 4 9zM3 12l13 7.5V35L3 27zm30 0v7l-13 7.5v-7zm0 10.5V27l-13 8v-5z"/></svg>"#;

pub fn motion_path() -> Option<PathBuf> {
    config::state_dir().map(|d| d.join("reduce-motion"))
}

impl Launcher {
    fn header(&self, cx: &mut Context<Self>) -> Div {
        let running = self.session.service.is_some();
        let external = !running && self.session.status != Health::Offline;
        let model = self
            .session
            .profile
            .as_ref()
            .and_then(|p| p.models.get(self.session.selected));
        let title = self.monitor.data.state["engine"]["model"]
            .as_str()
            .or_else(|| model.map(|m| m.name.as_str()))
            .unwrap_or(t("未选择模型"));

        let st = &self.monitor.data.state["live"]["state"];
        let (tint, state) = match &self.session.status {
            Health::Offline if running => (AMBER, t("正在启动").into()),
            Health::Offline => (DIM, t("未启动").into()),
            Health::Occupied if running => (AMBER, t("等待响应").into()),
            Health::Occupied => (RED, t("端口已占用").into()),
            Health::Loading(p) => (AMBER, ui_format!("loading", p = p)),
            Health::Ready(_) | Health::Idle(_) => (
                MINT,
                match st.as_str() {
                    Some("reading") => t("预填充"),
                    Some("generating") => t("生成中"),
                    Some("asleep") => t("休眠"),
                    Some("unloaded") => t("已卸载"),
                    Some("idle") => t("空闲"),
                    _ => t("已连接"),
                }
                .to_string(),
            ),
        };
        let mut launch = Button::new("launch")
            .w(px(144.))
            .h(px(36.))
            .on_click(cx.listener(|v, _, _, cx| v.control(cx)));
        launch = if running {
            launch
                .danger()
                .icon(symbol(glyph!("stop_filled"), FG, 17.))
                .label(t("停止服务"))
        } else {
            launch
                .primary()
                .icon(symbol(glyph!("play_filled"), ON_PRIMARY, 17.))
                .label(if external && self.session.status != Health::Occupied {
                    t("外部服务")
                } else {
                    t("启动服务")
                })
                .disabled(
                    self.library.scanning || external || !model.is_some_and(|m| m.bytes.is_some()),
                )
        };

        h_flex()
            .h(px(64.))
            .gap(space::GROUP)
            .flex_shrink_0()
            .child(label(self.nav.page.info().0, FG, 26.).font_weight(FontWeight::BOLD))
            .child(
                h_flex()
                    .gap(space::INLINE)
                    .rounded_full()
                    .px(space::GROUP)
                    .h(px(28.))
                    .bg(rgba((tint << 8) | 0x18))
                    .child(div().size(px(7.)).rounded_full().bg(rgb(tint)))
                    .child(label(state, tint, CAPTION)),
            )
            .child(div().flex_1().min_w_0().when(
                !self.monitor.data.state.is_null() || self.nav.page != Page::Overview,
                |d| d.child(label(title.to_owned(), DIM, TABLE_TEXT).truncate()),
            ))
            .child(
                Button::new("parameters")
                    .h(px(36.))
                    .icon(symbol(glyph!("options"), FG, 18.))
                    .label(t("模型参数"))
                    .disabled(
                        model.is_none()
                            || self.bench.running
                            || self.library.scanning
                            || self.library.switching.is_some(),
                    )
                    .on_click(cx.listener(|v, _, window, cx| v.open_editor(window, cx))),
            )
            .child(launch)
    }
    fn footer(&self, cx: &mut Context<Self>) -> Div {
        let addr = format!(
            "http://127.0.0.1:{}/v1",
            self.session.profile.as_ref().map_or(8080, |p| p.port)
        );
        let totals_data = &self.monitor.data.state["totals"];
        let tip = if self.session.service.is_some() {
            t("关闭窗口将停止服务")
        } else if self.session.status != Health::Offline {
            t("仅监测外部服务")
        } else if self.session.lan {
            t("局域网访问已开启")
        } else {
            t("仅本机访问")
        };
        let elapsed = self
            .session
            .service
            .as_ref()
            .map(|s| s.since.elapsed().as_secs());
        h_flex()
            .w_full()
            .flex_shrink_0()
            .h(px(36.))
            .gap(space::INLINE)
            .child(symbol(glyph!("globe"), BLUE, ICON_ACTION))
            .child(label(addr.clone(), FG, TABLE_TEXT))
            .child(
                Button::new("copy")
                    .small()
                    .ghost()
                    .icon(if self.copied.is_some() {
                        symbol(glyph!("checkmark"), MINT, ICON_ACTION)
                    } else {
                        symbol(glyph!("copy"), DIM, ICON_ACTION)
                    })
                    .tooltip(t("复制 API 地址"))
                    .on_click(cx.listener(move |v, _, _, cx| {
                        cx.write_to_clipboard(ClipboardItem::new_string(addr.clone()));
                        v.copied = Some(Instant::now());
                        cx.notify()
                    })),
            )
            .when(self.monitor.data.secured, |d| {
                d.child(symbol(glyph!("shield_lock"), MINT, ICON_ACTION))
            })
            .child(label(tip, DIM, CAPTION).truncate())
            .when_some(elapsed, |row, s| {
                row.child(label(
                    format!("{:02}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60),
                    DIM,
                    12.,
                ))
            })
            .child(div().flex_1())
            .when(!totals_data.is_null(), |row| {
                row.child(label(
                    ui_format!(
                        "requests_input_output",
                        num(&totals_data["requests"]),
                        num(&totals_data["prompt"]),
                        num(&totals_data["written"])
                    ),
                    DIM,
                    12.,
                ))
            })
    }
}

impl Render for Launcher {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let shell = v_flex()
            .size_full()
            .font_family(crate::ui::theme::typography::FAMILY)
            .bg(rgb(BG))
            .child(
                TitleBar::new()
                    .bg(rgb(BG))
                    .border_color(rgb(LINE))
                    .h(px(36.))
                    .child(
                        h_flex()
                            .gap(space::INLINE)
                            .child(
                                Icon::default()
                                    .data(MARK)
                                    .with_size(px(22.))
                                    .text_color(rgb(BLUE)),
                            )
                            .child(label("Stralith", FG, HEADING).font_weight(FontWeight::BOLD))
                            .child(label(t("推理启动器"), DIM, CAPTION)),
                    ),
            );
        let shell = shell.child(self.ribbon(cx));
        let mut ui = v_flex()
            .flex_1()
            .min_h_0()
            .w_full()
            .rounded_tl(px(12.))
            .border_l_1()
            .border_t_1()
            .border_color(rgb(LINE))
            .bg(gradient(0x1d2530, 0x171a20))
            .text_color(rgb(FG))
            .text_size(px(14.))
            .font_family(crate::ui::theme::typography::FAMILY);
        if self.editor.is_some() {
            return shell.child(ui.child(enter(self.render_editor(cx), "editor", EDITOR_ENTER)));
        }
        ui = ui
            .px(if window.viewport_size().width < px(1120.) {
                space::CARD
            } else {
                space::PAGE
            })
            .pb(space::LABEL)
            .min_w_0()
            .child(self.header(cx));
        if let Some(e) = self
            .session
            .error
            .as_ref()
            .or(self.monitor.data.error.as_ref())
        {
            ui = ui.child(label(e.clone(), RED, TABLE_TEXT).flex_shrink_0().truncate())
        }
        let content = match self.nav.page {
            Page::Overview => self.overview(cx),
            Page::Hardware => self.hardware(),
            Page::Slots => self.slot_details(cx),
            Page::Stats => self.stats(cx),
            Page::Requests => self.requests(cx),
            Page::Logs => self.logs(cx),
            Page::Api => self.api(cx),
            Page::Bench => self.benchmark(cx),
            Page::Config => self.config_panel(cx),
        };
        let small = window.viewport_size().width < px(1120.);
        shell.child(
            h_flex()
                .flex_1()
                .min_h_0()
                .w_full()
                .items_stretch()
                .child(self.sidebar(small, window.viewport_size().height < px(760.), cx))
                .child(
                    ui.child(
                        v_flex()
                            .id(SharedString::from(format!(
                                "page-{}-{}-{}-{}-{}-{}",
                                self.nav.page as usize,
                                self.nav.endpoint.path(),
                                self.nav.section,
                                self.nav.request.is_some(),
                                self.nav.article.is_some(),
                                self.nav.offset
                            )))
                            .w_full()
                            .flex_1()
                            .min_h_0()
                            .overflow_y_scroll()
                            .child(enter(
                                content,
                                ("page-in", self.nav.page as usize),
                                PAGE_ENTER,
                            )),
                    )
                    .child(self.footer(cx)),
                ),
        )
    }
}
