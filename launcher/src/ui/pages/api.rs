use crate::ui::prelude::*;
use stralith_launcher::api::endpoints::Endpoint;
const SOURCES: &[(Endpoint, &str, &[u8])] = &[
    (Endpoint::Stream, "实时状态", glyph!("pulse")),
    (Endpoint::Health, "健康检查", glyph!("checkmark_circle")),
    (Endpoint::Metrics, "运行指标", glyph!("gauge")),
    (Endpoint::Status, "当前任务", glyph!("clock")),
    (Endpoint::Service, "服务详情", glyph!("server")),
    (Endpoint::Models, "模型目录", glyph!("cube")),
    (Endpoint::Props, "生成配置", glyph!("options")),
    (Endpoint::Slots, "槽位", glyph!("layer")),
    (Endpoint::Settings, "启动参数", glyph!("settings")),
    (Endpoint::Version, "版本", glyph!("info")),
    (Endpoint::Schema, "接口定义", glyph!("code")),
    (Endpoint::Docs, "服务文档", glyph!("book_open")),
    (Endpoint::Requests, "请求索引", glyph!("arrow_swap")),
    (Endpoint::Logs, "日志记录", glyph!("document_bullet_list")),
    (Endpoint::Prometheus, "Prometheus", glyph!("data_trending")),
];
impl Launcher {
    pub(crate) fn api(&self, cx: &mut Context<Self>) -> Div {
        let mut menu = v_flex().w(px(174.)).gap(space::LABEL).flex_shrink_0();
        for (i, &(endpoint, name, icon)) in SOURCES.iter().enumerate() {
            let active = endpoint == self.nav.endpoint;
            menu = menu.child(
                h_flex()
                    .gap(space::INLINE)
                    .child(symbol(icon, if active { BLUE } else { DIM }, 16.))
                    .child(label(t(name), if active { BLUE } else { FG }, 13.).truncate())
                    .id(("source", i))
                    .px(space::GROUP)
                    .py(space::INLINE)
                    .rounded_md()
                    .cursor_pointer()
                    .when(active, |e| e.bg(rgb(0x26405a)))
                    .hover(|e| e.bg(rgb(LINE)))
                    .on_click(cx.listener(move |v, _, _, cx| {
                        v.nav.endpoint = endpoint;
                        v.nav.section = 0;
                        v.nav.offset = 0;
                        v.nav.article = None;
                        v.monitor.data.extra.clear();
                        cx.notify()
                    })),
            );
        }
        let path = self
            .api_paths()
            .pop()
            .unwrap_or_else(|| Endpoint::Stream.path().into());
        let data = if self.nav.endpoint == Endpoint::Stream {
            &self.monitor.data.state
        } else {
            self.monitor.data.get(&path)
        };
        let mut body = panel().flex_1().min_w_0();
        let mut selected = data;
        if self.nav.endpoint == Endpoint::Stream
            && let Some(fields) = data.as_object()
        {
            let mut picker = h_flex().flex_wrap().gap(space::LABEL);
            for (i, (key, value)) in fields.iter().enumerate() {
                if self.nav.section == i {
                    selected = value
                }
                picker = picker.child(
                    Button::new(("state-key", i))
                        .label(key.clone())
                        .small()
                        .when(i == self.nav.section, |b| b.primary())
                        .on_click(cx.listener(move |v, _, _, cx| {
                            v.nav.section = i;
                            v.nav.offset = 0;
                            cx.notify()
                        })),
                );
            }
            body = body.child(picker);
        }
        let copy = json_text(selected);
        let page = if self.nav.endpoint == Endpoint::Docs {
            None
        } else {
            Some(self.fields(selected, cx))
        };
        body = body.child(
            h_flex()
                .gap(space::INLINE)
                .child(
                    label(format!("GET   {path}"), BLUE, BODY)
                        .flex_1()
                        .truncate(),
                )
                .child(
                    Button::new("edit-settings")
                        .small()
                        .label(t("编辑模型参数"))
                        .icon(symbol(glyph!("options"), FG, ICON_ACTION))
                        .disabled(self.session.profile.is_none())
                        .on_click(cx.listener(|v, _, window, cx| v.open_editor(window, cx))),
                )
                .child(
                    Button::new("copy-data")
                        .ghost()
                        .small()
                        .label(t("复制数据"))
                        .icon(symbol(glyph!("copy"), FG, ICON_ACTION))
                        .disabled(data.is_null())
                        .on_click(cx.listener(move |_, _, _, cx| {
                            cx.write_to_clipboard(ClipboardItem::new_string(copy.clone()))
                        })),
                ),
        );
        if self.nav.endpoint == Endpoint::Docs {
            body = body.child(
                h_flex()
                    .gap(space::INLINE)
                    .child(div().flex_1().child(Input::new(&self.nav.query)))
                    .child(
                        Button::new("search")
                            .label(t("搜索"))
                            .icon(symbol(glyph!("search"), FG, ICON_ACTION))
                            .on_click(cx.listener(|v, _, _, cx| {
                                v.nav.search = v
                                    .nav
                                    .query
                                    .read(cx)
                                    .value()
                                    .trim()
                                    .chars()
                                    .take(200)
                                    .collect();
                                v.nav.article = None;
                                v.monitor.data.extra.clear();
                                cx.notify()
                            })),
                    ),
            );
        }
        if data.is_null() {
            body = body.child(label(self.extra_message(), DIM, BODY))
        } else if self.nav.endpoint == Endpoint::Docs && self.nav.article.is_none() {
            let hits = array(&data["results"]);
            if hits.is_empty() {
                body = body.child(label(t("未找到相关文档"), DIM, TABLE_TEXT))
            }
            for (i, hit) in hits.iter().enumerate() {
                let file = string(&hit["path"]);
                body = body.child(
                    v_flex()
                        .id(("doc", i))
                        .gap(space::LABEL)
                        .cursor_pointer()
                        .p(space::INLINE)
                        .hover(|e| e.bg(rgb(LINE)))
                        .child(label(string(&hit["heading"]), FG, BODY))
                        .child(label(file.clone(), BLUE, CAPTION))
                        .child(label(string(&hit["snippet"]), DIM, TABLE_TEXT))
                        .on_click(cx.listener(move |v, _, _, cx| {
                            v.nav.article = Some(file.clone());
                            v.monitor.data.extra.clear();
                            cx.notify()
                        })),
                );
            }
        } else if self.nav.endpoint == Endpoint::Docs {
            body = body.child(text_block(data["content"].as_str().unwrap_or_default()))
        } else {
            body = body.child(page.unwrap())
        }
        h_flex()
            .w_full()
            .flex_shrink_0()
            .items_start()
            .gap(space::GROUP)
            .child(menu)
            .child(body)
    }
}
