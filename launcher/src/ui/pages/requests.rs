use crate::ui::prelude::*;
use stralith_launcher::api::endpoints::{MONITOR, request_detail};
impl Launcher {
    pub(crate) fn requests(&self, cx: &mut Context<Self>) -> Div {
        let history = self.monitor.data.get(MONITOR);
        let mut head = h_flex()
            .gap(space::GROUP)
            .child(
                h_flex()
                    .gap(space::INLINE)
                    .child(symbol(glyph!("arrow_swap"), BLUE, ICON_SECTION))
                    .child(title(t("API 请求"))),
            )
            .child(label(
                ui_format!(
                    "in_flight_recorded",
                    num(&history["in_flight"]),
                    array(&history["requests"]).len(),
                    num(&history["capacity"])
                ),
                DIM,
                13.,
            ));
        if let Some(id) = &self.nav.request {
            let path = request_detail(id);
            let d = self.monitor.data.get(&path);
            head = head.child(div().flex_1()).child(
                Button::new("back")
                    .icon(symbol(glyph!("arrow_left"), FG, ICON_ACTION))
                    .label(t("返回列表"))
                    .on_click(cx.listener(|v, _, _, cx| v.go(Page::Requests, cx))),
            );
            let mut detail = panel().child(head);
            if d.is_null() {
                return detail.child(label(self.extra_message(), DIM, BODY));
            }
            let mut tabs = h_flex().gap(space::INLINE);
            for (i, label) in [
                t("对话"),
                t("工具"),
                t("请求体"),
                t("响应体"),
                t("全部字段"),
            ]
            .into_iter()
            .enumerate()
            {
                tabs = tabs.child(
                    Button::new(("request-tab", i))
                        .small()
                        .label(label)
                        .when(self.nav.section == i, |b| b.primary())
                        .on_click(cx.listener(move |v, _, _, cx| {
                            v.nav.section = i;
                            v.nav.offset = 0;
                            cx.notify()
                        })),
                );
            }
            detail = detail
                .child(
                    h_flex()
                        .gap(space::INLINE)
                        .child(pair(t("模型"), string(&d["model"])))
                        .child(pair("HTTP", string(&d["http_status"])))
                        .child(pair(t("总用时"), unit(&d["wallclock_s"], 2, " s")))
                        .child(pair(t("首字延迟"), unit(&d["first_token_s"], 2, " s")))
                        .child(pair(
                            t("生成速度"),
                            unit(&d["timings"]["predicted_per_second"], 1, " tok/s"),
                        )),
                )
                .child(tabs);
            if self.nav.section == 4 {
                return detail.child(self.fields(d, cx));
            }
            let keys: &[&str] = match self.nav.section {
                0 => &["input", "reasoning", "output", "error"],
                1 => &["tools", "tool_calls"],
                2 => &["input"],
                _ => &["response"],
            };
            let mut values = serde_json::Map::new();
            for &k in keys {
                if d[k].is_null() {
                    continue;
                }
                let parsed = d[k]
                    .as_str()
                    .and_then(|s| serde_json::from_str::<Value>(s).ok());
                let val = parsed.as_ref().unwrap_or(&d[k]);
                let value = if self.nav.section == 0 && k == "input" && val["messages"].is_array() {
                    &val["messages"]
                } else {
                    val
                };
                let name = if d[format!("{k}_truncated")] == true {
                    format!("{k} · {}", t("服务端已截断"))
                } else {
                    k.into()
                };
                values.insert(name, value.clone());
            }
            if values.is_empty() {
                return detail.child(label(t("暂无数据"), DIM, TABLE_TEXT));
            }
            return detail.child(self.fields(&Value::Object(values), cx));
        }
        let rows = array(&history["requests"]);
        let mut body = panel().child(head).child(rule());
        if rows.is_empty() {
            return body.child(label(self.extra_message(), DIM, BODY));
        }
        for (i, r) in rows.iter().enumerate() {
            let id = string(&r["id"]);
            let status = match r["state"].as_str() {
                Some("completed") => t("已完成"),
                Some("error") => t("失败"),
                Some("generating") => t("生成中"),
                Some("queued") => t("排队"),
                _ => t("处理中"),
            };
            body = body.child(
                h_flex()
                    .id(("request", i))
                    .gap(space::GROUP)
                    .py(space::INLINE)
                    .px(space::INLINE)
                    .rounded_md()
                    .cursor_pointer()
                    .hover(|s| s.bg(rgb(LINE)))
                    .child(
                        v_flex()
                            .flex_1()
                            .min_w_0()
                            .gap(space::LABEL)
                            .child(label(string(&r["path"]), FG, BODY).truncate())
                            .child(
                                label(format!("{}    {id}", string(&r["model"])), DIM, CAPTION)
                                    .truncate(),
                            ),
                    )
                    .child(
                        label(
                            format!("{} tokens", num(&r["usage"]["total_tokens"])),
                            DIM,
                            13.,
                        )
                        .w(px(128.)),
                    )
                    .child(
                        label(
                            unit(&r["timings"]["predicted_per_second"], 1, " tok/s"),
                            FG,
                            13.,
                        )
                        .w(px(112.)),
                    )
                    .child(label(unit(&r["wallclock_s"], 2, " s"), FG, TABLE_TEXT).w(px(90.)))
                    .child(label(
                        status,
                        if status == t("失败") { RED } else { MINT },
                        13.,
                    ))
                    .child(ico(IconName::ChevronRight, DIM))
                    .on_click(cx.listener(move |v, _, _, cx| {
                        v.nav.request = Some(id.clone());
                        v.nav.section = 0;
                        v.nav.offset = 0;
                        cx.notify()
                    })),
            );
        }
        body
    }
}
