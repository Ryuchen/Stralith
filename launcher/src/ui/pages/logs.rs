use crate::ui::prelude::*;
use stralith_launcher::api::endpoints::LOGS;
impl Launcher {
    pub(crate) fn logs(&self, cx: &mut Context<Self>) -> Div {
        let local = self.nav.local_log || self.monitor.data.state.is_null();
        let mut head = h_flex().gap(space::INLINE).child(
            h_flex()
                .gap(space::INLINE)
                .child(symbol(glyph!("document_bullet_list"), BLUE, ICON_SECTION))
                .child(title(t("运行日志"))),
        );
        for (i, name) in [t("服务日志"), t("启动日志")].into_iter().enumerate() {
            head = head.child(
                Button::new(("log-tab", i))
                    .small()
                    .label(name)
                    .when(local == (i == 1), |e| e.primary())
                    .disabled(i == 0 && self.monitor.data.state.is_null())
                    .on_click(cx.listener(move |v, _, _, cx| {
                        v.nav.local_log = i == 1;
                        cx.notify()
                    })),
            );
        }
        head = head.child(div().flex_1()).child(
            Button::new("logs")
                .ghost()
                .icon(symbol(glyph!("folder_open"), FG, ICON_ACTION))
                .label(t("日志目录"))
                .on_click(cx.listener(|v, _, _, cx| {
                    let dir = config::home().join("logs/serve");
                    match std::fs::create_dir_all(&dir) {
                        Ok(()) => cx.open_with_system(&dir),
                        Err(e) => {
                            v.fail(e.to_string());
                            cx.notify()
                        }
                    }
                })),
        );
        let mut body = panel().child(head).child(rule()).gap(space::LABEL);
        if local {
            for line in self
                .session
                .events
                .iter()
                .rev()
                .chain(self.session.lines.iter().rev())
            {
                body = body.child(log_line(
                    line,
                    if line.to_lowercase().contains("error") {
                        RED
                    } else {
                        DIM
                    },
                ));
            }
        } else {
            let rows = array(&self.monitor.data.get(LOGS)["lines"]);
            if rows.is_empty() {
                body = body.child(label(self.extra_message(), DIM, BODY))
            }
            for row in rows.iter().rev() {
                let c = match row["lvl"].as_str() {
                    Some("error") => RED,
                    Some("warning" | "warn") => AMBER,
                    _ => FG,
                };
                body = body.child(log_line(
                    &format!(
                        "{:>5}    {:<6}    {}",
                        string(&row["id"]),
                        string(&row["src"]),
                        string(&row["msg"])
                    ),
                    c,
                ));
            }
        }
        body
    }
}
