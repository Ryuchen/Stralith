use crate::ui::prelude::*;
pub(crate) fn stripe(i: usize) -> Div {
    h_flex()
        .w_full()
        .gap(space::GROUP)
        .px(space::GROUP)
        .py(space::INLINE)
        .flex_shrink_0()
        .bg(rgb(if i.is_multiple_of(2) {
            ROW_ALTERNATE
        } else {
            PANEL_BASE
        }))
        .hover(|s| s.bg(rgb(ROW_HOVER)))
}
pub(crate) fn heading() -> Div {
    h_flex()
        .w_full()
        .gap(space::GROUP)
        .px(space::GROUP)
        .py(space::INLINE)
        .bg(rgb(TABLE_HEADER))
        .flex_shrink_0()
}
pub(crate) fn key_label(s: &str) -> Div {
    label(s.to_owned(), DIM, TABLE_TEXT).font_weight(FontWeight::MEDIUM)
}

const PAGE_SIZE: usize = 32;
#[derive(Default)]
struct Rows {
    skip: usize,
    total: usize,
    values: Vec<(String, String)>,
}
impl Rows {
    fn push(&mut self, key: &str, text: &str) {
        if self.total >= self.skip && self.values.len() < PAGE_SIZE {
            self.values.push((key.to_owned(), text.to_owned()));
        }
        self.total += 1;
    }
    fn walk(&mut self, path: &str, v: &Value, depth: usize) {
        if depth > 48 {
            self.push(path, "…");
            return;
        }
        match v {
            Value::Object(o) if !o.is_empty() => {
                for (k, v) in o {
                    let key = if path.is_empty() {
                        k.clone()
                    } else {
                        format!("{path} / {k}")
                    };
                    self.walk(&key, v, depth + 1);
                }
            }
            Value::Array(a) if !a.is_empty() => {
                if a.iter().all(|e| e.is_number() || e.is_null()) {
                    for (i, chunk) in a.chunks(12).enumerate() {
                        self.push(
                            &format!("{path}  [{}–{}]", i * 12, i * 12 + chunk.len() - 1),
                            &chunk.iter().map(string).collect::<Vec<_>>().join("    "),
                        )
                    }
                } else {
                    for (i, v) in a.iter().enumerate() {
                        self.walk(&format!("{path} [{}]", i + 1), v, depth + 1)
                    }
                }
            }
            Value::Array(_) | Value::Object(_) | Value::Null => self.push(path, "—"),
            Value::String(text) => {
                let raw = text.trim();
                if (raw.starts_with('{') || raw.starts_with('['))
                    && let Ok(nested) = serde_json::from_str::<Value>(raw)
                {
                    self.walk(path, &nested, depth + 1);
                } else {
                    let mut tail = text.as_str();
                    if tail.is_empty() {
                        self.push(path, "—")
                    }
                    while !tail.is_empty() {
                        let (part, rest) =
                            tail.split_at(tail.floor_char_boundary(768.min(tail.len())));
                        self.push(path, part);
                        tail = rest
                    }
                }
            }
            _ => self.push(path, &string(v)),
        }
    }
}
impl Launcher {
    pub(crate) fn fields(&self, v: &Value, cx: &mut Context<Self>) -> Div {
        let mut rows = Rows {
            skip: self.nav.offset * PAGE_SIZE,
            ..Default::default()
        };
        if let Some(text) = v
            .as_str()
            .filter(|s| s.starts_with("# HELP") || s.starts_with("# TYPE"))
        {
            for line in text.lines() {
                if let Some((key, value)) = line.rsplit_once(' ') {
                    rows.push(key, value)
                }
            }
        } else {
            rows.walk("", v, 0)
        }
        let pages = rows.total.div_ceil(PAGE_SIZE).max(1);
        let offset = self.nav.offset;
        let mut view = v_flex().flex_shrink_0().w_full().min_w_0();
        if pages > 1 || offset > 0 {
            view = view.child(
                h_flex()
                    .gap(space::INLINE)
                    .pb(space::INLINE)
                    .child(label(
                        format!("{} {}", rows.total, t("项")),
                        DIM,
                        TABLE_TEXT,
                    ))
                    .child(div().flex_1())
                    .child(
                        Button::new("prev")
                            .small()
                            .icon(symbol(glyph!("chevron_left"), FG, ICON_ACTION))
                            .disabled(offset == 0)
                            .on_click(cx.listener(move |v, _, _, cx| {
                                v.nav.offset = offset.saturating_sub(1).min(pages - 1);
                                cx.notify()
                            })),
                    )
                    .child(label(
                        format!("{} / {}", offset + 1, pages),
                        DIM,
                        TABLE_TEXT,
                    ))
                    .child(
                        Button::new("next")
                            .small()
                            .icon(symbol(glyph!("chevron_right"), FG, ICON_ACTION))
                            .disabled(offset + 1 >= pages)
                            .on_click(cx.listener(move |v, _, _, cx| {
                                v.nav.offset = offset + 1;
                                cx.notify()
                            })),
                    ),
            );
        }
        view = view.child(
            heading()
                .child(key_label(t("字段")).w(relative(0.42)))
                .child(key_label(t("当前值"))),
        );
        for (i, (key, value)) in rows.values.into_iter().enumerate() {
            let key = if key.is_empty() {
                t("内容").to_owned()
            } else {
                key
            };
            view = view.child(
                stripe(i)
                    .items_start()
                    .child(
                        label(key, DIM, TABLE_TEXT)
                            .w(relative(0.42))
                            .line_height(px(21.))
                            .flex_shrink_0(),
                    )
                    .child(
                        label(value, FG, TABLE_TEXT)
                            .flex_1()
                            .min_w_0()
                            .line_height(px(21.)),
                    ),
            );
        }
        view
    }
}
#[cfg(test)]
mod tests {
    use super::Rows;
    #[test]
    fn nested_strings_in_request_are_rows() {
        let mut rows = Rows::default();
        rows.walk(
            "",
            &serde_json::json!({"input":"{\"messages\":[{\"content\":\"hello\"}]}","rate":1.2}),
            0,
        );
        assert_eq!(
            rows.values[0],
            (
                "input / messages [1] / content".to_string(),
                "hello".to_string()
            )
        );
        assert_eq!(rows.total, 2)
    }
}
