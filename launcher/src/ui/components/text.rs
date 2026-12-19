use crate::ui::prelude::*;
pub(crate) fn log_line(s: &str, c: u32) -> Div {
    label(s.to_string(), c, 13.)
        .w_full()
        .line_height(px(20.))
        .flex_shrink_0()
}
pub(crate) fn columns(labels: &[&str], c: u32) -> Div {
    let mut row = h_flex()
        .w_full()
        .gap(space::LABEL)
        .px(space::GROUP)
        .py(space::INLINE)
        .flex_shrink_0()
        .bg(rgb(TABLE_HEADER));
    for &s in labels {
        row = row.child(label(s.to_string(), c, 13.).flex_1().min_w_0().truncate())
    }
    row
}
pub(crate) fn json_text(v: &Value) -> String {
    v.as_str()
        .map(str::to_owned)
        .unwrap_or_else(|| serde_json::to_string_pretty(v).unwrap_or_default())
}
pub(crate) fn text_block(text: &str) -> Div {
    let mut view = v_flex()
        .w_full()
        .min_w_0()
        .p(space::GROUP)
        .rounded_md()
        .bg(rgb(BG))
        .flex_shrink_0();
    let mut rest = text;
    while !rest.is_empty() {
        let len = rest.floor_char_boundary(4096.min(rest.len()));
        let (chunk, next) = rest.split_at(len);
        rest = next;
        view = view.child(log_line(chunk, FG));
    }
    view
}

impl Launcher {
    pub(crate) fn extra_message(&self) -> String {
        if let Some(e) = self
            .monitor
            .data
            .extra
            .iter()
            .find_map(|(_, r)| r.as_ref().err())
        {
            return e.clone();
        }
        if self.monitor.data.state.is_null() {
            t("等待服务连接").into()
        } else if self.monitor.data.extra.is_empty() {
            t("正在读取…").into()
        } else {
            t("暂无数据").into()
        }
    }
}
