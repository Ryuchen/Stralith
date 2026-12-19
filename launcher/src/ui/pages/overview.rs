use crate::ui::prelude::*;

const PINK: u32 = 0xff78a9;
const GOLD: u32 = 0xffbf57;

fn trend(
    name: &'static str,
    value: String,
    unit: &'static str,
    caption: String,
    series: &Value,
    color: u32,
) -> Div {
    v_flex()
        .flex_1()
        .min_w_0()
        .h_full()
        .bg(gradient(PANEL_TOP, PANEL_BASE))
        .justify_between()
        .px(space::GROUP)
        .py(space::INLINE)
        .child(
            h_flex()
                .gap(space::INLINE)
                .child(symbol(
                    match name {
                        "GPU" => glyph!("developer_board"),
                        n if n == t("显存") => glyph!("database"),
                        _ => glyph!("hard_drive"),
                    },
                    color,
                    18.,
                ))
                .child(label(name, FG, BODY))
                .child(div().h(px(1.)).flex_1().bg(rgba((color << 8) | 0x45))),
        )
        .child(
            h_flex()
                .gap(space::INLINE)
                .child(label(value, FG, 26.).font_weight(FontWeight::MEDIUM))
                .child(label(unit, DIM, TABLE_TEXT)),
        )
        .child(
            label(caption, DIM, CAPTION)
                .line_height(px(16.))
                .flex_shrink_0()
                .truncate(),
        )
        .child(chart(series, color, 60, 24.))
}
fn cell(s: impl Into<SharedString>, color: u32) -> Div {
    label(s, color, TABLE_TEXT)
        .flex_1()
        .min_w_0()
        .truncate()
        .text_right()
}
impl Launcher {
    fn trends(&self) -> Div {
        let m = &self.monitor.data.state;
        let gpu = &m["hardware"]["gpus"][0];
        let h = &m["history"]["gpus"][0];
        let hw = &m["hardware"];
        let gib = |v: &Value| {
            v.as_f64()
                .map_or("—".into(), |x| format!("{:.1}", x / 1073741824.))
        };
        let mut bar = h_flex()
            .rounded_lg()
            .border_1()
            .border_color(rgb(LINE))
            .overflow_hidden()
            .w_full()
            .h(px(116.))
            .flex_shrink_0()
            .gap(px(1.))
            .bg(rgb(LINE));
        for card in [
            trend(
                t("显存"),
                gib(&gpu["mem_used"]),
                "GiB",
                ui_format!(
                    "used_gib",
                    pct(&gpu["mem_used"], &gpu["mem_total"]),
                    gib(&gpu["mem_total"])
                ),
                &h["mem_used"],
                PURPLE,
            ),
            trend(
                t("磁盘读取"),
                unit(&hw["disk_read_mb"], 1, ""),
                "MB/s",
                format!(
                    "RAM  {} / {} GiB",
                    gib(&hw["ram_used"]),
                    gib(&hw["ram_total"])
                ),
                &hw["disk_hist"],
                GOLD,
            ),
            trend(
                "GPU",
                unit(&gpu["util"], 0, ""),
                "%",
                format!(
                    "{}     {}",
                    unit(&gpu["temp"], 0, " °C"),
                    unit(&gpu["power"], 1, " W")
                ),
                &h["util"],
                PINK,
            ),
        ] {
            bar = bar.child(card)
        }
        bar
    }
    fn slot_table(&self, cx: &mut Context<Self>) -> Div {
        let m = &self.monitor.data.state;
        let live = &m["live"];
        let slots = array(&m["slots"]);
        let mut view = panel()
            .flex_1()
            .min_w_0()
            .gap(space::LABEL)
            .p(space::GROUP)
            .h(px(388.))
            .child(
                h_flex()
                    .gap(space::INLINE)
                    .h(px(32.))
                    .child(symbol(glyph!("server"), BLUE, 18.))
                    .child(title(t("运行槽位")))
                    .child(label(
                        format!(
                            "{} / {}",
                            num(&live["slots"]["active"]),
                            num(&live["slots"]["total"])
                        ),
                        BLUE,
                        14.,
                    ))
                    .child(div().flex_1())
                    .child(label(
                        ui_format!(
                            "queue_input",
                            num(&live["queued"]),
                            num(&live["prompt_tokens"])
                        ),
                        DIM,
                        13.,
                    ))
                    .child(
                        Button::new("slot-expand")
                            .small()
                            .ghost()
                            .icon(symbol(glyph!("chevron_right"), BLUE, ICON_ACTION))
                            .tooltip(t("全部槽位"))
                            .on_click(cx.listener(|v, _, _, cx| v.go(Page::Slots, cx))),
                    ),
            )
            .child(
                h_flex()
                    .px(space::INLINE)
                    .gap(space::LABEL)
                    .h(px(24.))
                    .child(label(t("槽位"), DIM, CAPTION).w(px(44.)))
                    .child(label(t("状态"), DIM, CAPTION).w(px(56.)))
                    .child(cell(t("上下文"), DIM))
                    .child(cell(t("输出"), DIM))
                    .child(cell("tok/s", DIM))
                    .child(cell(t("首字"), DIM))
                    .child(cell(t("复用"), DIM))
                    .child(cell(t("草稿接受"), DIM)),
            )
            .child(rule());
        let mut table = v_flex()
            .id("slots-grid")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll();
        for (i, s) in slots.iter().enumerate() {
            let busy = s["is_processing"] == true;
            let c = if busy { FG } else { DIM };
            let shade = if busy {
                0x223b3c
            } else if i % 2 == 0 {
                ROW_ALTERNATE
            } else {
                PANEL_BASE
            };
            table = table.child(
                h_flex()
                    .id(("slot-row", i))
                    .flex_shrink_0()
                    .w_full()
                    .px(space::INLINE)
                    .h(px(32.))
                    .gap(space::LABEL)
                    .bg(rgb(shade))
                    .cursor_pointer()
                    .hover(|e| e.bg(rgb(ROW_HOVER)))
                    .child(label(format!("#{}", num(&s["id"])), FG, TABLE_TEXT).w(px(44.)))
                    .child(label(phase(s), if busy { MINT } else { DIM }, 13.).w(px(56.)))
                    .child(cell(num(&s["ctx_used"]), FG))
                    .child(cell(num(&s["generated"]), c))
                    .child(cell(
                        unit(&s["tok_s"], 1, ""),
                        if busy { BLUE } else { DIM },
                    ))
                    .child(cell(unit(&s["ttft_s"], 2, " s"), c))
                    .child(cell(pct(&s["reused"], &s["prompt_tokens"]), c))
                    .child(cell(pct(&s["drafts_accepted"], &s["drafts_offered"]), c))
                    .on_click(cx.listener(move |v, _, _, cx| {
                        v.nav.slot = i;
                        v.go(Page::Slots, cx)
                    })),
            );
        }
        if slots.is_empty() {
            table = table.child(label(t("模型加载完成后显示槽位"), DIM, BODY).py(space::CARD))
        }
        let kv = &live["kv"];
        view = view.child(table).child(rule()).child(
            h_flex()
                .h(px(28.))
                .gap(space::GROUP)
                .child(label(t("KV 池"), DIM, TABLE_TEXT))
                .child(meter(&kv["used_tokens"], &kv["capacity_tokens"], PURPLE))
                .child(label(
                    format!(
                        "{} / {} tokens",
                        num(&kv["used_tokens"]),
                        num(&kv["capacity_tokens"])
                    ),
                    FG,
                    13.,
                )),
        );
        view
    }
    fn summary(&self) -> Div {
        let m = &self.monitor.data.state;
        let hw = &m["hardware"];
        let st = &m["hardware_static"];
        let gpu = st["gpus"][0]["name"]
            .as_str()
            .unwrap_or("GPU")
            .trim_start_matches("NVIDIA ")
            .trim_start_matches("GeForce ");
        let r = &m["requests"][0];
        panel()
            .py(space::INLINE)
            .px(space::GROUP)
            .h(px(64.))
            .justify_center()
            .child(
                h_flex()
                    .gap(space::GROUP)
                    .child(pair(t("计算设备"), gpu.to_string()))
                    .child(pair(t("CPU 负载"), unit(&hw["cpu"], 1, "%")))
                    .child(pair(
                        t("上下文"),
                        context(&string(&m["engine"]["max_context"])),
                    ))
                    .child(pair(t("最近输入"), num(&r["prompt_tokens"])))
                    .child(pair(t("最近输出"), num(&r["output_tokens"])))
                    .child(pair(t("首字延迟"), unit(&r["ttft_s"], 2, " s")))
                    .child(pair(t("缓存命中"), pct(&r["reused"], &r["prompt_tokens"])))
                    .child(pair(
                        t("草稿接受"),
                        pct(&r["drafts_accepted"], &r["drafts_offered"]),
                    )),
            )
    }
    pub(crate) fn overview(&self, cx: &mut Context<Self>) -> Div {
        if self.monitor.data.state.is_null() {
            return self.standby(cx);
        }
        v_flex()
            .gap(space::GROUP)
            .flex_shrink_0()
            .w_full()
            .child(self.trends())
            .child(
                h_flex()
                    .gap(space::GROUP)
                    .w_full()
                    .child(self.slot_table(cx))
                    .child(
                        div()
                            .w(relative(0.41))
                            .flex_shrink_0()
                            .child(self.experts(cx)),
                    ),
            )
            .child(self.summary())
    }
}
