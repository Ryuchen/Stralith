use crate::ui::prelude::*;
pub(crate) const TIERS: [(&str, u32); 4] = [
    ("显存", 0x51c3fa),
    ("其他 GPU", PURPLE),
    ("内存", MINT),
    ("SSD", AMBER),
];
pub(crate) fn tier(v: &Value) -> (&'static str, u32) {
    v.as_u64()
        .and_then(|n| TIERS.get(n as usize))
        .copied()
        .unwrap_or((t("未知"), DIM))
}
impl Launcher {
    pub(crate) fn experts(&self, cx: &mut Context<Self>) -> Div {
        let map = &self.monitor.data.state["experts_map"];
        let tiers = array(&map["tier"]);
        let distribution = self.monitor.data.metrics.experts.distribution();
        let (active, total, peak, weights, counts) = (
            distribution.active,
            distribution.total,
            distribution.peak,
            distribution.weights,
            distribution.counts,
        );
        let mut card = panel()
            .p(space::GROUP)
            .gap(space::INLINE)
            .h(px(388.))
            .justify_between()
            .bg(gradient(0x262e3a, 0x1b222d))
            .child(
                h_flex()
                    .gap(space::INLINE)
                    .child(symbol(glyph!("layer"), MINT, 18.))
                    .child(title(if weights {
                        t("权重分布")
                    } else {
                        t("专家分布")
                    }))
                    .child(label(
                        if tiers.is_empty() {
                            String::new()
                        } else {
                            format!(
                                "{} {}",
                                num(&map["total"]),
                                if weights {
                                    t("权重")
                                } else {
                                    t("层–专家")
                                }
                            )
                        },
                        DIM,
                        12.,
                    ))
                    .child(div().flex_1())
                    .child(label(
                        if tiers.is_empty() || weights {
                            String::new()
                        } else {
                            ui_format!("active", tiers.len(), active = active)
                        },
                        FG,
                        13.,
                    )),
            );
        let mut grid = v_flex().gap(space::LABEL).w_full();
        let cols = 36;
        if self.nav.matrix {
            for (row, chunk) in tiers.chunks(cols).enumerate() {
                let mut line = h_flex().gap(space::LABEL).w_full();
                for (j, t) in chunk.iter().enumerate() {
                    let i = row * cols + j;
                    let color = tier(t).1;
                    let n = map["routed"][i].as_f64().unwrap_or_default();
                    let recent = map["recent"][i].as_f64().unwrap_or_default();
                    let alpha = if weights {
                        190
                    } else if n > 0. {
                        130 + (125. * (n / peak).sqrt()) as u32
                    } else {
                        82 + (40. * recent.min(1.)) as u32
                    };
                    let selected = self.nav.group == Some(i);
                    line = line.child(
                        div()
                            .id(("expert", i))
                            .flex_1()
                            .h(px(10.))
                            .rounded(shape::CELL)
                            .cursor_pointer()
                            .bg(rgba((color << 8) | alpha))
                            .when(selected, |e| e.bg(rgb(FG)))
                            .hover(|e| e.bg(rgb(FG)))
                            .on_click(cx.listener(move |v, _, _, cx| {
                                v.nav.group = (!selected).then_some(i);
                                cx.notify()
                            })),
                    );
                }
                grid = grid.child(line);
            }
        }
        let mut key = h_flex().justify_between();
        for ((name, color), count) in TIERS.iter().zip(counts) {
            key = key.child(
                h_flex()
                    .gap(space::LABEL)
                    .child(div().size(px(9.)).bg(rgb(*color)).rounded(shape::CELL))
                    .child(label(
                        format!(
                            "{}  {}",
                            t(name),
                            if tiers.is_empty() {
                                "—".into()
                            } else {
                                count.to_string()
                            }
                        ),
                        DIM,
                        12.,
                    )),
            );
        }
        let face = if self.nav.matrix && !tiers.is_empty() {
            grid
        } else {
            self.orbit()
        };
        card = card.child(
            div()
                .w_full()
                .flex_1()
                .min_h_0()
                .flex()
                .items_center()
                .justify_center()
                .child(face),
        );
        let switch = Button::new("switch-map")
            .small()
            .ghost()
            .label(if self.nav.matrix {
                t("环形图")
            } else {
                t("分组矩阵")
            })
            .icon(if self.nav.matrix {
                IconName::ChartPie
            } else {
                IconName::Map
            })
            .disabled(tiers.is_empty())
            .on_click(cx.listener(|v, _, _, cx| {
                v.nav.matrix = !v.nav.matrix;
                v.nav.group = None;
                cx.notify()
            }));
        let info = if let Some(i) = self.nav.group.filter(|i| *i < tiers.len()) {
            ui_format!(
                "recent",
                i + 1,
                t(tier(&tiers[i]).0),
                unit(&map["routed"][i], 2, t(" 次/s")),
                unit(&map["recent"][i], 2, "")
            )
        } else if tiers.is_empty() {
            t("等待引擎上报分布数据").into()
        } else if weights {
            t("按存储位置分组").into()
        } else {
            ui_format!("s_peak_s", total = total, peak = peak)
        };
        card.child(
            h_flex()
                .gap(space::LABEL)
                .child(label(info, FG, CAPTION).flex_1().truncate())
                .child(switch),
        )
        .child(key)
    }
}
