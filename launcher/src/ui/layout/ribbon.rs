use crate::ui::prelude::*;
use stralith_launcher::telemetry::{
    rolling::{rolling, sampled_rates},
    throughput::Phase,
};
fn separator() -> Div {
    div().w(px(1.)).h(px(72.)).bg(rgb(LINE)).flex_shrink_0()
}
fn small_number(x: f64) -> String {
    if x >= 10000. {
        format!("{x:.0}")
    } else {
        format!("{x:.1}")
    }
}

impl Launcher {
    fn rate_card(&self, pre: bool, cx: &mut Context<Self>) -> Div {
        let m = &self.monitor.data.metrics;
        let (name, phase, tint, icon) = if pre {
            (
                "Prefill",
                Phase::Prefill,
                BLUE,
                glyph!("arrow_download").as_slice(),
            )
        } else {
            ("Decode", Phase::Decode, MINT, glyph!("flash").as_slice())
        };
        let (value, live) = phase.current(m);
        let tag = if live {
            t("实时")
        } else if value.is_some() {
            t("上次")
        } else {
            t("等待")
        };
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64();
        let series = &sampled_rates(m, phase, now);
        let range = rolling(series, self.monitor.span);
        let mut stats = h_flex().justify_between().w_full();
        for (k, n) in [
            (t("最大"), range.as_ref().map(|r| r.max)),
            (t("最小"), range.as_ref().map(|r| r.min)),
            (t("平均"), range.as_ref().map(|r| r.avg)),
        ] {
            stats = stats.child(
                v_flex()
                    .child(label(k, DIM, 11.).line_height(px(16.)))
                    .child(
                        label(n.map_or("—".into(), small_number), FG, TABLE_TEXT)
                            .font_weight(FontWeight::MEDIUM)
                            .line_height(px(16.)),
                    ),
            )
        }
        v_flex()
            .w(relative(0.195))
            .flex_shrink_0()
            .h_full()
            .px(space::GROUP)
            .py(space::INLINE)
            .gap(space::LABEL)
            .justify_center()
            .bg(gradient(
                if pre { PREFILL_TOP } else { DECODE_TOP },
                RATE_BASE,
            ))
            .child(
                h_flex()
                    .gap(space::INLINE)
                    .h(px(20.))
                    .child(symbol(icon, tint, ICON_ACTION))
                    .child(label(name, FG, BODY).font_weight(FontWeight::SEMIBOLD))
                    .child(div().flex_1())
                    .child(
                        Button::new(("span", pre as usize))
                            .ghost()
                            .xsmall()
                            .icon(symbol(glyph!("clock"), DIM, 13.))
                            .label(format!("{} s", self.monitor.span))
                            .tooltip(t("切换统计窗口（两项同步）"))
                            .on_click(cx.listener(|v, _, _, cx| {
                                v.monitor.span = match v.monitor.span {
                                    10 => 30,
                                    30 => 60,
                                    _ => 10,
                                };
                                cx.notify()
                            })),
                    ),
            )
            .child(
                h_flex()
                    .h(px(24.))
                    .gap(space::LABEL)
                    .child(
                        label(value.map_or("—".into(), small_number), tint, 23.)
                            .font_weight(FontWeight::BOLD),
                    )
                    .child(label("tok/s", DIM, 11.))
                    .child(div().flex_1())
                    .child(label(tag, if live { tint } else { DIM }, 11.)),
            )
            .child(
                div()
                    .h(px(16.))
                    .w_full()
                    .relative()
                    .child(
                        div()
                            .absolute()
                            .bottom_0()
                            .h(px(1.))
                            .w_full()
                            .bg(rgba((tint << 8) | 0x46)),
                    )
                    .child(rate_chart(series, tint, self.monitor.span, 16.)),
            )
            .child(stats)
    }
    fn resources(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let machine = &self.monitor.machine;
        let hw = self
            .monitor
            .data
            .metrics
            .hardware
            .as_ref()
            .unwrap_or(&machine.hardware);
        let temp = hw
            .gpus
            .first()
            .and_then(|g| g.temp)
            .map_or("—".into(), |x| format!("{x:.0} °C"));
        let cores = self.monitor.data.state["hardware_static"]["cores"]
            .as_u64()
            .or_else(|| machine.details["hardware_static"]["cores"].as_u64())
            .map_or("—".into(), |c| ui_format!("cores", c = c));
        let [cpu, gpu, vram, ram] = hw.usage();
        let mut group = h_flex()
            .id("resources")
            .flex_1()
            .min_w_0()
            .h_full()
            .px(space::GROUP)
            .gap(space::CARD);
        let mem = |n: Option<u64>| {
            n.map_or("—".into(), |v| {
                format!("{:.1} GiB", v as f64 / 1073741824.)
            })
        };
        for (i, (icon, key, usage, extra, tint)) in [
            (glyph!("desktop_tower").as_slice(), "CPU", cpu, cores, BLUE),
            (glyph!("developer_board"), "GPU", gpu, temp, PURPLE),
            (glyph!("database"), t("显存"), vram, mem(vram.bytes), MINT),
            (glyph!("board"), t("内存"), ram, mem(ram.bytes), AMBER),
        ]
        .into_iter()
        .enumerate()
        {
            let f = usage.ratio.unwrap_or_default().clamp(0., 1.) as f32;
            let percent = usage
                .ratio
                .map_or("—".into(), |v| format!("{:.0}%", 100. * v));
            group = group.child(
                v_flex()
                    .flex_1()
                    .min_w_0()
                    .h(px(92.))
                    .gap(space::INLINE)
                    .justify_center()
                    .child(
                        h_flex()
                            .gap(space::LABEL)
                            .child(symbol(icon, tint, ICON_ACTION))
                            .child(label(key, FG, TABLE_TEXT).font_weight(FontWeight::MEDIUM)),
                    )
                    .child(
                        label(percent, FG, 20.)
                            .line_height(px(24.))
                            .font_weight(FontWeight::SEMIBOLD),
                    )
                    .child(
                        div()
                            .w_full()
                            .h(px(4.))
                            .rounded_full()
                            .bg(rgb(TRACK))
                            .child(div().h_full().rounded_full().bg(rgb(tint)).with_spring(
                                ("resource", i),
                                spring(f).from(0.),
                                |d, t| d.w(relative(t.clamp(0., 1.))),
                            )),
                    )
                    .child(label(extra, DIM, CAPTION).line_height(px(20.)).truncate()),
            )
        }
        group.when(self.editor.is_none(), |d| {
            d.cursor_pointer()
                .hover(|s| s.bg(rgba(SOFT_HOVER)))
                .on_click(cx.listener(|v, _, _, cx| v.go(Page::Hardware, cx)))
        })
    }
    fn expert_strip(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let map = &self.monitor.data.metrics.experts;
        let dist = map.distribution();
        let (weights, active, counts, peak) =
            (dist.weights, dist.active, dist.counts, dist.peak.max(1.));
        let tiers = &map.tier;
        let colors = tiers
            .iter()
            .enumerate()
            .map(|(i, home)| {
                let rate = map.routed.get(i).copied().flatten().unwrap_or_default();
                let alpha = if weights {
                    215
                } else if rate > 0. {
                    145 + (110. * (rate / peak).sqrt()) as u32
                } else {
                    92
                };
                (home
                    .and_then(|n| TIERS.get(n as usize))
                    .map_or(DIM, |t| t.1)
                    << 8)
                    | alpha
            })
            .collect::<Vec<_>>();
        let mut key = h_flex().justify_between();
        for ((name, color), count) in TIERS.into_iter().zip(counts) {
            if count == 0 && name == "其他 GPU" {
                continue;
            }
            key = key.child(
                h_flex()
                    .gap(space::LABEL)
                    .child(div().size(px(6.)).rounded_full().bg(rgb(color)))
                    .child(label(
                        format!(
                            "{} {}",
                            t(name),
                            if tiers.is_empty() {
                                "—".into()
                            } else {
                                count.to_string()
                            }
                        ),
                        DIM,
                        11.,
                    )),
            )
        }
        let status = if tiers.is_empty() {
            String::new()
        } else if weights {
            num(&Value::from(map.total))
        } else {
            format!("{} {active} / {}", t("活跃组"), tiers.len())
        };
        v_flex()
            .id("expert-strip")
            .w(relative(0.245))
            .flex_shrink_0()
            .h_full()
            .justify_between()
            .py(space::GROUP)
            .px(space::GROUP)
            .child(
                h_flex()
                    .gap(space::LABEL)
                    .child(symbol(glyph!("layer"), BLUE, 17.))
                    .child(
                        label(
                            if weights {
                                t("权重分布")
                            } else {
                                t("专家分布")
                            },
                            FG,
                            14.,
                        )
                        .font_weight(FontWeight::MEDIUM),
                    )
                    .child(div().flex_1())
                    .child(label(status, DIM, CAPTION)),
            )
            .when(tiers.is_empty(), |d| {
                d.child(
                    h_flex()
                        .h(px(40.))
                        .w_full()
                        .rounded_md()
                        .bg(rgba(SOFT_HOVER))
                        .justify_center()
                        .child(label(
                            if self.monitor.data.state.is_null() {
                                t("待加载模型")
                            } else {
                                t("暂无专家数据")
                            },
                            DIM,
                            12.,
                        )),
                )
            })
            .when(!tiers.is_empty(), |d| {
                d.child(
                    canvas(
                        |_, _, _| {},
                        move |b, _, window, _| {
                            let cols = colors.len().div_ceil(8).max(1);
                            let dx = b.size.width / cols as f32;
                            let dy = b.size.height / 8.;
                            for (i, c) in colors.iter().enumerate() {
                                let p = point(
                                    b.origin.x + dx * (i % cols) as f32,
                                    b.origin.y + dy * (i / cols) as f32,
                                );
                                window.paint_quad(fill(
                                    Bounds::new(p, size((dx - px(0.8)).max(px(0.5)), dy - px(1.))),
                                    rgba(*c),
                                ))
                            }
                        },
                    )
                    .w_full()
                    .h(px(40.)),
                )
            })
            .child(key)
            .when(self.editor.is_none() && !tiers.is_empty(), |d| {
                d.cursor_pointer()
                    .hover(|s| s.bg(rgba(SOFT_HOVER)))
                    .on_click(cx.listener(|v, _, _, cx| v.go(Page::Overview, cx)))
            })
    }
    pub(crate) fn ribbon(&self, cx: &mut Context<Self>) -> Div {
        h_flex()
            .w_full()
            .h(px(124.))
            .flex_shrink_0()
            .border_b_1()
            .border_t_1()
            .border_color(rgb(LINE))
            .bg(rgb(RIBBON))
            .child(self.rate_card(true, cx))
            .child(separator())
            .child(self.rate_card(false, cx))
            .child(separator())
            .child(self.resources(cx))
            .child(separator())
            .child(self.expert_strip(cx))
    }
}
