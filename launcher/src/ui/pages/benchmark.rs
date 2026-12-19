use crate::app::SIZES;
use crate::ui::prelude::*;
use stralith_launcher::benchmark::{Report, Suite};
const PAGE: usize = 10;
fn suite_cards() -> [(Suite, &'static str, &'static [u8], u32); 4] {
    [
        (
            Suite::Cmmlu,
            t("中文知识"),
            glyph!("book_open").as_slice(),
            BLUE,
        ),
        (Suite::Mmlu, t("英文知识"), glyph!("brain"), PURPLE),
        (Suite::Arc, t("科学推理"), glyph!("beaker"), MINT),
        (Suite::Gsm, t("数学应用题"), glyph!("calculator"), AMBER),
    ]
}
impl Launcher {
    pub(crate) fn quick_bench(&self, cx: &mut Context<Self>) -> Div {
        let mut cards = h_flex().gap(space::CARD);
        for (i, (suite, name, icon, tint)) in suite_cards().into_iter().enumerate() {
            let (title, _, count) = suite.info();
            let card = h_flex()
                .h(px(80.))
                .px(space::GROUP)
                .gap(space::GROUP)
                .rounded(shape::PANEL)
                .border_1()
                .border_color(rgb(LINE))
                .bg(gradient(PANEL_TOP, PANEL_BASE))
                .child(
                    h_flex()
                        .justify_center()
                        .size(px(36.))
                        .rounded(shape::CONTROL)
                        .bg(rgba((tint << 8) | 0x1b))
                        .child(symbol(icon, tint, 22.)),
                )
                .child(
                    v_flex()
                        .flex_1()
                        .min_w_0()
                        .gap(space::LABEL)
                        .child(
                            label(title, FG, VALUE)
                                .font_weight(FontWeight::SEMIBOLD)
                                .truncate(),
                        )
                        .child(label(format!("{name} · {count}"), DIM, CAPTION).truncate()),
                )
                .id(("quick", i))
                .cursor_pointer()
                .hover(|d| d.border_color(rgb(tint)))
                .active(|d| d.bg(rgb(LINE)))
                .on_click(cx.listener(move |v, _, _, cx| {
                    if !v.bench.running {
                        v.bench.suite = suite;
                        v.bench.preview = None;
                    }
                    v.go(Page::Bench, cx)
                }));
            cards = cards.child(div().flex_1().min_w_0().child(card).with_animation(
                ("bank-in", i),
                stagger(i),
                |d, t| d.relative().top(px((1. - t).powi(3) * 16.)),
            ))
        }
        v_flex()
            .w_full()
            .gap(space::INLINE)
            .child(
                h_flex()
                    .gap(space::INLINE)
                    .child(title(t("模型评测")))
                    .child(div().flex_1())
                    .child(
                        Button::new("benchmarks")
                            .small()
                            .ghost()
                            .label(t("所有题集"))
                            .icon(symbol(glyph!("chevron_right"), BLUE, 14.))
                            .on_click(cx.listener(|v, _, _, cx| v.go(Page::Bench, cx))),
                    ),
            )
            .child(cards)
    }
    pub(crate) fn benchmark(&self, cx: &mut Context<Self>) -> Div {
        let b = &self.bench;
        let selected = self.selected_models();
        let ready = self.can_run(&selected);
        let mut grid = h_flex().gap(space::GROUP).w_full();
        for (i, (suite, name, icon, tint)) in suite_cards().into_iter().enumerate() {
            let (title, _, count) = suite.info();
            let active = b.suite == suite;
            let card = panel()
                .gap(space::INLINE)
                .flex_1()
                .min_w_0()
                .id(("suite", i))
                .when(active, |d| {
                    d.border_color(rgb(tint)).bg(gradient(0x2b415b, 0x232e42))
                })
                .when(!b.running, |d| {
                    d.cursor_pointer()
                        .hover(|s| s.border_color(rgb(tint)))
                        .on_click(cx.listener(move |v, _, _, cx| {
                            v.bench.suite = suite;
                            v.preview(cx);
                            cx.notify()
                        }))
                })
                .child(
                    h_flex()
                        .child(symbol(icon, tint, 26.))
                        .child(div().flex_1())
                        .when(active, |d| {
                            d.child(symbol(glyph!("checkmark_circle"), tint, ICON_SECTION))
                        }),
                )
                .child(label(title, FG, 18.).font_weight(FontWeight::SEMIBOLD))
                .child(label(
                    ui_format!("text", name = name, count = count),
                    DIM,
                    13.,
                ));
            grid = grid.child(div().flex_1().min_w_0().child(card).with_animation(
                ("suite-in", i),
                stagger(i),
                |d, t| d.relative().top(px(10. * (1. - t).powi(3))),
            ));
        }
        let mut controls = h_flex()
            .gap(space::INLINE)
            .child(label(t("题量"), FG, BODY).mr(space::INLINE));
        for (i, n) in SIZES.iter().enumerate() {
            controls = controls.child(
                Button::new(("quantity", i))
                    .w(px(68.))
                    .label(if *n == usize::MAX {
                        t("全部").to_string()
                    } else {
                        n.to_string()
                    })
                    .when(b.size == i, |d| d.primary())
                    .disabled(b.running)
                    .on_click(cx.listener(move |v, _, _, cx| {
                        v.bench.size = i;
                        cx.notify()
                    })),
            );
        }
        controls = controls.child(div().flex_1());
        if b.running {
            controls = controls.child(
                Button::new("abort")
                    .danger()
                    .icon(symbol(glyph!("stop_filled"), FG, ICON_ACTION))
                    .label(t("取消评测"))
                    .disabled(b.job.cancelled())
                    .on_click(cx.listener(|v, _, _, cx| {
                        v.bench.cancel();
                        cx.notify()
                    })),
            );
        } else {
            if !ready && !matches!(self.session.status, Health::Ready(_) | Health::Idle(_)) {
                controls = controls.child(label(t("请先启动并加载模型"), AMBER, TABLE_TEXT))
            }
            controls = controls.child(
                Button::new("run")
                    .primary()
                    .icon(symbol(glyph!("play_filled"), BG, ICON_ACTION))
                    .label(t("开始评测"))
                    .disabled(!ready || b.preview.is_none())
                    .on_click(cx.listener(|v, _, _, cx| v.run_bench(cx))),
            );
        }
        let mut view = v_flex()
            .w_full()
            .flex_shrink_0()
            .gap(space::SECTION)
            .child(grid)
            .child(
                panel()
                    .when(!b.running, |d| {
                        d.child(self.model_picker(&selected, cx)).child(rule())
                    })
                    .child(self.thinking_controls(&selected, cx))
                    .child(controls)
                    .child(label(
                        t("固定抽样 · 零样本 · 温度 0 · 每次发送一道题"),
                        DIM,
                        CAPTION,
                    )),
            );
        if let Some(e) = &b.error {
            view = view.child(label(e.clone(), RED, BODY))
        }
        if b.reports.first().is_none_or(|r| r.suite != b.suite)
            && let Some(q) = &b.preview
        {
            view = view.child(
                panel()
                    .child(
                        h_flex()
                            .gap(space::INLINE)
                            .child(symbol(glyph!("question_circle"), BLUE, 21.))
                            .child(title(t("首题预览")))
                            .child(label(q.subject.clone(), DIM, TABLE_TEXT)),
                    )
                    .child(rule())
                    .child(label(q.prompt.clone(), FG, VALUE).line_height(px(24.))),
            );
        }
        if let Some(r) = b.reports.get(b.view) {
            view = view.child(self.comparison(cx));
            if let Some(e) = &r.error {
                view = view.child(label(e.clone(), RED, BODY));
            }
            view = view.child(self.report(r, cx));
        }
        view
    }
    fn report(&self, r: &Report, cx: &mut Context<Self>) -> Div {
        let b = &self.bench;
        let n = r.answers.len();
        let status = b.status(b.view);
        let mut results = panel()
            .gap(space::INLINE)
            .child(
                h_flex()
                    .gap(space::GROUP)
                    .child(symbol(glyph!("beaker"), BLUE, 20.))
                    .child(title(r.suite.info().0))
                    .child(label(
                        format!(
                            "{} · {}",
                            t("思考强度"),
                            super::comparison::effort_name(r.effort)
                        ),
                        PURPLE,
                        TABLE_TEXT,
                    ))
                    .child(label(r.model.clone(), DIM, TABLE_TEXT).flex_1().truncate())
                    .child(label(format!("{status}   {n} / {}", r.goal), BLUE, BODY))
                    .child(
                        Button::new("export")
                            .small()
                            .ghost()
                            .icon(symbol(glyph!("copy"), BLUE, ICON_ACTION))
                            .label(if b.copied {
                                t("已复制")
                            } else {
                                t("复制结果")
                            })
                            .disabled(n == 0 || b.running)
                            .on_click(cx.listener(|v, _, _, cx| {
                                if let Some(r) = v.bench.reports.get(v.bench.view) {
                                    cx.write_to_clipboard(ClipboardItem::new_string(r.tsv()));
                                    v.bench.copied = true;
                                    cx.notify()
                                }
                            })),
                    ),
            )
            .child(div().h(px(4.)).rounded_full().bg(rgb(LINE)).child(
                div().rounded_full().h_full().bg(rgb(BLUE)).with_spring(
                    "progress",
                    spring(n as f32 / r.goal as f32).with_epsilon(0.00001),
                    |d, p| d.w(relative(p.clamp(0., 1.))),
                ),
            ))
            .child(
                h_flex()
                    .py(space::LABEL)
                    .gap(space::INLINE)
                    .child(pair(
                        t("正确率"),
                        if n == 0 {
                            "—".into()
                        } else {
                            format!("{:.1}%", 100. * r.correct as f32 / n as f32)
                        },
                    ))
                    .child(pair(t("正确"), r.correct.to_string()))
                    .child(pair(t("错误"), (n - r.correct).to_string()))
                    .child(pair(
                        t("平均耗时"),
                        if n == 0 {
                            "—".into()
                        } else {
                            format!("{:.2} s", r.seconds / n as f32)
                        },
                    ))
                    .child(pair(t("累计耗时"), format!("{:.1} s", r.seconds))),
            );
        if let Some(i) = b.detail
            && let Some(a) = r.answers.get(i)
        {
            return results
                .child(rule())
                .child(
                    Button::new("back")
                        .ghost()
                        .icon(symbol(glyph!("arrow_left"), BLUE, ICON_ACTION))
                        .label(t("返回列表"))
                        .on_click(cx.listener(|v, _, _, cx| {
                            v.bench.detail = None;
                            cx.notify()
                        })),
                )
                .child(enter(
                    v_flex()
                        .gap(space::INLINE)
                        .child(label(a.q.prompt.clone(), FG, BODY))
                        .child(label(
                            format!("{}    {}", t("标准答案"), a.q.answer),
                            MINT,
                            14.,
                        ))
                        .child(label(t("模型回答"), BLUE, BODY))
                        .child(label(a.reply.clone(), FG, BODY)),
                    "response",
                    DETAIL_ENTER,
                ));
        }
        results = results.child(
            table::heading()
                .child(table::key_label("#").w(px(56.)))
                .child(table::key_label(t("题目")).flex_1())
                .child(table::key_label(t("标准答案")).w(px(92.)))
                .child(table::key_label(t("模型回答")).w(px(90.)))
                .child(table::key_label(t("耗时")).w(px(80.))),
        );
        let mut rows = v_flex();
        for (i, a) in r.answers.iter().enumerate().skip(b.page * PAGE).take(PAGE) {
            let color = if a.correct() { MINT } else { RED };
            rows = rows.child(
                table::stripe(i)
                    .id(("question", i))
                    .cursor_pointer()
                    .child(label((i + 1).to_string(), DIM, TABLE_TEXT).w(px(56.)))
                    .child(
                        label(
                            a.q.text.lines().next().unwrap_or("").to_owned(),
                            FG,
                            TABLE_TEXT,
                        )
                        .flex_1()
                        .truncate(),
                    )
                    .child(label(a.q.answer.clone(), FG, TABLE_TEXT).w(px(90.)))
                    .child(
                        h_flex()
                            .gap(space::LABEL)
                            .w(px(90.))
                            .child(symbol(
                                if a.correct() {
                                    glyph!("checkmark_circle")
                                } else {
                                    glyph!("dismiss_circle")
                                },
                                color,
                                15.,
                            ))
                            .child(label(
                                a.parsed.clone().unwrap_or_else(|| "—".into()),
                                color,
                                13.,
                            )),
                    )
                    .child(label(format!("{:.2} s", a.seconds), DIM, TABLE_TEXT).w(px(80.)))
                    .on_click(cx.listener(move |v, _, _, cx| {
                        v.bench.detail = Some(i);
                        cx.notify()
                    })),
            );
        }
        let pages = n.div_ceil(PAGE).max(1);
        let pager = h_flex()
            .gap(space::INLINE)
            .justify_end()
            .child(
                Button::new("prev")
                    .small()
                    .icon(symbol(glyph!("chevron_left"), FG, ICON_ACTION))
                    .disabled(b.page == 0)
                    .on_click(cx.listener(|v, _, _, cx| {
                        v.bench.page = v.bench.page.saturating_sub(1);
                        cx.notify()
                    })),
            )
            .child(label(format!("{} / {pages}", b.page + 1), DIM, TABLE_TEXT))
            .child(
                Button::new("next")
                    .small()
                    .icon(symbol(glyph!("chevron_right"), FG, ICON_ACTION))
                    .disabled(b.page + 1 >= pages)
                    .on_click(cx.listener(|v, _, _, cx| {
                        v.bench.page += 1;
                        cx.notify()
                    })),
            );
        results.child(rows).when(pages > 1, |d| d.child(pager))
    }
}
