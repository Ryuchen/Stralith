use crate::ui::prelude::*;
use stralith_launcher::api::Effort;

pub(super) fn effort_name(effort: Effort) -> &'static str {
    match effort {
        Effort::Off => t("关闭"),
        Effort::Minimal => t("最低"),
        Effort::Low => t("低"),
        Effort::Medium => t("中"),
        Effort::High => t("高"),
        Effort::XHigh => t("很高"),
        Effort::Max => t("最高"),
    }
}
impl Launcher {
    pub(super) fn thinking_controls(&self, selected: &[String], cx: &mut Context<Self>) -> Div {
        let b = &self.bench;
        let mut row = h_flex()
            .gap(space::INLINE)
            .flex_wrap()
            .child(symbol(glyph!("brain"), PURPLE, ICON_SECTION))
            .child(label(t("思考强度"), FG, BODY).mr(space::LABEL));
        for (i, effort) in Effort::ALL.into_iter().enumerate() {
            if effort != b.effort && (!self.allows_effort(effort, selected) || b.running) {
                continue;
            }
            row = row.child(
                Button::new(("effort", i))
                    .small()
                    .label(effort_name(effort))
                    .when(b.effort == effort, |e| e.primary())
                    .disabled(b.running)
                    .on_click(cx.listener(move |v, _, _, cx| {
                        v.bench.effort = effort;
                        cx.notify()
                    })),
            );
        }
        if !self.allows_effort(b.effort, selected) && !b.running {
            row = row.child(label(t("所选模型不支持此档位"), AMBER, TABLE_TEXT));
        } else if b.effort != Effort::Off {
            row = row.child(label(
                format!("{}  {} tokens", t("思考预算"), b.effort.budget()),
                DIM,
                TABLE_TEXT,
            ));
        }
        row
    }

    pub(super) fn model_picker(&self, selected: &[String], cx: &mut Context<Self>) -> Div {
        let b = &self.bench;
        let names = self.candidates();
        let all = !names.is_empty() && names.iter().all(|n| selected.contains(n));
        let mut list = v_flex().gap(space::INLINE).child(
            h_flex()
                .gap(space::INLINE)
                .child(symbol(glyph!("layer"), MINT, ICON_SECTION))
                .child(label(
                    format!("{}   {} / {}", t("参评模型"), selected.len(), names.len()),
                    FG,
                    BODY,
                ))
                .child(
                    label(t("按勾选顺序逐个加载 · 使用相同题目"), DIM, CAPTION)
                        .flex_1()
                        .truncate(),
                )
                .child(
                    Button::new("select-models")
                        .small()
                        .ghost()
                        .label(if all { t("清空") } else { t("全选") })
                        .disabled(b.running || names.is_empty())
                        .on_click(cx.listener(move |v, _, _, cx| {
                            v.bench.selection = Some(if all { Vec::new() } else { v.candidates() });
                            cx.notify()
                        })),
                )
                .child(
                    Button::new("go-config")
                        .small()
                        .ghost()
                        .icon(symbol(glyph!("folder_open"), BLUE, ICON_ACTION))
                        .label(t("模型目录"))
                        .on_click(cx.listener(|v, _, _, cx| v.go(Page::Config, cx))),
                ),
        );
        for (line, chunk) in names.chunks(2).enumerate() {
            let mut row = h_flex().gap(space::INLINE).w_full();
            for (column, name) in chunk.iter().enumerate() {
                let index = selected.iter().position(|n| n == name);
                let name = name.clone();
                let enabled = index.is_some();
                let tint = if enabled { BLUE } else { DIM };
                row = row.child(
                    h_flex()
                        .id(("bench-model", line * 2 + column))
                        .flex_1()
                        .min_w_0()
                        .gap(space::INLINE)
                        .px(space::INLINE)
                        .h(px(36.))
                        .rounded(shape::CONTROL)
                        .bg(rgb(if enabled { 0x203750 } else { BG }))
                        .border_1()
                        .border_color(rgb(if enabled { 0x395f84 } else { LINE }))
                        .child(
                            h_flex()
                                .size(px(16.))
                                .justify_center()
                                .rounded_sm()
                                .border_1()
                                .border_color(rgb(tint))
                                .when(enabled, |s| {
                                    s.bg(rgb(BLUE)).child(symbol(glyph!("checkmark"), BG, 14.))
                                }),
                        )
                        .child(
                            label(name.clone(), if enabled { FG } else { DIM }, TABLE_TEXT)
                                .flex_1()
                                .truncate(),
                        )
                        .when_some(index, |e, i| {
                            e.child(label(format!("{:02}", i + 1), BLUE, CAPTION))
                        })
                        .when(!b.running, |e| {
                            e.cursor_pointer()
                                .hover(|s| s.border_color(rgb(BLUE)))
                                .on_click(cx.listener(move |v, _, _, cx| {
                                    let mut chosen = v.selected_models();
                                    if let Some(i) = chosen.iter().position(|m| m == &name) {
                                        chosen.remove(i);
                                    } else {
                                        chosen.push(name.clone());
                                    }
                                    v.bench.selection = Some(chosen);
                                    cx.notify();
                                }))
                        }),
                );
            }
            if chunk.len() == 1 {
                row = row.child(div().flex_1());
            }
            list = list.child(row);
        }
        if selected.iter().any(|n| !names.contains(n)) {
            list = list.child(label(t("列表已变化，请重新选择模型"), AMBER, TABLE_TEXT));
        }
        list
    }
    pub(super) fn comparison(&self, cx: &mut Context<Self>) -> Div {
        let b = &self.bench;
        let mut card = panel()
            .gap(space::INLINE)
            .child(
                h_flex()
                    .gap(space::INLINE)
                    .child(symbol(glyph!("data_trending"), BLUE, ICON_SECTION))
                    .child(title(t("模型对比")))
                    .child(label(t("点击一行查看逐题结果"), DIM, CAPTION))
                    .child(div().flex_1())
                    .child(
                        Button::new("copy-comparison")
                            .small()
                            .ghost()
                            .icon(symbol(glyph!("copy"), BLUE, ICON_ACTION))
                            .label(if b.copied_all {
                                t("已复制")
                            } else {
                                t("复制全部结果")
                            })
                            .disabled(b.running || b.reports.iter().all(|r| r.answers.is_empty()))
                            .on_click(cx.listener(|v, _, _, cx| {
                                let mut out = String::new();
                                for r in &v.bench.reports {
                                    let tsv = r.tsv();
                                    if out.is_empty() {
                                        out = tsv
                                    } else if let Some((_, rows)) = tsv.split_once('\n') {
                                        out.push_str(rows)
                                    }
                                }
                                cx.write_to_clipboard(ClipboardItem::new_string(out));
                                v.bench.copied_all = true;
                                cx.notify();
                            })),
                    ),
            )
            .child(
                table::heading()
                    .child(table::key_label(t("模型")).flex_1())
                    .child(table::key_label(t("状态")).w(px(84.)))
                    .child(table::key_label(t("进度")).w(px(100.)))
                    .child(table::key_label(t("正确率")).w(px(76.)))
                    .child(table::key_label(t("平均耗时")).w(px(88.)))
                    .child(table::key_label(t("思考 tokens")).w(px(104.))),
            );
        for (i, r) in b.reports.iter().enumerate() {
            let n = r.answers.len();
            let color = if r.error.is_some() {
                RED
            } else if n == r.goal {
                MINT
            } else {
                BLUE
            };
            let tokens: Option<u64> = r.answers.iter().map(|a| a.reasoning_tokens).sum();
            card = card.child(
                table::stripe(i)
                    .id(("score", i))
                    .cursor_pointer()
                    .when(i == b.view, |d| d.bg(rgb(0x203750)))
                    .child(label(r.model.clone(), FG, TABLE_TEXT).flex_1().truncate())
                    .child(label(b.status(i), color, TABLE_TEXT).w(px(84.)))
                    .child(label(format!("{n} / {}", r.goal), DIM, TABLE_TEXT).w(px(100.)))
                    .child(
                        label(
                            if n > 0 {
                                format!("{:.1}%", 100. * r.correct as f32 / n as f32)
                            } else {
                                "—".to_owned()
                            },
                            FG,
                            TABLE_TEXT,
                        )
                        .w(px(76.)),
                    )
                    .child(
                        label(
                            if n > 0 {
                                format!("{:.2} s", r.seconds / n as f32)
                            } else {
                                "—".to_owned()
                            },
                            DIM,
                            TABLE_TEXT,
                        )
                        .w(px(88.)),
                    )
                    .child(
                        label(
                            tokens
                                .filter(|_| n > 0)
                                .map(|k| k.to_string())
                                .unwrap_or_else(|| "—".into()),
                            DIM,
                            TABLE_TEXT,
                        )
                        .w(px(104.)),
                    )
                    .on_click(cx.listener(move |v, _, _, cx| {
                        v.bench.focus(i);
                        cx.notify()
                    })),
            );
        }
        card
    }
}
