use crate::ui::prelude::*;

impl Launcher {
    pub(crate) fn stats(&self, cx: &mut Context<Self>) -> Div {
        let m = &self.monitor.data.state;
        let totals_data = &m["totals"];
        let b = &m["best"];
        let c = &m["conversation"];
        let totals = panel()
            .child(
                h_flex()
                    .gap(space::INLINE)
                    .child(symbol(glyph!("data_usage"), BLUE, ICON_SECTION))
                    .child(title(t("累计用量"))),
            )
            .child(
                h_flex()
                    .gap(space::INLINE)
                    .child(pair(t("请求数"), num(&totals_data["requests"])))
                    .child(pair(t("输入 tokens"), num(&totals_data["prompt"])))
                    .child(pair(t("已复用"), num(&totals_data["reused"])))
                    .child(pair(t("输出 tokens"), num(&totals_data["written"])))
                    .child(pair(
                        t("累计费用"),
                        unit(&totals_data["cost_usd"], 4, " USD"),
                    )),
            )
            .child(
                h_flex()
                    .gap(space::INLINE)
                    .child(pair(
                        t("读取用时"),
                        unit(&totals_data["prompt_ms"], 0, " ms"),
                    ))
                    .child(pair(
                        t("解码用时"),
                        unit(&totals_data["decode_ms"], 0, " ms"),
                    ))
                    .child(pair(
                        t("复用率"),
                        pct(&totals_data["reused"], &totals_data["prompt"]),
                    ))
                    .child(pair(
                        t("最佳预填充"),
                        unit(&b["prefill"]["tok_s"], 1, " tok/s"),
                    ))
                    .child(pair(
                        t("最佳解码"),
                        unit(&b["decode"]["tok_s"], 1, " tok/s"),
                    )),
            )
            .child(rule())
            .child(label(t("计价  ·  USD / 百万 tokens"), DIM, TABLE_TEXT))
            .child(
                h_flex()
                    .gap(space::INLINE)
                    .child(pair(
                        t("输入"),
                        unit(&totals_data["cost_input_per_million"], 3, ""),
                    ))
                    .child(pair(
                        t("输出"),
                        unit(&totals_data["cost_output_per_million"], 3, ""),
                    ))
                    .child(pair(
                        t("缓存写入"),
                        unit(&totals_data["cost_cache_write_per_million"], 3, ""),
                    ))
                    .child(pair(
                        t("缓存命中"),
                        unit(&totals_data["cost_cache_hit_per_million"], 3, ""),
                    )),
            );
        let rows = if m["loaded_requests"].is_array() {
            &m["loaded_requests"]
        } else {
            &m["requests"]
        };
        let mut view = panel()
            .gap_0()
            .child(
                h_flex()
                    .gap(space::INLINE)
                    .child(symbol(glyph!("data_trending"), BLUE, ICON_SECTION))
                    .child(title(t("请求历史")))
                    .mb(space::GROUP),
            )
            .child(columns(
                &[
                    t("请求"),
                    t("槽位"),
                    t("输入"),
                    t("复用"),
                    t("输出"),
                    t("首字 / s"),
                    t("解码 tok/s"),
                    t("总耗时 / s"),
                    t("结束原因"),
                ],
                DIM,
            ));
        if array(rows).is_empty() {
            view = view.child(label(t("暂无已完成的请求"), DIM, TABLE_TEXT))
        }
        for (i, r) in array(rows).iter().enumerate() {
            view = view.child(
                columns(
                    &[
                        &string(&r["id"]),
                        &num(&r["slot"]),
                        &num(&r["prompt_tokens"]),
                        &num(&r["reused"]),
                        &num(&r["output_tokens"]),
                        &unit(&r["ttft_s"], 2, ""),
                        &unit(&r["decode_tok_s"], 1, ""),
                        &unit(&r["duration_s"], 2, ""),
                        &string(&r["finish"]),
                    ],
                    FG,
                )
                .bg(rgb(if i.is_multiple_of(2) {
                    ROW_ALTERNATE
                } else {
                    PANEL_BASE
                }))
                .hover(|s| s.bg(rgb(ROW_HOVER))),
            );
        }
        let mut result = v_flex()
            .gap(space::SECTION)
            .flex_shrink_0()
            .child(totals)
            .child(view);
        if c.as_object().is_some_and(|o| !o.is_empty()) || !m["gaps"].is_null() {
            result = result.child(
                panel()
                    .child(
                        h_flex()
                            .gap(space::INLINE)
                            .child(symbol(glyph!("timer"), BLUE, ICON_SECTION))
                            .child(title(t("会话缓存与解码间隔"))),
                    )
                    .child(self.fields(&serde_json::json!({"cache":c,"gaps":m["gaps"]}), cx)),
            );
        }
        result
    }
}
