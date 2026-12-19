use crate::ui::prelude::*;

impl Launcher {
    pub(crate) fn slot_details(&self, cx: &mut Context<Self>) -> Div {
        let m = &self.monitor.data.state;
        let slots = array(&m["slots"]);
        let mut head = h_flex().gap(space::INLINE).flex_wrap().child(
            h_flex()
                .gap(space::INLINE)
                .child(symbol(glyph!("server"), BLUE, ICON_SECTION))
                .child(title(t("运行槽位"))),
        );
        let selected = self.nav.slot.min(slots.len().saturating_sub(1));
        for (i, s) in slots.iter().enumerate() {
            head = head.child(
                Button::new(("slot", i))
                    .label(format!("#{}  {}", num(&s["id"]), phase(s)))
                    .small()
                    .when(i == selected, |b| b.primary())
                    .on_click(cx.listener(move |v, _, _, cx| {
                        v.nav.slot = i;
                        v.nav.offset = 0;
                        cx.notify()
                    })),
            );
        }
        let mut view = panel().child(head);
        let Some(s) = slots.get(selected) else {
            return view.child(label(t("暂无槽位数据"), DIM, BODY));
        };
        view = view
            .child(rule())
            .child(
                h_flex()
                    .gap(space::GROUP)
                    .child(pair(
                        t("上下文占用"),
                        format!("{} / {}", num(&s["ctx_used"]), num(&s["n_ctx"])),
                    ))
                    .child(pair(t("输入"), num(&s["prompt_tokens"])))
                    .child(pair(t("已预填充"), num(&s["prefill_done"])))
                    .child(pair(t("输出"), num(&s["generated"])))
                    .child(pair(t("首字延迟"), unit(&s["ttft_s"], 2, " s"))),
            )
            .child(
                h_flex()
                    .gap(space::GROUP)
                    .child(pair(t("当前速度"), unit(&s["tok_s"], 1, " tok/s")))
                    .child(pair(t("前缀复用"), pct(&s["reused"], &s["prompt_tokens"])))
                    .child(pair(
                        t("草稿接受"),
                        pct(&s["drafts_accepted"], &s["drafts_offered"]),
                    ))
                    .child(pair(t("平均草稿长度"), unit(&s["draft_len"], 2, "")))
                    .child(pair(
                        t("专家访问"),
                        unit(&s["hit"]["lookups_s"], 0, t(" 次/s")),
                    )),
            )
            .child(spark(&m["history"]["slot_tok_s"][selected], BLUE))
            .child(rule())
            .child(
                h_flex()
                    .gap(space::INLINE)
                    .child(symbol(glyph!("history"), BLUE, ICON_SECTION))
                    .child(title(t("草稿接受历史"))),
            )
            .child(spark(&s["accept_hist"], PURPLE));
        let live = &m["live"];
        view = view.child(rule()).child(
            h_flex()
                .gap(space::CARD)
                .child(
                    h_flex()
                        .gap(space::INLINE)
                        .child(symbol(glyph!("clock"), BLUE, ICON_SECTION))
                        .child(title(t("等待队列"))),
                )
                .child(label(
                    ui_format!(
                        "waiting_preempted",
                        num(&live["queued"]),
                        num(&live["preempted"])
                    ),
                    DIM,
                    13.,
                )),
        );
        for q in array(&live["queue"]) {
            view = view.child(label(
                format!(
                    "{}    {}    {} tokens    {}",
                    string(&q["model"]),
                    string(&q["api"]),
                    num(&q["prompt_tokens"]),
                    unit(&q["waited_s"], 1, " s")
                ),
                FG,
                13.,
            ))
        }
        view.child(rule())
            .child(
                h_flex()
                    .gap(space::INLINE)
                    .child(symbol(glyph!("layer"), BLUE, ICON_SECTION))
                    .child(title(t("槽位详情"))),
            )
            .child(self.fields(s, cx))
    }
}
