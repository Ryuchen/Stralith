use crate::ui::prelude::*;

impl Launcher {
    pub(crate) fn config_panel(&self, cx: &mut Context<Self>) -> Div {
        let locked = self.session.service.is_some();
        let mut models = panel().child(
            h_flex()
                .gap(space::GROUP)
                .child(
                    h_flex()
                        .gap(space::INLINE)
                        .child(symbol(glyph!("cube"), BLUE, ICON_SECTION))
                        .child(title(t("预加载模型"))),
                )
                .child(
                    label(self.session.path.display().to_string(), DIM, TABLE_TEXT)
                        .flex_1()
                        .truncate(),
                )
                .child(
                    Button::new("reload")
                        .ghost()
                        .icon(symbol(glyph!("arrow_sync"), FG, ICON_ACTION))
                        .label(t("重新读取"))
                        .disabled(locked)
                        .on_click(cx.listener(|v, _, _, cx| {
                            v.reload();
                            cx.notify()
                        })),
                )
                .child(
                    Button::new("choose")
                        .icon(symbol(glyph!("folder_open"), FG, ICON_ACTION))
                        .label(t("选择配置文件"))
                        .disabled(locked)
                        .on_click(cx.listener(|v, _, _, cx| v.choose(cx))),
                ),
        );
        if let Some(p) = &self.session.profile {
            for (i, m) in p.models.iter().enumerate() {
                let selected = i == self.session.selected;
                models = models.child(
                    h_flex()
                        .id(("config", i))
                        .p(space::GROUP)
                        .gap(space::GROUP)
                        .rounded_md()
                        .bg(rgb(if selected { 0x16354a } else { BG }))
                        .when(!locked, |e| {
                            e.cursor_pointer()
                                .hover(|s| s.bg(rgb(LINE)))
                                .on_click(cx.listener(move |v, _, _, cx| {
                                    v.session.selected = i;
                                    v.session.error = None;
                                    cx.notify()
                                }))
                        })
                        .child(
                            v_flex()
                                .flex_1()
                                .min_w_0()
                                .gap(space::LABEL)
                                .child(label(m.name.clone(), if selected { MINT } else { FG }, 16.))
                                .child(
                                    label(
                                        m.path.display().to_string(),
                                        if m.bytes.is_some() { DIM } else { RED },
                                        13.,
                                    )
                                    .truncate(),
                                ),
                        )
                        .child(label(gb(m.bytes), FG, TABLE_TEXT))
                        .when(selected, |e| e.child(ico(IconName::Check, MINT))),
                );
            }
            if let Some(m) = p.models.get(self.session.selected) {
                models = models.child(
                    h_flex()
                        .gap(space::INLINE)
                        .child(pair(t("模型格式"), m.format.clone()))
                        .child(pair(t("上下文上限"), context(&m.context)))
                        .child(pair(t("并发槽位"), m.slots.clone()))
                        .child(pair(t("KV 缓存"), m.kv.clone()))
                        .child(pair(t("服务端口"), p.port.to_string())),
                );
            }
        }
        let has_key = self
            .session
            .profile
            .as_ref()
            .and_then(|p| p.key.as_ref())
            .is_some_and(|k| k.is_file());
        let config = panel()
            .child(
                h_flex()
                    .gap(space::INLINE)
                    .child(symbol(glyph!("settings"), BLUE, ICON_SECTION))
                    .child(title(t("服务设置"))),
            )
            .child(
                h_flex()
                    .gap(space::GROUP)
                    .child(
                        Switch::new("lan")
                            .checked(self.session.lan)
                            .label(t("局域网访问"))
                            .color(rgb(MINT))
                            .disabled(
                                locked
                                    || self.session.status != Health::Offline
                                    || self.session.profile.is_none(),
                            )
                            .on_change(cx.listener(|v, on: &bool, _, cx| {
                                v.session.lan = *on;
                                v.session.error = None;
                                cx.notify()
                            })),
                    )
                    .child(label(
                        if self.session.lan {
                            t("监听 0.0.0.0")
                        } else {
                            t("仅本机 127.0.0.1")
                        },
                        DIM,
                        13.,
                    ))
                    .child(div().flex_1())
                    .child(label(
                        if has_key {
                            t("已配置密钥文件")
                        } else {
                            t("未配置密钥文件")
                        },
                        if has_key { MINT } else { DIM },
                        13.,
                    )),
            )
            .child(rule())
            .child(label(
                ui_format!("engine_2", config::engine().display()),
                FG,
                13.,
            ))
            .child(label(
                format!("Python    {}", config::python().display()),
                FG,
                13.,
            ))
            .child(label(
                t("关闭窗口会停止由本启动器启动的服务。修改配置后需重启服务。"),
                DIM,
                13.,
            ));
        v_flex()
            .gap(space::SECTION)
            .flex_shrink_0()
            .child(models)
            .child(config)
    }
}
