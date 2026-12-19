use crate::ui::prelude::*;

// Curved folds drawn at the window scale. No image assets or idle animation loop.
fn bloom() -> impl IntoElement {
    div().absolute().inset_0().with_animation(
        "unfold",
        Animation::new(Duration::from_millis(650)).with_easing(|p| 1. - (1. - p).powi(4)),
        |d, t| {
            d.child(
                canvas(
                    |_, _, _| {},
                    move |b, _, window, _| {
                        let xy = |x: f32, y: f32| {
                            point(
                                b.origin.x + b.size.width * (x / 1000.),
                                b.origin.y
                                    + b.size.height * ((y + (1. - t) * (1050. - x) * 0.18) / 240.),
                            )
                        };
                        for (a, c, angle, start, arcs) in [
                            (
                                0x5858d8,
                                0x19235e,
                                115.,
                                (485., 266.),
                                [
                                    [[622., 203.], [638., -42.], [816., -22.]],
                                    [[938., -9.], [859., 171.], [1060., 62.]],
                                    [[1030., 272.], [763., 288.], [485., 266.]],
                                ],
                            ),
                            (
                                0x9fcaff,
                                0x3848cb,
                                180.,
                                (509., 255.),
                                [
                                    [[598., 240.], [731., -104.], [812., -13.]],
                                    [[745., -12.], [775., 193.], [1050., 225.]],
                                    [[1010., 280.], [661., 296.], [509., 255.]],
                                ],
                            ),
                            (
                                0x0a1b69,
                                0x4494fc,
                                35.,
                                (510., 260.),
                                [
                                    [[715., 128.], [745., -18.], [819., -13.]],
                                    [[719., 38.], [954., 140.], [1050., 202.]],
                                    [[958., 345.], [641., 284.], [510., 260.]],
                                ],
                            ),
                            (
                                0x95e7ff,
                                0x1851cc,
                                158.,
                                (403., 270.),
                                [
                                    [[700., 215.], [690., 31.], [1044., -74.]],
                                    [[1024., 82.], [960., 231.], [811., 264.]],
                                    [[730., 305.], [558., 251.], [403., 270.]],
                                ],
                            ),
                            (
                                0x143a9f,
                                0x5bd6ff,
                                38.,
                                (502., 266.),
                                [
                                    [[736., 197.], [778., -19.], [1054., -41.]],
                                    [[926., -4.], [981., 194.], [1038., 217.]],
                                    [[799., 302.], [571., 267.], [502., 266.]],
                                ],
                            ),
                            (
                                0x89cfff,
                                0x235af1,
                                170.,
                                (361., 269.),
                                [
                                    [[727., 214.], [807., 10.], [1040., 36.]],
                                    [[939., 83.], [918., 206.], [1035., 261.]],
                                    [[828., 281.], [570., 292.], [361., 269.]],
                                ],
                            ),
                            (
                                0x092569,
                                0x367af8,
                                47.,
                                (431., 263.),
                                [
                                    [[726., 223.], [848., 23.], [1052., 38.]],
                                    [[961., 69.], [927., 193.], [1032., 252.]],
                                    [[870., 300.], [586., 285.], [431., 263.]],
                                ],
                            ),
                            (
                                0x66bdff,
                                0x283592,
                                145.,
                                (501., 273.),
                                [
                                    [[753., 253.], [848., 141.], [1050., 113.]],
                                    [[922., 183.], [918., 218.], [1078., 303.]],
                                    [[842., 349.], [698., 284.], [501., 273.]],
                                ],
                            ),
                            (
                                0x142062,
                                0x5575ff,
                                53.,
                                (593., 277.),
                                [
                                    [[808., 244.], [917., 119.], [1070., 115.]],
                                    [[996., 199.], [957., 216.], [1058., 295.]],
                                    [[893., 353.], [707., 283.], [593., 277.]],
                                ],
                            ),
                        ] {
                            let mut path = PathBuilder::fill();
                            path.move_to(xy(start.0, start.1));
                            for [[x, y], [u, v], [p, q]] in arcs {
                                path.cubic_bezier_to(xy(p, q), xy(x, y), xy(u, v));
                            }
                            path.close();
                            if let Ok(p) = path.build() {
                                window.paint_path(
                                    p,
                                    linear_gradient(
                                        angle,
                                        linear_color_stop(rgb(a), 0.),
                                        linear_color_stop(rgb(c), 1.),
                                    ),
                                )
                            }
                        }
                    },
                )
                .size_full(),
            )
        },
    )
}

impl Launcher {
    pub(crate) fn standby(&self, cx: &mut Context<Self>) -> Div {
        let model = self
            .session
            .profile
            .as_ref()
            .and_then(|p| p.models.get(self.session.selected));
        let loading =
            self.session.service.is_some() || matches!(self.session.status, Health::Loading(_));
        let (status, tint) = if loading {
            (t("正在加载模型"), BLUE)
        } else if self.session.status == Health::Occupied {
            (t("端口已占用"), RED)
        } else if self.session.error.is_some() || model.is_none_or(|m| m.bytes.is_none()) {
            (t("请检查启动配置"), AMBER)
        } else if self.session.status != Health::Offline {
            (t("等待监控连接"), BLUE)
        } else {
            (t("准备启动"), MINT)
        };
        let mut hero = v_flex()
            .relative()
            .w_full()
            .flex_shrink_0()
            .rounded(shape::PANEL)
            .overflow_hidden()
            .h(px(232.))
            .p(space::PAGE)
            .justify_between()
            .border_1()
            .border_color(rgb(0x3b506b))
            .bg(gradient(0x23394e, 0x1b2247))
            .child(bloom())
            .child(
                h_flex()
                    .gap(space::INLINE)
                    .child(symbol(glyph!("cube"), tint, ICON_SECTION))
                    .child(label(status, tint, BODY).font_weight(FontWeight::MEDIUM)),
            );
        if let Some(p) = model {
            let mut specs = h_flex().gap(space::CARD);
            for (i, (icon, key, value)) in [
                (glyph!("storage").as_slice(), t("权重大小"), gb(p.bytes)),
                (glyph!("layer"), t("上下文"), context(&p.context)),
                (glyph!("server"), t("并发槽位"), p.slots.clone()),
                (glyph!("database"), t("KV 缓存"), p.kv.clone()),
            ]
            .into_iter()
            .enumerate()
            {
                if i > 0 {
                    specs = specs.child(div().h(px(32.)).w(px(1.)).bg(rgba(0xffffff30)))
                }
                specs = specs.child(
                    v_flex()
                        .gap(space::LABEL)
                        .min_w(px(80.))
                        .child(
                            h_flex()
                                .gap(space::INLINE)
                                .child(symbol(icon, 0xb4d8ff, 15.))
                                .child(label(key, 0xc1d5ef, 12.)),
                        )
                        .child(label(value, FG, 17.).font_weight(FontWeight::SEMIBOLD)),
                )
            }
            hero = hero
                .child(
                    v_flex()
                        .gap(space::LABEL)
                        .w(relative(0.62))
                        .child(
                            label(p.name.clone(), FG, 31.)
                                .font_weight(FontWeight::BOLD)
                                .truncate(),
                        )
                        .child(
                            label(
                                p.path
                                    .file_name()
                                    .unwrap_or_default()
                                    .to_string_lossy()
                                    .to_string(),
                                0xc6d6eb,
                                14.,
                            )
                            .truncate(),
                        ),
                )
                .child(specs);
        }
        if loading {
            hero = hero.child(
                div()
                    .absolute()
                    .bottom_0()
                    .h(px(3.))
                    .w(relative(0.22))
                    .bg(rgb(BLUE))
                    .with_animation(
                        "loading",
                        Animation::new(Duration::from_millis(1250))
                            .repeat()
                            .with_max_fps(30.),
                        |d, t| d.left(relative(-0.22 + t * 1.22)),
                    ),
            )
        }
        let mut log = panel().gap(space::INLINE).min_h(px(164.)).child(
            h_flex()
                .gap(space::INLINE)
                .child(symbol(glyph!("document_bullet_list"), BLUE, 20.))
                .child(title(t("启动日志")))
                .child(div().flex_1())
                .child(self.more(Page::Logs, t("查看日志"), cx)),
        );
        for line in self
            .session
            .lines
            .iter()
            .chain(&self.session.events)
            .rev()
            .take(4)
        {
            log = log.child(
                h_flex()
                    .gap(space::INLINE)
                    .h(px(24.))
                    .child(symbol(glyph!("info"), DIM, 15.))
                    .child(label(line.clone(), DIM, TABLE_TEXT).flex_1().truncate()),
            )
        }
        v_flex()
            .w_full()
            .flex_shrink_0()
            .gap(space::SECTION)
            .child(hero)
            .child(self.quick_bench(cx))
            .child(
                h_flex()
                    .items_stretch()
                    .gap(space::GROUP)
                    .child(log.flex_1().min_w_0())
                    .child(
                        panel()
                            .w(relative(0.32))
                            .gap(space::INLINE)
                            .child(
                                h_flex()
                                    .gap(space::INLINE)
                                    .child(symbol(glyph!("document_text"), PURPLE, 20.))
                                    .child(title(t("启动配置")))
                                    .child(div().flex_1())
                                    .child(self.more(Page::Config, t("查看"), cx)),
                            )
                            .child(
                                label(
                                    self.session
                                        .path
                                        .file_name()
                                        .unwrap_or_default()
                                        .to_string_lossy()
                                        .to_string(),
                                    FG,
                                    16.,
                                )
                                .font_weight(FontWeight::SEMIBOLD)
                                .truncate(),
                            )
                            .child(
                                label(self.session.path.display().to_string(), DIM, CAPTION)
                                    .truncate(),
                            )
                            .child(
                                h_flex()
                                    .gap(space::INLINE)
                                    .child(symbol(glyph!("shield_lock"), BLUE, ICON_ACTION))
                                    .child(label(
                                        if self.session.lan {
                                            t("局域网访问已开启")
                                        } else {
                                            t("仅本机访问")
                                        },
                                        DIM,
                                        12.,
                                    )),
                            ),
                    ),
            )
    }
    fn more(&self, p: Page, name: &'static str, cx: &mut Context<Self>) -> Button {
        Button::new(("more", p as usize))
            .small()
            .ghost()
            .label(name)
            .icon(symbol(glyph!("chevron_right"), BLUE, 15.))
            .on_click(cx.listener(move |v, _, _, cx| v.go(p, cx)))
    }
}
