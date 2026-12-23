use crate::ui::prelude::*;

use gpui_kit::component::{
    IndexPath,
    input::{Input, InputEvent, InputState},
    select::{SearchableVec, Select, SelectEvent, SelectState},
};
use stralith_launcher::parameters::{FIELDS, Field, GROUPS, Kind, Preset};
use stralith_launcher::recommend::{COMMON_OPTIONS, HostSpec, Recommendation, recommend};
use stralith_launcher::telemetry::hardware::Machine;

type Options = SearchableVec<String>;
enum Control {
    Input(Entity<InputState>),
    Select(Entity<SelectState<Options>>),
}
struct Row {
    field: Field,
    original: String,
    inherited: String,
    placeholder: String,
    control: Control,
}
impl Row {
    fn value(&self, cx: &App) -> String {
        match &self.control {
            Control::Input(input) => input.read(cx).value().trim().to_owned(),
            Control::Select(select) => {
                let value = select
                    .read(cx)
                    .selected_value()
                    .cloned()
                    .unwrap_or_default();
                match value.as_str() {
                    "开启" | "On" => "true".into(),
                    "关闭" | "Off" => "false".into(),
                    _ => value,
                }
            }
        }
    }
    fn render(&self, i: usize, cx: &App) -> Div {
        let text = self.value(cx);
        let dirty = text != self.original;
        let invalid = dirty && !text.is_empty() && self.field.parse(&text).is_err();
        let color = if invalid {
            RED
        } else if dirty {
            BLUE
        } else {
            FG
        };
        let widget = match &self.control {
            Control::Input(state) => Input::new(state).w_full().into_any_element(),
            Control::Select(state) => Select::new(state)
                .w_full()
                .cleanable(true)
                .placeholder(self.placeholder.clone())
                .into_any_element(),
        };
        table::stripe(i)
            .child(
                label(t(self.field.title), color, BODY)
                    .font_weight(FontWeight::MEDIUM)
                    .w(relative(0.22)),
            )
            .child(label(self.field.key, DIM, TABLE_TEXT).w(relative(0.24)))
            .child(div().w(relative(0.23)).child(widget))
            .child(label(t(self.field.hint), DIM, CAPTION).flex_1().min_w_0())
    }
}
pub(crate) struct Editor {
    presets: Result<Vec<Preset>, String>,
    copied_preset: Option<usize>,
    host: Option<HostSpec>,
    recommendations: Vec<Recommendation>,
    groups: Vec<Vec<Row>>,
    tab: usize,
    error: Option<String>,
    _subscriptions: Vec<Subscription>,
}
fn switch_title(value: &str) -> &str {
    match value {
        "true" => t("开启"),
        "false" => t("关闭"),
        s => s,
    }
}
impl Editor {
    fn new(
        profile: &Profile,
        index: usize,
        host: Option<HostSpec>,
        window: &mut Window,
        cx: &mut Context<Launcher>,
    ) -> Self {
        let mut subscriptions = vec![];
        let groups = FIELDS
            .iter()
            .map(|fields| {
                fields
                    .iter()
                    .map(|&field| {
                        let (original, shared) = profile.overrides(index, field.key);
                        let placeholder = if shared.is_empty() {
                            t("使用默认值").to_owned()
                        } else {
                            ui_format!("inherited", switch_title(&shared))
                        };
                        let choices = match field.kind {
                            Kind::Flag if english() => Some(&["On", "Off"][..]),
                            Kind::Flag => Some(&["开启", "关闭"][..]),
                            Kind::Choice(c) => Some(c),
                            _ => None,
                        };
                        let control = if let Some(choices) = choices {
                            let mut options =
                                choices.iter().map(|s| s.to_string()).collect::<Vec<_>>();
                            let current = switch_title(&original);
                            if !current.is_empty() && !options.iter().any(|s| s == current) {
                                options.push(current.into())
                            }
                            let selected = options
                                .iter()
                                .position(|v| v == current)
                                .map(IndexPath::new);
                            let state = cx.new(|cx| {
                                SelectState::new(SearchableVec::new(options), selected, window, cx)
                            });
                            subscriptions.push(
                                cx.subscribe(&state, |v, _, _: &SelectEvent<Options>, cx| {
                                    v.edited(cx)
                                }),
                            );
                            Control::Select(state)
                        } else {
                            let state = cx.new(|cx| {
                                InputState::new(window, cx)
                                    .placeholder(placeholder.clone())
                                    .default_value(original.clone())
                            });
                            subscriptions.push(cx.subscribe(
                                &state,
                                |v, _, event: &InputEvent, cx| {
                                    if matches!(event, InputEvent::Change) {
                                        v.edited(cx)
                                    }
                                },
                            ));
                            Control::Input(state)
                        };
                        Row {
                            field,
                            original,
                            inherited: shared,
                            placeholder,
                            control,
                        }
                    })
                    .collect()
            })
            .collect();
        let recommendations = host.as_ref().map(recommend).unwrap_or_default();
        Self {
            presets: Preset::load(profile).map_err(|e| ui_format!("failed_to_read_presets", e = e)),
            copied_preset: None,
            host,
            recommendations,
            groups,
            tab: 0,
            error: None,
            _subscriptions: subscriptions,
        }
    }
    fn matches(&self, preset: &Preset, cx: &App) -> bool {
        preset.edits().into_iter().all(|(key, value)| {
            self.groups
                .iter()
                .flatten()
                .find(|row| row.field.key == key)
                .is_some_and(|row| {
                    let current = row.value(cx);
                    if current.is_empty() {
                        row.inherited == value
                    } else {
                        current == value
                    }
                })
        })
    }

    fn set_values(
        &mut self,
        edits: &[(&'static str, String)],
        window: &mut Window,
        cx: &mut Context<Launcher>,
    ) {
        for (key, value) in edits {
            if let Some(row) = self
                .groups
                .iter()
                .flatten()
                .find(|row| row.field.key == *key)
            {
                match &row.control {
                    Control::Input(input) => {
                        input.update(cx, |s, cx| s.set_value(value.clone(), window, cx))
                    }
                    Control::Select(select) => {
                        select.update(cx, |s, cx| s.set_selected_value(value, window, cx))
                    }
                }
            }
        }
        self.error = None;
        self.copied_preset = None;
    }

    fn apply(&mut self, index: usize, window: &mut Window, cx: &mut Context<Launcher>) {
        let Some(preset) = self.presets.as_ref().ok().and_then(|list| list.get(index)) else {
            return;
        };
        let edits = preset.edits();
        self.set_values(&edits, window, cx);
        self.tab = 1;
        cx.notify();
    }

    fn apply_recommendations(&mut self, window: &mut Window, cx: &mut Context<Launcher>) {
        let edits = self
            .recommendations
            .iter()
            .map(|r| (r.key, r.value.clone()))
            .collect::<Vec<_>>();
        self.set_values(&edits, window, cx);
        self.tab = 2;
        cx.notify();
    }

    fn choose_value(
        &mut self,
        key: &'static str,
        value: String,
        window: &mut Window,
        cx: &mut Context<Launcher>,
    ) {
        self.set_values(&[(key, value)], window, cx);
        cx.notify();
    }

    fn preset_bar(&self, alias: &str, cx: &mut Context<Launcher>) -> Div {
        let list = match &self.presets {
            Ok(list) => list,
            Err(message) => return label(message.clone(), RED, TABLE_TEXT).truncate(),
        };
        let mut buttons = h_flex().gap(space::INLINE).w_full();
        let mut active = None;
        for (i, preset) in list.iter().enumerate() {
            let selected = self.matches(preset, cx);
            if selected {
                active = Some((i, preset));
            }
            buttons = buttons.child(
                v_flex()
                    .id(("preset", i))
                    .flex_1()
                    .min_w_0()
                    .cursor_pointer()
                    .rounded_md()
                    .px(space::INLINE)
                    .py(space::INLINE)
                    .gap(space::LABEL)
                    .border_1()
                    .border_color(rgb(if selected { BLUE } else { LINE }))
                    .bg(rgb(if selected { 0x243c53 } else { 0x1d222a }))
                    .hover(|s| s.border_color(rgb(BLUE)))
                    .child(
                        h_flex()
                            .gap(space::INLINE)
                            .child(symbol(
                                [
                                    glyph!("flash").as_slice(),
                                    glyph!("pulse"),
                                    glyph!("brain"),
                                    glyph!("target"),
                                ][i.min(3)],
                                [BLUE, MINT, PURPLE, AMBER][i.min(3)],
                                18.,
                            ))
                            .child(
                                label(t(preset.title), if selected { BLUE } else { FG }, 14.)
                                    .font_weight(FontWeight::SEMIBOLD),
                            ),
                    )
                    .child(
                        label(
                            format!("{} · {}", preset.effort, preset.budget),
                            DIM,
                            CAPTION,
                        )
                        .truncate(),
                    )
                    .on_click(cx.listener(move |v, _, window, cx| {
                        if let Some(e) = &mut v.editor {
                            e.apply(i, window, cx);
                        }
                    })),
            );
        }
        let mut info = h_flex().gap(space::INLINE).h(px(28.)).w_full();
        if let Some((i, preset)) = active {
            let request = preset.request(alias).to_string();
            info = info
                .child(
                    label(
                        ui_format!("effort_and_budget_output_limit_tokens", preset.output),
                        DIM,
                        12.,
                    )
                    .flex_1()
                    .truncate(),
                )
                .child(
                    Button::new("copy-preset")
                        .icon(symbol(glyph!("copy"), BLUE, ICON_ACTION))
                        .ghost()
                        .small()
                        .label(if self.copied_preset == Some(i) {
                            t("已复制")
                        } else {
                            t("复制请求参数")
                        })
                        .tooltip(t("复制含 max_tokens 的 JSON，供本机或远端客户端使用"))
                        .on_click(cx.listener(move |v, _, _, cx| {
                            cx.write_to_clipboard(ClipboardItem::new_string(request.clone()));
                            if let Some(e) = &mut v.editor {
                                e.copied_preset = Some(i);
                            }
                            cx.notify();
                        })),
                );
        } else {
            info = info.child(label(
                t("自定义参数 · 选择预设仅修改思考强度和预算"),
                DIM,
                12.,
            ));
        }
        v_flex()
            .gap(space::LABEL)
            .flex_shrink_0()
            .child(buttons)
            .child(info)
    }
    fn common_bar(&self, tab: usize, cx: &mut Context<Launcher>) -> Option<Div> {
        let rows = &self.groups[tab];
        let mut options = h_flex().flex_wrap().gap(space::GROUP).items_start();
        let mut any = false;
        let mut button_id = 0usize;
        for option in COMMON_OPTIONS {
            let Some(row) = rows.iter().find(|row| row.field.key == option.key) else {
                continue;
            };
            any = true;
            let current = row.value(cx);
            let mut chips = h_flex().flex_wrap().gap(space::LABEL);
            for &(value, display) in option.values {
                let selected = current == value;
                let key = option.key;
                let value = value.to_owned();
                let index = button_id;
                button_id += 1;
                chips = chips.child(
                    Button::new(("common-option", index))
                        .small()
                        .label(t(display))
                        .when(selected, |button| button.primary())
                        .on_click(cx.listener(move |v, _, window, cx| {
                            if let Some(editor) = &mut v.editor {
                                editor.choose_value(key, value.clone(), window, cx);
                            }
                        })),
                );
            }
            options = options.child(
                v_flex()
                    .gap(space::LABEL)
                    .child(label(t(row.field.title), DIM, CAPTION).font_weight(FontWeight::MEDIUM))
                    .child(chips),
            );
        }
        any.then(|| {
            panel()
                .gap(space::LABEL)
                .child(
                    h_flex()
                        .gap(space::INLINE)
                        .child(symbol(glyph!("options"), BLUE, 15.))
                        .child(label(t("常用参数选项"), FG, 13.).font_weight(FontWeight::SEMIBOLD))
                        .child(label(t("点击填入后保存生效"), DIM, CAPTION)),
                )
                .child(options)
        })
    }
    fn changes(&self, cx: &App) -> Vec<(&'static str, String)> {
        self.groups
            .iter()
            .flatten()
            .filter_map(|row| {
                let text = row.value(cx);
                (text != row.original).then_some((row.field.key, text))
            })
            .collect()
    }
}
impl Launcher {
    pub(crate) fn open_editor(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.monitor.machine.details.is_null() {
            let mut cpu = None;
            self.monitor.machine = Machine::sample(&mut cpu);
        }
        if let Some(p) = &self.session.profile {
            let host = HostSpec::from_details(&self.monitor.machine.details);
            self.editor = Some(Editor::new(p, self.session.selected, host, window, cx));
            cx.notify()
        }
    }
    fn edited(&mut self, cx: &mut Context<Self>) {
        if let Some(e) = &mut self.editor {
            e.error = None;
            e.copied_preset = None;
            cx.notify()
        }
    }
    fn save_editor(&mut self, cx: &mut Context<Self>) {
        let (Some(editor), Some(profile)) = (&mut self.editor, &self.session.profile) else {
            return;
        };
        let changes = editor.changes(cx);
        for (i, group) in editor.groups.iter().enumerate() {
            for row in group {
                let value = row.value(cx);
                if value != row.original
                    && !value.is_empty()
                    && let Err(e) = row.field.parse(&value)
                {
                    editor.tab = i;
                    editor.error = Some(format!(
                        "{} · {}",
                        t(row.field.title),
                        i18n::validation(&e.to_string())
                    ));
                    cx.notify();
                    return;
                }
            }
        }
        let name = profile.models[self.session.selected].name.clone();
        match profile.save_parameters(self.session.selected, &changes) {
            Ok(backup) => {
                self.editor = None;
                if self.session.service.is_some() {
                    match Profile::read(&self.session.path) {
                        Ok(mut p) => {
                            p.add_packs(&self.library.packs);
                            self.session.selected =
                                p.models.iter().position(|m| m.name == name).unwrap_or(0);
                            self.session.profile = Some(p)
                        }
                        Err(err) => self.fail(ui_format!("saved_but_failed_to_refresh", err = err)),
                    }
                } else {
                    self.reload(cx);
                }
                if let Some(path) = backup {
                    self.note(ui_format!(
                        "saved_settings_for_restart_to_apply",
                        changes.len(),
                        name = name
                    ));
                    self.note(ui_format!("backup", path.display()));
                }
            }
            Err(e) => editor.error = Some(i18n::validation(&format!("{e:#}"))),
        }
        cx.notify();
    }
    fn hardware_card(
        &self,
        host: &Option<HostSpec>,
        recommendations: &[Recommendation],
        cx: &mut Context<Self>,
    ) -> Div {
        let mut card = panel().gap(space::LABEL);
        let head = h_flex()
            .gap(space::INLINE)
            .child(symbol(glyph!("desktop_tower"), BLUE, 18.))
            .child(label(t("主机硬件"), FG, 14.).font_weight(FontWeight::SEMIBOLD));
        let Some(host) = host else {
            return card.child(head.child(label(t("未识别到主机硬件"), DIM, TABLE_TEXT).flex_1()));
        };
        let cpu = host.cpu_name.split(',').next().unwrap_or("CPU");
        card = card.child(
            head.child(label(cpu.to_string(), DIM, TABLE_TEXT).flex_1().truncate())
                .child(
                    Button::new("apply-recommendations")
                        .small()
                        .icon(symbol(glyph!("flash"), FG, ICON_ACTION))
                        .label(t("应用推荐"))
                        .disabled(recommendations.is_empty())
                        .on_click(cx.listener(|v, _, window, cx| {
                            if let Some(editor) = &mut v.editor {
                                editor.apply_recommendations(window, cx);
                            }
                        })),
                ),
        );
        let mut facts = h_flex().gap(space::GROUP).flex_wrap();
        if let Some(cores) = host.physical_cores {
            facts = facts.child(label(format!("{} {}", t("物理核心"), cores), DIM, CAPTION));
        }
        if let Some(threads) = host.threads {
            facts = facts.child(label(format!("{} {}", t("线程"), threads), DIM, CAPTION));
        }
        if host.ram_bytes > 0 {
            facts = facts.child(label(
                format!(
                    "{} {:.1} GiB",
                    t("内存"),
                    host.ram_bytes as f64 / 1073741824.
                ),
                DIM,
                CAPTION,
            ));
        }
        for gpu in &host.gpus {
            let name = gpu
                .name
                .trim_start_matches("NVIDIA ")
                .trim_start_matches("GeForce ");
            facts = facts.child(label(
                format!(
                    "GPU {} · {} · {:.1} GiB",
                    gpu.index,
                    name,
                    gpu.vram_bytes as f64 / 1073741824.
                ),
                FG,
                CAPTION,
            ));
        }
        card = card.child(facts);
        if !recommendations.is_empty() {
            let parts = recommendations
                .iter()
                .filter_map(|r| {
                    FIELDS
                        .iter()
                        .flat_map(|group| group.iter())
                        .find(|f| f.key == r.key)
                        .map(|f| format!("{} {}", t(f.title), r.value))
                })
                .collect::<Vec<_>>();
            if !parts.is_empty() {
                card = card.child(
                    label(
                        format!("{}: {}", t("推荐参数"), parts.join(" · ")),
                        DIM,
                        CAPTION,
                    )
                    .truncate(),
                );
            }
        }
        card
    }

    pub(crate) fn render_editor(&self, cx: &mut Context<Self>) -> Div {
        let editor = self.editor.as_ref().unwrap();
        let model = &self.session.profile.as_ref().unwrap().models[self.session.selected];
        let hardware = self.hardware_card(&editor.host, &editor.recommendations, cx);
        let count = editor.changes(cx).len();
        let tab = editor.tab;
        let mut tabs = h_flex()
            .w_full()
            .flex_shrink_0()
            .gap(space::LABEL)
            .border_b_1()
            .border_color(rgb(LINE));
        for (i, title) in GROUPS.iter().take(editor.groups.len()).enumerate() {
            let active = i == tab;
            let changed = editor.groups[i].iter().any(|r| r.value(cx) != r.original);
            let title = t(title);
            let title = if changed {
                format!("{title} ·")
            } else {
                title.to_string()
            };
            tabs = tabs.child(
                h_flex()
                    .gap(space::INLINE)
                    .child(symbol(
                        [
                            glyph!("options").as_slice(),
                            glyph!("brain"),
                            glyph!("layer"),
                            glyph!("gauge"),
                            glyph!("settings"),
                        ][i],
                        if active { BLUE } else { DIM },
                        17.,
                    ))
                    .id(("tab", i))
                    .px(space::GROUP)
                    .py(space::INLINE)
                    .cursor_pointer()
                    .border_b_2()
                    .border_color(rgb(if active { BLUE } else { BG }))
                    .hover(|s| s.bg(rgb(0x20262d)))
                    .child(
                        label(title, if active { BLUE } else { DIM }, 14.)
                            .font_weight(FontWeight::MEDIUM),
                    )
                    .on_click(cx.listener(move |v, _, _, cx| {
                        if let Some(e) = &mut v.editor {
                            e.tab = i;
                            cx.notify()
                        }
                    })),
            );
        }
        let mut form = v_flex()
            .id(("form", tab))
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .pb(space::GROUP);
        let headings = table::heading()
            .child(table::key_label(t("参数")).w(relative(0.22)))
            .child(table::key_label(t("配置键")).w(relative(0.24)))
            .child(table::key_label(t("当前值")).w(relative(0.23)))
            .child(table::key_label(t("取值说明")).flex_1());
        for (i, item) in editor.groups[tab].iter().enumerate() {
            form = form.child(item.render(i, cx));
        }
        let common = editor.common_bar(tab, cx);
        let mut body = v_flex().flex_1().min_h_0();
        if let Some(bar) = common {
            body = body.child(bar);
        }
        body = body
            .child(headings)
            .child(v_flex().flex_1().min_h_0().child(form).with_animation(
                ("editor-tab", tab),
                selection(),
                |d, t| {
                    d.opacity(0.35 + 0.65 * t)
                        .relative()
                        .top(px(8. * (1. - t).powi(3)))
                },
            ));
        let mut panel = v_flex()
            .min_h_0()
            .flex_1()
            .min_w_0()
            .px(space::PAGE)
            .py(space::CARD)
            .gap(space::GROUP)
            .child(
                h_flex()
                    .gap(space::GROUP)
                    .flex_shrink_0()
                    .child(label(t("模型参数"), FG, 23.).font_weight(FontWeight::SEMIBOLD))
                    .child(
                        label(
                            if model.discovered {
                                format!("{} · {}", model.name, t("共用首个模型的参数"))
                            } else {
                                model.name.clone()
                            },
                            DIM,
                            BODY,
                        )
                        .flex_1()
                        .truncate(),
                    )
                    .child(
                        Button::new("reset")
                            .ghost()
                            .icon(symbol(glyph!("arrow_sync"), FG, ICON_ACTION))
                            .label(t("撤销修改"))
                            .disabled(count == 0)
                            .on_click(cx.listener(move |v, _, window, cx| {
                                v.open_editor(window, cx);
                                if let Some(e) = &mut v.editor {
                                    e.tab = tab
                                }
                            })),
                    ),
            )
            .child(hardware)
            .child(editor.preset_bar(&model.name, cx))
            .child(tabs)
            .child(body);
        if let Some(error) = &editor.error {
            panel = panel.child(
                label(error.clone(), RED, TABLE_TEXT)
                    .max_h(px(48.))
                    .overflow_hidden(),
            )
        }
        let caption = if count == 0 {
            t("留空沿用上层配置或默认值").to_owned()
        } else {
            ui_format!("changes_restart_to_apply", count = count)
        };
        panel.child(
            h_flex()
                .gap(space::INLINE)
                .pt(space::CARD)
                .flex_shrink_0()
                .border_t_1()
                .border_color(rgb(LINE))
                .child(label(caption, DIM, TABLE_TEXT).flex_1().truncate())
                .child(
                    Button::new("cancel")
                        .label(t("取消"))
                        .w(px(80.))
                        .on_click(cx.listener(|v, _, _, cx| {
                            v.editor = None;
                            cx.notify()
                        })),
                )
                .child(
                    Button::new("save")
                        .icon(symbol(glyph!("save"), BG, ICON_ACTION))
                        .primary()
                        .label(t("保存参数"))
                        .w(px(144.))
                        .disabled(count == 0)
                        .on_click(cx.listener(|v, _, _, cx| v.save_editor(cx))),
                ),
        )
    }
}
