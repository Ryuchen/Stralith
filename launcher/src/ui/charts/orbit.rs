use crate::ui::prelude::*;

use std::f32::consts::{FRAC_PI_2, TAU};

// Six bands of 96 groups for a standard frame. The grid and the dial share the same order.
fn dial(map: &Value) -> impl IntoElement {
    let tiers = array(&map["tier"]);
    let routed = array(&map["routed"]);
    let peak = routed.iter().filter_map(Value::as_f64).fold(1., f64::max);
    let groups = tiers
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let n = routed.get(i).and_then(Value::as_f64).unwrap_or_default();
            (tier(t).1, (n / peak).sqrt() as f32)
        })
        .collect::<Vec<_>>();
    canvas(
        |_, _, _| {},
        move |bounds, _, win, _| {
            let w = f32::from(bounds.size.width);
            let h = f32::from(bounds.size.height);
            let x = bounds.origin.x + px(w / 2.);
            let y = bounds.origin.y + px(h / 2.);
            let radius = (h.min(w) * 0.5 - 4.).max(1.);
            let at =
                |a: f32, r: f32| point(x + px(r * radius * a.sin()), y - px(r * radius * a.cos()));
            let paint = |p: PathBuilder, color: u32, window: &mut Window| {
                if let Ok(path) = p.build() {
                    window.paint_path(path, rgba(color));
                }
            };
            let mut grid = PathBuilder::stroke(px(0.65));
            for dx in -20..=20 {
                let dx = dx as f32 * 16.;
                if dx.abs() < w / 2. {
                    grid.move_to(point(x + px(dx), bounds.origin.y));
                    grid.line_to(point(x + px(dx), bounds.origin.y + px(h)));
                }
                if dx.abs() < h / 2. {
                    grid.move_to(point(bounds.origin.x, y + px(dx)));
                    grid.line_to(point(bounds.origin.x + px(w), y + px(dx)));
                }
            }
            paint(grid, 0x729da01f, win);
            let mut outlines = PathBuilder::stroke(px(0.8));
            for r in [0.48, 0.51, 0.56, 0.86, 0.91, 0.99] {
                outlines.move_to(at(0., r));
                for i in 1..=180 {
                    outlines.line_to(at(TAU * i as f32 / 180., r))
                }
            }
            for i in 0..4 {
                let a = FRAC_PI_2 * i as f32;
                outlines.move_to(at(a, 0.41));
                outlines.line_to(at(a, 0.52));
            }
            paint(outlines, 0x9abcd06a, win);
            let mut ticks = PathBuilder::stroke(px(1.));
            for i in 0..144 {
                let a = TAU * i as f32 / 144.;
                ticks.move_to(at(a, 0.925));
                ticks.line_to(at(a, if i % 6 == 0 { 0.99 } else { 0.95 }));
            }
            paint(ticks, 0xb2d7e2a1, win);
            let mut marks = PathBuilder::stroke(px(2.));
            for i in 0..4 {
                let a = i as f32 * FRAC_PI_2;
                marks.move_to(at(a - 0.12, 1.));
                for j in 1..=10 {
                    marks.line_to(at(a - 0.12 + 0.024 * j as f32, 1.))
                }
            }
            paint(marks, 0x9de4d4c0, win);
            let count = groups.len().div_ceil(6).max(1);
            let mut bands = std::collections::BTreeMap::new();
            for (i, (color, rate)) in groups.iter().enumerate() {
                let angle = TAU * (i % count) as f32 / count as f32;
                let r = 0.575 + 0.047 * (i / count) as f32;
                let intensity = if *rate > 0. {
                    165 + (*rate * 90.) as u32
                } else {
                    100
                };
                let key = (*color << 8) | (intensity / 12 * 12);
                let line = bands
                    .entry(key)
                    .or_insert_with(|| PathBuilder::stroke(px((radius * 0.032).max(1.))));
                line.move_to(at(angle + 0.006, r));
                line.line_to(at(angle + TAU / count as f32 - 0.006, r));
                if *rate > 0. {
                    let ray = bands
                        .entry((*color << 8) | 0xda)
                        .or_insert_with(|| PathBuilder::stroke(px(1.2)));
                    ray.move_to(at(angle, 0.865));
                    ray.line_to(at(angle, 0.865 + 0.12 * rate));
                }
            }
            for (c, band) in bands {
                paint(band, c, win)
            }
        },
    )
    .absolute()
    .size_full()
}
impl Launcher {
    pub(crate) fn orbit(&self) -> Div {
        let m = &self.monitor.data.state;
        let map = &m["experts_map"];
        let active = self.monitor.data.metrics.experts.distribution().active;
        let (caption, number, sub) = if array(&map["tier"]).is_empty() {
            let ctx = self
                .session
                .profile
                .as_ref()
                .and_then(|p| p.models.get(self.session.selected))
                .map(|p| context(&p.context))
                .unwrap_or("—".into());
            ("CONTEXT", ctx, t("配置上限").to_string())
        } else if map["kind"] == "weights" {
            ("WEIGHTS", num(&map["total"]), t("权重单元").into())
        } else {
            (
                "ACTIVE",
                active.to_string(),
                ui_format!("groups", array(&map["tier"]).len()),
            )
        };
        v_flex()
            .size_full()
            .relative()
            .justify_center()
            .items_center()
            .child(dial(map))
            .child(label(caption, DIM, CAPTION))
            .child(label(number, FG, 34.).font_weight(FontWeight::BOLD))
            .child(label(sub, MINT, CAPTION))
    }
}
