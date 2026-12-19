use crate::ui::prelude::*;
pub(crate) fn spark(values: &Value, tint: u32) -> impl IntoElement {
    chart(values, tint, 60, 44.)
}
pub(crate) fn chart(values: &Value, tint: u32, span: usize, height_px: f32) -> impl IntoElement {
    let series = array(values)
        .iter()
        .rev()
        .take(span)
        .map(|v| v.as_f64().map(|x| x as f32))
        .collect::<Vec<_>>();
    render_chart(series, tint, span, height_px)
}
pub(crate) fn rate_chart(
    values: &[Option<f64>],
    tint: u32,
    span: usize,
    height_px: f32,
) -> impl IntoElement {
    let series = values
        .iter()
        .rev()
        .take(span)
        .map(|n| n.map(|x| x as f32))
        .collect();
    render_chart(series, tint, span, height_px)
}
fn render_chart(
    mut series: Vec<Option<f32>>,
    tint: u32,
    span: usize,
    height_px: f32,
) -> impl IntoElement {
    series.reverse();
    canvas(
        |_, _, _| {},
        move |bounds, _, window, _| {
            let width = bounds.size.width;
            let height = bounds.size.height - px(4.);
            let max = series.iter().flatten().copied().fold(1f32, f32::max);
            let dx = width / (span - 1) as f32;
            let baseline = bounds.origin.y + height + px(2.);
            let mut prev = None;
            let mut stroke = PathBuilder::stroke(px(2.));
            let mut fill = PathBuilder::fill();
            let mut start = None;
            let mut segments = 0;
            for i in 0..=series.len() {
                let x = bounds.origin.x + dx * (span - series.len() + i) as f32;
                if let Some(Some(y)) = series.get(i) {
                    let p = point(x, baseline - height * (*y / max));
                    if let Some(old) = prev {
                        let mid = x - dx * 0.5;
                        for path in [&mut stroke, &mut fill] {
                            path.cubic_bezier_to(p, point(mid, old), point(mid, p.y));
                        }
                        segments += 1;
                    } else {
                        start = Some(x);
                        stroke.move_to(p);
                        fill.move_to(point(x, baseline));
                        fill.line_to(p);
                    }
                    prev = Some(p.y);
                } else if let Some(left) = start.take() {
                    fill.line_to(point(x - dx, baseline));
                    fill.line_to(point(left, baseline));
                    fill.close();
                    prev = None;
                }
            }
            if segments > 0 {
                if let Ok(p) = fill.build() {
                    window.paint_path(
                        p,
                        linear_gradient(
                            180.,
                            linear_color_stop(rgba((tint << 8) | 0x60), 0.),
                            linear_color_stop(rgba((tint << 8) | 0x05), 1.),
                        ),
                    );
                }
                if let Ok(p) = stroke.build() {
                    window.paint_path(p, rgb(tint));
                }
            }
        },
    )
    .w_full()
    .h(px(height_px))
    .flex_shrink_0()
}
