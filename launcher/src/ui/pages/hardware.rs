use crate::ui::prelude::*;
fn capacity(name: &'static str, a: &Value, b: &Value, color: u32) -> Div {
    let gib = |v: &Value| {
        v.as_f64()
            .map_or("—".into(), |n| format!("{:.1}", n / 1073741824.))
    };
    h_flex()
        .gap(space::GROUP)
        .child(label(name, DIM, TABLE_TEXT).w(px(55.)))
        .child(meter(a, b, color))
        .child(label(
            format!("{} / {} GiB", gib(a), gib(b)),
            FG,
            TABLE_TEXT,
        ))
}
impl Launcher {
    pub(crate) fn hardware(&self) -> Div {
        let online = !self.monitor.data.state["hardware"].is_null();
        let m = if online {
            &self.monitor.data.state
        } else {
            &self.monitor.machine.details
        };
        let hw = &m["hardware"];
        let st = &m["hardware_static"];
        let cpu = self.monitor.machine.details["hardware_static"]["cpu_name"]
            .as_str()
            .or_else(|| st["cpu_name"].as_str())
            .unwrap_or("CPU")
            .split(',')
            .next()
            .unwrap_or_default();
        let mut card = panel()
            .gap(space::INLINE)
            .child(
                h_flex()
                    .gap(space::INLINE)
                    .child(symbol(glyph!("desktop_tower"), BLUE, 20.))
                    .child(
                        label(cpu.to_string(), FG, BODY)
                            .font_weight(FontWeight::SEMIBOLD)
                            .flex_1()
                            .truncate(),
                    )
                    .child(label(
                        format!("CPU  {}", unit(&hw["cpu"], 1, "%")),
                        BLUE,
                        14.,
                    )),
            )
            .child(capacity("RAM", &hw["ram_used"], &hw["ram_total"], BLUE));
        {
            card = card
                .child(
                    h_flex()
                        .gap(space::INLINE)
                        .child(pair(t("物理核心"), num(&st["cores"])))
                        .child(pair(t("线程"), num(&st["threads"])))
                        .child(pair(t("驱动"), string(&st["driver"])))
                        .when(online, |row| row.child(pair("CUDA", string(&st["cuda"]))))
                        .when(online, |row| {
                            row.child(pair(t("磁盘读取"), unit(&hw["disk_read_mb"], 1, " MB/s")))
                        }),
                )
                .when(online, |e| e.child(spark(&hw["disk_hist"], BLUE)));
        }
        for (index, gpu) in array(&hw["gpus"]).iter().enumerate() {
            let idx = &gpu["index"];
            let find = |v: &'static str| {
                array(&m[v]["gpus"])
                    .iter()
                    .find(|g| g["index"] == *idx)
                    .unwrap_or(&Value::Null)
            };
            let s = find("hardware_static");
            let hist = find("history");
            let name = s["name"]
                .as_str()
                .unwrap_or("GPU")
                .trim_start_matches("NVIDIA ")
                .trim_start_matches("GeForce ");
            card = card
                .child(rule())
                .child(
                    h_flex()
                        .gap(space::INLINE)
                        .child(symbol(glyph!("developer_board"), MINT, 20.))
                        .child(
                            label(format!("GPU {}    {name}", string(idx)), FG, BODY)
                                .font_weight(FontWeight::SEMIBOLD)
                                .flex_1()
                                .truncate(),
                        )
                        .child(label(
                            format!(
                                "{}     {}     {}",
                                unit(&gpu["util"], 0, "%"),
                                unit(&gpu["power"], 1, " W"),
                                unit(&gpu["temp"], 0, " °C")
                            ),
                            MINT,
                            14.,
                        )),
                )
                .child(
                    capacity(t("显存"), &gpu["mem_used"], &gpu["mem_total"], MINT)
                        .id(("gpu-capacity", index)),
                );
            {
                let mut charts = h_flex().gap(space::CARD);
                for (k, name, c, u) in [
                    ("util", t("负载"), MINT, "%"),
                    ("power", t("功耗"), BLUE, " W"),
                    ("temp", t("温度"), AMBER, " °C"),
                ] {
                    charts = charts.child(
                        v_flex()
                            .flex_1()
                            .gap(space::INLINE)
                            .child(label(format!("{name}   {}", unit(&gpu[k], 1, u)), c, 13.))
                            .child(spark(&hist[k], c)),
                    );
                }
                card = card
                    .when(online, |e| e.child(charts))
                    .child(
                        h_flex()
                            .gap(space::INLINE)
                            .child(pair("PCI Bus", string(&s["bus"])))
                            .child(pair(
                                "PCIe",
                                format!(
                                    "Gen {} × {}",
                                    unit(&gpu["pcie_gen"], 0, ""),
                                    unit(&gpu["pcie_width"], 0, "")
                                ),
                            ))
                            .when(!gpu["h2d_gbps"].is_null(), |row| {
                                row.child(pair("H2D", unit(&gpu["h2d_gbps"], 2, " GB/s")))
                            }),
                    )
                    .child(
                        h_flex()
                            .gap(space::INLINE)
                            .child(pair(t("核心时钟"), unit(&gpu["sm_clock"], 0, " MHz")))
                            .child(pair(t("显存时钟"), unit(&gpu["mem_clock"], 0, " MHz")))
                            .child(pair(t("功率上限"), unit(&gpu["power_limit"], 0, " W")))
                            .when(online, |row| {
                                row.child(pair(
                                    t("PCIe 接收"),
                                    unit(&gpu["pcie_rx_mb"], 1, " MB/s"),
                                ))
                            })
                            .when(online, |row| {
                                row.child(pair(
                                    t("PCIe 发送"),
                                    unit(&gpu["pcie_tx_mb"], 1, " MB/s"),
                                ))
                            }),
                    )
                    .when(online, |e| {
                        e.child(
                            h_flex()
                                .gap(space::INLINE)
                                .child(pair(t("专家显存"), memory(&gpu["vram_parts"]["experts"])))
                                .child(pair(t("KV 显存"), memory(&gpu["vram_parts"]["kv"])))
                                .child(pair(t("其他显存"), memory(&gpu["vram_parts"]["other"])))
                                .child(pair(t("峰值显存"), memory(&gpu["mem_used_peak"])))
                                .child(pair(t("常驻专家"), num(&gpu["expert_slots"]))),
                        )
                    });
            }
        }
        if !online {
            card = card.child(label(t("本机硬件 · 未连接推理服务"), DIM, TABLE_TEXT));
        }
        if hw.is_null() {
            card = card.child(label(t("等待服务连接"), DIM, TABLE_TEXT))
        }
        card
    }
}
fn memory(v: &Value) -> String {
    v.as_u64().map(|n| gb(Some(n))).unwrap_or("—".into())
}
