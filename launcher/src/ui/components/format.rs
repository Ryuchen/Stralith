use serde_json::Value;
use stralith_launcher::i18n::t;
pub(crate) fn context(s: &str) -> String {
    match s.parse::<u64>() {
        Ok(n) if n >= 1024 && n % 1024 == 0 => format!("{}K", n / 1024),
        _ => s.into(),
    }
}
pub(crate) fn gb(n: Option<u64>) -> String {
    n.map(|n| format!("{:.1} GiB", n as f64 / 1073741824.))
        .unwrap_or_else(|| t("文件缺失").into())
}

pub(crate) fn array(v: &Value) -> &[Value] {
    v.as_array().map_or(&[], Vec::as_slice)
}
pub(crate) fn string(v: &Value) -> String {
    match v {
        Value::Null => "—".into(),
        Value::String(s) => s.clone(),
        Value::Bool(true) => t("是").into(),
        Value::Bool(false) => t("否").into(),
        Value::Array(a) => format!("{} {}", a.len(), t("项")),
        Value::Object(o) => format!("{} {}", o.len(), t("项")),
        _ => v.to_string(),
    }
}
pub(crate) fn num(v: &Value) -> String {
    let Some(n) = v.as_u64() else {
        return string(v);
    };
    let mut s = n.to_string();
    let len = s.len();
    for i in (1..len).rev().filter(|i| (len - i) % 3 == 0) {
        s.insert(i, ',')
    }
    s
}
pub(crate) fn unit(v: &Value, dp: usize, u: &str) -> String {
    v.as_f64()
        .map(|n| format!("{n:.dp$}{u}"))
        .unwrap_or_else(|| "—".into())
}
pub(crate) fn ratio(a: &Value, b: &Value) -> Option<f64> {
    Some(a.as_f64()? / b.as_f64().filter(|&n| n > 0.)?)
}
pub(crate) fn pct(a: &Value, b: &Value) -> String {
    ratio(a, b).map_or("—".into(), |f| format!("{:.0}%", 100. * f))
}
pub(crate) fn phase(s: &Value) -> String {
    match s["state"].as_str() {
        Some("idle") => t("空闲").into(),
        Some("prefill") => t("预填充").into(),
        Some("decode") => t("解码").into(),
        _ => string(&s["state"]),
    }
}

#[cfg(test)]
mod tests {
    use super::{num, pct};
    #[test]
    fn formats_capacity_and_missing_percentages() {
        assert_eq!(pct(&0.into(), &0.into()), "—");
        assert_eq!(num(&1234567.into()), "1,234,567");
    }
}
