use super::Suite;
impl Suite {
    pub fn extract(self, reply: &str) -> Option<String> {
        let s = reply.rsplit("</think>").next()?.trim();
        if self == Self::Gsm {
            return integer(s.rsplit("####").next()?);
        }
        let s = s
            .trim_matches(|c: char| {
                matches!(c, '*' | '(' | ')' | '.' | '。' | '（' | '）') || c.is_whitespace()
            })
            .to_ascii_uppercase();
        (s.len() == 1 && "ABCDE".contains(&s)).then_some(s)
    }
}
pub(super) fn integer(s: &str) -> Option<String> {
    let s = s.trim();
    if s.contains(',') {
        let mut parts = s.trim_start_matches(['+', '-']).split(',');
        let first = parts.next()?;
        if !(1..=3).contains(&first.len())
            || !parts.all(|p| p.len() == 3 && p.bytes().all(|x| x.is_ascii_digit()))
        {
            return None;
        }
    }
    s.replace(',', "")
        .parse::<i64>()
        .ok()
        .map(|n| n.to_string())
}
