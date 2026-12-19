use std::{
    fs,
    sync::atomic::{AtomicBool, Ordering},
};
static EN: AtomicBool = AtomicBool::new(false);
pub fn english() -> bool {
    EN.load(Ordering::Relaxed)
}
pub fn load() {
    if let Some(dir) = crate::config::state_dir() {
        EN.store(
            fs::read_to_string(dir.join("language")).is_ok_and(|s| s.trim() == "en"),
            Ordering::Relaxed,
        );
    }
}
pub fn toggle() {
    let en = !english();
    EN.store(en, Ordering::Relaxed);
    if let Some(dir) = crate::config::state_dir() {
        let _ = fs::create_dir_all(&dir);
        let _ = fs::write(dir.join("language"), if en { "en" } else { "zh" });
    }
}
include!(concat!(env!("OUT_DIR"), "/translations.rs"));

pub fn validation(message: &str) -> String {
    if !english() {
        return message.to_owned();
    }
    let mut s = message.to_owned();
    for &(cn, en) in VALIDATION {
        s = s.replace(cn, en);
    }
    s
}
#[cfg(test)]
mod tests {
    use super::{EN, Ordering, t};
    use crate::parameters::{FIELDS, GROUPS};
    #[test]
    fn both_languages_cover_editor() {
        EN.store(true, Ordering::Relaxed);
        for text in GROUPS.into_iter().chain(
            FIELDS
                .iter()
                .flat_map(|g| g.iter())
                .flat_map(|f| [f.title, f.hint]),
        ) {
            assert!(t(text).is_ascii(), "Missing translation: {text}");
        }
        assert_eq!(t("启动服务"), "Start server");
        EN.store(false, Ordering::Relaxed);
        assert_eq!(t("启动服务"), "启动服务");
    }
}
