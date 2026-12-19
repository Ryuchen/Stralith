#![windows_subsystem = "windows"]
extern crate gpui_kit as gpui;
use stralith_launcher::i18n;
include!(concat!(env!("OUT_DIR"), "/messages.rs"));
macro_rules! glyph {
    ($n:literal) => {
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/icons/",
            $n,
            ".svg"
        ))
    };
}

mod app;
mod ui;

fn main() {
    app::run();
}
