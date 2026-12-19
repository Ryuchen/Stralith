use super::{evaluation::Bench, navigation::Navigation};
use crate::ui::pages::editor::Editor;
use gpui_kit::{Context, Window};
use std::{path::PathBuf, time::Instant};
use stralith_launcher::{
    Health, Service,
    api::Snapshot,
    config::{self, Profile},
    telemetry::hardware::Machine,
};
pub(crate) struct Launcher {
    pub(crate) nav: Navigation,
    pub(crate) library: super::models::Library,
    pub(crate) session: Session,
    pub(crate) monitor: Monitor,
    pub(crate) bench: Bench,
    pub(crate) editor: Option<Editor>,
    pub(crate) copied: Option<Instant>,
}
pub(crate) struct Session {
    pub(crate) path: PathBuf,
    pub(crate) profile: Option<Profile>,
    pub(crate) selected: usize,
    pub(crate) lan: bool,
    pub(crate) service: Option<Service>,
    pub(crate) status: Health,
    pub(crate) error: Option<String>,
    pub(crate) events: Vec<String>,
    pub(crate) lines: Vec<String>,
    pub(crate) log: Option<PathBuf>,
    pub(crate) revision: u64,
}
pub(crate) struct Monitor {
    pub(crate) span: usize,
    pub(crate) machine: Machine,
    pub(crate) data: Snapshot,
}
impl Launcher {
    pub(super) fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let mut view = Self {
            library: Default::default(),
            nav: Navigation::new(window, cx),
            session: Session {
                path: config::default_config(),
                profile: None,
                selected: 0,
                lan: false,
                service: None,
                status: Health::Offline,
                error: None,
                events: vec![],
                lines: vec![],
                log: None,
                revision: 0,
            },
            monitor: Monitor {
                span: 60,
                machine: Machine::default(),
                data: Snapshot::default(),
            },
            bench: Bench::default(),
            editor: None,
            copied: None,
        };
        view.reload(cx);
        Self::subscribe(cx);
        view
    }
    pub(super) fn reset_snapshot(&mut self) {
        self.library.cancel();
        self.session.revision += 1;
        self.monitor.data = Snapshot::default();
        self.nav.clear_selection();
    }
}
