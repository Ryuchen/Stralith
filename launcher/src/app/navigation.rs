use super::Launcher;
use gpui_kit::AppContext;
use gpui_kit::{Context, Entity, Window, component::input::InputState};
use stralith_launcher::{
    api::endpoints::{Endpoint, LOGS, MONITOR, request_detail},
    i18n::t,
};
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum Page {
    #[default]
    Overview,
    Hardware,
    Slots,
    Stats,
    Requests,
    Logs,
    Api,
    Config,
    Bench,
}

pub(crate) struct Navigation {
    pub(crate) compact: bool,
    pub(crate) hovered: Option<Page>,
    pub(crate) page: Page,
    pub(crate) group: Option<usize>,
    pub(crate) matrix: bool,
    pub(crate) slot: usize,
    pub(crate) request: Option<String>,
    pub(crate) section: usize,
    pub(crate) offset: usize,
    pub(crate) endpoint: Endpoint,
    pub(crate) query: Entity<InputState>,
    pub(crate) search: String,
    pub(crate) article: Option<String>,
    pub(crate) local_log: bool,
}
impl Navigation {
    pub(super) fn new(window: &mut Window, cx: &mut Context<Launcher>) -> Self {
        Self {
            compact: false,
            hovered: None,
            page: Page::Overview,
            group: None,
            matrix: true,
            slot: 0,
            request: None,
            section: 0,
            offset: 0,
            endpoint: Endpoint::Stream,
            query: cx.new(|cx| {
                InputState::new(window, cx)
                    .placeholder(t("搜索服务文档"))
                    .default_value("stralith")
            }),
            search: "stralith".into(),
            article: None,
            local_log: false,
        }
    }
    pub(super) fn clear_selection(&mut self) {
        self.request = None;
        self.group = None;
        self.slot = 0;
    }
}
impl Launcher {
    pub(crate) fn api_paths(&self) -> Vec<String> {
        self.nav
            .endpoint
            .paths(self.nav.article.as_deref(), &self.nav.search)
    }
    pub(crate) fn paths(&self) -> Vec<String> {
        match self.nav.page {
            Page::Requests => {
                let mut paths = vec![MONITOR.to_owned()];
                if let Some(id) = &self.nav.request {
                    paths.push(request_detail(id))
                }
                paths
            }
            Page::Logs if !self.nav.local_log => vec![LOGS.into()],
            Page::Api => self.api_paths(),
            Page::Config | Page::Bench => vec![Endpoint::Models.path().into()],
            _ => Vec::new(),
        }
    }

    pub(crate) fn go(&mut self, page: Page, cx: &mut Context<Self>) {
        self.nav.page = page;
        if page == Page::Bench && self.bench.preview.is_none() && !self.bench.running {
            self.preview(cx)
        }
        self.nav.request = None;
        self.nav.section = 0;
        self.nav.offset = 0;
        self.monitor.data.extra.clear();
        cx.notify()
    }
}
