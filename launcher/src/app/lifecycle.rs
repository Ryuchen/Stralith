use super::{Launcher, Page};
use gpui_kit::{Context, PathPromptOptions};
use stralith_launcher::{
    Health, Service,
    config::{self, Profile},
    i18n::t,
};
impl Launcher {
    pub(crate) fn note(&mut self, s: String) {
        if self.session.events.len() >= 24 {
            self.session.events.remove(0);
        }
        self.session.events.push(s);
    }
    pub(crate) fn fail(&mut self, s: String) {
        self.session.error = Some(s.clone());
        self.note(s)
    }
    pub(crate) fn reload(&mut self, cx: &mut Context<Self>) {
        self.bench.cancel();
        if self.session.service.is_some() {
            return;
        }
        let old = self
            .session
            .profile
            .as_ref()
            .and_then(|p| p.models.get(self.session.selected))
            .map(|m| m.name.clone());
        self.reset_snapshot();
        self.session.events.clear();
        self.session.lines.clear();
        self.session.log = None;
        self.session.error = None;
        self.session.status = Health::Offline;
        self.session.profile = None;
        match Profile::read(&self.session.path) {
            Ok(p) => {
                self.session.path = p.path.clone();
                self.session.selected = p
                    .models
                    .iter()
                    .position(|m| Some(&m.name) == old.as_ref())
                    .unwrap_or(0);
                let found = p.models.iter().filter(|m| m.bytes.is_some()).count();
                self.note(ui_format!(
                    "loaded_found_model_files",
                    p.path.file_name().unwrap().to_string_lossy(),
                    found,
                    p.models.len()
                ));
                let engine = config::engine();
                if engine.is_file() {
                    self.note(ui_format!("engine", engine.display()));
                } else {
                    self.fail(t("找不到 Stralith 引擎，请先运行 stralith/compile.ps1。").into())
                }
                self.note(format!("Python   {}", config::python().display()));
                if self.session.profile.is_none() && self.session.revision == 1 {
                    self.session.lan = p.lan;
                }
                self.session.profile = Some(p);
            }
            Err(e) => self.fail(format!("{e:#}")),
        }
        self.scan_models(old, cx);
    }
    pub(crate) fn choose(&mut self, cx: &mut Context<Self>) {
        let picker = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some(t("选择 Stralith JSON 配置").into()),
        });
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(files))) = picker.await
                && let Some(file) = files.into_iter().next()
            {
                let _ = this.update(cx, |v, cx| {
                    if v.session.service.is_none() {
                        v.session.path = file;
                        v.session.lan = false;
                        v.reload(cx);
                        cx.notify()
                    }
                });
            }
        })
        .detach();
    }
    pub(crate) fn control(&mut self, cx: &mut Context<Self>) {
        if self.library.scanning {
            return;
        }
        self.bench.cancel();
        self.session.error = None;
        self.reset_snapshot();
        if let Some(service) = self.session.service.as_mut() {
            match service.stop() {
                Ok(()) => {
                    self.session.service = None;
                    self.session.status = Health::Offline;
                    self.note(t("服务已停止").into())
                }
                Err(e) => self.fail(format!("{e:#}")),
            }
        } else if let Some(p) = &self.session.profile {
            match Service::start(p, self.session.selected, self.session.lan) {
                Ok(service) => {
                    self.session.log = Some(service.log.clone());
                    self.session.lines.clear();
                    self.session.events.clear();
                    self.session.service = Some(service);
                    if self.nav.page != Page::Bench {
                        self.nav.page = Page::Overview;
                    }
                    self.session.status = Health::Loading(String::new());
                }
                Err(e) => self.fail(format!("{e:#}")),
            }
        }
        cx.notify()
    }
}
