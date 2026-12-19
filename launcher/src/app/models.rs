use super::Launcher;
use gpui_kit::{Context, PathPromptOptions};
use std::{path::PathBuf, sync::Arc};
use stralith_launcher::{
    api::{Evaluation, Health, endpoints::Endpoint},
    core::catalog::{self, Pack},
    i18n::t,
};

#[derive(Default)]
pub(crate) struct Library {
    pub folder: Option<PathBuf>,
    pub packs: Vec<Pack>,
    pub scanning: bool,
    pub switching: Option<(String, Arc<Evaluation>)>,
    pub warning: Option<String>,
    generation: u64,
}
impl Library {
    pub fn cancel(&mut self) {
        if let Some((_, job)) = self.switching.take() {
            job.cancel()
        }
    }
}

impl Launcher {
    pub(crate) fn choose_folder(&mut self, cx: &mut Context<Self>) {
        let picker = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some(t("选择模型目录").into()),
        });
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = picker.await
                && let Some(folder) = paths.into_iter().next()
            {
                let _ = this.update(cx, |v, cx| v.set_folder(Some(folder), cx));
            }
        })
        .detach();
    }
    pub(crate) fn set_folder(&mut self, folder: Option<PathBuf>, cx: &mut Context<Self>) {
        if self.session.service.is_some() || self.bench.running {
            return;
        }
        match catalog::remember_folder(folder.as_deref()) {
            Ok(()) => self.reload(cx),
            Err(e) => self.fail(e.to_string()),
        }
        cx.notify();
    }
    pub(super) fn scan_models(&mut self, old: Option<String>, cx: &mut Context<Self>) {
        self.library.generation += 1;
        self.library.warning = None;
        self.library.scanning = false;
        self.library.packs.clear();
        self.library.folder = None;
        let Some(p) = &self.session.profile else {
            return;
        };
        let configured = catalog::preferred_folder();
        let default = p.path == stralith_launcher::config::home().join("stralith/qwen4.json");
        let Some(folder) = configured
            .or_else(|| default.then(|| p.models[0].path.parent().unwrap_or(p.root()).to_owned()))
        else {
            return;
        };
        self.library.folder = Some(folder.clone());
        let (drafter, vision) = p.scan_settings();
        self.library.scanning = true;
        let generation = self.library.generation;
        cx.spawn(async move |this, cx| {
            let result = cx
                .background_executor()
                .spawn(async move { catalog::scan(&folder, &drafter, vision) })
                .await;
            let _ = this.update(cx, |v, cx| {
                if generation != v.library.generation {
                    return;
                }
                v.library.scanning = false;
                if let Some(p) = &mut v.session.profile {
                    match result {
                        Ok(packs) => {
                            p.add_packs(&packs);
                            if packs.is_empty() {
                                v.library.warning = Some(t("目录中没有兼容的模型").into());
                            }
                            v.library.packs = packs;
                            if let Some(i) = p
                                .models
                                .iter()
                                .position(|m| m.bytes.is_some() && Some(&m.name) == old.as_ref())
                                .or_else(|| p.models.iter().position(|m| m.bytes.is_some()))
                            {
                                v.session.selected = i;
                            }
                        }
                        Err(e) => v.library.warning = Some(format!("{} · {e}", t("扫描失败"))),
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }
    pub(crate) fn model_list(&self) -> Option<&Vec<serde_json::Value>> {
        self.monitor.data.get(Endpoint::Models.path())["data"].as_array()
    }
    pub(crate) fn select_model(&mut self, index: usize, cx: &mut Context<Self>) {
        if self.library.switching.is_some()
            || self.bench.running
            || self.library.scanning
            || self.editor.is_some()
        {
            return;
        }
        let Some(p) = &self.session.profile else {
            return;
        };
        let Some(m) = p.models.get(index).filter(|m| m.bytes.is_some()) else {
            return;
        };
        self.session.error = None;
        if self.session.service.is_none() {
            if self.session.status == Health::Offline {
                self.session.selected = index;
            }
            cx.notify();
            return;
        }
        let (model, port, key, revision) =
            (m.name.clone(), p.port, p.key.clone(), self.session.revision);
        let job = Arc::new(Evaluation::default());
        self.library.switching = Some((model.clone(), job.clone()));
        cx.notify();
        cx.spawn(async move |this, cx| {
            let result = cx
                .background_executor()
                .spawn(async move { job.load(port, key.as_deref(), &model) })
                .await;
            let _ = this.update(cx, |v, cx| {
                if revision != v.session.revision {
                    return;
                }
                v.library.switching = None;
                match result {
                    Ok(()) => {
                        v.session.selected = index;
                        v.nav.clear_selection();
                    }
                    Err(e) => v.fail(e.to_string()),
                }
                cx.notify();
            });
        })
        .detach();
    }
}
