use super::{Launcher, Page};
use gpui_kit::Context;
use std::sync::Arc;
use stralith_launcher::{
    Health,
    api::{Effort, Evaluation},
    benchmark::{Question, Report, Runner, Step, Suite},
};
pub(crate) const SIZES: [usize; 4] = [5, 25, 100, usize::MAX];

#[derive(Default)]
pub(crate) struct Bench {
    pub(crate) suite: Suite,
    pub(crate) size: usize,
    pub running: bool,
    pub(crate) job: Arc<Evaluation>,
    pub(crate) preview: Option<Question>,
    pub(crate) error: Option<String>,
    pub(crate) reports: Vec<Report>,
    pub(crate) selection: Option<Vec<String>>,
    pub(crate) effort: Effort,
    pub(crate) active: usize,
    pub(crate) loaded: bool,
    pub(crate) view: usize,
    pub(crate) page: usize,
    pub(crate) detail: Option<usize>,
    pub(crate) copied: bool,
    pub(crate) copied_all: bool,
}

impl Bench {
    pub fn focus(&mut self, index: usize) {
        self.view = index;
        self.detail = None;
        self.page = 0;
        self.copied = false;
    }
    pub fn status(&self, index: usize) -> &'static str {
        use stralith_launcher::i18n::t;
        let r = &self.reports[index];
        if r.error.is_some() {
            t("已中断")
        } else if r.answers.len() == r.goal {
            t("已完成")
        } else if self.job.cancelled() {
            t("已取消")
        } else if !self.running {
            t("已中断")
        } else if self.active != index {
            t("等待")
        } else if !self.loaded {
            t("正在切换")
        } else {
            t("评测中")
        }
    }
    pub fn cancel(&self) {
        if self.running {
            self.job.cancel()
        }
    }
}

impl Launcher {
    pub(crate) fn preview(&mut self, cx: &mut Context<Self>) {
        let suite = self.bench.suite;
        self.bench.preview = None;
        self.bench.error = None;
        cx.spawn(async move |this, cx| {
            let data = cx
                .background_executor()
                .spawn(async move { suite.load(1) })
                .await;
            let _ = this.update(cx, |v, cx| {
                if v.bench.suite == suite && !v.bench.running {
                    match data {
                        Ok(mut questions) => v.bench.preview = questions.pop(),
                        Err(e) => v.bench.error = Some(e.to_string()),
                    }
                    cx.notify()
                }
            });
        })
        .detach();
    }

    pub(crate) fn candidates(&self) -> Vec<String> {
        if let Some(rows) = self.model_list() {
            return rows
                .iter()
                .filter(|r| !matches!(r["status"]["value"].as_str(), Some("failed" | "starting")))
                .filter_map(|r| r["id"].as_str().map(str::to_owned))
                .collect();
        }
        if let Health::Ready(name) = &self.session.status {
            return vec![name.clone()];
        }
        self.session
            .profile
            .as_ref()
            .map(|p| {
                p.models
                    .iter()
                    .filter(|m| m.bytes.is_some())
                    .map(|m| m.name.clone())
                    .collect()
            })
            .unwrap_or_default()
    }
    pub(crate) fn selected_models(&self) -> Vec<String> {
        if let Some(names) = &self.bench.selection {
            return names.clone();
        }
        if let Health::Ready(name) = &self.session.status {
            return vec![name.clone()];
        }
        self.session
            .profile
            .as_ref()
            .and_then(|p| p.models.get(self.session.selected))
            .map(|m| vec![m.name.clone()])
            .unwrap_or_default()
    }
    pub(crate) fn allows_effort(&self, effort: Effort, names: &[String]) -> bool {
        match self.model_list() {
            Some(rows) => effort.supported(names, rows),
            None => matches!(
                effort,
                Effort::Off | Effort::Low | Effort::High | Effort::Max
            ),
        }
    }
    pub(crate) fn can_run(&self, names: &[String]) -> bool {
        let options = self.candidates();
        !names.is_empty()
            && names.iter().all(|name| options.contains(name))
            && self.session.profile.is_some()
            && matches!(self.session.status, Health::Ready(_) | Health::Idle(_))
            && self.model_list().is_some()
            && self.library.switching.is_none()
            && !self.library.scanning
            && self.allows_effort(self.bench.effort, names)
    }
    pub(crate) fn run_bench(&mut self, cx: &mut Context<Self>) {
        let models = self.selected_models();
        if self.bench.running || !self.can_run(&models) {
            return;
        }
        let Some(profile) = &self.session.profile else {
            return;
        };
        let b = &mut self.bench;
        let suite = b.suite;
        let goal = SIZES[b.size].min(suite.info().2);
        b.job = Arc::default();
        b.running = true;
        b.error = None;
        b.focus(0);
        b.copied_all = false;
        b.active = 0;
        b.loaded = false;
        b.selection = Some(models.clone());
        b.reports = models
            .iter()
            .map(|m| Report::new(suite, m.clone(), goal, b.effort))
            .collect();
        let runner = Runner {
            suite,
            models,
            effort: b.effort,
            port: profile.port,
            key: profile.key.clone(),
            job: b.job.clone(),
        };
        cx.notify();
        cx.spawn(async move |this, cx| {
            let run = cx
                .background_executor()
                .spawn(async move { runner.start(goal) })
                .await;
            let error = match run {
                Err(e) => Some(e.to_string()),
                Ok(mut run) => loop {
                    let (next, progress) = cx
                        .background_executor()
                        .spawn(async move { (run.next(), run) })
                        .await;
                    run = progress;
                    let Some((index, event)) = next else {
                        break None;
                    };
                    if this
                        .update(cx, |v, cx| {
                            let b = &mut v.bench;
                            if b.job.cancelled() {
                                return;
                            }
                            let r = &mut b.reports[index];
                            match event {
                                Step::Loaded => b.loaded = true,
                                Step::Answer(a) => r.push(a),
                                Step::Failed(e) => r.error = Some(e),
                            }
                            if r.answers.len() == r.goal || r.error.is_some() {
                                b.active = index + 1;
                                b.loaded = false;
                                if b.view == index
                                    && b.detail.is_none()
                                    && b.active < b.reports.len()
                                {
                                    b.focus(b.active);
                                }
                            }
                            if v.nav.page == Page::Bench {
                                cx.notify()
                            }
                        })
                        .is_err()
                    {
                        return;
                    }
                },
            };
            let _ = this.update(cx, |v, cx| {
                v.bench.running = false;
                v.bench.error = error;
                cx.notify()
            });
        })
        .detach();
    }
}
