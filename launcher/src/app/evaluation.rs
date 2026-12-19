use super::{Launcher, Page};
use gpui_kit::Context;
use std::sync::Arc;
use stralith_launcher::{
    Health,
    api::Evaluation,
    benchmark::{Question, Report, Runner, Suite},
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
    pub(crate) result: Option<Report>,
    pub(crate) page: usize,
    pub(crate) detail: Option<usize>,
    pub(crate) copied: bool,
}

impl Bench {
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
    pub(crate) fn run_bench(&mut self, cx: &mut Context<Self>) {
        let (Health::Ready(model), Some(profile)) = (&self.session.status, &self.session.profile)
        else {
            return;
        };
        let b = &mut self.bench;
        if b.running {
            return;
        }
        let (port, key, model) = (profile.port, profile.key.clone(), model.clone());
        let suite = b.suite;
        let goal = SIZES[b.size].min(suite.info().2);
        b.job = Arc::default();
        b.running = true;
        b.error = None;
        b.detail = None;
        b.page = 0;
        b.copied = false;
        b.result = Some(Report::new(suite, model.clone(), goal));
        let runner = Runner {
            suite,
            port,
            key,
            model,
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
                        .spawn(async move {
                            let next = run.next();
                            (next, run)
                        })
                        .await;
                    run = progress;
                    let answer = match next {
                        Some(Ok(answer)) => answer,
                        Some(Err(e)) => break Some(e.to_string()),
                        None => break None,
                    };
                    if this
                        .update(cx, |v, cx| {
                            if let Some(report) = &mut v.bench.result {
                                report.push(answer);
                            }
                            if v.nav.page == Page::Bench {
                                cx.notify();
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
