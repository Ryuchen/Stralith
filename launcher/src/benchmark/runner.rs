use super::{Answer, Question, Suite};
use crate::api::Evaluation;
use std::{path::PathBuf, sync::Arc, time::Instant};

pub struct Runner {
    pub suite: Suite,
    pub model: String,
    pub port: u16,
    pub key: Option<PathBuf>,
    pub job: Arc<Evaluation>,
}
impl Runner {
    pub fn start(self, goal: usize) -> anyhow::Result<Run> {
        let questions = self.suite.load(goal)?.into_iter();
        Ok(Run {
            runner: self,
            questions,
            finished: false,
        })
    }

    fn evaluate(&self, q: Question) -> anyhow::Result<Answer> {
        let now = Instant::now();
        let cap = if self.suite == Suite::Gsm { 768 } else { 32 };
        let reply = self
            .job
            .answer(self.port, self.key.as_deref(), &self.model, &q.prompt, cap)?;
        Ok(Answer {
            parsed: self.suite.extract(&reply),
            reply,
            q,
            seconds: now.elapsed().as_secs_f32(),
        })
    }
}

pub struct Run {
    runner: Runner,
    questions: std::vec::IntoIter<Question>,
    finished: bool,
}

impl Iterator for Run {
    type Item = anyhow::Result<Answer>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished || self.runner.job.cancelled() {
            return None;
        }
        let answer = self.runner.evaluate(self.questions.next()?);
        // Cancelling a pending request closes its socket. Discard the interrupted result.
        if self.runner.job.cancelled() {
            return None;
        }
        self.finished = answer.is_err();
        Some(answer)
    }
}
