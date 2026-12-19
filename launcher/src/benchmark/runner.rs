use super::{Answer, Question, Suite};
use crate::api::{Effort, Evaluation};
use std::{path::PathBuf, sync::Arc, time::Instant};

pub struct Runner {
    pub suite: Suite,
    pub models: Vec<String>,
    pub effort: Effort,
    pub port: u16,
    pub key: Option<PathBuf>,
    pub job: Arc<Evaluation>,
}

pub enum Step {
    Loaded,
    Answer(Answer),
    Failed(String),
}
impl Runner {
    pub fn start(self, goal: usize) -> anyhow::Result<Run> {
        anyhow::ensure!(!self.models.is_empty() && goal > 0, "Empty benchmark");
        let questions = self.suite.load(goal)?;
        Ok(Run {
            runner: self,
            questions,
            model: 0,
            row: 0,
            loaded: false,
        })
    }
    fn evaluate(&self, model: &str, q: Question) -> anyhow::Result<Answer> {
        let now = Instant::now();
        let cap = if self.suite == Suite::Gsm { 768 } else { 32 };
        let reply = self.job.answer(
            self.port,
            self.key.as_deref(),
            model,
            &q.prompt,
            cap,
            self.effort,
        )?;
        Ok(Answer {
            parsed: self.suite.extract(&reply.content),
            reasoning_tokens: reply.reasoning_tokens,
            reply: reply.content,
            q,
            seconds: now.elapsed().as_secs_f32(),
        })
    }
}

/// Every model sees the same sample in the same order, with no simultaneous requests.
/// Loading is timed separately from inference by starting the question clock after /v1/load.
pub struct Run {
    runner: Runner,
    questions: Vec<Question>,
    model: usize,
    row: usize,
    loaded: bool,
}
impl Iterator for Run {
    type Item = (usize, Step);
    fn next(&mut self) -> Option<Self::Item> {
        let runner = &self.runner;
        if runner.job.cancelled() {
            return None;
        }
        let index = self.model;
        let model = runner.models.get(index)?;
        let step = if !self.loaded {
            runner
                .job
                .load(runner.port, runner.key.as_deref(), model)
                .map(|()| Step::Loaded)
        } else {
            runner
                .evaluate(model, self.questions.get(self.row)?.clone())
                .map(Step::Answer)
        };
        if runner.job.cancelled() {
            return None;
        }
        let event = match step {
            Ok(Step::Loaded) => {
                self.loaded = true;
                Step::Loaded
            }
            Ok(answer) => {
                self.row += 1;
                answer
            }
            Err(e) => Step::Failed(e.to_string()),
        };
        if self.row == self.questions.len() || matches!(event, Step::Failed(_)) {
            self.model += 1;
            self.row = 0;
            self.loaded = false;
        }
        Some((index, event))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        io::{BufRead, BufReader, Write},
        net::TcpListener,
    };

    #[test]
    fn failed_model_does_not_skip_next_and_cancel_stops_the_queue() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let worker = std::thread::spawn(move || {
            for reply in [
                r#"{"service":"other"}"#,
                r#"{"service":"stralith","loaded":true,"model":"B"}"#,
            ] {
                let (mut socket, _) = listener.accept().unwrap();
                let mut req = BufReader::new(&socket);
                let mut headers = String::new();
                while !headers.ends_with("\r\n\r\n") {
                    assert!(req.read_line(&mut headers).unwrap() > 0);
                }
                assert!(headers.starts_with("GET /health "));
                write!(socket, "HTTP/1.0 200 OK\r\n\r\n{reply}").unwrap();
            }
        });
        let job = Arc::new(Evaluation::default());
        let runner = Runner {
            suite: Suite::Arc,
            models: vec!["A".into(), "B".into(), "C".into()],
            effort: Effort::Low,
            port,
            key: None,
            job: job.clone(),
        };
        let questions = vec![Question {
            answer: "A".into(),
            subject: String::new(),
            text: "?".into(),
            prompt: "?".into(),
        }];
        let mut run = Run {
            runner,
            questions,
            model: 0,
            row: 0,
            loaded: false,
        };
        assert!(matches!(run.next(), Some((0, Step::Failed(_)))));
        assert!(matches!(run.next(), Some((1, Step::Loaded))));
        job.cancel();
        assert!(run.next().is_none());
        worker.join().unwrap();
    }
}
