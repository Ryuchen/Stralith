use super::{Question, Suite};
pub struct Answer {
    pub q: Question,
    pub reply: String,
    pub reasoning_tokens: Option<u64>,
    pub parsed: Option<String>,
    pub seconds: f32,
}
impl Answer {
    pub fn correct(&self) -> bool {
        self.parsed.as_ref() == Some(&self.q.answer)
    }
}
pub struct Report {
    pub effort: crate::api::Effort,
    pub error: Option<String>,
    pub suite: Suite,
    pub model: String,
    pub goal: usize,
    pub answers: Vec<Answer>,
    pub correct: usize,
    pub seconds: f32,
}
impl Report {
    pub fn new(suite: Suite, model: String, goal: usize, effort: crate::api::Effort) -> Self {
        Self {
            effort,
            error: None,
            suite,
            model,
            goal,
            answers: Vec::new(),
            correct: 0,
            seconds: 0.,
        }
    }
    pub fn push(&mut self, row: Answer) {
        self.correct += usize::from(row.correct());
        self.seconds += row.seconds;
        self.answers.push(row);
    }
    pub fn tsv(&self) -> String {
        let mut out = String::from(
            "suite\tmodel\teffort\tbudget\treasoning_tokens\tsubject\tquestion\treference\tprediction\tcorrect\tseconds\tresponse\n",
        );
        for a in &self.answers {
            let cells = [
                self.suite.info().0,
                &self.model,
                self.effort.id(),
                &self.effort.budget().to_string(),
                &a.reasoning_tokens
                    .map(|n| n.to_string())
                    .unwrap_or_default(),
                &a.q.subject,
                &a.q.text,
                &a.q.answer,
                a.parsed.as_deref().unwrap_or(""),
                &a.correct().to_string(),
                &format!("{:.3}", a.seconds),
                &a.reply,
            ]
            .map(|s| {
                let clean = s.replace(['\t', '\r', '\n'], " ");
                if clean.trim_start().starts_with(['=', '+', '-', '@']) {
                    format!("'{clean}")
                } else {
                    clean
                }
            });
            out.push_str(&cells.join("\t"));
            out.push('\n');
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn report_counts_unparsed_answers_and_preserves_tsv_columns() {
        let mut report = Report::new(Suite::Arc, "model".into(), 3, crate::api::Effort::Off);
        for parsed in [Some("A"), Some("B"), None] {
            report.push(Answer {
                reasoning_tokens: Some(0),
                q: Question {
                    text: "=sum(1)\nnext".into(),
                    answer: "A".into(),
                    subject: "a\tb".into(),
                    prompt: String::new(),
                },
                parsed: parsed.map(String::from),
                seconds: 0.5,
                reply: "+1\n".into(),
            });
        }
        assert_eq!(
            (report.correct, report.answers.len(), report.seconds),
            (1, 3, 1.5)
        );
        let tsv = report.tsv();
        assert_eq!(tsv.lines().count(), 4);
        assert!(tsv.lines().all(|row| row.split('\t').count() == 12));
        assert!(tsv.contains("a b\t'=sum(1) next"));
        assert!(tsv.contains("\t'+1 "));
    }
}
