//! Local oMLX test splits. Strict zero-shot scoring, never execute generated text.
use super::scoring::integer;
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{
    fs::File,
    io::{BufRead, BufReader},
};
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub enum Suite {
    #[default]
    Cmmlu,
    Mmlu,
    Arc,
    Gsm,
}
impl Suite {
    pub fn info(self) -> (&'static str, &'static str, usize) {
        match self {
            Self::Cmmlu => ("CMMLU", "cmmlu_test", 11582),
            Self::Mmlu => ("MMLU", "mmlu_test", 14042),
            Self::Arc => ("ARC-Challenge", "arc_challenge", 1172),
            Self::Gsm => ("GSM8K", "gsm8k_test", 1319),
        }
    }
    pub fn load(self, count: usize) -> Result<Vec<Question>> {
        let (_, file, size) = self.info();
        let path = crate::config::state_dir()
            .context("LOCALAPPDATA")?
            .join("benchmarks")
            .join(format!("{file}.jsonl"));
        let f = File::open(path).context("Run launcher/scripts/install-benchmarks.ps1")?;
        ensure!(
            f.metadata()?.len() < 64 * 1024 * 1024,
            "Invalid dataset size"
        );
        let mut lines = BufReader::new(f)
            .lines()
            .collect::<std::io::Result<Vec<_>>>()?;
        ensure!(lines.len() == size, "Invalid dataset length");
        // Fixed permutation gives nested, repeatable samples, independent of process or model.
        let mut seed = 42u32;
        for i in (1..lines.len()).rev() {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            lines.swap(i, seed as usize % (i + 1));
        }
        lines
            .into_iter()
            .take(count)
            .map(|line| self.parse(&serde_json::from_str(&line)?))
            .collect()
    }
    fn parse(self, v: &Value) -> Result<Question> {
        let mut text = v["question"].as_str().context("question")?.to_owned();
        let subject = v["subject"].as_str().unwrap_or(self.info().0).to_string();
        let answer = if self == Self::Gsm {
            integer(
                v["answer"]
                    .as_str()
                    .context("answer")?
                    .rsplit("####")
                    .next()
                    .unwrap_or(""),
            )
            .context("number")?
        } else {
            let choices = v["choices"].as_array().context("choices")?;
            ensure!((2..=5).contains(&choices.len()), "Invalid choices");
            for (i, c) in choices.iter().enumerate() {
                text.push_str(&format!(
                    "\n{}. {}",
                    (b'A' + i as u8) as char,
                    c.as_str().context("choice")?
                ));
            }
            let idx = match self {
                Self::Mmlu => v["answer"].as_u64().map(|i| i as usize),
                Self::Arc => v["labels"]
                    .as_array()
                    .and_then(|ls| ls.iter().position(|s| s == &v["answer"])),
                _ => v["answer"].as_str().and_then(|s| "ABCDE".find(s)),
            }
            .filter(|&i| i < choices.len())
            .context("Invalid answer")?;
            ((b'A' + idx as u8) as char).to_string()
        };
        let instruction = match self {
            Self::Cmmlu => "请只回答正确选项的大写字母，不要给出解释。",
            Self::Gsm => {
                "Solve the problem. End the response with #### followed by the integer answer and nothing else."
            }
            _ => "Reply with only the letter of the correct choice.",
        };
        let prompt = format!("{text}\n\n{instruction}");
        Ok(Question {
            text,
            prompt,
            answer,
            subject,
        })
    }
}
#[derive(Clone, Debug)]
pub struct Question {
    pub text: String,
    pub prompt: String,
    pub answer: String,
    pub subject: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn formats() {
        let q = json!({"question":"?","choices":["a","b","c"],"answer":1});
        assert_eq!(Suite::Mmlu.parse(&q).unwrap().answer, "B");
        let q = json!({"question":"?","choices":["a","b","c"],"labels":["1","2","3"],"answer":"3"});
        assert_eq!(Suite::Arc.parse(&q).unwrap().answer, "C");
        assert_eq!(Suite::Cmmlu.extract("（b）").as_deref(), Some("B"));
        assert!(Suite::Arc.extract("A or B").is_none());
        assert_eq!(
            Suite::Gsm.extract("steps 1, 2\n#### -1,033").as_deref(),
            Some("-1033")
        );
        for wrong in ["3,2", "1.7", "#### 3 or 4", ""] {
            assert!(Suite::Gsm.extract(wrong).is_none())
        }
    }
    #[test]
    #[ignore = "requires the four installed local banks"]
    fn all_banks() {
        for suite in [Suite::Cmmlu, Suite::Mmlu, Suite::Arc, Suite::Gsm] {
            let full = suite.load(usize::MAX).unwrap();
            assert_eq!(full.len(), suite.info().2);
            assert_eq!(full[0].prompt, suite.load(5).unwrap()[0].prompt);
        }
    }
}
