use super::endpoints::Endpoint;
use super::{Health, client::*, types::Metrics};
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::{
    io::{BufRead, Read},
    path::Path,
    time::{Duration, Instant},
};
fn frame(reader: &mut impl BufRead) -> Result<Value> {
    let mut line = String::new();
    let mut event = String::new();
    let mut bytes = 0;
    let start = Instant::now();
    loop {
        line.clear();
        let n = (&mut *reader).take(LIMIT + 1).read_line(&mut line)?;
        ensure!(n > 0, "状态流已断开");
        bytes += n as u64;
        ensure!(
            bytes <= LIMIT && start.elapsed() < Duration::from_secs(4),
            "状态帧过大或超时"
        );
        if line.trim().is_empty() && !event.is_empty() {
            let data: Value = serde_json::from_str(&event)?;
            ensure!(data.is_object(), "状态帧无效");
            return Ok(data);
        }
        if let Some(data) = line.strip_prefix("data:") {
            event.push_str(data)
        }
    }
}

#[derive(Default)]
pub struct Feed {
    reader: Option<Reader>,
}

#[derive(Default)]
pub struct Snapshot {
    pub state: Value,
    pub metrics: Metrics,
    pub error: Option<String>,
    pub extra: Vec<(String, Result<Value, String>)>,
    pub secured: bool,
}

impl Snapshot {
    pub fn get(&self, path: &str) -> &Value {
        self.extra
            .iter()
            .find(|(p, _)| p == path)
            .and_then(|(_, r)| r.as_ref().ok())
            .unwrap_or(&Value::Null)
    }
}

impl Feed {
    pub fn read(&mut self, port: u16, key: Option<&Path>, paths: &[String]) -> (Health, Snapshot) {
        let (health, secured) = probe(port);
        let mut snapshot = Snapshot {
            secured,
            ..Default::default()
        };
        if matches!(health, Health::Offline | Health::Occupied) {
            self.reader = None;
            return (health, snapshot);
        }
        let open = |path: &str| -> Result<Reader> {
            let auth = if secured {
                Some(key.context("需要配置 API 密钥文件")?)
            } else {
                None
            };
            let (code, r) = request(connect(port)?, port, path, auth)?;
            match code {
                200 => Ok(r),
                401 | 403 => bail!("鉴权失败，请检查密钥文件"),
                _ => bail!("{path} · HTTP {code}"),
            }
        };
        let stream = self
            .reader
            .take()
            .map_or_else(|| open(Endpoint::Stream.path()), Ok);
        match stream.and_then(|mut r| {
            let value = frame(&mut r)?;
            self.reader = Some(r);
            Ok(value)
        }) {
            Ok(value) => snapshot.state = value,
            Err(e) => {
                snapshot.error = Some(e.to_string());
                if let Ok(mut data) = open(Endpoint::Metrics.path()).and_then(body) {
                    snapshot.error = Some(format!("实时流中断，已切换到定时读取 · {e}"));
                    if let Ok(slots) = open(Endpoint::Slots.path()).and_then(body)
                        && data.is_object()
                    {
                        data["slots"] = slots;
                    }
                    snapshot.state = data;
                }
            }
        }
        snapshot.metrics = Metrics::decode(&snapshot.state);
        for path in paths {
            let data = open(path)
                .and_then(|reader| {
                    if path == Endpoint::Prometheus.path() {
                        Ok(Value::String(String::from_utf8(read_bytes(reader)?)?))
                    } else {
                        body(reader)
                    }
                })
                .map_err(|e| e.to_string());
            snapshot.extra.push((path.clone(), data));
        }
        (health, snapshot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::encode;
    use std::io::{BufReader, Write};
    #[test]
    fn cancel_interrupts_the_pending_post() {
        use std::sync::{Arc, mpsc};
        let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = server.local_addr().unwrap().port();
        let job = Arc::new(Evaluation::default());
        let token = job.clone();
        let (tx, rx) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let result = token.answer(port, None, "unit", "hello", 32, crate::api::Effort::Off);
            tx.send(result.is_err()).unwrap();
        });
        let accept = || {
            let (stream, _) = server.accept().unwrap();
            let mut r = BufReader::new(stream);
            let mut req = String::new();
            while !req.ends_with("\r\n\r\n") {
                assert!(r.read_line(&mut req).unwrap() > 0)
            }
            (req, r)
        };
        {
            let (head, mut conn) = accept();
            assert!(head.starts_with("GET /health "));
            conn.get_mut().write_all(b"HTTP/1.0 200 OK\r\n\r\n{\"service\":\"stralith\",\"loaded\":true,\"model\":\"unit\"}").unwrap();
        }
        let (head, mut conn) = accept();
        assert!(head.starts_with("POST /v1/chat/completions "));
        let len = head
            .lines()
            .find_map(|s| s.strip_prefix("Content-Length: "))
            .unwrap()
            .parse()
            .unwrap();
        let mut body = vec![0u8; len];
        conn.read_exact(&mut body).unwrap();
        let data: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(data["messages"][0]["content"], "hello");
        assert_eq!(data["chat_template_kwargs"]["enable_thinking"], false);
        job.cancel();
        assert!(rx.recv_timeout(Duration::from_secs(2)).unwrap());
        worker.join().unwrap();
    }
    #[test]
    fn state_frames_are_delimited() {
        let mut r = &b": ping\n\nevent: state\r\ndata: {\"n\":1}\r\n\r\ndata: {\"n\":2}\n\n"[..];
        assert_eq!(frame(&mut r).unwrap()["n"], 1);
        assert_eq!(frame(&mut r).unwrap()["n"], 2);
        assert!(frame(&mut r).is_err());
    }
    #[test]
    fn query_values_are_not_routes() {
        assert_eq!(encode("a&b/中\r\n"), "a%26b%2F%E4%B8%AD%0D%0A");
    }
    #[test]
    fn unrelated_server_never_receives_credentials() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(&s);
            let mut headers = String::new();
            while !headers.ends_with("\r\n\r\n") {
                assert!(reader.read_line(&mut headers).unwrap() > 0);
            }
            assert!(!headers.contains("Authorization"));
            s.write_all(b"HTTP/1.0 200 OK\r\n\r\n{}").unwrap();
        });
        let (h, m) = Feed::default().read(port, Some(Path::new("missing")), &["/status".into()]);
        assert_eq!(h, Health::Occupied);
        assert!(m.extra.is_empty());
        server.join().unwrap();
    }
}
