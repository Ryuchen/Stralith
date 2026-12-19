//! Loopback HTTP against the local Stralith server. Never use a proxy or follow redirects.
use super::types::{Completion, Health, HealthResponse};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{SocketAddr, TcpStream},
    path::Path,
    time::{Duration, Instant},
};

pub(super) const LIMIT: u64 = 8 * 1024 * 1024;
pub(super) type Reader = BufReader<Response<'static>>;
pub(super) struct Response<'a> {
    socket: TcpStream,
    evaluation: Option<&'a Evaluation>,
    started: Instant,
}
impl Read for Response<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        use std::io::ErrorKind;
        let Some(job) = self.evaluation else {
            return self.socket.read(buf);
        };
        // Windows may keep an already blocked recv alive after shutdown on a
        // cloned handle. Only evaluation responses use a nonblocking socket.
        loop {
            if job.cancelled() {
                return Err(ErrorKind::ConnectionAborted.into());
            }
            if self.started.elapsed() > Duration::from_secs(1800) {
                return Err(ErrorKind::TimedOut.into());
            }
            match self.socket.read(buf) {
                Err(e) if e.kind() == ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(25))
                }
                result => return result,
            }
        }
    }
}

pub(super) fn connect(port: u16) -> std::io::Result<TcpStream> {
    TcpStream::connect_timeout(
        &SocketAddr::from(([127, 0, 0, 1], port)),
        Duration::from_millis(500),
    )
}

pub(super) fn request(
    stream: TcpStream,
    port: u16,
    path: &str,
    key: Option<&Path>,
) -> Result<(u16, Reader)> {
    exchange(stream, port, path, key, None, None)
}
fn exchange<'a>(
    mut stream: TcpStream,
    port: u16,
    path: &str,
    key: Option<&Path>,
    payload: Option<&[u8]>,
    evaluation: Option<&'a Evaluation>,
) -> Result<(u16, BufReader<Response<'a>>)> {
    ensure!(
        path.starts_with('/') && path.bytes().all(|b| b.is_ascii_graphic()),
        "请求地址无效"
    );
    let timeout = Some(Duration::from_millis(if payload.is_some() {
        2500
    } else if path == super::endpoints::Endpoint::Health.path() {
        700
    } else {
        2500
    }));
    stream.set_read_timeout(timeout)?;
    stream.set_write_timeout(timeout)?;
    let method = if payload.is_some() { "POST" } else { "GET" };
    let mut req =
        format!("{method} {path} HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n");
    if let Some(file) = key {
        let mut first = String::new();
        BufReader::new(fs::File::open(file).context("无法读取密钥文件")?.take(8192))
            .read_line(&mut first)?;
        let token = first.trim();
        ensure!(
            !token.is_empty() && !token.chars().any(char::is_control),
            "密钥格式无效"
        );
        req.push_str("Authorization: Bearer ");
        req.push_str(token);
        req.push_str("\r\n");
    }
    if let Some(bytes) = payload {
        req.push_str(&format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            bytes.len()
        ));
    }
    stream.write_all(format!("{req}\r\n").as_bytes())?;
    if let Some(bytes) = payload {
        stream.write_all(bytes)?;
    }
    if evaluation.is_some() {
        stream.set_nonblocking(true)?;
    }
    let mut r = BufReader::new(Response {
        socket: stream,
        evaluation,
        started: Instant::now(),
    });
    let mut headers = String::new();
    let start = Instant::now();
    while !headers.ends_with("\r\n\r\n") {
        ensure!(
            headers.len() < 32768
                && start.elapsed()
                    < if payload.is_some() {
                        Duration::from_secs(1800)
                    } else {
                        Duration::from_secs(3)
                    }
                && (&mut r).take(32768).read_line(&mut headers)? > 0,
            "HTTP 响应头无效"
        );
    }
    let code = headers
        .split_whitespace()
        .nth(1)
        .context("缺少 HTTP 状态码")?
        .parse()?;
    Ok((code, r))
}

pub(super) fn read_bytes(mut r: impl Read) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    let start = Instant::now();
    let mut buf = [0; 16384];
    loop {
        let n = r.read(&mut buf)?;
        if n == 0 {
            break;
        }
        ensure!(
            data.len() + n <= LIMIT as usize && start.elapsed() < Duration::from_secs(5),
            "响应过大或超时"
        );
        data.extend_from_slice(&buf[..n]);
    }
    Ok(data)
}
pub(super) fn body(r: impl Read) -> Result<Value> {
    Ok(serde_json::from_slice(&read_bytes(r)?)?)
}

pub(super) fn probe(port: u16) -> (Health, bool) {
    let Ok(stream) = connect(port) else {
        return (Health::Offline, false);
    };
    let Ok(v) = request(
        stream,
        port,
        super::endpoints::Endpoint::Health.path(),
        None,
    )
    .and_then(|(_, r)| body(r.take(65536))) else {
        return (Health::Occupied, false);
    };
    let Ok(response) = serde_json::from_value::<HealthResponse>(v) else {
        return (Health::Occupied, false);
    };
    response.classify()
}

pub fn health(port: u16) -> Health {
    probe(port).0
}

pub struct CompletionResult {
    pub content: String,
    pub reasoning_tokens: Option<u64>,
}

/// Cancellation token shared by the UI and its sequential evaluation worker.
#[derive(Default)]
pub struct Evaluation {
    cancelled: std::sync::atomic::AtomicBool,
}
impl Evaluation {
    pub fn cancelled(&self) -> bool {
        self.cancelled.load(std::sync::atomic::Ordering::Acquire)
    }
    pub fn cancel(&self) {
        self.cancelled
            .store(true, std::sync::atomic::Ordering::Release);
    }
    pub fn load(&self, port: u16, key: Option<&Path>, model: &str) -> Result<()> {
        let (state, secured) = probe(port);
        if matches!(&state,Health::Ready(active) if active==model) {
            return Ok(());
        }
        ensure!(
            matches!(
                state,
                Health::Ready(_) | Health::Idle(_) | Health::Loading(_)
            ),
            "Stralith unavailable"
        );
        ensure!(!secured || key.is_some(), "Missing API key");
        ensure!(!self.cancelled(), "Cancelled");
        let payload = serde_json::to_vec(&serde_json::json!({"model":model}))?;
        let (status, r) = exchange(
            connect(port)?,
            port,
            "/v1/load",
            if secured { key } else { None },
            Some(&payload),
            Some(self),
        )?;
        let reply = body(r)?;
        ensure!(
            status == 200,
            "{model} · HTTP {status} · {}",
            reply["error"]["message"].as_str().unwrap_or("load failed")
        );
        ensure!(
            reply["model"] == model && reply["loaded"] == true,
            "{model} · load incomplete"
        );
        Ok(())
    }

    pub fn answer(
        &self,
        port: u16,
        key: Option<&Path>,
        model: &str,
        prompt: &str,
        limit: u32,
        effort: super::Effort,
    ) -> Result<CompletionResult> {
        let (h, secured) = probe(port);
        ensure!(
            matches!(h,Health::Ready(ref n) if n==model),
            "Stralith model unavailable or changed"
        );
        ensure!(!secured || key.is_some(), "Missing API key");
        let data = serde_json::to_vec(&effort.request(model, prompt, limit))?;
        let stream = connect(port)?;
        ensure!(!self.cancelled(), "Cancelled");
        let (status, r) = exchange(
            stream,
            port,
            "/v1/chat/completions",
            if secured { key } else { None },
            Some(&data),
            Some(self),
        )?;
        let value = body(r)?;
        ensure!(
            status == 200,
            "HTTP {status} · {}",
            value["error"]["message"]
                .as_str()
                .unwrap_or("completion failed")
        );
        let reasoning_tokens =
            value["usage"]["completion_tokens_details"]["reasoning_tokens"].as_u64();
        let reply: Completion = serde_json::from_value(value)?;
        let content = reply
            .choices
            .into_iter()
            .next()
            .and_then(|c| c.message.content)
            .context("Missing completion content")?;
        Ok(CompletionResult {
            content,
            reasoning_tokens,
        })
    }
}
