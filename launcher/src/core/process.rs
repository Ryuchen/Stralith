use super::config::{self, Profile};
use anyhow::{Context, Result, ensure};
use command_group::{CommandGroup, GroupChild};
use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    net::TcpListener,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use tempfile::{Builder, NamedTempFile};

pub struct Service {
    child: GroupChild,
    _runtime: NamedTempFile,
    pub log: PathBuf,
    pub since: Instant,
}

impl Service {
    pub fn start(profile: &Profile, index: usize, lan: bool) -> Result<Self> {
        let cfg = profile.runtime(index, lan)?;
        let root = profile.root();
        let host = if lan { "0.0.0.0" } else { "127.0.0.1" };
        let port = profile.port;
        let guard = TcpListener::bind((host, port))
            .with_context(|| format!("端口 {port} 已被占用或不可用，未停止任何程序"))?;
        let key = &profile.key;
        if let Some(path) = key {
            ensure!(
                path.metadata().is_ok_and(|m| m.is_file() && m.len() > 0),
                "请检查密钥文件 · {}",
                path.display()
            );
        } else {
            ensure!(
                !lan,
                "局域网访问需要密钥文件（%LOCALAPPDATA%/Stralith/api-key.txt）"
            )
        }
        let engine = config::engine();
        let dir = config::home();
        ensure!(
            engine.is_absolute() && engine.is_file(),
            "引擎路径无效 · {}",
            engine.display()
        );
        let mut runtime = Builder::new()
            .prefix(".stralith-run-")
            .suffix(".json")
            .tempfile_in(root)
            .context("无法创建临时配置")?;
        serde_json::to_writer(&mut runtime, &cfg)?;
        runtime.flush()?;
        let logs = dir.join("logs/serve");
        fs::create_dir_all(&logs)?;
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
        let log = logs.join(format!("desktop-{stamp}-{}.log", std::process::id()));
        let mut output = File::create_new(&log)?;
        writeln!(
            output,
            "[Stralith] {}   {host}:{port}",
            profile.models[index].name
        )?;
        let mut cmd = Command::new(&engine);
        {
            ensure!(
                config::python().is_file() && dir.join("serve/server.py").is_file(),
                "请检查 Stralith 的 Python 环境和服务目录 · {}",
                dir.display()
            );
            writeln!(output, "[Stralith] {}", engine.display())?;
            cmd.env("PYTHONUTF8", "1");
            for name in [
                "STRALITH_LORA",
                "STRALITH_BASE",
                "STRALITH_OVERLAY",
                "STRALITH_PROFILE",
                "STRALITH_DRAFTER",
            ] {
                cmd.env_remove(name);
            }
        }
        if let Some(state) = config::state_dir() {
            fs::create_dir_all(&state)?;
            cmd.env("HOME", &state).env("USERPROFILE", &state);
        }
        #[cfg(windows)]
        let bin = dir.join("bin");
        cmd.current_dir(dir)
            .arg("serve")
            .arg("--config")
            .arg(runtime.path())
            .arg("--python")
            .arg(config::python())
            .arg("--host")
            .arg(host)
            .arg("--port")
            .arg(port.to_string())
            .env("PYTHONUNBUFFERED", "1")
            .stdin(Stdio::null())
            .stderr(output.try_clone()?)
            .stdout(output);
        if let Some(key) = key {
            cmd.arg("--api-key-file").arg(key);
        }
        #[cfg(windows)]
        {
            let existing = std::env::var_os("PATH").unwrap_or_default();
            cmd.env(
                "PATH",
                std::env::join_paths(std::iter::once(bin).chain(std::env::split_paths(&existing)))?,
            );
        }
        let mut group = cmd.group();
        #[cfg(windows)]
        group.creation_flags(0x08000000).kill_on_drop(true);
        drop(guard);
        let child = group
            .spawn()
            .with_context(|| format!("启动失败 · {}", engine.display()))?;
        Ok(Self {
            child,
            _runtime: runtime,
            log,
            since: Instant::now(),
        })
    }
    pub fn exit(&mut self) -> Result<Option<String>> {
        Ok(self.child.try_wait()?.map(|s| s.to_string()))
    }
    pub fn stop(&mut self) -> Result<()> {
        if self.child.try_wait()?.is_none() {
            self.child.kill().context("停止进程组失败")?;
            self.child.inner().wait()?;
        }
        Ok(())
    }
}
impl Drop for Service {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

pub fn tail(path: &Path) -> Result<Vec<String>> {
    let mut f = File::open(path)?;
    let len = f.metadata()?.len();
    f.seek(SeekFrom::Start(len.saturating_sub(32768)))?;
    let mut buf = Vec::new();
    f.take(32768).read_to_end(&mut buf)?;
    let mut lines = String::from_utf8_lossy(&buf)
        .split(['\r', '\n'])
        .rev()
        .filter(|s| !s.trim().is_empty())
        .take(100)
        .map(|s| s.chars().filter(|c| !c.is_control()).take(500).collect())
        .collect::<Vec<String>>();
    lines.reverse();
    Ok(lines)
}
