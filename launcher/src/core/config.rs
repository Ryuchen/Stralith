use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{
    env, fs,
    path::{Path, PathBuf},
};

#[derive(Clone, Debug)]
pub struct Model {
    pub discovered: bool,
    pub name: String,
    pub path: PathBuf,
    pub bytes: Option<u64>,
    pub context: String,
    pub slots: String,
    pub kv: String,
    pub format: String,
}

pub struct Profile {
    pub path: PathBuf,
    pub models: Vec<Model>,
    pub port: u16,
    pub(crate) raw: Value,
    pub lan: bool,
    pub key: Option<PathBuf>,
}

pub fn home() -> PathBuf {
    if let Some(dir) = setting("STRALITH_HOME") {
        return dir;
    }
    let search = [
        env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_owned)),
        env::current_dir().ok(),
    ];
    for start in search.into_iter().flatten() {
        for dir in start.ancestors().take(6) {
            if dir.join("stralith/qwen4.json").is_file() && dir.join("serve/server.py").is_file() {
                return dir.to_owned();
            }
        }
    }
    env::current_dir().unwrap_or_default()
}

pub fn default_config() -> PathBuf {
    env::args_os()
        .nth(1)
        .filter(|s| !s.to_string_lossy().starts_with('-'))
        .map(PathBuf::from)
        .or_else(|| setting("STRALITH_CONFIG"))
        .unwrap_or_else(|| home().join("stralith/qwen4.json"))
}

pub fn state_dir() -> Option<PathBuf> {
    setting("LOCALAPPDATA").map(|dir| dir.join("Stralith"))
}

pub fn engine() -> PathBuf {
    home().join(if cfg!(windows) {
        "bin/stralith.exe"
    } else {
        "bin/stralith"
    })
}

pub fn python() -> PathBuf {
    home().join(if cfg!(windows) {
        ".venv/Scripts/python.exe"
    } else {
        ".venv/bin/python"
    })
}

fn service_settings(path: &Path) -> Result<(u16, bool, PathBuf)> {
    let text = fs::read_to_string(path).with_context(|| format!("无法读取 {}", path.display()))?;
    let json: Value = serde_json::from_str(text.trim_start_matches('\u{feff}'))
        .context("service.json 格式错误")?;
    let port = json["port"]
        .as_u64()
        .and_then(|n| u16::try_from(n).ok())
        .filter(|&n| n != 0)
        .context("service.json 端口无效")?;
    let lan = match json["host"].as_str() {
        Some("127.0.0.1") => false,
        Some("0.0.0.0") => true,
        _ => anyhow::bail!("service.json 监听地址无效"),
    };
    let key = PathBuf::from(
        json["api_key_file"]
            .as_str()
            .context("service.json 缺少 api_key_file")?,
    );
    ensure!(key.is_absolute(), "密钥文件必须使用绝对路径");
    Ok((port, lan, key))
}

impl Profile {
    pub fn read(path: &Path) -> Result<Self> {
        let path = std::path::absolute(path)?;
        ensure!(
            path.metadata().map_or(true, |m| m.len() <= 8 * 1024 * 1024),
            "请选择 JSON 配置文件，文件过大"
        );
        let text =
            fs::read_to_string(&path).with_context(|| format!("无法读取 {}", path.display()))?;
        let raw: Value = serde_json::from_str(text.trim_start_matches('\u{feff}'))
            .context("配置 JSON 格式错误")?;
        ensure!(raw["version"] == 2, "需要 Stralith version 2 配置");
        let mut port = match raw["server"].get("port") {
            Some(p) => p
                .as_u64()
                .and_then(|n| u16::try_from(n).ok())
                .filter(|n| *n > 0)
                .context("端口应在 1 至 65535 之间")?,
            None => 8080,
        };
        let entries = raw["models"]
            .as_array()
            .filter(|a| !a.is_empty())
            .context("配置缺少 models 列表")?;
        let mut models = Vec::new();
        for (i, entry) in entries.iter().enumerate() {
            let file = entry["model"]
                .as_str()
                .filter(|s| !s.trim().is_empty())
                .with_context(|| format!("第 {} 个模型缺少文件路径", i + 1))?;
            let path = path.parent().unwrap().join(file);
            let name = entry["alias"]
                .as_str()
                .filter(|s| !s.trim().is_empty())
                .or_else(|| path.file_stem()?.to_str())
                .context("模型名称无效")?
                .to_owned();
            ensure!(
                !models
                    .iter()
                    .any(|m: &Model| m.name.eq_ignore_ascii_case(&name)),
                "模型别名重复 · {name}"
            );
            let value = |k: &str| {
                entry
                    .get(crate::parameters::existing_key(entry, k))
                    .or_else(|| {
                        raw["engine"].get(crate::parameters::existing_key(&raw["engine"], k))
                    })
                    .map(|v| v.to_string().trim_matches('"').to_owned())
                    .unwrap_or_else(|| "自动".into())
            };
            let bytes = fs::metadata(&path)
                .ok()
                .filter(|m| m.is_file() && m.len() > 0)
                .map(|m| m.len());
            let format = file
                .strip_suffix(".basalt")
                .unwrap_or(file)
                .rsplit(['/', '\\', '-'])
                .next()
                .unwrap_or("")
                .to_string();
            models.push(Model {
                discovered: false,
                name,
                path,
                bytes,
                context: value("max-context"),
                slots: value("max-running"),
                kv: value("kv").to_uppercase(),
                format,
            });
        }
        let mut lan = false;
        let mut key = state_dir()
            .map(|dir| dir.join("api-key.txt"))
            .filter(|file| file.is_file());
        if path.canonicalize()?
            == home()
                .join("stralith/qwen4.json")
                .canonicalize()
                .unwrap_or_default()
            && let Some(local) = state_dir().map(|dir| dir.join("service.json"))
            && local.try_exists()?
        {
            let (local_port, local_lan, local_key) = service_settings(&local)?;
            port = local_port;
            lan = local_lan;
            key = Some(local_key);
        }
        Ok(Self {
            lan,
            key,
            path,
            models,
            port,
            raw,
        })
    }

    pub fn root(&self) -> &Path {
        self.path.parent().unwrap()
    }

    pub fn runtime(&self, index: usize, lan: bool) -> Result<Value> {
        let model = self.models.get(index).context("请选择模型")?;
        ensure!(
            model
                .path
                .metadata()
                .is_ok_and(|m| m.is_file() && m.len() > 0),
            "找不到模型文件 · {}",
            model.path.display()
        );
        let mut cfg = self.raw.clone();
        let entries = cfg["models"].as_array_mut().unwrap();
        let base = entries[0].clone();
        let combined = base["drafter"] == "mtp"
            && self.models[0].name == "Qwen4-35B-A3B"
            && base.get("exp").is_none()
            && self.raw["engine"].get("exp").is_none();
        for m in self.models.iter().filter(|m| m.discovered) {
            let mut entry = base.clone();
            entry["model"] = serde_json::json!(m.path);
            entry["alias"] = m.name.clone().into();
            // Never share a configured cache directory between different weights.
            if let Some(obj) = entry.as_object_mut() {
                obj.shift_remove("conversation-cache-dir");
            }
            entries.push(entry);
        }
        for (m, entry) in self.models.iter().zip(entries.iter_mut()) {
            if combined && (m.discovered || m.name == "Qwen4-35B-A3B") {
                entry["exp"] = "stralith_proj=1,stralith_nvfp4=1".into();
            }
        }
        entries[..=index].rotate_right(1);
        if self.models.iter().any(|m| m.discovered) {
            entries.retain(|e| {
                self.models.iter().any(|m| {
                    m.bytes.is_some()
                        && (e["alias"] == m.name
                            || self.root().join(e["model"].as_str().unwrap_or("")) == m.path)
                })
            });
        }
        if cfg["server"].is_null() {
            cfg["server"] = serde_json::json!({})
        }
        let server = cfg["server"]
            .as_object_mut()
            .context("server 必须是 JSON 对象")?;
        if self.models.iter().any(|m| m.discovered) {
            server.insert("max-loaded-models".into(), 1.into());
            server.insert("model-cache-mib".into(), 0.into());
        }
        server.insert("port".into(), self.port.into());
        server.insert(
            "host".into(),
            if lan { "0.0.0.0" } else { "127.0.0.1" }.into(),
        );
        server.entry("totals-file").or_insert_with(|| {
            Value::from(
                self.path
                    .with_extension("totals.json")
                    .to_string_lossy()
                    .to_string(),
            )
        });
        Ok(cfg)
    }
}

fn setting(key: &str) -> Option<PathBuf> {
    env::var_os(key)
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reads_local_service_settings_without_opening_key() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("service.json");
        let key = dir.path().join("secret.txt");
        let mut json = serde_json::json!({"host":"0.0.0.0","port":8080,"api_key_file":key});
        fs::write(&file, format!("\u{feff}{json}")).unwrap();
        assert_eq!(service_settings(&file).unwrap(), (8080, true, key));
        json["port"] = 0.into();
        fs::write(&file, json.to_string()).unwrap();
        assert!(service_settings(&file).is_err());
    }
}
