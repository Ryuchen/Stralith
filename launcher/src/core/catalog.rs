//! Directory discovery extends the in-memory model list only.
use super::config::{self, Profile};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

#[derive(Clone, Debug, Deserialize)]
pub struct Pack {
    pub path: PathBuf,
    pub bytes: u64,
}

pub fn preferred_folder() -> Option<PathBuf> {
    let file = config::state_dir()?.join("model-directory");
    fs::read_to_string(file)
        .ok()
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
}

pub fn remember_folder(folder: Option<&Path>) -> Result<()> {
    let dir = config::state_dir().context("LOCALAPPDATA")?;
    fs::create_dir_all(&dir)?;
    let file = dir.join("model-directory");
    if let Some(path) = folder {
        ensure!(
            path.is_absolute() && path.is_dir(),
            "Invalid model directory"
        );
        fs::write(file, path.to_string_lossy().as_bytes())?;
    } else if file.try_exists()? {
        fs::remove_file(file)?;
    }
    Ok(())
}

pub fn scan(folder: &Path, drafter: &str, vision: bool) -> Result<Vec<Pack>> {
    ensure!(folder.is_dir(), "{}", folder.display());
    let mut cmd = Command::new(config::python());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    let output = cmd
        .current_dir(config::home())
        .args(["-m", "stralith.catalog"])
        .arg(folder)
        .arg(drafter)
        .arg(if vision { "vision" } else { "text" })
        .env("PYTHONUTF8", "1")
        .output()?;
    ensure!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
            .lines()
            .last()
            .unwrap_or("catalog")
    );
    Ok(serde_json::from_slice(&output.stdout)?)
}

impl Profile {
    pub fn scan_settings(&self) -> (String, bool) {
        let entry = &self.raw["models"][0];
        let drafter = entry["drafter"]
            .as_str()
            .or(self.raw["engine"]["drafter"].as_str())
            .unwrap_or("none");
        (
            drafter.to_owned(),
            !matches!(entry["vision"].as_str(), None | Some("off" | "none")),
        )
    }

    pub fn add_packs(&mut self, packs: &[Pack]) {
        let base = self.models[0].clone();
        for pack in packs {
            if self.models.iter().any(|m| same_file(&m.path, &pack.path)) {
                continue;
            }
            let Some(stem) = pack.path.file_stem().and_then(|v| v.to_str()) else {
                continue;
            };
            let mut name = stem.to_owned();
            let mut n = 2;
            while self
                .models
                .iter()
                .any(|m| m.name.eq_ignore_ascii_case(&name))
            {
                name = format!("{stem}-{n}");
                n += 1;
            }
            let mut m = base.clone();
            m.name = name;
            m.discovered = true;
            m.path = pack.path.clone();
            m.bytes = Some(pack.bytes);
            m.format = stem.rsplit('-').next().unwrap_or("").to_owned();
            self.models.push(m);
        }
    }
}

fn same_file(a: &Path, b: &Path) -> bool {
    a == b || matches!((a.canonicalize(),b.canonicalize()),(Ok(x),Ok(y)) if x==y)
}
