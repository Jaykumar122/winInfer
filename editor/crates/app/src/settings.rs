//! User-level IDE settings and data directory (shared by every workspace/window).

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

/// User data directory: `WININFER_IDE_HOME`, else the dev checkout `D:\WinInfer\editor` when
/// present (keeps existing installs), else `%APPDATA%\WinInfer IDE`.
pub fn ide_home() -> PathBuf {
    if let Ok(p) = std::env::var("WININFER_IDE_HOME") {
        if !p.trim().is_empty() {
            return PathBuf::from(p);
        }
    }
    let dev = PathBuf::from(r"D:\WinInfer\editor");
    if dev.join("Cargo.toml").is_file() {
        return dev;
    }
    let base = std::env::var("APPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir());
    let dir = base.join("WinInfer IDE");
    let _ = fs::create_dir_all(&dir);
    dir
}

#[derive(Debug, Clone, Default)]
pub struct Settings {
    values: BTreeMap<String, String>,
    path: PathBuf,
}

impl Settings {
    pub fn load() -> Self {
        let path = ide_home().join(".ide-settings");
        let mut values = BTreeMap::new();
        if let Ok(raw) = fs::read_to_string(&path) {
            for line in raw.lines() {
                if let Some((k, v)) = line.split_once('=') {
                    values.insert(k.trim().to_string(), v.trim().to_string());
                }
            }
        }
        Self { values, path }
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.values.get(key).map(String::as_str).filter(|v| !v.is_empty())
    }

    pub fn get_bool(&self, key: &str, default: bool) -> bool {
        match self.get(key) {
            Some("1" | "true" | "on") => true,
            Some("0" | "false" | "off") => false,
            _ => default,
        }
    }

    pub fn get_f32(&self, key: &str, default: f32) -> f32 {
        self.get(key).and_then(|v| v.parse().ok()).unwrap_or(default)
    }

    pub fn set(&mut self, key: &str, value: impl Into<String>) {
        let v: String = value.into();
        let v = v.replace(['\r', '\n'], " ");
        if self.values.get(key) != Some(&v) {
            self.values.insert(key.to_string(), v);
            self.save();
        }
    }

    pub fn path(&self) -> &std::path::Path {
        &self.path
    }

    pub fn reset_all(&mut self) {
        self.values.clear();
        self.save();
    }

    fn save(&self) {
        let body: String = self
            .values
            .iter()
            .map(|(k, v)| format!("{k}={v}\n"))
            .collect();
        let _ = fs::write(&self.path, body);
    }
}
