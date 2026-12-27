//! Thin IDE control-plane client & LM Studio-inspired Model Hub UI for `wininfer-host`.
//! All network/process work runs on background threads so the egui UI stays <= 150 MB & lag-free.

use crate::icons::{draw_icon, icon_button, Icon};
use crate::theme::{self, ThemePreset};
use eframe::egui::{
    self, Align, Color32, CornerRadius, CursorIcon, Layout, Margin, Rect, RichText, ScrollArea,
    Sense, Stroke, TextEdit, Ui,
};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HubSection {
    Discover,
    MyModels,
    Runtime,
}

#[derive(Debug, Clone, Default)]
pub struct DownloadInfo {
    pub filename: String,
    pub bytes_done: u64,
    pub total_bytes: u64,
    pub speed_bps: u64,
    pub eta_s: f64,
    pub done: bool,
    pub error: Option<String>,
    /// 1-based index of the file being fetched and the number of files in the build.
    pub file_index: u32,
    pub file_count: u32,
    /// Bytes done / total across every file of the build.
    pub overall_done: u64,
    pub overall_total: u64,
}

impl DownloadInfo {
    /// (done, total) for the whole build, falling back to the current file.
    pub fn overall(&self) -> (u64, u64) {
        if self.overall_total > 0 {
            (self.overall_done, self.overall_total)
        } else {
            (self.bytes_done, self.total_bytes)
        }
    }
}

#[derive(Debug, Clone, Default)]
#[allow(dead_code)]
pub struct HostStatus {
    pub reachable: bool,
    pub state: String, // stopped|starting|loading|ready|generating|error
    pub model: String,
    pub mock: bool,
    pub load_ms: u64,
    pub rss_mb: f64,
    pub total_ram_mib: u64,
    pub free_ram_mib: u64,
    pub tok_s_last: f64,
    pub threads: u32,
    pub max_seq: u32,
    pub enable_cuda: bool,
    pub error: Option<String>,
    pub logs: Vec<String>,
    pub active_download: Option<DownloadInfo>,
}

impl HostStatus {
    pub fn short_label(&self) -> &str {
        if !self.reachable {
            return "Offline";
        }
        match self.state.as_str() {
            "stopped" => "Stopped",
            "starting" => "Starting",
            "loading" => "Loading",
            "ready" => "Ready",
            "generating" => "Generating",
            "error" => "Error",
            _ => "Unknown",
        }
    }
}

#[derive(Debug, Clone)]
pub struct LocalModel {
    pub id: String,
    pub display_name: String,
    pub role: String,
    pub arch: String,
    pub total_bytes: u64,
    pub shards: Vec<String>,
    pub mtp_sidecar: Option<String>,
    pub compat: String,
    pub fit: String,
    /// Why the model cannot run (unsupported formats / missing files), from the host scanner.
    pub note: Option<String>,
    pub resident_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct HfSearchItem {
    pub id: String,
    pub downloads: u64,
    pub likes: u64,
    pub pipeline_tag: Option<String>,
    pub tags: Vec<String>,
    pub gated: bool,
    pub compat: String,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct HfGroup {
    pub key: String,
    pub label: String,
    pub quant: Option<String>,
    pub role: String, // "model" | "shard" | "mtp" | "draft" | "mmproj"
    pub total_bytes: u64,
    pub first_file: String,
    pub first_sha: Option<String>,
    pub file_count: usize,
    pub compat: String,
    pub fit: String,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct HfRepoDetail {
    pub id: String,
    pub sha: Option<String>,
    pub license: Option<String>,
    pub arch: String,
    pub gated: bool,
    pub compat: String,
    pub groups: Vec<HfGroup>,
}

enum HubMsg {
    Status(Result<HostStatus, String>),
    LocalModels(Result<Vec<LocalModel>, String>),
    HfSearch(Result<Vec<HfSearchItem>, String>),
    HfRepo(Result<HfRepoDetail, String>),
    ActionNote(String),
}

pub struct HubState {
    pub host_addr: String,
    pub host_token: String,
    pub status: HostStatus,
    pub local_models: Vec<LocalModel>,
    pub hub_section: HubSection,
    pub hf_query: String,
    pub hf_compatible_only: bool,
    pub hf_detail_fits_only: bool,
    pub hf_results: Vec<HfSearchItem>,
    pub hf_selected_repo: Option<HfRepoDetail>,
    pub hf_searching: bool,
    pub hf_loading_repo: Option<String>,
    pub hf_auto_searched: bool,
    pub hf_last_exact_repo: Option<String>,
    pub hf_search_error: Option<String>,
    pub hf_copied_at: Option<Instant>,
    pub hf_status_msg: String,
    pub local_filter: String,
    pub confirm_delete_id: Option<String>,
    pub show_models_tab: bool,
    pub models_tab_focused: bool,
    pub show_backend_popover: bool,
    pub cfg_threads: u32,
    pub cfg_max_seq: u32,
    pub cfg_cuda: bool,
    pub cfg_speed: u8, // 0=Exact(top-8), 1=Bal(top-6), 2=Turbo(top-5), 3=Ultra(top-4)
    pub cfg_temperature: f32,
    pub cfg_repeat_penalty: f32,
    pub cfg_presence_penalty: f32,
    pub cfg_repeat_last_n: u32,
    pub cfg_sampling_dirty: bool,
    pub cfg_hw_dirty: bool,
    pub models_dir: String,
    pub busy: bool,
    tx: Sender<HubMsg>,
    rx: Receiver<HubMsg>,
    last_poll: Instant,
    spawned_host: Option<Child>,
    models_retry_at: Instant,
    host_token_file: PathBuf,
}

impl Drop for HubState {
    fn drop(&mut self) {
        if let Some(ref mut c) = self.spawned_host {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

impl HubState {
    pub fn new(host_addr: String, host_token: String, open_tab: bool) -> Self {
        let (tx, rx) = mpsc::channel();
        let mut st = Self {
            host_addr,
            host_token,
            status: HostStatus {
                state: "stopped".to_string(),
                threads: 6,
                max_seq: 32768,
                enable_cuda: true,
                ..Default::default()
            },
            local_models: Vec::new(),
            hub_section: HubSection::Discover,
            hf_query: "Qwen4".to_string(),
            hf_compatible_only: false, // Show all matches by default (like LM Studio) so no repo is silently hidden
            hf_detail_fits_only: false,
            hf_results: Vec::new(),
            hf_selected_repo: None,
            hf_searching: false,
            hf_loading_repo: None,
            hf_auto_searched: false,
            hf_last_exact_repo: None,
            hf_search_error: None,
            hf_copied_at: None,
            hf_status_msg: String::new(),
            local_filter: String::new(),
            confirm_delete_id: None,
            show_models_tab: open_tab,
            models_tab_focused: open_tab,
            show_backend_popover: false,
            cfg_threads: 6,
            cfg_max_seq: 32768,
            cfg_cuda: true,
            cfg_speed: 2, // Default Turbo (uniform top-5): ~18.3 tok/s code, ~14.2 tok/s prose @ 16k ctx
            cfg_temperature: crate::settings::Settings::load()
                .get("hub.cfg_temperature")
                .and_then(|v| v.parse::<f32>().ok())
                .map(|v| v.clamp(0.0, 1.5))
                .unwrap_or(0.0),
            cfg_repeat_penalty: crate::settings::Settings::load()
                .get("hub.cfg_repeat_penalty")
                .and_then(|v| v.parse::<f32>().ok())
                .map(|v| v.clamp(1.0, 1.5))
                .unwrap_or(1.05),
            cfg_presence_penalty: crate::settings::Settings::load()
                .get("hub.cfg_presence_penalty")
                .and_then(|v| v.parse::<f32>().ok())
                .map(|v| v.clamp(0.0, 1.0))
                .unwrap_or(0.0),
            cfg_repeat_last_n: crate::settings::Settings::load()
                .get("hub.cfg_repeat_last_n")
                .and_then(|v| v.parse::<u32>().ok())
                .map(|v| v.clamp(0, 512))
                .unwrap_or(64),
            cfg_sampling_dirty: false,
            cfg_hw_dirty: false,
            models_dir: crate::settings::Settings::load()
                .get("hub.models_dir")
                .map(str::to_string)
                .unwrap_or_else(|| r"D:\WinInfer\models".to_string()),
            busy: false,
            tx,
            rx,
            last_poll: Instant::now() - Duration::from_secs(10),
            spawned_host: None,
            models_retry_at: Instant::now(),
            host_token_file: PathBuf::from(r"D:\WinInfer\editor\.host-token"),
        };
        if std::env::var("WININFER_NO_HOST_AUTOSTART").as_deref() != Ok("1") {
            st.ensure_host_running();
        }
        st.refresh_status();
        st.refresh_local_models();
        st
    }

    pub fn is_active(&self) -> bool {
        self.busy
            || self.hf_searching
            || self.hf_loading_repo.is_some()
            || matches!(self.status.state.as_str(), "starting" | "loading" | "generating")
            || self
                .status
                .active_download
                .as_ref()
                .is_some_and(|d| !d.done && d.error.is_none())
    }

    /// Changes the model download directory and restarts the app-managed host so new downloads save there.
    pub fn set_models_dir(&mut self, dir: String) -> String {
        let trimmed = dir.trim().to_string();
        if trimmed.is_empty() {
            return "Model folder cannot be empty".to_string();
        }
        let _ = std::fs::create_dir_all(&trimmed);
        self.models_dir = trimmed.clone();
        if let Some(mut child) = self.spawned_host.take() {
            let _ = child.kill();
            let _ = child.wait();
            if std::env::var("WININFER_NO_HOST_AUTOSTART").as_deref() != Ok("1") {
                self.ensure_host_running();
            }
            self.refresh_status();
            self.refresh_local_models();
            format!("Downloads now save to {trimmed}")
        } else {
            self.refresh_local_models();
            format!("Saved {trimmed} (restart external wininfer-host to apply)")
        }
    }

    /// Ensures a local `wininfer-host` control daemon is running on `127.0.0.1:8787`.
    pub fn ensure_host_running(&mut self) {
        if let Some(c) = self.spawned_host.as_mut() {
            match c.try_wait() {
                Ok(None) => return, // still running
                _ => self.spawned_host = None,
            }
        }
        let probe = self
            .host_addr
            .parse::<std::net::SocketAddr>()
            .ok()
            .and_then(|a| TcpStream::connect_timeout(&a, Duration::from_millis(200)).ok());
        if probe.is_some() {
            if !self.status.reachable {
                if let Ok(tok) = std::fs::read_to_string(&self.host_token_file) {
                    let t = tok.trim();
                    if !t.is_empty() {
                        self.host_token = t.to_string();
                    }
                }
                self.refresh_status();
                self.refresh_local_models();
            }
            return;
        }
        let host_exe = [
            PathBuf::from(r"D:\WinInfer\editor\target\release\wininfer-host.exe"),
            PathBuf::from(r"D:\WinInfer\editor\target\debug\wininfer-host.exe"),
        ]
        .into_iter()
        .find(|p| p.exists());
        let Some(exe) = host_exe else {
            self.hf_status_msg = "wininfer-host.exe not built yet".to_string();
            return;
        };
        let mut cmd = Command::new(exe);
        cmd.arg("--bind")
            .arg(&self.host_addr)
            .arg("--no-autostart")
            .arg("--token-file")
            .arg(&self.host_token_file)
            .arg("--models-dir")
            .arg(&self.models_dir)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        if let Ok(child) = cmd.spawn() {
            self.spawned_host = Some(child);
            thread::sleep(Duration::from_millis(250));
            if let Ok(tok) = std::fs::read_to_string(&self.host_token_file) {
                let t = tok.trim();
                if !t.is_empty() {
                    self.host_token = t.to_string();
                }
            }
            self.hf_status_msg = "Started wininfer-host daemon".to_string();
            self.refresh_status();
            self.refresh_local_models();
        }
    }

    pub fn poll(&mut self) {
        let mut auto_inspect: Option<String> = None;
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                HubMsg::Status(Ok(s)) => {
                    let became_reachable = !self.status.reachable && s.reachable;
                    let was_downloading = self.status.active_download.as_ref().is_some_and(|d| !d.done);
                    let now_done = s.active_download.as_ref().is_some_and(|d| d.done);
                    self.status = s;
                    if was_downloading && now_done {
                        self.hf_status_msg = "Download complete. Available under My Models.".to_string();
                        self.refresh_local_models();
                    }
                    self.busy = false;
                    if became_reachable {
                        self.refresh_local_models();
                    }
                }
                HubMsg::Status(Err(e)) => {
                    self.status.reachable = false;
                    self.status.error = Some(e);
                    self.busy = false;
                }
                HubMsg::LocalModels(Ok(list)) => {
                    self.local_models = list;
                    self.busy = false;
                }
                HubMsg::LocalModels(Err(e)) => {
                    self.hf_status_msg = e;
                    self.busy = false;
                }
                HubMsg::HfSearch(Ok(list)) => {
                    self.hf_searching = false;
                    self.hf_search_error = None;
                    self.hf_status_msg = format!("{} model(s)", list.len());
                    let exact = self.hf_last_exact_repo.clone();
                    if let Some(first) = list.first() {
                        let is_exact_hit = exact
                            .as_deref()
                            .is_some_and(|ex| first.id.eq_ignore_ascii_case(ex));
                        if is_exact_hit || list.len() == 1 || self.hf_selected_repo.is_none() {
                            auto_inspect = Some(first.id.clone());
                        }
                    }
                    self.hf_results = list;
                    self.busy = false;
                }
                HubMsg::HfSearch(Err(e)) => {
                    self.hf_searching = false;
                    self.hf_search_error = Some(e.clone());
                    self.hf_status_msg = e;
                    self.busy = false;
                }
                HubMsg::HfRepo(Ok(detail)) => {
                    self.hf_loading_repo = None;
                    self.hf_selected_repo = Some(detail);
                    self.busy = false;
                }
                HubMsg::HfRepo(Err(e)) => {
                    self.hf_loading_repo = None;
                    self.hf_status_msg = e;
                    self.busy = false;
                }
                HubMsg::ActionNote(note) => {
                    self.hf_status_msg = note;
                    self.busy = false;
                }
            }
        }
        if let Some(repo) = auto_inspect {
            let already = self
                .hf_selected_repo
                .as_ref()
                .is_some_and(|d| d.id.eq_ignore_ascii_case(&repo))
                || self
                    .hf_loading_repo
                    .as_deref()
                    .is_some_and(|r| r.eq_ignore_ascii_case(&repo));
            if !already {
                self.inspect_hf_repo(&repo);
            }
        }
        if self.status.reachable && self.local_models.is_empty() && self.models_retry_at.elapsed() >= Duration::from_secs(3) {
            self.models_retry_at = Instant::now();
            self.refresh_local_models();
        }
        let interval = if self.is_active() {
            Duration::from_millis(450)
        } else if self.show_models_tab || self.show_backend_popover {
            Duration::from_secs(3)
        } else if !self.status.reachable {
            Duration::from_secs(2)
        } else {
            Duration::from_secs(10)
        };
        if self.last_poll.elapsed() >= interval {
            self.last_poll = Instant::now();
            self.refresh_status();
        }
    }

    fn reload_token(&mut self) {
        if let Ok(tok) = std::fs::read_to_string(&self.host_token_file) {
            let t = tok.trim();
            if !t.is_empty() && t != self.host_token {
                self.host_token = t.to_string();
            }
        }
    }

    pub fn refresh_status(&mut self) {
        if !self.status.reachable {
            self.reload_token();
        }
        let addr = self.host_addr.clone();
        let tok = self.host_token.clone();
        let tx = self.tx.clone();
        thread::spawn(move || {
            let res = http_json(&addr, "GET", "/control/status", &tok, None).map(|v| parse_status(&v));
            let _ = tx.send(HubMsg::Status(res));
        });
    }

    pub fn refresh_local_models(&mut self) {
        let addr = self.host_addr.clone();
        let tok = self.host_token.clone();
        let tx = self.tx.clone();
        thread::spawn(move || {
            let res = http_json(&addr, "GET", "/control/models", &tok, None).map(|v| {
                v.get("models")
                    .and_then(|a| a.as_array())
                    .map(|arr| arr.iter().map(parse_local_model).collect())
                    .unwrap_or_default()
            });
            let _ = tx.send(HubMsg::LocalModels(res));
        });
    }

    pub fn start_mock(&mut self) {
        self.ensure_host_running();
        self.busy = true;
        let payload = json!({
            "mock": true,
            "threads": self.cfg_threads,
            "max_seq": self.cfg_max_seq,
            "enable_cuda": self.cfg_cuda,
        });
        self.post_control("/control/load", payload);
    }

    pub fn quick_load_first(&mut self, selected_model: &mut String) {
        self.ensure_host_running();
        let target = self
            .local_models
            .iter()
            .find(|m| (m.role == "model" || m.role == "shard") && m.compat != "unsupported")
            .cloned();
        if let Some(m) = target {
            *selected_model = m.id.clone();
            self.load_local(&m);
        } else {
            self.refresh_local_models();
            self.show_models_tab = true;
            self.models_tab_focused = true;
            self.hub_section = HubSection::Discover;
        }
    }

    pub fn load_local(&mut self, model: &LocalModel) {
        self.ensure_host_running();
        self.busy = true;
        let moe_topk = match self.cfg_speed {
            1 => Value::from(6u32),
            2 => Value::from(5u32),
            3 => Value::from(4u32),
            _ => Value::Null,
        };
        let payload = json!({
            "mock": false,
            "shards": model.shards,
            "mtp": model.mtp_sidecar,
            "threads": self.cfg_threads,
            "max_seq": self.cfg_max_seq,
            "enable_cuda": self.cfg_cuda,
            "moe_topk": moe_topk,
            "moe_topk_profile": Value::Null,
        });
        self.post_control("/control/load", payload);
    }

    pub fn post_control(&mut self, path: &str, body: Value) {
        let addr = self.host_addr.clone();
        let tok = self.host_token.clone();
        let path_s = path.to_string();
        let tx = self.tx.clone();
        self.busy = true;
        thread::spawn(move || {
            let res = http_json(&addr, "POST", &path_s, &tok, Some(&body)).map(|v| parse_status(&v));
            let _ = tx.send(HubMsg::Status(res));
        });
    }

    pub fn delete_local(&mut self, model: &LocalModel) {
        self.confirm_delete_id = None;
        self.busy = true;
        self.hf_status_msg = format!("Deleting {}...", model.display_name);
        let addr = self.host_addr.clone();
        let tok = self.host_token.clone();
        let shards = model.shards.clone();
        let tx = self.tx.clone();
        thread::spawn(move || {
            let body = json!({ "shards": shards });
            let res = http_json(&addr, "POST", "/control/models/delete", &tok, Some(&body)).map(|v| {
                v.get("models")
                    .and_then(|a| a.as_array())
                    .map(|arr| arr.iter().map(parse_local_model).collect())
                    .unwrap_or_default()
            });
            let _ = tx.send(HubMsg::LocalModels(res));
        });
    }

    pub fn search_hf(&mut self) {
        self.ensure_host_running();
        self.reload_token();
        self.busy = true;
        self.hf_searching = true;
        self.hf_search_error = None;
        self.hf_auto_searched = true;
        self.hf_last_exact_repo = extract_exact_repo(&self.hf_query);
        self.hf_status_msg = "Searching Hugging Face…".to_string();
        let addr = self.host_addr.clone();
        let tok = self.host_token.clone();
        let q = self.hf_query.clone();
        let tx = self.tx.clone();
        thread::spawn(move || {
            let body = json!({"query": q, "limit": 30});
            let res = http_json(&addr, "POST", "/control/hf/search", &tok, Some(&body)).map(|v| {
                v.get("results")
                    .and_then(|a| a.as_array())
                    .map(|arr| {
                        arr.iter()
                            .map(|x| HfSearchItem {
                                id: x.get("id").and_then(|s| s.as_str()).unwrap_or("").to_string(),
                                downloads: x.get("downloads").and_then(|n| n.as_u64()).unwrap_or(0),
                                likes: x.get("likes").and_then(|n| n.as_u64()).unwrap_or(0),
                                pipeline_tag: x
                                    .get("pipeline_tag")
                                    .and_then(|s| s.as_str())
                                    .map(str::to_string),
                                tags: x
                                    .get("tags")
                                    .and_then(|a| a.as_array())
                                    .map(|t| {
                                        t.iter()
                                            .filter_map(|s| s.as_str().map(str::to_string))
                                            .collect()
                                    })
                                    .unwrap_or_default(),
                                gated: x.get("gated").and_then(|b| b.as_bool()).unwrap_or(false),
                                compat: x
                                    .get("compat")
                                    .and_then(|s| s.as_str())
                                    .unwrap_or("unknown")
                                    .to_string(),
                            })
                            .collect()
                    })
                    .unwrap_or_default()
            });
            let _ = tx.send(HubMsg::HfSearch(res));
        });
    }

    pub fn inspect_hf_repo(&mut self, repo_id: &str) {
        self.ensure_host_running();
        self.reload_token();
        self.busy = true;
        self.hf_loading_repo = Some(repo_id.to_string());
        self.hf_status_msg = format!("Loading {repo_id}…");
        let addr = self.host_addr.clone();
        let tok = self.host_token.clone();
        let repo = repo_id.to_string();
        let tx = self.tx.clone();
        thread::spawn(move || {
            let body = json!({"repo_id": repo});
            let res = http_json(&addr, "POST", "/control/hf/repo", &tok, Some(&body)).map(|v| {
                let groups = v
                    .get("groups")
                    .and_then(|a| a.as_array())
                    .map(|arr| {
                        arr.iter()
                            .map(|g| {
                                let files = g.get("files").and_then(|f| f.as_array());
                                let first = files.and_then(|a| a.first());
                                let first_file = first
                                    .and_then(|f| f.get("rfilename"))
                                    .and_then(|s| s.as_str())
                                    .unwrap_or("")
                                    .to_string();
                                let first_sha = first
                                    .and_then(|f| f.get("sha256"))
                                    .and_then(|s| s.as_str())
                                    .map(str::to_string);
                                let role = first
                                    .and_then(|f| f.get("role"))
                                    .and_then(|s| s.as_str())
                                    .unwrap_or("model")
                                    .to_string();
                                HfGroup {
                                    key: g.get("key").and_then(|s| s.as_str()).unwrap_or("").to_string(),
                                    label: g.get("label").and_then(|s| s.as_str()).unwrap_or("").to_string(),
                                    quant: g.get("quant").and_then(|s| s.as_str()).map(str::to_string),
                                    role,
                                    total_bytes: g.get("total_bytes").and_then(|n| n.as_u64()).unwrap_or(0),
                                    first_file,
                                    first_sha,
                                    file_count: files.map_or(0, |a| a.len()),
                                    compat: g.get("compat").and_then(|s| s.as_str()).unwrap_or("unknown").to_string(),
                                    fit: g.get("fit").and_then(|s| s.as_str()).unwrap_or("tight").to_string(),
                                }
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                HfRepoDetail {
                    id: v.get("id").and_then(|s| s.as_str()).unwrap_or("").to_string(),
                    sha: v.get("sha").and_then(|s| s.as_str()).map(str::to_string),
                    license: v.get("license").and_then(|s| s.as_str()).map(str::to_string),
                    arch: v.get("arch_hint").and_then(|s| s.as_str()).unwrap_or("unknown").to_string(),
                    gated: v.get("gated").and_then(|b| b.as_bool()).unwrap_or(false),
                    compat: v.get("compat").and_then(|s| s.as_str()).unwrap_or("unknown").to_string(),
                    groups,
                }
            });
            let _ = tx.send(HubMsg::HfRepo(res));
        });
    }

    pub fn download_hf_group(&mut self, repo_id: &str, group_key: &str) {
        let addr = self.host_addr.clone();
        let tok = self.host_token.clone();
        let body = json!({"repo_id": repo_id, "group_key": group_key});
        let tx = self.tx.clone();
        let key = group_key.to_string();
        self.hf_status_msg = format!("Preparing download of {key}…");
        thread::spawn(move || {
            let res = http_json(&addr, "POST", "/control/hf/download", &tok, Some(&body));
            let note = match res {
                Ok(v) => {
                    let plan = v.get("plan");
                    let n = plan
                        .and_then(|p| p.get("items"))
                        .and_then(|a| a.as_array())
                        .map_or(1, |a| a.len());
                    let total = plan
                        .and_then(|p| p.get("total_bytes"))
                        .and_then(|x| x.as_u64())
                        .unwrap_or(0);
                    let notes: Vec<String> = plan
                        .and_then(|p| p.get("notes"))
                        .and_then(|a| a.as_array())
                        .map(|a| a.iter().filter_map(|s| s.as_str().map(str::to_string)).collect())
                        .unwrap_or_default();
                    let mut s = format!("Downloading {key}: {n} file(s), {}", format_bytes(total));
                    for x in notes {
                        s.push_str(" · ");
                        s.push_str(&x);
                    }
                    s
                }
                Err(e) => format!("Download error: {e}"),
            };
            let _ = tx.send(HubMsg::ActionNote(note));
        });
        self.last_poll = Instant::now() - Duration::from_secs(5);
    }

    pub fn cancel_download(&mut self) {
        let addr = self.host_addr.clone();
        let tok = self.host_token.clone();
        let tx = self.tx.clone();
        thread::spawn(move || {
            let _ = http_json(&addr, "POST", "/control/hf/cancel", &tok, Some(&json!({})));
            let _ = tx.send(HubMsg::ActionNote("Cancelled download".to_string()));
        });
    }
}

fn extract_exact_repo(raw: &str) -> Option<String> {
    let mut s = raw.trim().trim_matches('"').trim_matches('\'').trim();
    for prefix in [
        "https://huggingface.co/",
        "http://huggingface.co/",
        "https://www.huggingface.co/",
        "http://www.huggingface.co/",
        "huggingface.co/",
    ] {
        if let Some(rest) = s
            .get(..prefix.len())
            .filter(|h| h.eq_ignore_ascii_case(prefix))
            .and_then(|_| s.get(prefix.len()..))
        {
            s = rest;
            break;
        }
    }
    if let Some((before, _)) = s.split_once(['?', '#']) {
        s = before;
    }
    let parts: Vec<&str> = s.trim_matches('/').split('/').filter(|p| !p.is_empty()).collect();
    let ok = |seg: &str| {
        !seg.is_empty()
            && seg != "."
            && seg != ".."
            && seg
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    };
    if parts.len() >= 2
        && ok(parts[0])
        && ok(parts[1])
        && (parts.len() == 2
            || matches!(parts[2], "tree" | "blob" | "resolve" | "discussions" | "commits"))
    {
        Some(format!("{}/{}", parts[0], parts[1]))
    } else {
        None
    }
}

fn split_repo_id(id: &str) -> (&str, &str) {
    id.split_once('/').unwrap_or(("", id))
}

fn open_url_in_browser(url: &str) {
    #[cfg(target_os = "windows")]
    {
        let _ = Command::new("cmd").args(["/C", "start", "", url]).spawn();
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = Command::new("xdg-open").arg(url).spawn();
    }
}

fn format_eta(secs: f64) -> String {
    if secs <= 0.0 || !secs.is_finite() {
        return "--".to_string();
    }
    let s = secs as u64;
    if s >= 3600 {
        format!("{}h {:02}m", s / 3600, (s % 3600) / 60)
    } else if s >= 60 {
        format!("{}m {:02}s", s / 60, s % 60)
    } else {
        format!("{s}s")
    }
}

fn http_json(
    addr: &str,
    method: &str,
    path: &str,
    token: &str,
    body: Option<&Value>,
) -> Result<Value, String> {
    let body_str = body
        .map(|v| serde_json::to_string(v).unwrap_or_else(|_| "{}".into()))
        .unwrap_or_default();
    let mut stream = TcpStream::connect(addr).map_err(|e| format!("host unreachable: {e}"))?;
    let timeout_secs = if path.starts_with("/control/hf/") { 25 } else { 12 };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(timeout_secs)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_str}",
        body_str.len()
    );
    stream
        .write_all(req.as_bytes())
        .and_then(|_| stream.flush())
        .map_err(|e| format!("write error: {e}"))?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader
        .read_line(&mut status_line)
        .map_err(|e| format!("read status error: {e}"))?;
    let code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let mut content_len = 0usize;
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h).unwrap_or(0) == 0 || h.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut raw = vec![0u8; content_len];
    if content_len > 0 {
        reader
            .read_exact(&mut raw)
            .map_err(|e| format!("read body error: {e}"))?;
    } else {
        let _ = reader.read_to_end(&mut raw);
    }
    let val: Value = serde_json::from_slice(&raw).unwrap_or(json!({}));
    if code >= 400 {
        let msg = val
            .get("error")
            .and_then(|e| e.get("message"))
            .and_then(|m| m.as_str())
            .unwrap_or("request failed");
        return Err(format!("HTTP {code}: {msg}"));
    }
    Ok(val)
}

fn parse_status(v: &Value) -> HostStatus {
    let active_download = v.get("active_download").and_then(|d| {
        if d.is_null() {
            return None;
        }
        Some(DownloadInfo {
            filename: d.get("filename").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            bytes_done: d.get("bytes_done").and_then(|x| x.as_u64()).unwrap_or(0),
            total_bytes: d.get("total_bytes").and_then(|x| x.as_u64()).unwrap_or(0),
            speed_bps: d.get("speed_bps").and_then(|x| x.as_u64()).unwrap_or(0),
            eta_s: d.get("eta_s").and_then(|x| x.as_f64()).unwrap_or(0.0),
            done: d.get("done").and_then(|x| x.as_bool()).unwrap_or(false),
            error: d.get("error").and_then(|x| x.as_str()).map(str::to_string),
            file_index: d.get("file_index").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
            file_count: d.get("file_count").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
            overall_done: d.get("overall_done").and_then(|x| x.as_u64()).unwrap_or(0),
            overall_total: d.get("overall_total").and_then(|x| x.as_u64()).unwrap_or(0),
        })
    });
    HostStatus {
        reachable: true,
        state: v.get("state").and_then(|x| x.as_str()).unwrap_or("stopped").to_string(),
        model: v.get("model").and_then(|x| x.as_str()).unwrap_or("").to_string(),
        mock: v.get("mock").and_then(|x| x.as_bool()).unwrap_or(false),
        load_ms: v.get("load_ms").and_then(|x| x.as_u64()).unwrap_or(0),
        rss_mb: v.get("rss_mb").and_then(|x| x.as_f64()).unwrap_or(0.0),
        total_ram_mib: v.get("total_ram_mib").and_then(|x| x.as_u64()).unwrap_or(0),
        free_ram_mib: v.get("free_ram_mib").and_then(|x| x.as_u64()).unwrap_or(0),
        tok_s_last: v.get("tok_s_last").and_then(|x| x.as_f64()).unwrap_or(0.0),
        threads: v.get("threads").and_then(|x| x.as_u64()).unwrap_or(6) as u32,
        max_seq: v.get("max_seq").and_then(|x| x.as_u64()).unwrap_or(16384) as u32,
        enable_cuda: v.get("enable_cuda").and_then(|x| x.as_bool()).unwrap_or(false),
        error: v.get("error").and_then(|x| x.as_str()).map(str::to_string),
        logs: v
            .get("logs")
            .and_then(|a| a.as_array())
            .map(|arr| arr.iter().filter_map(|s| s.as_str().map(str::to_string)).collect())
            .unwrap_or_default(),
        active_download,
    }
}

fn parse_local_model(v: &Value) -> LocalModel {
    LocalModel {
        id: v.get("id").and_then(|x| x.as_str()).unwrap_or("").to_string(),
        display_name: v.get("display_name").and_then(|x| x.as_str()).unwrap_or("").to_string(),
        role: v.get("role").and_then(|x| x.as_str()).unwrap_or("model").to_string(),
        arch: v.get("arch").and_then(|x| x.as_str()).unwrap_or("unknown").to_string(),
        total_bytes: v.get("total_bytes").and_then(|x| x.as_u64()).unwrap_or(0),
        shards: v
            .get("shards")
            .and_then(|a| a.as_array())
            .map(|arr| arr.iter().filter_map(|s| s.as_str().map(str::to_string)).collect())
            .unwrap_or_default(),
        mtp_sidecar: v.get("mtp_sidecar").and_then(|x| x.as_str()).map(str::to_string),
        compat: v.get("compat").and_then(|x| x.as_str()).unwrap_or("unknown").to_string(),
        fit: v.get("fit").and_then(|x| x.as_str()).unwrap_or("tight").to_string(),
        note: v.get("note").and_then(|x| x.as_str()).map(str::to_string),
        resident_bytes: v.get("resident_bytes").and_then(|x| x.as_u64()).unwrap_or(0),
    }
}

pub fn format_bytes(b: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    if b as f64 >= GIB {
        format!("{:.1} GB", b as f64 / GIB)
    } else if b as f64 >= MIB {
        format!("{:.0} MB", b as f64 / MIB)
    } else {
        format!("{b} B")
    }
}

fn state_dot_color(st: &HostStatus, preset: ThemePreset) -> Color32 {
    if !st.reachable {
        return theme::TEXT_DIM();
    }
    match st.state.as_str() {
        "ready" => theme::SUCCESS(),
        "generating" | "starting" | "loading" => preset.warn_color(),
        "error" => theme::REMOVED(),
        _ => theme::TEXT_MUTED(),
    }
}

fn chip(ui: &mut Ui, label: &str, col: Color32) {
    let bg = Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 30);
    egui::Frame::new()
        .fill(bg)
        .stroke(Stroke::new(0.6_f32, col.gamma_multiply(0.75)))
        .corner_radius(CornerRadius::same(99))
        .inner_margin(Margin::symmetric(6, 1))
        .show(ui, |ui| {
            ui.label(RichText::new(label).font(theme::ui_font(9.5)).color(col));
        });
}

fn compat_color(c: &str, preset: ThemePreset) -> (&'static str, Color32) {
    match c {
        "compatible" => ("Compatible", theme::SUCCESS()),
        "partial" => ("Partial", preset.warn_color()),
        "unsupported" => ("Unsupported", theme::REMOVED()),
        _ => ("Check arch", theme::TEXT_MUTED()),
    }
}

fn fit_color(f: &str, preset: ThemePreset) -> (&'static str, Color32) {
    match f {
        "fits" => ("Fits RAM", theme::SUCCESS()),
        "tight" => ("Tight", preset.warn_color()),
        "wont_fit" => ("Too large", theme::REMOVED()),
        _ => ("?", theme::TEXT_MUTED()),
    }
}

fn pretty_pipeline(tag: &str) -> &'static str {
    match tag {
        "image-text-to-text" => "Vision + Text",
        "text-generation" => "Text Gen",
        "text2text-generation" => "Text2Text",
        "feature-extraction" => "Embedding",
        "visual-question-answering" => "VQA",
        _ => "LLM",
    }
}

fn format_count(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

fn hub_seg_pill(ui: &mut Ui, label: &str, active: bool, preset: ThemePreset) -> egui::Response {
    let fill = if active {
        preset.accent_color()
    } else {
        theme::GLASS_FILL()
    };
    let text_col = if active {
        theme::ACCENT_PILL_TEXT()
    } else {
        theme::TEXT_MUTED()
    };
    let stroke = if active {
        Stroke::NONE
    } else {
        Stroke::new(0.6_f32, theme::GLASS_BORDER())
    };
    ui.add(
        egui::Button::new(RichText::new(label).font(theme::ui_font(10.5)).color(text_col))
            .fill(fill)
            .stroke(stroke)
            .corner_radius(CornerRadius::same(7))
            .min_size(egui::vec2(0.0, 24.0)),
    )
}

fn hub_glass_btn(ui: &mut Ui, label: &str) -> egui::Response {
    ui.add(
        egui::Button::new(
            RichText::new(label)
                .font(theme::ui_font(10.5))
                .color(theme::TEXT_PRIMARY()),
        )
        .fill(theme::GLASS_FILL_STRONG())
        .stroke(Stroke::new(0.6_f32, theme::GLASS_BORDER_BRIGHT()))
        .corner_radius(CornerRadius::same(7))
        .min_size(egui::vec2(0.0, 25.0)),
    )
}

fn hub_accent_btn(ui: &mut Ui, label: &str, preset: ThemePreset) -> egui::Response {
    ui.add(
        egui::Button::new(
            RichText::new(label)
                .font(theme::ui_font(10.5))
                .strong()
                .color(theme::ACCENT_PILL_TEXT()),
        )
        .fill(preset.accent_color())
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(7))
        .min_size(egui::vec2(0.0, 25.0)),
    )
}

/// Renders the compact backend status badge inside the Right Agent Panel header + popover.
pub fn render_backend_badge(hub: &mut HubState, ui: &mut Ui, preset: ThemePreset) -> Rect {
    let dot = state_dot_color(&hub.status, preset);
    let label = hub.status.short_label();
    let fr = egui::Frame::new()
        .fill(theme::DARK_CODE_BOX())
        .stroke(Stroke::new(0.7_f32, theme::GLASS_BORDER()))
        .corner_radius(CornerRadius::same(99))
        .inner_margin(Margin::symmetric(7, 2))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                let (dr, _) = ui.allocate_exact_size(egui::vec2(6.0, 6.0), Sense::hover());
                ui.painter().circle_filled(dr.center(), 3.0, dot);
                ui.label(RichText::new(label).font(theme::ui_font(9.5)).color(dot));
            });
        });
    let resp = fr.response.interact(Sense::click());
    let resp_rect = resp.rect;
    if resp.hovered() {
        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
    }
    if resp.on_hover_text("Backend lifecycle, threads & logs").clicked() {
        hub.show_backend_popover = !hub.show_backend_popover;
        if hub.show_backend_popover {
            hub.refresh_status();
        }
    }
    resp_rect
}

pub fn render_backend_popover(hub: &mut HubState, ctx: &egui::Context, preset: ThemePreset, anchor: Rect) {
    if !hub.show_backend_popover {
        return;
    }
    let pos = egui::pos2((anchor.right() - 270.0).max(16.0), anchor.bottom() + 6.0);
    egui::Area::new(egui::Id::new("backend_control_popover"))
        .order(egui::Order::Foreground)
        .fixed_pos(pos)
        .show(ctx, |ui| {
            egui::Frame::new()
                .fill(preset.panel_color())
                .stroke(Stroke::new(1.0_f32, preset.border_color()))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(Margin::same(12))
                .show(ui, |ui| {
                    ui.set_width(256.0);
                    ui.horizontal(|ui| {
                        draw_icon(ui, Icon::Cpu, 13.0, preset.purple_color());
                        ui.label(
                            RichText::new("WinInfer Backend")
                                .font(theme::ui_font(12.0))
                                .strong()
                                .color(theme::TEXT_PRIMARY()),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if icon_button(
                                ui,
                                Icon::Close,
                                18.0,
                                10.0,
                                Color32::TRANSPARENT,
                                theme::GLASS_FILL_HOVER(),
                                Stroke::NONE,
                                theme::TEXT_MUTED(),
                                4.0,
                            )
                            .clicked()
                            {
                                hub.show_backend_popover = false;
                            }
                        });
                    });
                    ui.add_space(4.0);
                    let dot = state_dot_color(&hub.status, preset);
                    ui.horizontal(|ui| {
                        chip(ui, hub.status.short_label(), dot);
                        if hub.status.tok_s_last > 0.0 {
                            ui.label(
                                RichText::new(format!("{:.1} tok/s", hub.status.tok_s_last))
                                    .font(theme::code_font(10.5))
                                    .color(theme::TEXT_BODY()),
                            );
                        }
                        if hub.status.load_ms > 0 {
                            ui.label(
                                RichText::new(format!("load {}ms", hub.status.load_ms))
                                    .font(theme::code_font(10.0))
                                    .color(theme::TEXT_MUTED()),
                            );
                        }
                    });
                    if !hub.status.model.is_empty() || hub.status.rss_mb > 0.0 {
                        ui.label(
                            RichText::new(format!(
                                "model: {} · host {:.0} MB · free {:.1} GB",
                                if hub.status.model.is_empty() { "none" } else { &hub.status.model },
                                hub.status.rss_mb,
                                hub.status.free_ram_mib as f64 / 1024.0
                            ))
                            .font(theme::code_font(9.5))
                            .color(theme::TEXT_MUTED()),
                        );
                    }
                    if hub.status.reachable && hub.status.free_ram_mib > 0 && hub.status.free_ram_mib < 2500 {
                        ui.add_space(2.0);
                        ui.label(
                            RichText::new(format!(
                                "Low RAM ({} MiB free) — close browser tabs or use Q2_K/Q3_K to avoid paging slowdown",
                                hub.status.free_ram_mib
                            ))
                            .font(theme::ui_font(9.5))
                            .color(preset.warn_color()),
                        );
                    }
                    if let Some(ref err) = hub.status.error {
                        ui.add_space(2.0);
                        ui.label(RichText::new(err).font(theme::ui_font(10.0)).color(theme::REMOVED()));
                    }
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        let first_runnable = hub
                            .local_models
                            .iter()
                            .find(|m| (m.role == "model" || m.role == "shard") && m.compat != "unsupported")
                            .cloned();
                        if let Some(ref m) = first_runnable {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new("Load Model")
                                            .font(theme::ui_font(10.5))
                                            .color(theme::ACCENT_PILL_TEXT()),
                                    )
                                    .fill(preset.accent_color()),
                                )
                                .on_hover_text(format!("Load {}", m.display_name))
                                .clicked()
                            {
                                hub.load_local(m);
                            }
                        }
                        if ui.button("Start Mock").clicked() {
                            hub.start_mock();
                        }
                        if ui
                            .button(if matches!(hub.status.state.as_str(), "ready" | "generating") {
                                "Unload"
                            } else {
                                "Stop"
                            })
                            .clicked()
                        {
                            hub.post_control("/control/stop", json!({}));
                        }
                        if ui.button("Restart").clicked() {
                            hub.post_control("/control/restart", json!({}));
                        }
                    });
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Threads:").font(theme::ui_font(10.5)).color(theme::TEXT_MUTED()));
                        for t in [4u32, 6, 8] {
                            let sel = hub.cfg_threads == t;
                            if ui.selectable_label(sel, format!("{t}")).clicked() {
                                hub.cfg_threads = t;
                                hub.cfg_hw_dirty = true;
                            }
                        }
                        if ui.checkbox(&mut hub.cfg_cuda, "CUDA").changed() {
                            hub.cfg_hw_dirty = true;
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("MoE:").font(theme::ui_font(10.5)).color(theme::TEXT_MUTED()));
                        for (idx, lbl) in [(0u8, "Exact"), (1u8, "Bal"), (2u8, "Turbo"), (3u8, "Ultra")] {
                            if ui.selectable_label(hub.cfg_speed == idx, lbl).clicked() {
                                hub.cfg_speed = idx;
                                hub.cfg_hw_dirty = true;
                            }
                        }
                    });
                    ui.add_space(4.0);
                    if ui.button("Open Models Hub…").clicked() {
                        hub.show_models_tab = true;
                        hub.models_tab_focused = true;
                        hub.show_backend_popover = false;
                        hub.refresh_local_models();
                    }
                    if !hub.status.logs.is_empty() {
                        ui.separator();
                        ui.label(RichText::new("LOGS").font(theme::ui_font(9.5)).color(theme::TEXT_MUTED()));
                        ScrollArea::vertical()
                            .id_salt("host_logs_scroll")
                            .max_height(100.0)
                            .stick_to_bottom(true)
                            .show(ui, |ui| {
                                for line in hub.status.logs.iter().rev().take(24).rev() {
                                    ui.label(
                                        RichText::new(line)
                                            .font(theme::code_font(9.5))
                                            .color(theme::TEXT_MUTED()),
                                    );
                                }
                            });
                    }
                });
        });
}

// ════════════════════════════════════════════════════════════════════════════════════════════
// LM Studio-style Models Hub
// ════════════════════════════════════════════════════════════════════════════════════════════

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HfModality {
    All,
    Llm,
    Image,
    Video,
    Model3d,
}

#[derive(Clone, Copy)]
enum BrandKind {
    Qwen,
    DeepSeek,
    Llama,
    Mistral,
    Gemma,
    HuggingFace,
    Image,
    Video,
    Model3d,
    Unsloth,
    DefaultAi,
}

fn model_brand_badge(id: &str) -> (Color32, BrandKind, &'static str) {
    let l = id.to_ascii_lowercase();
    if l.contains("qwen") {
        (Color32::from_rgb(0x10, 0xB9, 0x81), BrandKind::Qwen, "Q")
    } else if l.contains("deepseek") {
        (Color32::from_rgb(0x0E, 0xA5, 0xE9), BrandKind::DeepSeek, "D")
    } else if l.contains("llama") || l.contains("meta") {
        (Color32::from_rgb(0x3B, 0x82, 0xF6), BrandKind::Llama, "L")
    } else if l.contains("mistral") || l.contains("mixtral") {
        (Color32::from_rgb(0xF9, 0x73, 0x16), BrandKind::Mistral, "M")
    } else if l.contains("gemma") || l.contains("google") {
        (Color32::from_rgb(0x63, 0x66, 0xF1), BrandKind::Gemma, "G")
    } else if l.contains("smol") || l.contains("hugging") {
        (Color32::from_rgb(0xEA, 0xB3, 0x08), BrandKind::HuggingFace, "HF")
    } else if l.contains("flux") || l.contains("diffusion") || l.contains("sdxl") || l.contains("sd") {
        (Color32::from_rgb(0xEC, 0x48, 0x99), BrandKind::Image, "SD")
    } else if l.contains("hunyuan") || l.contains("trellis") || l.contains("tripo") || l.contains("3d") {
        (Color32::from_rgb(0x14, 0xB8, 0xA6), BrandKind::Model3d, "3D")
    } else if l.contains("wan") || l.contains("ltx") || l.contains("video") {
        (Color32::from_rgb(0xF4, 0x3F, 0x5E), BrandKind::Video, "V")
    } else if l.contains("unsloth") {
        (Color32::from_rgb(0x22, 0xC5, 0x5E), BrandKind::Unsloth, "U")
    } else {
        (Color32::from_rgb(0x10, 0xB9, 0x81), BrandKind::DefaultAi, "AI")
    }
}

fn paint_org_avatar(painter: &egui::Painter, rect: Rect, id: &str) {
    let (col, kind, fallback) = model_brand_badge(id);
    let r = (rect.width() * 0.26).clamp(6.0, 12.0) as u8;
    // Vivid solid badge so every AI logo pops clearly in both Light and Dark modes
    painter.rect_filled(rect, CornerRadius::same(r), col);
    painter.line_segment(
        [
            egui::pos2(rect.left() + r as f32 * 0.7, rect.top() + 1.0),
            egui::pos2(rect.right() - r as f32 * 0.7, rect.top() + 1.0),
        ],
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 110)),
    );
    let c = rect.center();
    let s = rect.width().min(rect.height()) * 0.30;
    let white = Color32::WHITE;
    match kind {
        BrandKind::Qwen => {
            // Crisp hexagonal diamond spark emblem (Qwen identity)
            let pts: Vec<egui::Pos2> = (0..6)
                .map(|i| {
                    let a = (i as f32) * std::f32::consts::FRAC_PI_3 - std::f32::consts::FRAC_PI_2;
                    c + egui::vec2(a.cos() * s, a.sin() * s)
                })
                .collect();
            painter.add(egui::Shape::convex_polygon(pts, Color32::from_rgba_unmultiplied(255, 255, 255, 42), Stroke::new(1.6_f32, white)));
            painter.circle_filled(c, s * 0.36, white);
        }
        BrandKind::DeepSeek => {
            // Stylized ocean wave arc + eye dot
            painter.circle_stroke(c + egui::vec2(0.0, s * 0.1), s * 0.78, Stroke::new(1.7_f32, white));
            painter.circle_filled(c + egui::vec2(s * 0.32, -s * 0.12), s * 0.20, white);
            painter.line_segment([c + egui::vec2(-s * 0.55, s * 0.35), c + egui::vec2(s * 0.45, s * 0.15)], Stroke::new(1.6_f32, white));
        }
        BrandKind::Llama => {
            // Meta-style twin infinity rings
            let d = s * 0.44;
            painter.circle_stroke(c - egui::vec2(d, 0.0), s * 0.44, Stroke::new(1.7_f32, white));
            painter.circle_stroke(c + egui::vec2(d, 0.0), s * 0.44, Stroke::new(1.7_f32, white));
        }
        BrandKind::Mistral => {
            // Iconic stepped 3-column M mark
            let bw = s * 0.42;
            painter.rect_filled(Rect::from_center_size(c + egui::vec2(-s * 0.52, 0.0), egui::vec2(bw, s * 1.45)), CornerRadius::same(1), white);
            painter.rect_filled(Rect::from_center_size(c + egui::vec2(0.0, s * 0.18), egui::vec2(bw, s * 1.05)), CornerRadius::same(1), white);
            painter.rect_filled(Rect::from_center_size(c + egui::vec2(s * 0.52, 0.0), egui::vec2(bw, s * 1.45)), CornerRadius::same(1), white);
        }
        BrandKind::Gemma => {
            // 4-point Gemini/Gemma sparkle star
            let pts = vec![
                c + egui::vec2(0.0, -s * 1.05),
                c + egui::vec2(s * 0.30, -s * 0.30),
                c + egui::vec2(s * 1.05, 0.0),
                c + egui::vec2(s * 0.30, s * 0.30),
                c + egui::vec2(0.0, s * 1.05),
                c + egui::vec2(-s * 0.30, s * 0.30),
                c + egui::vec2(-s * 1.05, 0.0),
                c + egui::vec2(-s * 0.30, -s * 0.30),
            ];
            painter.add(egui::Shape::convex_polygon(pts, white, Stroke::NONE));
        }
        BrandKind::HuggingFace => {
            // Smiling Hugging Face badge emblem
            let dark = Color32::from_rgb(0x42, 0x20, 0x06);
            painter.circle_filled(c + egui::vec2(-s * 0.36, -s * 0.18), s * 0.15, dark);
            painter.circle_filled(c + egui::vec2(s * 0.36, -s * 0.18), s * 0.15, dark);
            painter.add(egui::Shape::line(
                vec![
                    c + egui::vec2(-s * 0.48, s * 0.22),
                    c + egui::vec2(0.0, s * 0.62),
                    c + egui::vec2(s * 0.48, s * 0.22),
                ],
                Stroke::new(1.7_f32, dark),
            ));
        }
        BrandKind::Image => {
            // Framed mountain/sun image icon
            let fr = Rect::from_center_size(c, egui::vec2(s * 1.75, s * 1.45));
            painter.rect_stroke(fr, CornerRadius::same(2), Stroke::new(1.5_f32, white), egui::StrokeKind::Inside);
            painter.circle_filled(fr.min + egui::vec2(fr.width() * 0.30, fr.height() * 0.34), s * 0.20, white);
            painter.add(egui::Shape::line(
                vec![
                    egui::pos2(fr.left() + 2.0, fr.bottom() - 2.0),
                    egui::pos2(fr.center().x, fr.top() + fr.height() * 0.42),
                    egui::pos2(fr.right() - 2.0, fr.bottom() - 2.0),
                ],
                Stroke::new(1.5_f32, white),
            ));
        }
        BrandKind::Video => {
            // Crisp play triangle
            let pts = vec![
                c + egui::vec2(-s * 0.45, -s * 0.68),
                c + egui::vec2(s * 0.72, 0.0),
                c + egui::vec2(-s * 0.45, s * 0.68),
            ];
            painter.add(egui::Shape::convex_polygon(pts, white, Stroke::NONE));
        }
        BrandKind::Model3d => {
            // Isometric 3D cube wireframe
            let top = vec![c + egui::vec2(0.0, -s * 0.92), c + egui::vec2(s * 0.85, -s * 0.44), c, c + egui::vec2(-s * 0.85, -s * 0.44)];
            painter.add(egui::Shape::convex_polygon(top, Color32::from_rgba_unmultiplied(255, 255, 255, 90), Stroke::new(1.3_f32, white)));
            let left = vec![c + egui::vec2(-s * 0.85, -s * 0.44), c, c + egui::vec2(0.0, s * 0.92), c + egui::vec2(-s * 0.85, s * 0.44)];
            painter.add(egui::Shape::convex_polygon(left, Color32::from_rgba_unmultiplied(255, 255, 255, 40), Stroke::new(1.3_f32, white)));
            let right = vec![c, c + egui::vec2(s * 0.85, -s * 0.44), c + egui::vec2(s * 0.85, s * 0.44), c + egui::vec2(0.0, s * 0.92)];
            painter.add(egui::Shape::convex_polygon(right, Color32::from_rgba_unmultiplied(255, 255, 255, 160), Stroke::new(1.3_f32, white)));
        }
        BrandKind::Unsloth | BrandKind::DefaultAi => {
            let font_sz = (rect.height() * 0.38).clamp(9.0, 15.0);
            painter.text(c, egui::Align2::CENTER_CENTER, fallback, theme::ui_font(font_sz), white);
        }
    }
}

/// Renders the Model Library browse list (one clean full-width row per model — never clips).
pub fn render_center_browse_grid(
    hub: &mut HubState,
    ui: &mut Ui,
    preset: ThemePreset,
    modality: &mut HfModality,
    on_pick_repo: &mut Option<String>,
) {
    if !hub.hf_auto_searched && !hub.hf_searching && hub.hf_results.is_empty() && hub.status.reachable {
        hub.search_hf();
    }
    let mut trigger_search = false;
    ui.spacing_mut().item_spacing.y = 12.0;

    // Responsive search row + modality pills (wraps cleanly so nothing clips off-screen)
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(8.0, 8.0);
        let avail = ui.available_width();
        let search_w = if avail >= 700.0 {
            (avail - 390.0).max(210.0)
        } else {
            (avail - 4.0).max(160.0)
        };
        egui::Frame::new()
            .fill(theme::GLASS_FILL())
            .stroke(Stroke::new(0.9_f32, theme::GLASS_BORDER_BRIGHT()))
            .corner_radius(CornerRadius::same(10))
            .inner_margin(Margin::symmetric(12, 7))
            .show(ui, |ui| {
                ui.set_width((search_w - 24.0).max(130.0));
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    draw_icon(ui, Icon::Search, 14.0, theme::TEXT_DIM());
                    let te = ui.add(
                        TextEdit::singleline(&mut hub.hf_query)
                            .frame(false)
                            .font(theme::ui_font(12.0))
                            .hint_text("Search models on Hugging Face…")
                            .desired_width((ui.available_width() - 24.0).max(80.0)),
                    );
                    if te.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                        trigger_search = true;
                    }
                    if hub.hf_searching {
                        ui.add(egui::Spinner::new().size(13.0).color(preset.accent_color()));
                    } else {
                        draw_icon(ui, Icon::Sliders, 13.0, theme::TEXT_DIM());
                    }
                });
            });

        for (m, lbl, q) in [
            (HfModality::All, "All", "Qwen4"),
            (HfModality::Llm, "LLM", "Qwen4-35B-A3B-GGUF"),
            (HfModality::Image, "Image", "flux gguf"),
            (HfModality::Video, "Video", "wan gguf"),
            (HfModality::Model3d, "3D", "hunyuan3d"),
        ] {
            let active = *modality == m;
            let btn = ui.add(
                egui::Button::new(
                    RichText::new(lbl)
                        .font(theme::ui_font(11.0))
                        .strong()
                        .color(if active { theme::ACCENT_PILL_TEXT() } else { theme::TEXT_BODY() }),
                )
                .fill(if active { preset.accent_color() } else { theme::GLASS_FILL_STRONG() })
                .stroke(Stroke::new(0.7_f32, if active { preset.accent_color() } else { theme::GLASS_BORDER() }))
                .corner_radius(CornerRadius::same(8))
                .min_size(egui::vec2(50.0, 32.0)),
            );
            if btn.hovered() {
                ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
            }
            if btn.clicked() {
                *modality = m;
                hub.hf_query = q.to_string();
                trigger_search = true;
            }
        }
    });

    if trigger_search {
        hub.search_hf();
    }

    if hub.hf_searching {
        ui.ctx().request_repaint_after(Duration::from_millis(80));
        ui.add_space(20.0);
        ui.horizontal(|ui| {
            ui.add(egui::Spinner::new().size(16.0).color(preset.accent_color()));
            ui.label(RichText::new("Searching Hugging Face…").font(theme::ui_font(12.5)).color(theme::TEXT_MUTED()));
        });
        return;
    }

    if hub.hf_results.is_empty() {
        ui.add_space(24.0);
        ui.vertical_centered(|ui| {
            draw_icon(ui, Icon::Globe, 32.0, theme::TEXT_DIM());
            ui.add_space(8.0);
            ui.label(RichText::new("Search Hugging Face to browse models").font(theme::ui_font(13.5)).color(theme::TEXT_BODY()));
            ui.label(RichText::new("Try Qwen4, Llama, DeepSeek, flux gguf, or paste owner/repo.").font(theme::ui_font(11.5)).color(theme::TEXT_MUTED()));
        });
        return;
    }

    // One clean full-width row per model — zero side-by-side overflow or clipping!
    for item in &hub.hf_results {
        let (owner, name) = split_repo_id(&item.id);
        let (compat_lbl, cc) = compat_color(&item.compat, preset);
        let row_w = ui.available_width();
        let inner_w = (row_w - 30.0).max(200.0);
        let card = egui::Frame::new()
            .fill(theme::GLASS_FILL())
            .stroke(Stroke::new(0.85_f32, theme::GLASS_BORDER()))
            .corner_radius(CornerRadius::same(13))
            .inner_margin(Margin::symmetric(14, 12))
            .show(ui, |ui| {
                ui.set_width(inner_w);
                ui.set_max_width(inner_w);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 12.0;
                    // Org avatar
                    let (av_r, _) = ui.allocate_exact_size(egui::vec2(38.0, 38.0), Sense::hover());
                    paint_org_avatar(ui.painter(), av_r, &item.id);

                    // Middle metadata (clamped cleanly so buttons on the right are always visible)
                    let actions_reserve = if inner_w >= 460.0 { 196.0 } else { 150.0 };
                    let text_w = (inner_w - 38.0 - 12.0 - actions_reserve).max(90.0);
                    ui.vertical(|ui| {
                        ui.set_max_width(text_w);
                        ui.spacing_mut().item_spacing.y = 3.0;
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 7.0;
                            ui.add(
                                egui::Label::new(
                                    RichText::new(name)
                                        .font(theme::ui_font(13.0))
                                        .strong()
                                        .color(theme::TEXT_PRIMARY()),
                                )
                                .truncate(),
                            )
                            .on_hover_text(&item.id);
                            if inner_w >= 540.0 {
                                chip(ui, compat_lbl, cc);
                            }
                            if item.gated {
                                chip(ui, "Gated", preset.warn_color());
                            }
                        });
                        let owner_lbl = if owner.is_empty() { "Hugging Face" } else { owner };
                        let meta = if item.likes > 0 {
                            format!("{owner_lbl}  ·  {} downloads  ·  {} likes", format_count(item.downloads), format_count(item.likes))
                        } else {
                            format!("{owner_lbl}  ·  {} downloads", format_count(item.downloads))
                        };
                        ui.add(
                            egui::Label::new(
                                RichText::new(meta)
                                    .font(theme::code_font(9.8))
                                    .color(theme::TEXT_MUTED()),
                            )
                            .truncate(),
                        );
                    });

                    // Right-aligned actions (always crisp, never pushed off-screen)
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        let dl_btn = ui.add(
                            egui::Button::new(
                                RichText::new(if inner_w >= 460.0 { "View & Download" } else { "Download" })
                                    .font(theme::ui_font(11.0))
                                    .strong()
                                    .color(theme::ACCENT_PILL_TEXT()),
                            )
                            .fill(preset.accent_color())
                            .stroke(Stroke::NONE)
                            .corner_radius(CornerRadius::same(9))
                            .min_size(egui::vec2(if inner_w >= 460.0 { 142.0 } else { 96.0 }, 32.0)),
                        );
                        if dl_btn.hovered() {
                            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                        }
                        if dl_btn.clicked() {
                            *on_pick_repo = Some(item.id.clone());
                        }
                        if icon_button(
                            ui,
                            Icon::ExternalLink,
                            28.0,
                            13.0,
                            theme::GLASS_FILL_STRONG(),
                            theme::GLASS_FILL_HOVER(),
                            Stroke::new(0.6_f32, theme::GLASS_BORDER()),
                            theme::TEXT_MUTED(),
                            8.0,
                        )
                        .on_hover_text(format!("Open https://huggingface.co/{}", item.id))
                        .clicked()
                        {
                            open_url_in_browser(&format!("https://huggingface.co/{}", item.id));
                        }
                    });
                });
            });
        let hov = card.response.hovered();
        ui.painter().rect_stroke(
            card.response.rect.translate(egui::vec2(0.0, 1.5)),
            CornerRadius::same(13),
            Stroke::new(1.2_f32, theme::shadow_soft().gamma_multiply(if hov { 0.80 } else { 0.40 })),
            egui::StrokeKind::Outside,
        );
        if hov {
            ui.painter().rect_stroke(
                card.response.rect,
                CornerRadius::same(13),
                Stroke::new(1.0_f32, theme::PURPLE().gamma_multiply(0.55)),
                egui::StrokeKind::Inside,
            );
            let bar = Rect::from_min_size(
                egui::pos2(card.response.rect.left() + 1.0, card.response.rect.top() + 12.0),
                egui::vec2(3.0, (card.response.rect.height() - 24.0).max(16.0)),
            );
            ui.painter().rect_filled(bar, CornerRadius::same(2), theme::PURPLE());
        }
    }
}

/// Compact Hugging Face model finder rendered in the Antigravity left sidebar.
/// Clicking any model loads its full quant/file inspector in the Center canvas.
pub fn render_hf_left_sidebar(
    hub: &mut HubState,
    ui: &mut Ui,
    preset: ThemePreset,
    modality: &mut HfModality,
    on_pick_repo: &mut Option<String>,
) {
    if !hub.hf_auto_searched && !hub.hf_searching && hub.hf_results.is_empty() && hub.status.reachable {
        hub.search_hf();
    }

    let mut trigger_search = false;
    ui.spacing_mut().item_spacing.y = 6.0;

    // Hugging Face Hub brand badge header
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 7.0;
        let (hf_r, _) = ui.allocate_exact_size(egui::vec2(22.0, 22.0), Sense::hover());
        paint_org_avatar(ui.painter(), hf_r, "huggingface/hub");
        ui.label(
            RichText::new("Hugging Face Hub")
                .font(theme::ui_font(11.5))
                .strong()
                .color(theme::TEXT_PRIMARY()),
        );
    });

    // Minimal search bar (recessed fill, whisper hairline, crisp action pill)
    egui::Frame::new()
        .fill(theme::GLASS_FILL())
        .stroke(Stroke::new(0.7_f32, theme::hairline_bright()))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(9, 6))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                draw_icon(ui, Icon::Search, 12.5, theme::TEXT_DIM());
                let te = ui.add(
                    TextEdit::singleline(&mut hub.hf_query)
                        .frame(false)
                        .font(theme::ui_font(11.5))
                        .hint_text("Search Hugging Face…")
                        .desired_width((ui.available_width() - 44.0).max(80.0)),
                );
                let enter = te.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                let go = ui
                    .add_enabled(
                        !hub.hf_searching,
                        egui::Button::new(
                            RichText::new(if hub.hf_searching { "…" } else { "Go" })
                                .font(theme::ui_font(10.0))
                                .strong()
                                .color(theme::ACCENT_PILL_TEXT()),
                        )
                        .fill(preset.accent_color())
                        .stroke(Stroke::NONE)
                        .corner_radius(CornerRadius::same(7))
                        .min_size(egui::vec2(28.0, 20.0)),
                    )
                    .clicked();
                if go || enter {
                    trigger_search = true;
                }
            });
        });

    // Clean borderless modality filter pills (All | LLM | Image | Video | 3D)
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(3.0, 4.0);
        for (m, lbl, default_q) in [
            (HfModality::All, "All", "Qwen4"),
            (HfModality::Llm, "LLM", "Qwen4-35B-A3B-GGUF"),
            (HfModality::Image, "Image", "flux gguf"),
            (HfModality::Video, "Video", "wan gguf"),
            (HfModality::Model3d, "3D", "hunyuan3d"),
        ] {
            let active = *modality == m;
            let resp = ui.add(
                egui::Button::new(
                    RichText::new(lbl)
                        .font(theme::ui_font(10.0))
                        .color(if active { theme::ACCENT_PILL_TEXT() } else { theme::TEXT_MUTED() }),
                )
                .fill(if active { preset.accent_color() } else { theme::GLASS_FILL() })
                .stroke(Stroke::NONE)
                .corner_radius(CornerRadius::same(7))
                .min_size(egui::vec2(0.0, 21.0)),
            );
            if resp.clicked() {
                *modality = m;
                hub.hf_query = default_q.to_string();
                trigger_search = true;
            }
        }
    });

    // Quick repo pills for LLM
    if *modality == HfModality::All || *modality == HfModality::Llm {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(4.0, 3.0);
            for (lbl, q) in [
                ("unsloth", "unsloth/Qwen4-35B-A3B-GGUF"),
                ("ggml-org", "ggml-org/Qwen4-35B-A3B-GGUF"),
                ("ISTA", "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"),
            ] {
                if ui
                    .add(
                        egui::Button::new(RichText::new(lbl).font(theme::ui_font(9.5)).color(theme::TEXT_DIM()))
                            .fill(Color32::TRANSPARENT)
                            .stroke(Stroke::new(0.6_f32, theme::GLASS_BORDER()))
                            .corner_radius(CornerRadius::same(99))
                            .min_size(egui::vec2(0.0, 18.0)),
                    )
                    .clicked()
                {
                    hub.hf_query = q.to_string();
                    trigger_search = true;
                }
            }
        });
    } else {
        // Non-GGUF media repos open nicely on huggingface.co as well
        ui.horizontal(|ui| {
            let web_q = match *modality {
                HfModality::Image => "https://huggingface.co/models?pipeline_tag=text-to-image&sort=downloads",
                HfModality::Video => "https://huggingface.co/models?pipeline_tag=text-to-video&sort=downloads",
                HfModality::Model3d => "https://huggingface.co/models?pipeline_tag=image-to-3d&sort=downloads",
                _ => "https://huggingface.co/models",
            };
            if ui
                .link(RichText::new("Browse all on huggingface.co ↗").font(theme::ui_font(9.5)).color(preset.purple_color()))
                .clicked()
            {
                open_url_in_browser(web_q);
            }
        });
    }

    if trigger_search {
        hub.search_hf();
    }

    // Status line
    if !hub.hf_status_msg.is_empty() {
        let col = if hub.hf_search_error.is_some() { theme::REMOVED() } else { theme::TEXT_DIM() };
        ui.label(RichText::new(&hub.hf_status_msg).font(theme::code_font(9.5)).color(col));
    }

    // Scrollable repo cards
    let selected_id = hub
        .hf_loading_repo
        .as_deref()
        .or_else(|| hub.hf_selected_repo.as_ref().map(|d| d.id.as_str()));

    let avail_h = (ui.available_height() - 4.0).max(80.0);
    ScrollArea::vertical()
        .id_salt("ag_hf_sidebar_scroll")
        .max_height(avail_h)
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 5.0;
            if hub.hf_searching {
                ui.ctx().request_repaint_after(Duration::from_millis(80));
                ui.horizontal(|ui| {
                    ui.add(egui::Spinner::new().size(11.0).color(preset.purple_color()));
                    ui.label(RichText::new("Searching Hugging Face…").font(theme::ui_font(11.0)).color(theme::TEXT_MUTED()));
                });
                return;
            }
            if hub.hf_results.is_empty() {
                ui.add_space(10.0);
                ui.label(
                    RichText::new("No results yet. Search any GGUF model or paste owner/repo above.")
                        .font(theme::ui_font(10.5))
                        .color(theme::TEXT_DIM()),
                );
                return;
            }
            for item in &hub.hf_results {
                let is_sel = selected_id.is_some_and(|s| s.eq_ignore_ascii_case(&item.id));
                let (_owner, name) = split_repo_id(&item.id);
                let (_cl, cc) = compat_color(&item.compat, preset);
                let card = egui::Frame::new()
                    .fill(if is_sel { theme::GLASS_FILL_SELECTED() } else { Color32::TRANSPARENT })
                    .stroke(if is_sel {
                        Stroke::new(0.8_f32, preset.accent_color().gamma_multiply(0.32))
                    } else {
                        Stroke::NONE
                    })
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(Margin::symmetric(8, 7))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 9.0;
                            let (av_r, _) = ui.allocate_exact_size(egui::vec2(30.0, 30.0), Sense::hover());
                            paint_org_avatar(ui.painter(), av_r, &item.id);
                            let mid_w = (ui.available_width() - 26.0).max(80.0);
                            ui.vertical(|ui| {
                                ui.set_max_width(mid_w);
                                ui.spacing_mut().item_spacing.y = 1.5;
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(name)
                                            .font(theme::ui_font(11.5))
                                            .strong()
                                            .color(if is_sel { theme::TEXT_PRIMARY() } else { theme::TEXT_BODY() }),
                                    )
                                    .truncate(),
                                );
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 6.0;
                                    ui.label(
                                        RichText::new(format!("{} dl", format_count(item.downloads)))
                                            .font(theme::code_font(9.2))
                                            .color(theme::TEXT_MUTED()),
                                    );
                                    if item.likes > 0 {
                                        ui.label(
                                            RichText::new(format!("{} likes", format_count(item.likes)))
                                                .font(theme::code_font(9.2))
                                                .color(theme::TEXT_DIM()),
                                        );
                                    }
                                    if item.gated {
                                        let _ = cc;
                                        ui.label(RichText::new("gated").font(theme::code_font(9.0)).color(preset.warn_color()));
                                    }
                                });
                            });
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                draw_icon(ui, Icon::Download, 13.0, if is_sel { preset.accent_color() } else { theme::TEXT_DIM() });
                            });
                        });
                    });
                let resp = card.response.interact(Sense::click());
                if is_sel {
                    let bar = Rect::from_min_size(
                        egui::pos2(card.response.rect.left() + 1.0, card.response.rect.top() + 9.0),
                        egui::vec2(3.0, (card.response.rect.height() - 18.0).max(12.0)),
                    );
                    ui.painter().rect_filled(bar, CornerRadius::same(2), theme::PURPLE());
                } else if resp.hovered() {
                    ui.painter().rect_filled(
                        card.response.rect,
                        CornerRadius::same(10),
                        theme::GLASS_FILL_HOVER().gamma_multiply(0.75),
                    );
                }
                if resp.hovered() {
                    ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                }
                if resp.clicked() {
                    *on_pick_repo = Some(item.id.clone());
                }
            }
        });
}

/// Center-canvas Hugging Face repo inspector (quant table, RAM fit, download & cancel banner).
pub fn render_center_hf_detail(
    hub: &mut HubState,
    ui: &mut Ui,
    preset: ThemePreset,
    on_back: &mut bool,
) {
    let mut cancel_dl = false;
    let mut dl_req: Option<(String, String)> = None;
    let dl_active = hub
        .status
        .active_download
        .as_ref()
        .is_some_and(|d| !d.done && d.error.is_none());

    ui.horizontal(|ui| {
        if hub_glass_btn(ui, "← Back").clicked() {
            *on_back = true;
        }
        ui.label(
            RichText::new("Hugging Face Model Details")
                .font(theme::ui_font(12.5))
                .strong()
                .color(theme::TEXT_PRIMARY()),
        );
    });
    ui.add_space(4.0);
    render_download_banner(hub, ui, preset, &mut cancel_dl);
    let pane_h = (ui.available_height() - 6.0).max(260.0);
    render_repo_detail_pane(hub, ui, preset, dl_active, pane_h, &mut dl_req);

    if cancel_dl {
        hub.cancel_download();
    }
    if let Some((repo, key)) = dl_req {
        hub.download_hf_group(&repo, &key);
    }
}

/// Center-canvas Model Loader stage (used both on the Models page and as a compact card inside Chat).
pub fn render_center_model_loader(
    hub: &mut HubState,
    ui: &mut Ui,
    preset: ThemePreset,
    selected_model: &mut String,
    include_full_hub: bool,
) {
    let mut load_target: Option<LocalModel> = None;
    let mut delete_target: Option<LocalModel> = None;
    let mut unload_clicked = false;
    let mut cancel_dl = false;

    render_download_banner(hub, ui, preset, &mut cancel_dl);
    hub_hero(hub, ui, preset, &mut load_target, &mut unload_clicked);

    if include_full_hub {
        ui.add_space(8.0);
        hub_performance(hub, ui, preset);
        ui.add_space(10.0);
        hub_local_models(hub, ui, preset, &mut load_target, &mut delete_target, &mut unload_clicked);
        render_runtime_logs(hub, ui);
    }

    if cancel_dl {
        hub.cancel_download();
    }
    if unload_clicked {
        hub.post_control("/control/stop", json!({}));
    }
    if let Some(m) = delete_target {
        hub.delete_local(&m);
    }
    if let Some(m) = load_target {
        *selected_model = m.id.clone();
        hub.load_local(&m);
    }
}

#[allow(dead_code)]
pub fn render_models_tab(
    hub: &mut HubState,
    ui: &mut Ui,
    preset: ThemePreset,
    selected_model: &mut String,
) {
    // Auto-populate Discover on first open so the page is immediately rich like LM Studio.
    if !hub.hf_auto_searched && !hub.hf_searching && hub.hf_results.is_empty() && hub.status.reachable {
        hub.search_hf();
    }

    let mut load_target: Option<LocalModel> = None;
    let mut delete_target: Option<LocalModel> = None;
    let mut unload_clicked = false;
    let mut inspect_repo: Option<String> = None;
    let mut dl_req: Option<(String, String)> = None;
    let mut trigger_search = false;
    let mut cancel_dl = false;

    let dl_active = hub
        .status
        .active_download
        .as_ref()
        .is_some_and(|d| !d.done && d.error.is_none());

    let local_main_count = hub
        .local_models
        .iter()
        .filter(|m| m.role == "model" || m.role == "shard")
        .count();

    // Outer container with tight LM Studio chrome margins
    egui::Frame::new()
        .fill(theme::BG_BASE())
        .inner_margin(Margin::symmetric(14, 10))
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 8.0;

            // ── Top Bar: Navigation Tabs + Compact Loaded-Model Bar ───────────────
            render_top_bar(
                hub,
                ui,
                preset,
                local_main_count,
                &mut load_target,
                &mut unload_clicked,
            );

            // ── Docked Download Banner (visible across all tabs) ──────────────────
            render_download_banner(hub, ui, preset, &mut cancel_dl);

            // ── Main View Body ────────────────────────────────────────────────────
            match hub.hub_section {
                HubSection::Discover => {
                    render_discover_view(
                        hub,
                        ui,
                        preset,
                        dl_active,
                        &mut trigger_search,
                        &mut inspect_repo,
                        &mut dl_req,
                    );
                }
                HubSection::MyModels => {
                    ScrollArea::vertical()
                        .id_salt("hub_my_models_scroll")
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing.y = 10.0;
                            render_my_models_view(
                                hub,
                                ui,
                                preset,
                                &mut load_target,
                                &mut delete_target,
                                &mut unload_clicked,
                            );
                        });
                }
                HubSection::Runtime => {
                    ScrollArea::vertical()
                        .id_salt("hub_runtime_scroll")
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing.y = 10.0;
                            hub_hero(hub, ui, preset, &mut load_target, &mut unload_clicked);
                            hub_performance(hub, ui, preset);
                            render_runtime_logs(hub, ui);
                        });
                }
            }
        });

    if cancel_dl {
        hub.cancel_download();
    }
    if trigger_search {
        hub.search_hf();
    }
    if unload_clicked {
        hub.post_control("/control/stop", json!({}));
    }
    if let Some(m) = delete_target {
        hub.delete_local(&m);
    }
    if let Some(m) = load_target {
        *selected_model = m.id.clone();
        hub.load_local(&m);
    }
    if let Some(r) = inspect_repo {
        hub.inspect_hf_repo(&r);
    }
    if let Some((repo, key)) = dl_req {
        hub.download_hf_group(&repo, &key);
    }
}

fn render_top_bar(
    hub: &mut HubState,
    ui: &mut Ui,
    preset: ThemePreset,
    local_count: usize,
    load_target: &mut Option<LocalModel>,
    unload_clicked: &mut bool,
) {
    let st = hub.status.clone();
    let state = if st.reachable { st.state.as_str() } else { "offline" };
    let ready = matches!(state, "ready" | "generating");
    let loading = matches!(state, "starting" | "loading");
    let dot = state_dot_color(&st, preset);
    let loaded_model = hub.local_models.iter().find(|m| is_model_loaded(hub, m)).cloned();
    let first_model = hub
        .local_models
        .iter()
        .find(|m| (m.role == "model" || m.role == "shard") && m.compat != "unsupported")
        .cloned();

    egui::Frame::new()
        .fill(theme::DARK_PANEL_FILL())
        .stroke(Stroke::new(0.7_f32, theme::GLASS_BORDER()))
        .corner_radius(CornerRadius::same(11))
        .inner_margin(Margin::symmetric(12, 8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 10.0;
                draw_icon(ui, Icon::Cpu, 16.0, preset.purple_color());
                ui.label(
                    RichText::new("Model Hub")
                        .font(theme::ui_font(14.5))
                        .strong()
                        .color(theme::TEXT_PRIMARY()),
                );

                // Segmented tab switcher (LM Studio style)
                egui::Frame::new()
                    .fill(theme::DARK_CODE_BOX())
                    .stroke(Stroke::new(0.6_f32, theme::GLASS_BORDER()))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::same(3))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 3.0;
                            if hub_seg_pill(ui, "Discover", hub.hub_section == HubSection::Discover, preset).clicked() {
                                hub.hub_section = HubSection::Discover;
                            }
                            let my_lbl = format!("My Models ({local_count})");
                            if hub_seg_pill(ui, &my_lbl, hub.hub_section == HubSection::MyModels, preset).clicked() {
                                hub.hub_section = HubSection::MyModels;
                            }
                            if hub_seg_pill(ui, "Runtime", hub.hub_section == HubSection::Runtime, preset).clicked() {
                                hub.hub_section = HubSection::Runtime;
                            }
                        });
                    });

                // Right-aligned live model status & quick action
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 7.0;
                    if hub_glass_btn(ui, "↻").on_hover_text("Refresh status & local models").clicked() {
                        hub.ensure_host_running();
                        hub.refresh_status();
                        hub.refresh_local_models();
                    }
                    if state == "offline" {
                        if hub_accent_btn(ui, "Start", preset).clicked() {
                            hub.ensure_host_running();
                        }
                    } else if loading {
                        if hub_glass_btn(ui, "Cancel").clicked() {
                            *unload_clicked = true;
                        }
                    } else if ready {
                        if hub_glass_btn(ui, "Unload").clicked() {
                            *unload_clicked = true;
                        }
                    } else if let Some(m) = first_model {
                        if hub_accent_btn(ui, "Load", preset)
                            .on_hover_text(format!("Load {}", m.display_name))
                            .clicked()
                        {
                            *load_target = Some(m);
                        }
                    }

                    // Status pill
                    let status_text = match (&loaded_model, state) {
                        (Some(m), _) => {
                            let name = short_model_name(&m.display_name, 26);
                            if st.tok_s_last > 0.0 {
                                format!("{name} · {:.1} tok/s", st.tok_s_last)
                            } else {
                                name
                            }
                        }
                        (None, "ready" | "generating") if st.mock => "Mock engine".to_string(),
                        (None, "starting" | "loading") => "Loading model…".to_string(),
                        (None, "offline") => "Host offline".to_string(),
                        _ => "No model loaded".to_string(),
                    };
                    egui::Frame::new()
                        .fill(theme::DARK_CODE_BOX())
                        .stroke(Stroke::new(0.6_f32, theme::GLASS_BORDER()))
                        .corner_radius(CornerRadius::same(99))
                        .inner_margin(Margin::symmetric(9, 4))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 5.0;
                                let (dr, _) = ui.allocate_exact_size(egui::vec2(7.0, 7.0), Sense::hover());
                                ui.painter().circle_filled(dr.center(), 3.5, dot);
                                ui.label(
                                    RichText::new(status_text)
                                        .font(theme::ui_font(10.5))
                                        .color(if ready { theme::TEXT_PRIMARY() } else { theme::TEXT_MUTED() }),
                                );
                            });
                        });
                    if loading {
                        ui.ctx().request_repaint_after(Duration::from_millis(80));
                    }
                });
            });
        });
}

fn short_model_name(name: &str, max_chars: usize) -> String {
    if name.chars().count() <= max_chars {
        name.to_string()
    } else {
        let mut s: String = name.chars().take(max_chars.saturating_sub(1)).collect();
        s.push('…');
        s
    }
}

fn render_download_banner(hub: &HubState, ui: &mut Ui, preset: ThemePreset, cancel_dl: &mut bool) {
    let Some(ref dl) = hub.status.active_download else {
        return;
    };
    egui::Frame::new()
        .fill(theme::DARK_PANEL_FILL())
        .stroke(Stroke::new(0.9_f32, if dl.error.is_some() { theme::REMOVED() } else if dl.done { theme::SUCCESS() } else { preset.purple_color() }))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(12, 8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(&dl.filename)
                        .font(theme::code_font(10.5))
                        .strong()
                        .color(theme::TEXT_PRIMARY()),
                );
                if let Some(ref err) = dl.error {
                    chip(ui, "Error", theme::REMOVED());
                    ui.label(RichText::new(err).font(theme::ui_font(10.0)).color(theme::REMOVED()));
                } else if dl.done {
                    chip(ui, "Complete", theme::SUCCESS());
                } else {
                    let mb_s = dl.speed_bps as f64 / (1024.0 * 1024.0);
                    let (od, ot) = dl.overall();
                    let pct = if ot > 0 { (od as f64 / ot as f64 * 100.0).clamp(0.0, 100.0) } else { 0.0 };
                    chip(ui, &format!("{pct:.0}%"), preset.purple_color());
                    if dl.file_count > 1 {
                        chip(ui, &format!("file {}/{}", dl.file_index, dl.file_count), theme::TEXT_MUTED());
                    }
                    ui.label(
                        RichText::new(format!(
                            "{} / {}  ·  {mb_s:.1} MB/s  ·  ETA {}",
                            format_bytes(od),
                            format_bytes(ot),
                            format_eta(dl.eta_s)
                        ))
                        .font(theme::code_font(10.0))
                        .color(theme::TEXT_MUTED()),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if hub_glass_btn(ui, "Cancel").clicked() {
                            *cancel_dl = true;
                        }
                    });
                }
            });
            let (od, ot) = dl.overall();
            if ot > 0 {
                ui.add_space(5.0);
                let frac = (od as f32 / ot as f32).clamp(0.0, 1.0);
                ui.add(
                    egui::ProgressBar::new(frac)
                        .desired_height(5.0)
                        .corner_radius(CornerRadius::same(3))
                        .fill(if dl.done { theme::SUCCESS() } else { preset.purple_color() }),
                );
            }
            if dl.error.is_some() && !dl.done {
                ui.label(
                    RichText::new("Progress is saved on disk — click Resume on the same build to continue.")
                        .font(theme::ui_font(9.5))
                        .color(theme::TEXT_DIM()),
                );
            }
        });
}

fn render_discover_view(
    hub: &mut HubState,
    ui: &mut Ui,
    preset: ThemePreset,
    dl_active: bool,
    trigger_search: &mut bool,
    inspect_repo: &mut Option<String>,
    dl_req: &mut Option<(String, String)>,
) {
    // ── Prominent LM Studio-style Search Bar + Quick Filters ──────────────
    egui::Frame::new()
        .fill(theme::DARK_PANEL_FILL())
        .stroke(Stroke::new(0.7_f32, theme::GLASS_BORDER()))
        .corner_radius(CornerRadius::same(11))
        .inner_margin(Margin::symmetric(12, 10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.spacing_mut().item_spacing.y = 7.0;

            // Search input row
            egui::Frame::new()
                .fill(theme::DARK_CODE_BOX())
                .stroke(Stroke::new(1.0_f32, theme::GLASS_BORDER_BRIGHT()))
                .corner_radius(CornerRadius::same(9))
                .inner_margin(Margin::symmetric(10, 6))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        draw_icon(ui, Icon::Search, 15.0, preset.purple_color());
                        let input_w = (ui.available_width() - 120.0).max(120.0);
                        let te = ui.add(
                            TextEdit::singleline(&mut hub.hf_query)
                                .frame(false)
                                .font(theme::ui_font(12.5))
                                .hint_text("Search models, exact owner/repo (e.g. unsloth/Qwen4-35B-A3B-GGUF), or paste HF URL…")
                                .desired_width(input_w),
                        );
                        let enter = te.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                        if !hub.hf_query.is_empty()
                            && icon_button(
                                ui,
                                Icon::Close,
                                20.0,
                                10.0,
                                Color32::TRANSPARENT,
                                theme::GLASS_FILL_HOVER(),
                                Stroke::NONE,
                                theme::TEXT_MUTED(),
                                5.0,
                            )
                            .on_hover_text("Clear search")
                            .clicked()
                        {
                            hub.hf_query.clear();
                        }
                        let btn_lbl = if hub.hf_searching { "Searching…" } else { "Search" };
                        if ui
                            .add_enabled_ui(!hub.hf_searching, |ui| hub_accent_btn(ui, btn_lbl, preset))
                            .inner
                            .clicked()
                            || enter
                        {
                            *trigger_search = true;
                        }
                    });
                });

            // Filter pills + quick searches row
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(5.0, 4.0);
                if hub_seg_pill(ui, "All models", !hub.hf_compatible_only, preset).clicked() {
                    hub.hf_compatible_only = false;
                }
                if hub_seg_pill(ui, "Compatible", hub.hf_compatible_only, preset)
                    .on_hover_text("Hide repos marked Unsupported (exact owner/repo searches are always shown)")
                    .clicked()
                {
                    hub.hf_compatible_only = true;
                }
                ui.add_space(6.0);
                ui.label(RichText::new("Quick:").font(theme::ui_font(10.0)).color(theme::TEXT_DIM()));
                for (label, query) in [
                    ("unsloth Qwen4", "unsloth/Qwen4-35B-A3B-GGUF"),
                    ("Qwen4", "Qwen4"),
                    ("ggml-org", "ggml-org/Qwen4-35B-A3B-GGUF"),
                    ("ISTA-DASLab", "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"),
                    ("Q3_K", "Qwen4-35B-A3B Q3_K"),
                    ("Q2_K", "Qwen4-35B-A3B Q2_K"),
                ] {
                    let active = hub.hf_query.trim().eq_ignore_ascii_case(query);
                    let resp = ui.add(
                        egui::Button::new(
                            RichText::new(label)
                                .font(theme::ui_font(10.0))
                                .color(if active { preset.purple_color() } else { theme::TEXT_MUTED() }),
                        )
                        .fill(if active { theme::GLASS_FILL_ACTIVE() } else { theme::GLASS_FILL() })
                        .stroke(Stroke::new(
                            0.6_f32,
                            if active { preset.purple_color() } else { theme::GLASS_BORDER() },
                        ))
                        .corner_radius(CornerRadius::same(99))
                        .min_size(egui::vec2(0.0, 21.0)),
                    );
                    if resp.clicked() {
                        hub.hf_query = query.to_string();
                        *trigger_search = true;
                    }
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let msg_col = if hub.hf_search_error.is_some() {
                        theme::REMOVED()
                    } else {
                        theme::TEXT_DIM()
                    };
                    if !hub.hf_status_msg.is_empty() {
                        ui.label(RichText::new(&hub.hf_status_msg).font(theme::code_font(10.0)).color(msg_col));
                    }
                });
            });
        });

    // ── LM Studio 2-Pane Split: Model List (Left) | Quant Detail (Right) ──
    let avail_w = ui.available_width();
    let avail_h = ui.available_height().max(260.0);
    let exact_ref = hub.hf_last_exact_repo.clone();
    let visible: Vec<HfSearchItem> = hub
        .hf_results
        .iter()
        .filter(|r| {
            let is_exact = exact_ref
                .as_deref()
                .is_some_and(|ex| r.id.eq_ignore_ascii_case(ex));
            is_exact || !hub.hf_compatible_only || r.compat == "compatible" || r.compat == "unknown"
        })
        .cloned()
        .collect();
    let hidden_count = hub.hf_results.len().saturating_sub(visible.len());

    if avail_w >= 720.0 {
        let gap = 10.0;
        let left_w = ((avail_w - gap) * 0.40).clamp(270.0, 440.0);
        let right_w = (avail_w - gap - left_w).max(320.0);
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            ui.allocate_ui_with_layout(
                egui::vec2(left_w, avail_h),
                Layout::top_down(Align::Min),
                |ui| {
                    render_result_list_pane(hub, ui, preset, &visible, hidden_count, avail_h, inspect_repo);
                },
            );
            ui.allocate_ui_with_layout(
                egui::vec2(right_w, avail_h),
                Layout::top_down(Align::Min),
                |ui| {
                    render_repo_detail_pane(hub, ui, preset, dl_active, avail_h, dl_req);
                },
            );
        });
    } else {
        ScrollArea::vertical()
            .id_salt("hub_discover_stacked_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                render_result_list_pane(hub, ui, preset, &visible, hidden_count, 260.0, inspect_repo);
                ui.add_space(8.0);
                render_repo_detail_pane(hub, ui, preset, dl_active, 380.0, dl_req);
            });
    }
}

fn render_result_list_pane(
    hub: &mut HubState,
    ui: &mut Ui,
    preset: ThemePreset,
    visible: &[HfSearchItem],
    hidden_count: usize,
    pane_h: f32,
    inspect_repo: &mut Option<String>,
) {
    egui::Frame::new()
        .fill(theme::DARK_PANEL_FILL())
        .stroke(Stroke::new(0.7_f32, theme::GLASS_BORDER()))
        .corner_radius(CornerRadius::same(11))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.set_min_height((pane_h - 20.0).max(160.0));

            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("RESULTS")
                        .font(theme::ui_font(10.0))
                        .strong()
                        .color(theme::TEXT_MUTED()),
                );
                chip(ui, &visible.len().to_string(), preset.purple_color());
                if hidden_count > 0 {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui
                            .link(
                                RichText::new(format!("{hidden_count} hidden · Show all"))
                                    .font(theme::ui_font(9.5))
                                    .color(preset.warn_color()),
                            )
                            .clicked()
                        {
                            hub.hf_compatible_only = false;
                        }
                    });
                }
            });
            ui.add_space(4.0);

            ScrollArea::vertical()
                .id_salt("hub_results_list_scroll")
                .max_height((pane_h - 52.0).max(120.0))
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 6.0;
                    if hub.hf_searching {
                        ui.ctx().request_repaint_after(Duration::from_millis(80));
                        ui.add_space(16.0);
                        ui.vertical_centered(|ui| {
                            ui.label(
                                RichText::new("Searching Hugging Face…")
                                    .font(theme::ui_font(12.0))
                                    .color(theme::TEXT_MUTED()),
                            );
                        });
                        return;
                    }
                    if let Some(ref err) = hub.hf_search_error {
                        egui::Frame::new()
                            .fill(theme::REMOVED_LINE_BG)
                            .stroke(Stroke::new(0.8_f32, theme::REMOVED()))
                            .corner_radius(CornerRadius::same(8))
                            .inner_margin(Margin::symmetric(10, 8))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.label(RichText::new("Search failed").font(theme::ui_font(11.0)).strong().color(theme::REMOVED()));
                                ui.label(RichText::new(err).font(theme::code_font(9.5)).color(theme::TEXT_BODY()));
                            });
                        return;
                    }
                    if visible.is_empty() {
                        ui.add_space(20.0);
                        ui.vertical_centered(|ui| {
                            draw_icon(ui, Icon::Search, 24.0, theme::TEXT_DIM());
                            ui.add_space(6.0);
                            ui.label(
                                RichText::new("No matching models")
                                    .font(theme::ui_font(12.5))
                                    .strong()
                                    .color(theme::TEXT_BODY()),
                            );
                            ui.label(
                                RichText::new("Try a model name, owner/repo, or click a quick filter above.")
                                    .font(theme::ui_font(10.5))
                                    .color(theme::TEXT_DIM()),
                            );
                        });
                        return;
                    }

                    let selected_id = hub
                        .hf_loading_repo
                        .as_deref()
                        .or_else(|| hub.hf_selected_repo.as_ref().map(|d| d.id.as_str()));

                    for item in visible {
                        let is_selected = selected_id.is_some_and(|s| s.eq_ignore_ascii_case(&item.id));
                        let (publisher, name) = split_repo_id(&item.id);
                        let (cl, cc) = compat_color(&item.compat, preset);

                        let fill = if is_selected {
                            theme::GLASS_FILL_ACTIVE()
                        } else {
                            theme::DARK_CODE_BOX()
                        };
                        let stroke = if is_selected {
                            Stroke::new(1.2_f32, preset.purple_color())
                        } else {
                            Stroke::new(0.6_f32, theme::GLASS_BORDER())
                        };

                        let card = egui::Frame::new()
                            .fill(fill)
                            .stroke(stroke)
                            .corner_radius(CornerRadius::same(9))
                            .inner_margin(Margin::symmetric(12, 9))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.vertical(|ui| {
                                    ui.spacing_mut().item_spacing.y = 3.0;
                                    // Publisher line
                                    if !publisher.is_empty() {
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                RichText::new(publisher)
                                                    .font(theme::ui_font(10.0))
                                                    .color(theme::TEXT_DIM()),
                                            );
                                            if item.gated {
                                                chip(ui, "Gated", preset.warn_color());
                                            }
                                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                                chip(ui, cl, cc);
                                            });
                                        });
                                    }
                                    // Model name
                                    ui.label(
                                        RichText::new(name)
                                            .font(theme::ui_font(12.5))
                                            .strong()
                                            .color(theme::TEXT_PRIMARY()),
                                    );
                                    // Stats & modality row (LM Studio style)
                                    ui.horizontal_wrapped(|ui| {
                                        ui.spacing_mut().item_spacing = egui::vec2(8.0, 2.0);
                                        ui.label(
                                            RichText::new(format!("↓ {}", format_count(item.downloads)))
                                                .font(theme::code_font(10.0))
                                                .color(theme::TEXT_MUTED()),
                                        );
                                        if item.likes > 0 {
                                            ui.label(
                                                RichText::new(format!("♥ {}", format_count(item.likes)))
                                                    .font(theme::code_font(10.0))
                                                    .color(theme::TEXT_MUTED()),
                                            );
                                        }
                                        if let Some(ref pt) = item.pipeline_tag {
                                            ui.label(
                                                RichText::new(pretty_pipeline(pt))
                                                    .font(theme::ui_font(9.5))
                                                    .color(theme::BLUE()),
                                            );
                                        }
                                        if item.tags.iter().any(|t| t.eq_ignore_ascii_case("gguf")) {
                                            ui.label(
                                                RichText::new("GGUF")
                                                    .font(theme::code_font(9.5))
                                                    .color(theme::TEXT_DIM()),
                                            );
                                        }
                                    });
                                });
                            });
                        let resp = card.response.interact(Sense::click());
                        if resp.hovered() {
                            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                            if !is_selected {
                                ui.painter().rect_stroke(
                                    card.response.rect,
                                    CornerRadius::same(9),
                                    Stroke::new(0.9_f32, theme::GLASS_BORDER_BRIGHT()),
                                    egui::StrokeKind::Inside,
                                );
                            }
                        }
                        if resp.clicked() {
                            *inspect_repo = Some(item.id.clone());
                        }
                    }
                });
        });
}

fn render_repo_detail_pane(
    hub: &mut HubState,
    ui: &mut Ui,
    preset: ThemePreset,
    dl_active: bool,
    pane_h: f32,
    dl_req: &mut Option<(String, String)>,
) {
    egui::Frame::new()
        .fill(theme::DARK_PANEL_FILL())
        .stroke(Stroke::new(0.7_f32, theme::GLASS_BORDER()))
        .corner_radius(CornerRadius::same(11))
        .inner_margin(Margin::same(14))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.set_min_height((pane_h - 28.0).max(160.0));

            if let Some(ref loading_id) = hub.hf_loading_repo {
                ui.ctx().request_repaint_after(Duration::from_millis(80));
                ui.add_space(24.0);
                ui.vertical_centered(|ui| {
                    draw_icon(ui, Icon::Cpu, 28.0, preset.purple_color());
                    ui.add_space(8.0);
                    ui.label(
                        RichText::new(loading_id)
                            .font(theme::ui_font(13.5))
                            .strong()
                            .color(theme::TEXT_PRIMARY()),
                    );
                    ui.label(
                        RichText::new("Fetching quantizations & file sizes from Hugging Face…")
                            .font(theme::ui_font(11.0))
                            .color(theme::TEXT_MUTED()),
                    );
                });
                return;
            }

            let Some(detail) = hub.hf_selected_repo.clone() else {
                ui.add_space(40.0);
                ui.vertical_centered(|ui| {
                    draw_icon(ui, Icon::Sparkles, 32.0, theme::TEXT_DIM());
                    ui.add_space(10.0);
                    ui.label(
                        RichText::new("Select a model to inspect")
                            .font(theme::ui_font(14.0))
                            .strong()
                            .color(theme::TEXT_BODY()),
                    );
                    ui.label(
                        RichText::new(format!("Pick any repository on the left to browse quantizations, check RAM fit, and download directly into {}.", hub.models_dir))
                            .font(theme::ui_font(11.0))
                            .color(theme::TEXT_DIM()),
                    );
                });
                return;
            };

            let search_meta = hub
                .hf_results
                .iter()
                .find(|r| r.id.eq_ignore_ascii_case(&detail.id))
                .cloned();
            let (publisher, model_name) = split_repo_id(&detail.id);
            let (repo_cl, repo_cc) = compat_color(&detail.compat, preset);

            ScrollArea::vertical()
                .id_salt("hub_detail_scroll")
                .max_height((pane_h - 28.0).max(160.0))
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 10.0;

                    // ── Model Header Card (LM Studio style) ───────────────────────
                    egui::Frame::new()
                        .fill(theme::DARK_CODE_BOX())
                        .stroke(Stroke::new(0.7_f32, theme::GLASS_BORDER_BRIGHT()))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(Margin::symmetric(14, 12))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.vertical(|ui| {
                                ui.spacing_mut().item_spacing.y = 6.0;
                                // Top meta + brand logo + action buttons
                                ui.horizontal(|ui| {
                                    let (logo_r, _) = ui.allocate_exact_size(egui::vec2(38.0, 38.0), Sense::hover());
                                    paint_org_avatar(ui.painter(), logo_r, &detail.id);
                                    if !publisher.is_empty() {
                                        chip(ui, publisher, preset.purple_color());
                                    }
                                    chip(ui, &detail.arch, theme::BLUE());
                                    if let Some(ref lic) = detail.license {
                                        chip(ui, lic, theme::TEXT_MUTED());
                                    }
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        ui.spacing_mut().item_spacing.x = 6.0;
                                        if hub_glass_btn(ui, "Open on HF ↗")
                                            .on_hover_text(format!("Open https://huggingface.co/{}", detail.id))
                                            .clicked()
                                        {
                                            open_url_in_browser(&format!("https://huggingface.co/{}", detail.id));
                                        }
                                        let copied = hub
                                            .hf_copied_at
                                            .is_some_and(|t| t.elapsed() < Duration::from_secs(2));
                                        if hub_glass_btn(ui, if copied { "Copied ✓" } else { "Copy ID" }).clicked() {
                                            ui.ctx().copy_text(detail.id.clone());
                                            hub.hf_copied_at = Some(Instant::now());
                                        }
                                    });
                                });

                                // Big model title
                                ui.label(
                                    RichText::new(model_name)
                                        .font(theme::ui_font(18.0))
                                        .strong()
                                        .color(theme::TEXT_PRIMARY()),
                                );

                                // Stats & compatibility badges
                                ui.horizontal_wrapped(|ui| {
                                    ui.spacing_mut().item_spacing = egui::vec2(8.0, 4.0);
                                    chip(ui, repo_cl, repo_cc);
                                    if detail.gated {
                                        chip(ui, "Gated · HF token required", preset.warn_color());
                                    }
                                    if let Some(ref meta) = search_meta {
                                        ui.label(
                                            RichText::new(format!("↓ {} downloads", format_count(meta.downloads)))
                                                .font(theme::ui_font(10.5))
                                                .color(theme::TEXT_MUTED()),
                                        );
                                        if meta.likes > 0 {
                                            ui.label(
                                                RichText::new(format!("♥ {} likes", format_count(meta.likes)))
                                                    .font(theme::ui_font(10.5))
                                                    .color(theme::TEXT_MUTED()),
                                            );
                                        }
                                        if let Some(ref pt) = meta.pipeline_tag {
                                            chip(ui, pretty_pipeline(pt), theme::BLUE());
                                        }
                                    }
                                    if let Some(ref sha) = detail.sha {
                                        let short = &sha[..sha.len().min(8)];
                                        ui.label(
                                            RichText::new(format!("rev {short}"))
                                                .font(theme::code_font(9.5))
                                                .color(theme::TEXT_DIM()),
                                        );
                                    }
                                });

                                // Hardware RAM context bar
                                if hub.status.total_ram_mib > 0 {
                                    let total_gb = hub.status.total_ram_mib as f64 / 1024.0;
                                    let free_gb = hub.status.free_ram_mib as f64 / 1024.0;
                                    let used_frac = ((hub.status.total_ram_mib.saturating_sub(hub.status.free_ram_mib)) as f32
                                        / hub.status.total_ram_mib.max(1) as f32)
                                        .clamp(0.0, 1.0);
                                    ui.add_space(2.0);
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new(format!("RAM: {free_gb:.1} GB free of {total_gb:.0} GB"))
                                                .font(theme::code_font(9.5))
                                                .color(theme::TEXT_DIM()),
                                        );
                                        let bar_w = ui.available_width().clamp(60.0, 180.0);
                                        let (r, _) = ui.allocate_exact_size(egui::vec2(bar_w, 4.0), Sense::hover());
                                        ui.painter().rect_filled(r, CornerRadius::same(2), theme::GLASS_FILL_STRONG());
                                        let mut fr = r;
                                        fr.set_width(r.width() * used_frac);
                                        ui.painter().rect_filled(
                                            fr,
                                            CornerRadius::same(2),
                                            if used_frac > 0.9 { theme::REMOVED() } else { theme::SUCCESS() },
                                        );
                                    });
                                }
                            });
                        });

                    // Split groups into main model builds vs sidecars (MTP, DFlash, Vision mmproj)
                    let mut main_groups: Vec<HfGroup> = detail
                        .groups
                        .iter()
                        .filter(|g| g.role == "model" || g.role == "shard")
                        .cloned()
                        .collect();
                    let sidecar_groups: Vec<HfGroup> = detail
                        .groups
                        .iter()
                        .filter(|g| g.role != "model" && g.role != "shard")
                        .cloned()
                        .collect();

                    // Sort: Fits/Tight before Too large, Compatible before Partial, then size ascending
                    main_groups.sort_by_key(|g| {
                        let fit_rank = match g.fit.as_str() {
                            "fits" => 0,
                            "tight" => 1,
                            _ => 2,
                        };
                        let compat_rank = match g.compat.as_str() {
                            "compatible" => 0,
                            "unknown" => 1,
                            "partial" => 2,
                            _ => 3,
                        };
                        (fit_rank, compat_rank, g.total_bytes)
                    });

                    let displayed_main: Vec<&HfGroup> = main_groups
                        .iter()
                        .filter(|g| !hub.hf_detail_fits_only || g.fit != "wont_fit")
                        .collect();

                    // ── Quantizations Header ──────────────────────────────────────
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("DOWNLOAD OPTIONS")
                                .font(theme::ui_font(10.5))
                                .strong()
                                .color(theme::TEXT_MUTED()),
                        );
                        chip(ui, &displayed_main.len().to_string(), preset.purple_color());
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            if hub_seg_pill(ui, "Fits / Tight", hub.hf_detail_fits_only, preset).clicked() {
                                hub.hf_detail_fits_only = true;
                            }
                            if hub_seg_pill(ui, "All sizes", !hub.hf_detail_fits_only, preset).clicked() {
                                hub.hf_detail_fits_only = false;
                            }
                        });
                    });

                    let total_ram_bytes = (hub.status.total_ram_mib.max(1) as f64) * 1024.0 * 1024.0;
                    let resumable = hub
                        .status
                        .active_download
                        .as_ref()
                        .is_some_and(|d| d.error.is_some() && !d.done);

                    if displayed_main.is_empty() {
                        ui.label(
                            RichText::new("No builds match this size filter. Click \"All sizes\" to view every quantization.")
                                .font(theme::ui_font(10.5))
                                .color(theme::TEXT_DIM()),
                        );
                    } else {
                        for g in displayed_main {
                            let is_recommended = g.compat == "compatible"
                                && g.fit != "wont_fit"
                                && g.quant.as_deref().is_some_and(|q| {
                                    let qu = q.to_ascii_uppercase();
                                    qu.starts_with("Q4_K") || qu.starts_with("Q3_K") || qu.starts_with("IQ4_")
                                });
                            render_quant_row(
                                hub,
                                ui,
                                preset,
                                &detail.id,
                                g,
                                total_ram_bytes,
                                is_recommended,
                                dl_active,
                                resumable,
                                dl_req,
                            );
                        }
                    }

                    // ── Sidecars (MTP / DFlash / Vision mmproj) ───────────────────
                    if !sidecar_groups.is_empty() {
                        ui.add_space(4.0);
                        egui::CollapsingHeader::new(
                            RichText::new(format!("Draft & Vision Sidecars ({})", sidecar_groups.len()))
                                .font(theme::ui_font(11.0))
                                .strong()
                                .color(theme::TEXT_MUTED()),
                        )
                        .id_salt("hub_detail_sidecars")
                        .default_open(false)
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing.y = 5.0;
                            for g in &sidecar_groups {
                                render_quant_row(
                                    hub,
                                    ui,
                                    preset,
                                    &detail.id,
                                    g,
                                    total_ram_bytes,
                                    false,
                                    dl_active,
                                    resumable,
                                    dl_req,
                                );
                            }
                        });
                    }
                });
        });
}

#[allow(clippy::too_many_arguments)]
fn render_quant_row(
    hub: &HubState,
    ui: &mut Ui,
    preset: ThemePreset,
    repo_id: &str,
    g: &HfGroup,
    total_ram_bytes: f64,
    is_recommended: bool,
    dl_active: bool,
    resumable: bool,
    dl_req: &mut Option<(String, String)>,
) {
    let q = g
        .quant
        .clone()
        .unwrap_or_else(|| quant_label(&g.key));
    let qc = quant_color(&q, preset);
    let (cl, cc) = compat_color(&g.compat, preset);
    let (fl, fc) = fit_color(&g.fit, preset);

    let installed = hub.local_models.iter().any(|m| {
        m.display_name.eq_ignore_ascii_case(&g.key)
            || m.shards.iter().any(|s| s.ends_with(&g.first_file))
    });

    let stroke = if installed {
        Stroke::new(1.0_f32, theme::SUCCESS())
    } else if is_recommended {
        Stroke::new(0.9_f32, preset.purple_color())
    } else {
        Stroke::new(0.6_f32, theme::GLASS_BORDER())
    };
    let bg = if is_recommended {
        theme::GLASS_FILL_ACTIVE()
    } else {
        theme::DARK_CODE_BOX()
    };

    egui::Frame::new()
        .fill(bg)
        .stroke(stroke)
        .corner_radius(CornerRadius::same(9))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                // Fixed-width quant badge (aligns rows like LM Studio's table)
                let (br, _) = ui.allocate_exact_size(egui::vec2(66.0, 38.0), Sense::hover());
                ui.painter().rect_filled(br, CornerRadius::same(7), qc.gamma_multiply(0.16));
                ui.painter().rect_stroke(br, CornerRadius::same(7), Stroke::new(0.8_f32, qc.gamma_multiply(0.8)), egui::StrokeKind::Inside);
                let top_lbl = match g.role.as_str() {
                    "mtp" => "MTP".to_string(),
                    "draft" => "DFlash".to_string(),
                    "mmproj" => "Vision".to_string(),
                    _ => quant_bits(&q).map(|b| format!("{b}-bit")).unwrap_or_else(|| "GGUF".into()),
                };
                ui.painter().text(
                    br.center() - egui::vec2(0.0, 6.5),
                    egui::Align2::CENTER_CENTER,
                    &top_lbl,
                    theme::ui_font(10.5),
                    qc,
                );
                ui.painter().text(
                    br.center() + egui::vec2(0.0, 7.5),
                    egui::Align2::CENTER_CENTER,
                    &q,
                    theme::code_font(8.5),
                    theme::TEXT_MUTED(),
                );

                ui.add_space(6.0);
                // Middle info
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 3.0;
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = egui::vec2(5.0, 2.0);
                        ui.label(
                            RichText::new(&g.key)
                                .font(theme::code_font(10.5))
                                .strong()
                                .color(theme::TEXT_PRIMARY()),
                        );
                        if installed {
                            chip(ui, "Installed", theme::SUCCESS());
                        } else if is_recommended {
                            chip(ui, "★ Recommended", preset.purple_color());
                        }
                        if g.compat != "compatible" {
                            chip(ui, cl, cc);
                        }
                    });
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = egui::vec2(8.0, 2.0);
                        let files_lbl = if g.file_count > 1 {
                            format!("{} shards", g.file_count)
                        } else {
                            "1 file".to_string()
                        };
                        ui.label(
                            RichText::new(files_lbl)
                                .font(theme::code_font(9.5))
                                .color(theme::TEXT_DIM()),
                        );
                        if g.role == "model" || g.role == "shard" {
                            let pct = (g.total_bytes as f64 / total_ram_bytes * 100.0).min(999.0);
                            ui.label(
                                RichText::new(format!("{fl} · {pct:.0}% RAM"))
                                    .font(theme::ui_font(9.5))
                                    .color(fc),
                            );
                        }
                        if let Some(ref sha) = g.first_sha {
                            let short = &sha[..sha.len().min(8)];
                            ui.label(
                                RichText::new(format!("sha:{short}"))
                                    .font(theme::code_font(9.0))
                                    .color(theme::TEXT_DIM()),
                            );
                        }
                    });
                });

                // Right-aligned size + download action
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 10.0;
                    if g.compat == "unsupported" {
                        ui.add_enabled(
                            false,
                            egui::Button::new(RichText::new("Unsupported").font(theme::ui_font(10.0)))
                                .min_size(egui::vec2(84.0, 28.0)),
                        );
                    } else if !g.first_file.is_empty() {
                        let label = if dl_active {
                            "Downloading…"
                        } else if installed {
                            "Re-download"
                        } else if resumable {
                            "Resume"
                        } else {
                            "Download"
                        };
                        let btn = if installed {
                            ui.add_enabled_ui(!dl_active, |ui| hub_glass_btn(ui, label)).inner
                        } else {
                            ui.add_enabled_ui(!dl_active, |ui| hub_accent_btn(ui, label, preset)).inner
                        };
                        if btn
                            .on_hover_text(format!("Downloads all shards into {} (resumable .part files)", hub.models_dir))
                            .clicked()
                        {
                            *dl_req = Some((repo_id.to_string(), g.key.clone()));
                        }
                    }
                    ui.label(
                        RichText::new(format_bytes(g.total_bytes))
                            .font(theme::code_font(11.0))
                            .strong()
                            .color(theme::TEXT_BODY()),
                    );
                });
            });
        });
}

// ════════════════════════════════════════════════════════════════════════════════════════════
// My Models View & Runtime Settings View
// ════════════════════════════════════════════════════════════════════════════════════════════

fn render_my_models_view(
    hub: &mut HubState,
    ui: &mut Ui,
    preset: ThemePreset,
    load_target: &mut Option<LocalModel>,
    delete_target: &mut Option<LocalModel>,
    unload_clicked: &mut bool,
) {
    // Filter bar
    egui::Frame::new()
        .fill(theme::DARK_PANEL_FILL())
        .stroke(Stroke::new(0.7_f32, theme::GLASS_BORDER()))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(12, 8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                draw_icon(ui, Icon::Search, 14.0, theme::TEXT_MUTED());
                ui.add(
                    TextEdit::singleline(&mut hub.local_filter)
                        .frame(false)
                        .hint_text(format!("Filter local models in {}…", hub.models_dir))
                        .desired_width((ui.available_width() - 180.0).max(120.0)),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if hub_accent_btn(ui, "Discover more →", preset).clicked() {
                        hub.hub_section = HubSection::Discover;
                    }
                });
            });
        });

    hub_local_models(hub, ui, preset, load_target, delete_target, unload_clicked);
}

fn render_runtime_logs(hub: &HubState, ui: &mut Ui) {
    if hub.status.logs.is_empty() {
        return;
    }
    ui.add_space(6.0);
    ui.label(RichText::new("HOST LOGS").font(theme::ui_font(10.5)).strong().color(theme::TEXT_MUTED()));
    egui::Frame::new()
        .fill(theme::DARK_CODE_BOX())
        .stroke(Stroke::new(0.6_f32, theme::GLASS_BORDER()))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ScrollArea::vertical()
                .id_salt("hub_runtime_logs_scroll")
                .max_height(220.0)
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    for line in hub.status.logs.iter().rev().take(60).rev() {
                        ui.label(RichText::new(line).font(theme::code_font(10.0)).color(theme::TEXT_MUTED()));
                    }
                });
        });
}

/// Short quantization label parsed from a GGUF file name (e.g. `Q4_K_M`, `Q3_K_XL`, `IQ3_XXS`).
pub fn quant_label(name: &str) -> String {
    let up = name.to_ascii_uppercase();
    let bytes = up.as_bytes();
    for i in 0..bytes.len() {
        let rest = &up[i..];
        let starts = rest.starts_with("IQ")
            || (rest.starts_with('Q') && rest.as_bytes().get(1).is_some_and(|b| b.is_ascii_digit()));
        let boundary = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
        if starts && boundary {
            let end = rest
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .unwrap_or(rest.len());
            let tok = &rest[..end];
            if tok.len() >= 2 && tok.len() <= 9 {
                return tok.to_string();
            }
        }
    }
    for f in ["BF16", "F16", "F32"] {
        if up.contains(f) {
            return f.to_string();
        }
    }
    "GGUF".to_string()
}

fn quant_bits(q: &str) -> Option<u32> {
    let s = q.trim_start_matches('U').trim_start_matches('D').trim_start_matches('-').trim_start_matches('I').trim_start_matches('Q');
    s.chars().next().and_then(|c| c.to_digit(10))
}

fn quant_color(q: &str, preset: ThemePreset) -> Color32 {
    match quant_bits(q) {
        Some(1..=2) => theme::REMOVED(),
        Some(3) => preset.warn_color(),
        Some(4) => preset.purple_color(),
        Some(5..=8) => theme::SUCCESS(),
        _ => theme::BLUE(),
    }
}

fn is_model_loaded(hub: &HubState, m: &LocalModel) -> bool {
    matches!(hub.status.state.as_str(), "ready" | "generating")
        && !hub.status.mock
        && !hub.status.model.is_empty()
        && m.shards.first().is_some_and(|s| s.ends_with(&hub.status.model))
}

fn stat_tile(ui: &mut Ui, label: &str, value: &str, sub: &str, frac: Option<f32>, col: Color32, w: f32) {
    egui::Frame::new()
        .fill(theme::DARK_CODE_BOX())
        .stroke(Stroke::new(0.6_f32, theme::GLASS_BORDER()))
        .corner_radius(CornerRadius::same(9))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.set_width(w);
            ui.set_min_height(50.0);
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 2.0;
                ui.label(RichText::new(label).font(theme::ui_font(10.0)).color(theme::TEXT_DIM()));
                ui.label(RichText::new(value).font(theme::ui_font(15.0)).strong().color(theme::TEXT_PRIMARY()));
                if let Some(f) = frac {
                    let (r, _) = ui.allocate_exact_size(egui::vec2(w, 4.0), Sense::hover());
                    ui.painter().rect_filled(r, CornerRadius::same(2), theme::GLASS_FILL_STRONG());
                    let mut fr = r;
                    fr.set_width(r.width() * f.clamp(0.0, 1.0));
                    ui.painter().rect_filled(fr, CornerRadius::same(2), col);
                }
                if !sub.is_empty() {
                    ui.label(RichText::new(sub).font(theme::ui_font(9.5)).color(theme::TEXT_MUTED()));
                }
            });
        });
}

fn hub_hero(
    hub: &mut HubState,
    ui: &mut Ui,
    preset: ThemePreset,
    load_target: &mut Option<LocalModel>,
    unload_clicked: &mut bool,
) {
    let st = hub.status.clone();
    let state = if st.reachable { st.state.as_str() } else { "offline" };
    let loading = matches!(state, "starting" | "loading");
    let ready = matches!(state, "ready" | "generating");
    let dot = state_dot_color(&st, preset);
    let first_model = hub
        .local_models
        .iter()
        .find(|m| (m.role == "model" || m.role == "shard") && m.compat != "unsupported")
        .cloned();
    let loaded_model = hub.local_models.iter().find(|m| is_model_loaded(hub, m)).cloned();

    egui::Frame::new()
        .fill(theme::GLASS_FILL())
        .stroke(Stroke::new(1.0_f32, if ready { theme::SUCCESS() } else { theme::GLASS_BORDER_BRIGHT() }))
        .corner_radius(CornerRadius::same(14))
        .inner_margin(Margin::symmetric(18, 16))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let (orb, _) = ui.allocate_exact_size(egui::vec2(52.0, 52.0), Sense::hover());
                let t = ui.input(|i| i.time) as f32;
                let pulse = if loading { 0.5 + 0.5 * (t * 3.0).sin() } else { 1.0 };
                ui.painter().circle_filled(orb.center(), 26.0, dot.gamma_multiply(0.16 * pulse + 0.06));
                ui.painter().circle_stroke(orb.center(), 25.0, Stroke::new(2.0_f32, dot.gamma_multiply(0.5 + 0.5 * pulse)));
                let mut ic = ui.new_child(egui::UiBuilder::new().max_rect(Rect::from_center_size(orb.center(), egui::vec2(22.0, 22.0))));
                draw_icon(&mut ic, Icon::Cpu, 22.0, dot);
                if loading {
                    ui.ctx().request_repaint_after(Duration::from_millis(80));
                }
                ui.add_space(8.0);
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 4.0;
                    let title = match (&loaded_model, state) {
                        (Some(m), _) => m.display_name.clone(),
                        (None, "ready" | "generating") if st.mock => "Mock engine (no model)".to_string(),
                        (None, "starting" | "loading") => "Loading model…".to_string(),
                        (None, "offline") => "Local engine offline".to_string(),
                        _ => "No model loaded".to_string(),
                    };
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(title).font(theme::ui_font(17.0)).strong().color(theme::TEXT_PRIMARY()));
                        chip(ui, st.short_label(), dot);
                        if let Some(ref m) = loaded_model {
                            let q = quant_label(&m.display_name);
                            chip(ui, &q, quant_color(&q, preset));
                        }
                    });
                    let sub = if ready {
                        let mut s = String::from("Ready to chat");
                        if st.tok_s_last > 0.0 {
                            s.push_str(&format!("  ·  last {:.1} tok/s", st.tok_s_last));
                        }
                        if st.load_ms > 0 {
                            s.push_str(&format!("  ·  loaded in {:.1}s", st.load_ms as f64 / 1000.0));
                        }
                        s
                    } else if loading {
                        "Mapping weights into memory and warming the GPU — usually 10–30 s".to_string()
                    } else if state == "offline" {
                        "The local host starts automatically. Click Start if it did not.".to_string()
                    } else if let Some(ref m) = first_model {
                        format!("One click loads {} ({})", m.display_name, format_bytes(m.total_bytes))
                    } else {
                        "No compatible GGUF found yet — download one from Discover".to_string()
                    };
                    ui.label(RichText::new(sub).font(theme::ui_font(11.5)).color(theme::TEXT_MUTED()));
                });
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    let big = |ui: &mut Ui, label: &str, fill: Color32, fg: Color32| {
                        ui.add(
                            egui::Button::new(RichText::new(label).font(theme::ui_font(13.0)).strong().color(fg))
                                .fill(fill)
                                .stroke(Stroke::NONE)
                                .corner_radius(CornerRadius::same(9))
                                .min_size(egui::vec2(118.0, 36.0)),
                        )
                    };
                    if state == "offline" {
                        if big(ui, "Start", preset.accent_color(), theme::ACCENT_PILL_TEXT()).clicked() {
                            hub.ensure_host_running();
                        }
                    } else if loading {
                        if big(ui, "Cancel", theme::GLASS_FILL_STRONG(), theme::TEXT_PRIMARY()).clicked() {
                            *unload_clicked = true;
                        }
                    } else if ready {
                        if big(ui, "Unload", theme::GLASS_FILL_STRONG(), theme::TEXT_PRIMARY()).clicked() {
                            *unload_clicked = true;
                        }
                    } else if let Some(m) = first_model.clone() {
                        if big(ui, "Load model", preset.accent_color(), theme::ACCENT_PILL_TEXT()).clicked() {
                            *load_target = Some(m);
                        }
                    }
                    if hub_glass_btn(ui, "Refresh").clicked() {
                        hub.ensure_host_running();
                        hub.refresh_status();
                        hub.refresh_local_models();
                    }
                });
            });

            if loading {
                ui.add_space(10.0);
                let (r, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 4.0), Sense::hover());
                ui.painter().rect_filled(r, CornerRadius::same(2), theme::GLASS_FILL_STRONG());
                let t = (ui.input(|i| i.time) as f32 * 0.6).fract();
                let w = r.width() * 0.28;
                let x = r.left() + (r.width() + w) * t - w;
                let seg = Rect::from_min_max(egui::pos2(x.max(r.left()), r.top()), egui::pos2((x + w).min(r.right()), r.bottom()));
                ui.painter().rect_filled(seg, CornerRadius::same(2), dot);
            }

            ui.add_space(12.0);
            let tile_w = ((ui.available_width() - 3.0 * 8.0) / 4.0 - 22.0).max(90.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(8.0, 8.0);
                let total = st.total_ram_mib.max(1) as f32;
                let used = (st.total_ram_mib.saturating_sub(st.free_ram_mib)) as f32;
                stat_tile(
                    ui,
                    "SYSTEM RAM",
                    &format!("{:.1} / {:.0} GB", used / 1024.0, total / 1024.0),
                    &format!("{:.1} GB free", st.free_ram_mib as f32 / 1024.0),
                    Some(used / total),
                    if used / total > 0.9 { theme::REMOVED() } else { theme::SUCCESS() },
                    tile_w,
                );
                stat_tile(
                    ui,
                    "SPEED",
                    &if st.tok_s_last > 0.0 { format!("{:.1} tok/s", st.tok_s_last) } else { "—".to_string() },
                    "last generation",
                    None,
                    preset.purple_color(),
                    tile_w,
                );
                let mode = ["Accurate", "Balanced", "Fast", "Fastest"][hub.cfg_speed.min(3) as usize];
                stat_tile(
                    ui,
                    "MODE",
                    mode,
                    &format!("{} threads · {}", hub.cfg_threads, if hub.cfg_cuda { "GPU on" } else { "CPU only" }),
                    None,
                    preset.purple_color(),
                    tile_w,
                );
                stat_tile(
                    ui,
                    "CONTEXT",
                    &format!("{}k", hub.cfg_max_seq / 1024),
                    "tokens per chat",
                    None,
                    preset.purple_color(),
                    tile_w,
                );
            });

            if let Some(ref err) = st.error {
                ui.add_space(8.0);
                egui::Frame::new()
                    .fill(theme::REMOVED_LINE_BG)
                    .stroke(Stroke::new(0.8_f32, theme::REMOVED()))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::symmetric(10, 6))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(RichText::new(err).font(theme::code_font(10.5)).color(theme::REMOVED()));
                    });
            }
        });
}

fn hub_performance(hub: &mut HubState, ui: &mut Ui, preset: ThemePreset) {
    ui.add_space(4.0);
    ui.label(RichText::new("PERFORMANCE").font(theme::ui_font(10.5)).strong().color(theme::TEXT_MUTED()));
    let modes: [(u8, &str, &str, &str); 4] = [
        (0, "Accurate", "8 experts", "Best quality"),
        (1, "Balanced", "6 experts", "Small quality cost"),
        (2, "Fast", "5 experts", "Recommended"),
        (3, "Fastest", "4 experts", "Lowest quality"),
    ];
    let tile_w = ((ui.available_width() - 3.0 * 8.0) / 4.0 - 2.0).max(110.0);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(8.0, 8.0);
        for (idx, name, sub, note) in modes {
            let sel = hub.cfg_speed == idx;
            let resp = egui::Frame::new()
                .fill(if sel { theme::GLASS_FILL_ACTIVE() } else { theme::DARK_CODE_BOX() })
                .stroke(Stroke::new(if sel { 1.2_f32 } else { 0.6_f32 }, if sel { preset.purple_color() } else { theme::GLASS_BORDER() }))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(Margin::symmetric(12, 9))
                .show(ui, |ui| {
                    ui.set_width(tile_w - 24.0);
                    ui.set_min_height(46.0);
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 2.0;
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(name).font(theme::ui_font(13.0)).strong().color(theme::TEXT_PRIMARY()));
                            if idx == 2 {
                                chip(ui, "★", preset.warn_color());
                            }
                        });
                        ui.label(RichText::new(sub).font(theme::ui_font(10.5)).color(theme::TEXT_MUTED()));
                        ui.label(RichText::new(note).font(theme::ui_font(9.5)).color(if sel { preset.purple_color() } else { theme::TEXT_DIM() }));
                    });
                })
                .response
                .interact(Sense::click());
            if resp.hovered() {
                ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
            }
            if resp.on_hover_text("MoE experts used per token: fewer = faster, slightly less accurate").clicked() {
                hub.cfg_speed = idx;
                hub.cfg_hw_dirty = true;
            }
        }
    });
    ui.add_space(4.0);
    egui::Frame::new()
        .fill(theme::DARK_CODE_BOX())
        .stroke(Stroke::new(0.6_f32, theme::GLASS_BORDER()))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(12, 8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(5.0, 5.0);
                ui.label(RichText::new("Context").font(theme::ui_font(10.5)).color(theme::TEXT_DIM()));
                for (v, l) in [(4096u32, "4k"), (8192, "8k"), (16384, "16k"), (32768, "32k"), (65536, "64k"), (131072, "128k")] {
                    if hub_seg_pill(ui, l, hub.cfg_max_seq == v, preset).clicked() {
                        hub.cfg_max_seq = v;
                        hub.cfg_hw_dirty = true;
                    }
                }
                ui.add_space(10.0);
                ui.label(RichText::new("CPU threads").font(theme::ui_font(10.5)).color(theme::TEXT_DIM()));
                for t in [4u32, 6, 8, 12] {
                    if hub_seg_pill(ui, &t.to_string(), hub.cfg_threads == t, preset)
                        .on_hover_text("Match physical CPU cores (6 on Ryzen 5 4600H); too many threads slows decode via spin contention")
                        .clicked()
                    {
                        hub.cfg_threads = t;
                        hub.cfg_hw_dirty = true;
                    }
                }
                ui.add_space(10.0);
                if hub_seg_pill(
                    ui,
                    if hub.cfg_cuda { "GPU acceleration: On" } else { "GPU acceleration: Off" },
                    hub.cfg_cuda,
                    preset,
                )
                .on_hover_text("Use the NVIDIA GPU for attention, DeltaNet and the LM head")
                .clicked()
                {
                    hub.cfg_cuda = !hub.cfg_cuda;
                    hub.cfg_hw_dirty = true;
                }
            });
            ui.label(RichText::new("Hardware settings apply the next time a model is loaded.").font(theme::ui_font(9.5)).color(theme::TEXT_DIM()));
        });

    ui.add_space(6.0);
    ui.horizontal(|ui| {
        ui.label(RichText::new("SAMPLING & CREATIVITY").font(theme::ui_font(10.5)).strong().color(theme::TEXT_MUTED()));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            for (lbl, temp, rep, pres, last_n) in [
                ("Reset", 0.0_f32, 1.05_f32, 0.0_f32, 64u32),
                ("Creative", 0.85, 1.08, 0.15, 128),
                ("Balanced", 0.40, 1.05, 0.05, 96),
                ("Coding", 0.0, 1.02, 0.0, 64),
            ] {
                let active = lbl != "Reset" && (hub.cfg_temperature - temp).abs() < 0.02;
                if hub_seg_pill(ui, lbl, active, preset).clicked() {
                    hub.cfg_temperature = temp;
                    hub.cfg_repeat_penalty = rep;
                    hub.cfg_presence_penalty = pres;
                    hub.cfg_repeat_last_n = last_n;
                    hub.cfg_sampling_dirty = true;
                }
            }
        });
    });
    egui::Frame::new()
        .fill(theme::DARK_CODE_BOX())
        .stroke(Stroke::new(0.6_f32, theme::GLASS_BORDER()))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(14, 10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.spacing_mut().item_spacing.y = 8.0;

            let mut changed = false;
            ui.horizontal(|ui| {
                ui.label(RichText::new("Temperature").font(theme::ui_font(11.0)).strong().color(theme::TEXT_BODY()));
                ui.add_space(6.0);
                let sl = ui.add(
                    egui::Slider::new(&mut hub.cfg_temperature, 0.0..=1.5)
                        .step_by(0.05)
                        .fixed_decimals(2),
                );
                if sl.changed() {
                    changed = true;
                }
                let hint = if hub.cfg_temperature <= 0.05 {
                    "Exact / deterministic"
                } else if hub.cfg_temperature < 0.55 {
                    "Focused & steady"
                } else if hub.cfg_temperature < 0.95 {
                    "Balanced & creative"
                } else {
                    "High variation"
                };
                ui.label(RichText::new(hint).font(theme::ui_font(10.0)).color(theme::TEXT_MUTED()));
            });

            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(14.0, 6.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Repeat penalty").font(theme::ui_font(10.5)).color(theme::TEXT_MUTED()));
                    if ui.add(egui::Slider::new(&mut hub.cfg_repeat_penalty, 1.0..=1.5).step_by(0.01).fixed_decimals(2)).changed() {
                        changed = true;
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Presence penalty").font(theme::ui_font(10.5)).color(theme::TEXT_MUTED()));
                    if ui.add(egui::Slider::new(&mut hub.cfg_presence_penalty, 0.0..=1.0).step_by(0.05).fixed_decimals(2)).changed() {
                        changed = true;
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Repeat window").font(theme::ui_font(10.5)).color(theme::TEXT_MUTED()));
                    if ui.add(egui::Slider::new(&mut hub.cfg_repeat_last_n, 0..=512).step_by(16.0)).changed() {
                        changed = true;
                    }
                });
            });

            ui.label(
                RichText::new("Applies immediately to every new message in Chat.")
                    .font(theme::ui_font(9.5))
                    .color(theme::TEXT_DIM()),
            );

            if changed {
                hub.cfg_sampling_dirty = true;
            }
        });
}

fn hub_local_models(
    hub: &mut HubState,
    ui: &mut Ui,
    preset: ThemePreset,
    load_target: &mut Option<LocalModel>,
    delete_target: &mut Option<LocalModel>,
    unload_clicked: &mut bool,
) {
    let filter_lc = hub.local_filter.trim().to_ascii_lowercase();
    let models: Vec<LocalModel> = hub
        .local_models
        .iter()
        .filter(|m| {
            (m.role == "model" || m.role == "shard")
                && (filter_lc.is_empty()
                    || m.display_name.to_ascii_lowercase().contains(&filter_lc)
                    || m.arch.to_ascii_lowercase().contains(&filter_lc))
        })
        .cloned()
        .collect();
    let others: Vec<LocalModel> = hub
        .local_models
        .iter()
        .filter(|m| !(m.role == "model" || m.role == "shard"))
        .cloned()
        .collect();
    ui.horizontal(|ui| {
        ui.label(RichText::new("INSTALLED MODELS").font(theme::ui_font(10.5)).strong().color(theme::TEXT_MUTED()));
        chip(ui, &models.len().to_string(), preset.purple_color());
    });
    if models.is_empty() {
        egui::Frame::new()
            .fill(theme::DARK_CODE_BOX())
            .stroke(Stroke::new(0.7_f32, theme::GLASS_BORDER()))
            .corner_radius(CornerRadius::same(12))
            .inner_margin(Margin::symmetric(16, 18))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(RichText::new(format!("No matching GGUF models in {}", hub.models_dir)).font(theme::ui_font(13.0)).strong().color(theme::TEXT_PRIMARY()));
                ui.label(RichText::new("Open Discover to browse and download models from Hugging Face — 4-bit (Q4_K_M) balances quality and speed; 3-bit (Q3_K_XL) uses less RAM.").font(theme::ui_font(11.0)).color(theme::TEXT_MUTED()));
            });
    }
    let total_ram = hub.status.total_ram_mib.max(1) as f64 * 1024.0 * 1024.0;
    let busy = matches!(hub.status.state.as_str(), "starting" | "loading");
    for m in &models {
        let loaded = is_model_loaded(hub, m);
        let q = quant_label(&m.display_name);
        let qc = quant_color(&q, preset);
        let (cl, cc) = compat_color(&m.compat, preset);
        let (fl, fc) = fit_color(&m.fit, preset);
        egui::Frame::new()
            .fill(if loaded { theme::GLASS_FILL_ACTIVE() } else { theme::DARK_CODE_BOX() })
            .stroke(Stroke::new(if loaded { 1.2_f32 } else { 0.7_f32 }, if loaded { theme::SUCCESS() } else { theme::GLASS_BORDER() }))
            .corner_radius(CornerRadius::same(12))
            .inner_margin(Margin::symmetric(14, 12))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    let (br, _) = ui.allocate_exact_size(egui::vec2(58.0, 44.0), Sense::hover());
                    ui.painter().rect_filled(br, CornerRadius::same(9), qc.gamma_multiply(0.18));
                    ui.painter().rect_stroke(br, CornerRadius::same(9), Stroke::new(1.0_f32, qc), egui::StrokeKind::Inside);
                    let bits = quant_bits(&q).map(|b| format!("{b}-bit")).unwrap_or_else(|| "GGUF".into());
                    ui.painter().text(br.center() - egui::vec2(0.0, 7.0), egui::Align2::CENTER_CENTER, &bits, theme::ui_font(11.5), qc);
                    ui.painter().text(br.center() + egui::vec2(0.0, 9.0), egui::Align2::CENTER_CENTER, &q, theme::code_font(8.5), theme::TEXT_MUTED());
                    ui.add_space(6.0);
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 4.0;
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = egui::vec2(6.0, 3.0);
                            ui.label(RichText::new(&m.display_name).font(theme::ui_font(13.0)).strong().color(theme::TEXT_PRIMARY()));
                            if loaded {
                                chip(ui, "● Loaded", theme::SUCCESS());
                            }
                            chip(ui, cl, cc);
                            if m.mtp_sidecar.is_some() {
                                chip(ui, "MTP draft", theme::BLUE());
                            }
                        });
                        let shards = if m.shards.len() > 1 { format!("{} files", m.shards.len()) } else { "1 file".into() };
                        ui.label(
                            RichText::new(format!("{}  ·  {}  ·  {}", m.arch, format_bytes(m.total_bytes), shards))
                                .font(theme::code_font(10.0))
                                .color(theme::TEXT_MUTED()),
                        );
                        let ram_bytes = if m.resident_bytes > 0 { m.resident_bytes } else { m.total_bytes };
                        let frac = (ram_bytes as f64 / total_ram) as f32;
                        ui.horizontal(|ui| {
                            let w = (ui.available_width() - 240.0).clamp(90.0, 260.0);
                            let (r, _) = ui.allocate_exact_size(egui::vec2(w, 5.0), Sense::hover());
                            ui.painter().rect_filled(r, CornerRadius::same(3), theme::GLASS_FILL_STRONG());
                            let mut fr = r;
                            fr.set_width(r.width() * frac.clamp(0.0, 1.0));
                            ui.painter().rect_filled(fr, CornerRadius::same(3), fc);
                            ui.label(
                                RichText::new(format!("{fl}: {:.0}% of RAM", frac * 100.0))
                                    .font(theme::ui_font(9.5))
                                    .color(fc),
                            );
                        });
                        if let Some(ref why) = m.note {
                            ui.label(RichText::new(why).font(theme::ui_font(10.5)).color(theme::REMOVED()));
                        }
                    });
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        let confirming = hub.confirm_delete_id.as_deref() == Some(m.id.as_str());
                        if confirming {
                            if hub_glass_btn(ui, "Keep").clicked() {
                                hub.confirm_delete_id = None;
                            }
                            if ui
                                .add(
                                    egui::Button::new(RichText::new("Delete files").font(theme::ui_font(10.5)).strong().color(theme::TEXT_PRIMARY()))
                                        .fill(theme::CLOSE_HOVER)
                                        .corner_radius(CornerRadius::same(7))
                                        .min_size(egui::vec2(0.0, 28.0)),
                                )
                                .clicked()
                            {
                                *delete_target = Some(m.clone());
                            }
                            return;
                        }
                        if !loaded
                            && icon_button(
                                ui,
                                Icon::Trash,
                                28.0,
                                13.0,
                                theme::GLASS_FILL(),
                                theme::REMOVED_LINE_BG,
                                Stroke::new(0.6_f32, theme::GLASS_BORDER()),
                                theme::REMOVED(),
                                7.0,
                            )
                            .on_hover_text("Delete model files")
                            .clicked()
                        {
                            hub.confirm_delete_id = Some(m.id.clone());
                        }
                        let btn = |ui: &mut Ui, l: &str, fill: Color32, fg: Color32| {
                            ui.add(
                                egui::Button::new(RichText::new(l).font(theme::ui_font(12.0)).strong().color(fg))
                                    .fill(fill)
                                    .stroke(Stroke::NONE)
                                    .corner_radius(CornerRadius::same(8))
                                    .min_size(egui::vec2(88.0, 30.0)),
                            )
                        };
                        if m.compat == "unsupported" {
                            ui.add_enabled(false, egui::Button::new("Unsupported").min_size(egui::vec2(88.0, 30.0)))
                                .on_hover_text(m.note.clone().unwrap_or_else(|| format!("Not supported by WinInfer: {}", m.arch)));
                        } else if loaded {
                            if btn(ui, "Unload", theme::GLASS_FILL_STRONG(), theme::TEXT_PRIMARY()).clicked() {
                                *unload_clicked = true;
                            }
                        } else if ui
                            .add_enabled(
                                !busy,
                                egui::Button::new(RichText::new("Load").font(theme::ui_font(12.0)).strong().color(theme::ACCENT_PILL_TEXT()))
                                    .fill(preset.accent_color())
                                    .corner_radius(CornerRadius::same(8))
                                    .min_size(egui::vec2(88.0, 30.0)),
                            )
                            .on_hover_text(if hub.status.state == "ready" { "Switch to this model" } else { "Load this model" })
                            .clicked()
                        {
                            *load_target = Some(m.clone());
                        }
                    });
                });
            });
    }
    if !others.is_empty() {
        egui::CollapsingHeader::new(
            RichText::new(format!("Other GGUF files ({})", others.len())).font(theme::ui_font(10.5)).color(theme::TEXT_MUTED()),
        )
        .id_salt("hub_other_files")
        .default_open(false)
        .show(ui, |ui| {
            for m in &others {
                ui.horizontal(|ui| {
                    chip(ui, &m.role, theme::TEXT_DIM());
                    ui.label(RichText::new(&m.display_name).font(theme::ui_font(11.0)).color(theme::TEXT_BODY()));
                    ui.label(RichText::new(format_bytes(m.total_bytes)).font(theme::code_font(10.0)).color(theme::TEXT_MUTED()));
                });
            }
        });
    }
}

#[cfg(test)]
mod hub_tests {
    use super::*;

    #[test]
    fn parses_quant_labels() {
        assert_eq!(quant_label("Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"), "Q4_K_M");
        assert_eq!(quant_label("Qwen4-35B-A3B-Q3_K_M.gguf"), "Q3_K_M");
        assert_eq!(quant_label("Qwen4-35B-A3B-IQ3_XXS.gguf"), "IQ3_XXS");
        assert_eq!(quant_label("model-f16.gguf"), "F16");
        assert_eq!(quant_bits("IQ3_XXS"), Some(3));
        assert_eq!(quant_bits("Q4_K_M"), Some(4));
    }

    #[test]
    fn extracts_exact_hf_repo() {
        assert_eq!(
            extract_exact_repo("unsloth/Qwen4-35B-A3B-GGUF"),
            Some("unsloth/Qwen4-35B-A3B-GGUF".to_string())
        );
        assert_eq!(
            extract_exact_repo("https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main"),
            Some("unsloth/Qwen4-35B-A3B-GGUF".to_string())
        );
        assert_eq!(extract_exact_repo("Qwen4-35B Q4_K_M"), None);
    }
}
