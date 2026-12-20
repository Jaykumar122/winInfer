//! Thin IDE control-plane client & UI for `wininfer-host` + Hugging Face Model Hub.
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

#[derive(Debug, Clone, Default)]
pub struct DownloadInfo {
    pub filename: String,
    pub bytes_done: u64,
    pub total_bytes: u64,
    pub speed_bps: u64,
    pub eta_s: f64,
    pub done: bool,
    pub error: Option<String>,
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
}

#[derive(Debug, Clone)]
pub struct HfSearchItem {
    pub id: String,
    pub downloads: u64,
    pub gated: bool,
    pub compat: String,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct HfGroup {
    pub key: String,
    pub label: String,
    pub quant: Option<String>,
    pub total_bytes: u64,
    pub first_file: String,
    pub first_sha: Option<String>,
    pub compat: String,
    pub fit: String,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct HfRepoDetail {
    pub id: String,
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
    pub hf_query: String,
    pub hf_compatible_only: bool,
    pub hf_results: Vec<HfSearchItem>,
    pub hf_selected_repo: Option<HfRepoDetail>,
    pub hf_status_msg: String,
    pub confirm_delete_id: Option<String>,
    pub show_models_tab: bool,
    pub show_backend_popover: bool,
    pub cfg_threads: u32,
    pub cfg_max_seq: u32,
    pub cfg_cuda: bool,
    pub cfg_speed: u8, // 0=Exact(top-8), 1=Bal(top-6), 2=Turbo(top-5), 3=Ultra(top-4)
    pub busy: bool,
    tx: Sender<HubMsg>,
    rx: Receiver<HubMsg>,
    last_poll: Instant,
    spawned_host: Option<Child>,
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
                max_seq: 16384,
                enable_cuda: true,
                ..Default::default()
            },
            local_models: Vec::new(),
            hf_query: "Qwen4".to_string(),
            hf_compatible_only: true,
            hf_results: Vec::new(),
            hf_selected_repo: None,
            hf_status_msg: String::new(),
            confirm_delete_id: None,
            show_models_tab: open_tab,
            show_backend_popover: false,
            cfg_threads: 6,
            cfg_max_seq: 16384,
            cfg_cuda: true,
            cfg_speed: 2, // Default Turbo (uniform top-5): ~18.3 tok/s code, ~14.2 tok/s prose @ 16k ctx
            busy: false,
            tx,
            rx,
            last_poll: Instant::now() - Duration::from_secs(10),
            spawned_host: None,
            host_token_file: PathBuf::from(r"D:\WinInfer\editor\.host-token"),
        };
        st.refresh_status();
        st.refresh_local_models();
        st
    }

    pub fn is_active(&self) -> bool {
        self.busy
            || matches!(self.status.state.as_str(), "starting" | "loading" | "generating")
            || self
                .status
                .active_download
                .as_ref()
                .is_some_and(|d| !d.done && d.error.is_none())
    }

    /// Ensures a local `wininfer-host` control daemon is running on `127.0.0.1:8787`.
    pub fn ensure_host_running(&mut self) {
        if self.status.reachable || self.spawned_host.is_some() {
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
            .arg(r"D:\WinInfer\models")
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
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                HubMsg::Status(Ok(s)) => {
                    self.status = s;
                    self.busy = false;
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
                    self.hf_status_msg = format!("{} repo(s)", list.len());
                    self.hf_results = list;
                    self.busy = false;
                }
                HubMsg::HfSearch(Err(e)) => {
                    self.hf_status_msg = e;
                    self.busy = false;
                }
                HubMsg::HfRepo(Ok(detail)) => {
                    self.hf_selected_repo = Some(detail);
                    self.busy = false;
                }
                HubMsg::HfRepo(Err(e)) => {
                    self.hf_status_msg = e;
                    self.busy = false;
                }
                HubMsg::ActionNote(note) => {
                    self.hf_status_msg = note;
                    self.busy = false;
                }
            }
        }
        // Only poll periodically while something active is happening or popover/tab is open.
        let interval = if self.is_active() {
            Duration::from_millis(450)
        } else if self.show_models_tab || self.show_backend_popover {
            Duration::from_secs(3)
        } else {
            return;
        };
        if self.last_poll.elapsed() >= interval {
            self.last_poll = Instant::now();
            self.refresh_status();
        }
    }

    pub fn refresh_status(&mut self) {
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

    /// One-click helper to auto-start host and load the first compatible local model.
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
        self.busy = true;
        self.hf_status_msg = "Searching Hugging Face...".to_string();
        let addr = self.host_addr.clone();
        let tok = self.host_token.clone();
        let q = self.hf_query.clone();
        let tx = self.tx.clone();
        thread::spawn(move || {
            let body = json!({"query": q, "limit": 20});
            let res = http_json(&addr, "POST", "/control/hf/search", &tok, Some(&body)).map(|v| {
                v.get("results")
                    .and_then(|a| a.as_array())
                    .map(|arr| {
                        arr.iter()
                            .map(|x| HfSearchItem {
                                id: x.get("id").and_then(|s| s.as_str()).unwrap_or("").to_string(),
                                downloads: x.get("downloads").and_then(|n| n.as_u64()).unwrap_or(0),
                                gated: x.get("gated").and_then(|b| b.as_bool()).unwrap_or(false),
                                compat: x.get("compat").and_then(|s| s.as_str()).unwrap_or("unknown").to_string(),
                            })
                            .collect()
                    })
                    .unwrap_or_default()
            });
            let _ = tx.send(HubMsg::HfSearch(res));
        });
    }

    pub fn inspect_hf_repo(&mut self, repo_id: &str) {
        self.busy = true;
        self.hf_status_msg = format!("Loading {repo_id}...");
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
                                let first_file = files
                                    .and_then(|a| a.first())
                                    .and_then(|f| f.get("rfilename"))
                                    .and_then(|s| s.as_str())
                                    .unwrap_or("")
                                    .to_string();
                                let first_sha = files
                                    .and_then(|a| a.first())
                                    .and_then(|f| f.get("sha256"))
                                    .and_then(|s| s.as_str())
                                    .map(str::to_string);
                                HfGroup {
                                    key: g.get("key").and_then(|s| s.as_str()).unwrap_or("").to_string(),
                                    label: g.get("label").and_then(|s| s.as_str()).unwrap_or("").to_string(),
                                    quant: g.get("quant").and_then(|s| s.as_str()).map(str::to_string),
                                    total_bytes: g.get("total_bytes").and_then(|n| n.as_u64()).unwrap_or(0),
                                    first_file,
                                    first_sha,
                                    compat: g.get("compat").and_then(|s| s.as_str()).unwrap_or("unknown").to_string(),
                                    fit: g.get("fit").and_then(|s| s.as_str()).unwrap_or("tight").to_string(),
                                }
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                HfRepoDetail {
                    id: v.get("id").and_then(|s| s.as_str()).unwrap_or("").to_string(),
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

    pub fn download_hf_file(&mut self, repo_id: &str, rfilename: &str) {
        let addr = self.host_addr.clone();
        let tok = self.host_token.clone();
        let body = json!({"repo_id": repo_id, "rfilename": rfilename});
        let tx = self.tx.clone();
        let fn_clone = rfilename.to_string();
        thread::spawn(move || {
            let res = http_json(&addr, "POST", "/control/hf/download", &tok, Some(&body));
            let note = match res {
                Ok(_) => format!("Started download: {fn_clone}"),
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
    let _ = stream.set_read_timeout(Some(Duration::from_secs(12)));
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
        return theme::TEXT_DIM;
    }
    match st.state.as_str() {
        "ready" => theme::SUCCESS,
        "generating" | "starting" | "loading" => preset.warn_color(),
        "error" => theme::REMOVED,
        _ => theme::TEXT_MUTED,
    }
}

fn chip(ui: &mut Ui, label: &str, col: Color32) {
    let bg = Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 34);
    egui::Frame::new()
        .fill(bg)
        .stroke(Stroke::new(0.6_f32, col))
        .corner_radius(CornerRadius::same(99))
        .inner_margin(Margin::symmetric(6, 1))
        .show(ui, |ui| {
            ui.label(RichText::new(label).font(theme::ui_font(9.5)).color(col));
        });
}

fn compat_color(c: &str, preset: ThemePreset) -> (&'static str, Color32) {
    match c {
        "compatible" => ("Compatible", theme::SUCCESS),
        "partial" => ("Partial", preset.warn_color()),
        "unsupported" => ("Unsupported", theme::REMOVED),
        _ => ("Check arch", theme::TEXT_MUTED),
    }
}

fn fit_color(f: &str, preset: ThemePreset) -> (&'static str, Color32) {
    match f {
        "fits" => ("Fits", theme::SUCCESS),
        "tight" => ("Tight", preset.warn_color()),
        "wont_fit" => ("Won't fit", theme::REMOVED),
        _ => ("?", theme::TEXT_MUTED),
    }
}

/// Renders the compact backend status badge inside the Right Agent Panel header + popover.
pub fn render_backend_badge(hub: &mut HubState, ui: &mut Ui, preset: ThemePreset) -> Rect {
    let dot = state_dot_color(&hub.status, preset);
    let label = hub.status.short_label();
    let fr = egui::Frame::new()
        .fill(theme::DARK_CODE_BOX)
        .stroke(Stroke::new(0.7_f32, theme::GLASS_BORDER))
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
                                .color(theme::TEXT_PRIMARY),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if icon_button(
                                ui,
                                Icon::Close,
                                18.0,
                                10.0,
                                Color32::TRANSPARENT,
                                theme::GLASS_FILL_HOVER,
                                Stroke::NONE,
                                theme::TEXT_MUTED,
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
                                    .color(theme::TEXT_BODY),
                            );
                        }
                        if hub.status.load_ms > 0 {
                            ui.label(
                                RichText::new(format!("load {}ms", hub.status.load_ms))
                                    .font(theme::code_font(10.0))
                                    .color(theme::TEXT_MUTED),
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
                            .color(theme::TEXT_MUTED),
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
                        ui.label(RichText::new(err).font(theme::ui_font(10.0)).color(theme::REMOVED));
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
                                            .color(theme::ACCENT_PILL_TEXT),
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
                        if ui.button(if matches!(hub.status.state.as_str(), "ready" | "generating") { "Unload" } else { "Stop" }).clicked() {
                            hub.post_control("/control/stop", json!({}));
                        }
                        if ui.button("Restart").clicked() {
                            hub.post_control("/control/restart", json!({}));
                        }
                    });
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Threads:").font(theme::ui_font(10.5)).color(theme::TEXT_MUTED));
                        for t in [4u32, 6, 8] {
                            let sel = hub.cfg_threads == t;
                            if ui.selectable_label(sel, format!("{t}")).clicked() {
                                hub.cfg_threads = t;
                            }
                        }
                        ui.checkbox(&mut hub.cfg_cuda, "CUDA");
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("MoE:").font(theme::ui_font(10.5)).color(theme::TEXT_MUTED));
                        for (idx, lbl) in [(0u8, "Exact"), (1u8, "Bal"), (2u8, "Turbo"), (3u8, "Ultra")] {
                            if ui.selectable_label(hub.cfg_speed == idx, lbl).clicked() {
                                hub.cfg_speed = idx;
                            }
                        }
                    });
                    ui.add_space(4.0);
                    if ui.button("Open Models Hub…").clicked() {
                        hub.show_models_tab = true;
                        hub.show_backend_popover = false;
                        hub.refresh_local_models();
                    }
                    if !hub.status.logs.is_empty() {
                        ui.separator();
                        ui.label(RichText::new("LOGS").font(theme::ui_font(9.5)).color(theme::TEXT_MUTED));
                        ScrollArea::vertical()
                            .id_salt("host_logs_scroll")
                            .max_height(100.0)
                            .stick_to_bottom(true)
                            .show(ui, |ui| {
                                for line in hub.status.logs.iter().rev().take(24).rev() {
                                    ui.label(
                                        RichText::new(line)
                                            .font(theme::code_font(9.5))
                                            .color(theme::TEXT_MUTED),
                                    );
                                }
                            });
                    }
                });
        });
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
        theme::GLASS_FILL
    };
    let text_col = if active {
        theme::ACCENT_PILL_TEXT
    } else {
        theme::TEXT_MUTED
    };
    let stroke = if active {
        Stroke::NONE
    } else {
        Stroke::new(0.6_f32, theme::GLASS_BORDER)
    };
    ui.add(
        egui::Button::new(RichText::new(label).font(theme::ui_font(10.5)).color(text_col))
            .fill(fill)
            .stroke(stroke)
            .corner_radius(CornerRadius::same(6))
            .min_size(egui::vec2(0.0, 22.0)),
    )
}

fn hub_glass_btn(ui: &mut Ui, label: &str) -> egui::Response {
    ui.add(
        egui::Button::new(
            RichText::new(label)
                .font(theme::ui_font(10.5))
                .color(theme::TEXT_PRIMARY),
        )
        .fill(theme::GLASS_FILL_STRONG)
        .stroke(Stroke::new(0.6_f32, theme::GLASS_BORDER_BRIGHT))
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
                .color(theme::ACCENT_PILL_TEXT),
        )
        .fill(preset.accent_color())
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(7))
        .min_size(egui::vec2(0.0, 25.0)),
    )
}

/// Renders the docked Center **Models Hub** tab (runtime bar + local models + HF search + repo details + download row).
pub fn render_models_tab(
    hub: &mut HubState,
    ui: &mut Ui,
    preset: ThemePreset,
    selected_model: &mut String,
) {
    let mut load_target: Option<LocalModel> = None;
    let mut delete_target: Option<LocalModel> = None;
    let mut unload_clicked = false;
    let mut inspect_repo: Option<String> = None;
    let mut clear_selected_repo = false;
    let mut dl_req: Option<(String, String)> = None;

    ScrollArea::vertical()
        .id_salt("models_hub_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            egui::Frame::new()
                .inner_margin(Margin::symmetric(18, 14))
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 8.0;

                    // ── Hero Header Card ─────────────────────────────────────
                    egui::Frame::new()
                        .fill(theme::GLASS_FILL)
                        .stroke(Stroke::new(0.8_f32, theme::GLASS_BORDER_BRIGHT))
                        .corner_radius(CornerRadius::same(12))
                        .inner_margin(Margin::symmetric(14, 12))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                // Icon badge
                                let (badge_rect, _) =
                                    ui.allocate_exact_size(egui::vec2(34.0, 34.0), Sense::hover());
                                ui.painter().rect_filled(
                                    badge_rect,
                                    CornerRadius::same(9),
                                    theme::GLASS_FILL_ACTIVE,
                                );
                                ui.painter().rect_stroke(
                                    badge_rect,
                                    CornerRadius::same(9),
                                    Stroke::new(0.8_f32, preset.purple_color()),
                                    egui::StrokeKind::Inside,
                                );
                                let ic_pos = badge_rect.center();
                                let mut ic_ui = ui.new_child(
                                    egui::UiBuilder::new()
                                        .max_rect(Rect::from_center_size(ic_pos, egui::vec2(18.0, 18.0))),
                                );
                                draw_icon(&mut ic_ui, Icon::Cpu, 18.0, preset.purple_color());

                                ui.add_space(4.0);
                                ui.vertical(|ui| {
                                    ui.spacing_mut().item_spacing.y = 3.0;
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 8.0;
                                        ui.label(
                                            RichText::new("Models Hub")
                                                .font(theme::ui_font(16.0))
                                                .strong()
                                                .color(theme::TEXT_PRIMARY),
                                        );
                                        chip(ui, hub.status.short_label(), state_dot_color(&hub.status, preset));
                                        if hub.status.reachable
                                            && hub.status.free_ram_mib > 0
                                            && hub.status.free_ram_mib < 2500
                                        {
                                            chip(ui, "Low RAM", preset.warn_color());
                                        }
                                    });
                                    let mut meta_parts: Vec<String> = Vec::new();
                                    if hub.status.reachable {
                                        meta_parts.push(format!("host {}", hub.host_addr));
                                        if hub.status.free_ram_mib > 0 {
                                            meta_parts.push(format!(
                                                "{:.1} GB RAM free",
                                                hub.status.free_ram_mib as f64 / 1024.0
                                            ));
                                        }
                                        if hub.status.tok_s_last > 0.0 {
                                            meta_parts.push(format!("{:.1} tok/s", hub.status.tok_s_last));
                                        }
                                        if hub.status.load_ms > 0 {
                                            meta_parts.push(format!("loaded in {:.1}s", hub.status.load_ms as f64 / 1000.0));
                                        }
                                    } else {
                                        meta_parts.push("Local host offline — click Start Host to scan and load models".into());
                                    }
                                    ui.label(
                                        RichText::new(meta_parts.join("  ·  "))
                                            .font(theme::code_font(10.0))
                                            .color(theme::TEXT_MUTED),
                                    );
                                });

                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.spacing_mut().item_spacing.x = 6.0;
                                    if hub_glass_btn(ui, "Refresh").clicked() {
                                        hub.ensure_host_running();
                                        hub.refresh_status();
                                        hub.refresh_local_models();
                                    }
                                    if !hub.status.reachable {
                                        if hub_accent_btn(ui, "Start Host", preset).clicked() {
                                            hub.ensure_host_running();
                                        }
                                    } else if matches!(hub.status.state.as_str(), "stopped" | "error") {
                                        if hub_glass_btn(ui, "Start Mock").clicked() {
                                            hub.start_mock();
                                        }
                                        if let Some(m) = hub
                                            .local_models
                                            .iter()
                                            .find(|m| {
                                                (m.role == "model" || m.role == "shard")
                                                    && m.compat != "unsupported"
                                            })
                                            .cloned()
                                        {
                                            if hub_accent_btn(ui, "Load Model", preset)
                                                .on_hover_text(format!("Load {}", m.display_name))
                                                .clicked()
                                            {
                                                load_target = Some(m);
                                            }
                                        }
                                    } else if hub_glass_btn(ui, "Unload").clicked() {
                                        unload_clicked = true;
                                    }
                                });
                            });
                            if let Some(ref err) = hub.status.error {
                                ui.add_space(6.0);
                                ui.label(
                                    RichText::new(err)
                                        .font(theme::code_font(10.0))
                                        .color(theme::REMOVED),
                                );
                            }
                        });

                    // ── Runtime Config Strip ─────────────────────────────────
                    egui::Frame::new()
                        .fill(theme::DARK_CODE_BOX)
                        .stroke(Stroke::new(0.7_f32, theme::GLASS_BORDER))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(Margin::symmetric(12, 8))
                        .show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = egui::vec2(5.0, 5.0);
                                ui.label(
                                    RichText::new("Threads")
                                        .font(theme::ui_font(10.0))
                                        .color(theme::TEXT_DIM),
                                );
                                for t in [4u32, 6, 8] {
                                    if hub_seg_pill(ui, &format!("{t}"), hub.cfg_threads == t, preset).clicked() {
                                        hub.cfg_threads = t;
                                    }
                                }
                                ui.add_space(8.0);
                                ui.label(
                                    RichText::new("Context")
                                        .font(theme::ui_font(10.0))
                                        .color(theme::TEXT_DIM),
                                );
                                for (ctx_val, ctx_lbl) in [
                                    (4096u32, "4k"),
                                    (8192, "8k"),
                                    (16384, "16k"),
                                    (32768, "32k"),
                                ] {
                                    if hub_seg_pill(ui, ctx_lbl, hub.cfg_max_seq == ctx_val, preset).clicked() {
                                        hub.cfg_max_seq = ctx_val;
                                    }
                                }
                                ui.add_space(8.0);
                                if hub_seg_pill(ui, if hub.cfg_cuda { "CUDA On" } else { "CPU Only" }, hub.cfg_cuda, preset)
                                    .on_hover_text("Toggle hybrid GTX 1650 CUDA acceleration")
                                    .clicked()
                                {
                                    hub.cfg_cuda = !hub.cfg_cuda;
                                }
                                ui.add_space(8.0);
                                ui.label(
                                    RichText::new("MoE")
                                        .font(theme::ui_font(10.0))
                                        .color(theme::TEXT_DIM),
                                );
                                for (idx, lbl, tip) in [
                                    (0u8, "Exact", "Top-8 experts (highest accuracy)"),
                                    (1u8, "Bal", "Top-6 experts (~17 tok/s code @ 16k)"),
                                    (2u8, "Turbo", "Top-5 experts (~18.3 tok/s code, ~14.2 prose @ 16k)"),
                                    (3u8, "Ultra", "Top-4 experts (~18.7 tok/s code @ 16k)"),
                                ] {
                                    if hub_seg_pill(ui, lbl, hub.cfg_speed == idx, preset)
                                        .on_hover_text(tip)
                                        .clicked()
                                    {
                                        hub.cfg_speed = idx;
                                    }
                                }
                            });
                        });

                    // ── Active Download Progress Card ────────────────────────
                    let mut cancel_dl = false;
                    if let Some(ref dl) = hub.status.active_download {
                        egui::Frame::new()
                            .fill(theme::DARK_CODE_BOX)
                            .stroke(Stroke::new(0.9_f32, preset.purple_color()))
                            .corner_radius(CornerRadius::same(10))
                            .inner_margin(Margin::symmetric(12, 10))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(&dl.filename)
                                            .font(theme::code_font(11.0))
                                            .strong()
                                            .color(theme::TEXT_PRIMARY),
                                    );
                                    if let Some(ref err) = dl.error {
                                        chip(ui, "Error", theme::REMOVED);
                                        ui.label(
                                            RichText::new(err)
                                                .font(theme::ui_font(10.5))
                                                .color(theme::REMOVED),
                                        );
                                    } else if dl.done {
                                        chip(ui, "Complete", theme::SUCCESS);
                                    } else {
                                        let mb_s = dl.speed_bps as f64 / (1024.0 * 1024.0);
                                        let pct = if dl.total_bytes > 0 {
                                            (dl.bytes_done as f64 / dl.total_bytes as f64 * 100.0).clamp(0.0, 100.0)
                                        } else {
                                            0.0
                                        };
                                        chip(ui, &format!("{pct:.0}%"), preset.purple_color());
                                        ui.label(
                                            RichText::new(format!(
                                                "{} / {}  ·  {mb_s:.1} MB/s  ·  ETA {:.0}s",
                                                format_bytes(dl.bytes_done),
                                                format_bytes(dl.total_bytes),
                                                dl.eta_s
                                            ))
                                            .font(theme::code_font(10.0))
                                            .color(theme::TEXT_MUTED),
                                        );
                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            if hub_glass_btn(ui, "Cancel").clicked() {
                                                cancel_dl = true;
                                            }
                                        });
                                    }
                                });
                                if dl.total_bytes > 0 {
                                    ui.add_space(6.0);
                                    let frac = (dl.bytes_done as f32 / dl.total_bytes as f32).clamp(0.0, 1.0);
                                    ui.add(
                                        egui::ProgressBar::new(frac)
                                            .desired_height(6.0)
                                            .corner_radius(CornerRadius::same(3))
                                            .fill(if dl.done {
                                                theme::SUCCESS
                                            } else {
                                                preset.purple_color()
                                            }),
                                    );
                                }
                            });
                    }
                    if cancel_dl {
                        hub.cancel_download();
                    }

                    // ── Local Models Section ─────────────────────────────────
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("LOCAL MODELS")
                                .font(theme::ui_font(10.5))
                                .strong()
                                .color(theme::TEXT_MUTED),
                        );
                        chip(ui, &hub.local_models.len().to_string(), preset.purple_color());
                    });
                    if hub.local_models.is_empty() {
                        egui::Frame::new()
                            .fill(theme::DARK_CODE_BOX)
                            .stroke(Stroke::new(0.7_f32, theme::GLASS_BORDER))
                            .corner_radius(CornerRadius::same(10))
                            .inner_margin(Margin::symmetric(14, 16))
                            .show(ui, |ui| {
                                ui.label(
                                    RichText::new("No local GGUF models scanned yet.")
                                        .font(theme::ui_font(11.5))
                                        .color(theme::TEXT_MUTED),
                                );
                                ui.label(
                                    RichText::new("Click Start Host or Refresh above, or download a model from Hugging Face below.")
                                        .font(theme::ui_font(10.5))
                                        .color(theme::TEXT_DIM),
                                );
                            });
                    } else {
                        for m in &hub.local_models {
                            let (cl, cc) = compat_color(&m.compat, preset);
                            let (fl, fc) = fit_color(&m.fit, preset);
                            let is_loaded = matches!(hub.status.state.as_str(), "ready" | "generating")
                                && !hub.status.mock
                                && !hub.status.model.is_empty()
                                && m.shards.first().is_some_and(|s| s.ends_with(&hub.status.model));
                            let border = if is_loaded {
                                Stroke::new(1.0_f32, theme::SUCCESS)
                            } else {
                                Stroke::new(0.7_f32, theme::GLASS_BORDER)
                            };
                            egui::Frame::new()
                                .fill(theme::DARK_CODE_BOX)
                                .stroke(border)
                                .corner_radius(CornerRadius::same(10))
                                .inner_margin(Margin::symmetric(12, 9))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.vertical(|ui| {
                                            ui.spacing_mut().item_spacing.y = 3.0;
                                            ui.horizontal_wrapped(|ui| {
                                                ui.spacing_mut().item_spacing = egui::vec2(6.0, 3.0);
                                                ui.label(
                                                    RichText::new(&m.display_name)
                                                        .font(theme::ui_font(12.0))
                                                        .strong()
                                                        .color(theme::TEXT_PRIMARY),
                                                );
                                                if is_loaded {
                                                    chip(ui, "Loaded", theme::SUCCESS);
                                                }
                                                chip(ui, cl, cc);
                                                chip(ui, fl, fc);
                                            });
                                            let shard_lbl = if m.shards.len() > 1 {
                                                format!("{} shards", m.shards.len())
                                            } else {
                                                m.role.clone()
                                            };
                                            let mtp_lbl = if m.mtp_sidecar.is_some() {
                                                "  ·  MTP sidecar"
                                            } else {
                                                ""
                                            };
                                            ui.label(
                                                RichText::new(format!(
                                                    "{}  ·  {}  ·  {}{}",
                                                    m.arch,
                                                    format_bytes(m.total_bytes),
                                                    shard_lbl,
                                                    mtp_lbl
                                                ))
                                                .font(theme::code_font(10.0))
                                                .color(theme::TEXT_MUTED),
                                            );
                                        });

                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            ui.spacing_mut().item_spacing.x = 6.0;
                                            let confirming = hub.confirm_delete_id.as_deref() == Some(m.id.as_str());
                                            if confirming {
                                                if hub_glass_btn(ui, "Cancel").clicked() {
                                                    hub.confirm_delete_id = None;
                                                }
                                                if ui
                                                    .add(
                                                        egui::Button::new(
                                                            RichText::new("Confirm Delete")
                                                                .font(theme::ui_font(10.0))
                                                                .strong()
                                                                .color(theme::TEXT_PRIMARY),
                                                        )
                                                        .fill(theme::CLOSE_HOVER)
                                                        .stroke(Stroke::NONE)
                                                        .corner_radius(CornerRadius::same(7))
                                                        .min_size(egui::vec2(0.0, 25.0)),
                                                    )
                                                    .clicked()
                                                {
                                                    delete_target = Some(m.clone());
                                                }
                                            } else if !is_loaded && !m.shards.is_empty()
                                                && icon_button(
                                                    ui,
                                                    Icon::Trash,
                                                    24.0,
                                                    13.0,
                                                    theme::GLASS_FILL,
                                                    theme::REMOVED_LINE_BG,
                                                    Stroke::new(0.6_f32, theme::GLASS_BORDER),
                                                    theme::REMOVED,
                                                    6.0,
                                                )
                                                .on_hover_text(format!("Delete {}", m.display_name))
                                                .clicked()
                                            {
                                                hub.confirm_delete_id = Some(m.id.clone());
                                            }
                                            if !confirming {
                                                if m.role == "model" || m.role == "shard" {
                                                    let supported = m.compat != "unsupported";
                                                    if is_loaded {
                                                        if hub_glass_btn(ui, "Unload").clicked() {
                                                            unload_clicked = true;
                                                        }
                                                    } else if supported {
                                                        if hub_accent_btn(ui, "Load", preset).clicked() {
                                                            load_target = Some(m.clone());
                                                        }
                                                    } else {
                                                        ui.add_enabled(
                                                            false,
                                                            egui::Button::new(
                                                                RichText::new("Unsupported")
                                                                    .font(theme::ui_font(10.5))
                                                                    .color(theme::TEXT_DIM),
                                                            )
                                                            .fill(theme::GLASS_FILL)
                                                            .corner_radius(CornerRadius::same(7)),
                                                        )
                                                        .on_hover_text(format!("Unsupported architecture: {}", m.arch));
                                                    }
                                                } else {
                                                    chip(ui, &m.role, theme::TEXT_DIM);
                                                }
                                            }
                                        });
                                    });
                                });
                        }
                    }

                    // ── Hugging Face Browser Section ─────────────────────────
                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("BROWSE HUGGING FACE GGUF")
                                .font(theme::ui_font(10.5))
                                .strong()
                                .color(theme::TEXT_MUTED),
                        );
                        if !hub.hf_status_msg.is_empty() {
                            ui.label(
                                RichText::new(&hub.hf_status_msg)
                                    .font(theme::code_font(10.0))
                                    .color(theme::TEXT_DIM),
                            );
                        }
                    });

                    egui::Frame::new()
                        .fill(theme::DARK_CODE_BOX)
                        .stroke(Stroke::new(0.8_f32, theme::GLASS_BORDER_BRIGHT))
                        .corner_radius(CornerRadius::same(9))
                        .inner_margin(Margin::symmetric(10, 6))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                draw_icon(ui, Icon::Search, 14.0, theme::TEXT_MUTED);
                                let te = ui.add(
                                    TextEdit::singleline(&mut hub.hf_query)
                                        .frame(false)
                                        .hint_text("Search GGUF models (e.g. Qwen4, Q2_K, Q3_K)...")
                                        .desired_width((ui.available_width() - 210.0).max(120.0)),
                                );
                                let enter = te.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                                if hub_seg_pill(
                                    ui,
                                    "Compatible only",
                                    hub.hf_compatible_only,
                                    preset,
                                )
                                .clicked()
                                {
                                    hub.hf_compatible_only = !hub.hf_compatible_only;
                                }
                                if hub_accent_btn(ui, "Search", preset).clicked() || enter {
                                    hub.search_hf();
                                }
                            });
                        });

                    // ── Details Drawer for Selected Repo (shown right below search bar) ──
                    if let Some(ref detail) = hub.hf_selected_repo {
                        egui::Frame::new()
                            .fill(theme::DARK_CODE_BOX)
                            .stroke(Stroke::new(1.0_f32, preset.purple_color()))
                            .corner_radius(CornerRadius::same(11))
                            .inner_margin(Margin::same(14))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.horizontal_wrapped(|ui| {
                                        ui.spacing_mut().item_spacing = egui::vec2(6.0, 3.0);
                                        ui.label(
                                            RichText::new(&detail.id)
                                                .font(theme::ui_font(13.0))
                                                .strong()
                                                .color(theme::TEXT_PRIMARY),
                                        );
                                        chip(ui, &detail.arch, preset.purple_color());
                                        if let Some(ref lic) = detail.license {
                                            chip(ui, lic, theme::TEXT_MUTED);
                                        }
                                        if detail.gated {
                                            chip(ui, "Accept license on HF", preset.warn_color());
                                        }
                                    });
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        if icon_button(
                                            ui,
                                            Icon::Close,
                                            20.0,
                                            11.0,
                                            Color32::TRANSPARENT,
                                            theme::GLASS_FILL_HOVER,
                                            Stroke::NONE,
                                            theme::TEXT_MUTED,
                                            5.0,
                                        )
                                        .on_hover_text("Close repo details")
                                        .clicked()
                                        {
                                            clear_selected_repo = true;
                                        }
                                    });
                                });
                                ui.add_space(8.0);
                                for g in &detail.groups {
                                    let (cl, cc) = compat_color(&g.compat, preset);
                                    let (fl, fc) = fit_color(&g.fit, preset);
                                    egui::Frame::new()
                                        .fill(theme::GLASS_FILL)
                                        .stroke(Stroke::new(0.6_f32, theme::GLASS_BORDER))
                                        .corner_radius(CornerRadius::same(7))
                                        .inner_margin(Margin::symmetric(10, 6))
                                        .show(ui, |ui| {
                                            ui.horizontal(|ui| {
                                                ui.horizontal_wrapped(|ui| {
                                                    ui.spacing_mut().item_spacing = egui::vec2(6.0, 2.0);
                                                    ui.label(
                                                        RichText::new(&g.label)
                                                            .font(theme::code_font(10.5))
                                                            .strong()
                                                            .color(theme::TEXT_BODY),
                                                    );
                                                    chip(ui, cl, cc);
                                                    chip(ui, fl, fc);
                                                    ui.label(
                                                        RichText::new(format_bytes(g.total_bytes))
                                                            .font(theme::code_font(10.0))
                                                            .color(theme::TEXT_MUTED),
                                                    );
                                                    if let Some(ref sha) = g.first_sha {
                                                        let short = &sha[..sha.len().min(8)];
                                                        ui.label(
                                                            RichText::new(format!("sha:{short}"))
                                                                .font(theme::code_font(9.5))
                                                                .color(theme::TEXT_DIM),
                                                        );
                                                    }
                                                });
                                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                                    if !g.first_file.is_empty()
                                                        && hub_accent_btn(ui, "Download", preset).clicked()
                                                    {
                                                        dl_req = Some((detail.id.clone(), g.first_file.clone()));
                                                    }
                                                });
                                            });
                                        });
                                }
                            });
                    }

                    let visible: Vec<&HfSearchItem> = hub
                        .hf_results
                        .iter()
                        .filter(|r| !hub.hf_compatible_only || r.compat == "compatible" || r.compat == "unknown")
                        .collect();

                    if visible.is_empty() {
                        ui.label(
                            RichText::new("Search Hugging Face above to inspect GGUF shards, check RAM fit, and download directly into D:\\WinInfer\\models.")
                                .font(theme::ui_font(10.5))
                                .color(theme::TEXT_DIM),
                        );
                    } else {
                        for item in visible.iter().take(12) {
                            let (cl, cc) = compat_color(&item.compat, preset);
                            let is_selected = hub
                                .hf_selected_repo
                                .as_ref()
                                .is_some_and(|d| d.id == item.id);
                            let stroke = if is_selected {
                                Stroke::new(1.0_f32, preset.purple_color())
                            } else {
                                Stroke::new(0.6_f32, theme::GLASS_BORDER)
                            };
                            egui::Frame::new()
                                .fill(if is_selected {
                                    theme::GLASS_FILL_ACTIVE
                                } else {
                                    theme::GLASS_FILL
                                })
                                .stroke(stroke)
                                .corner_radius(CornerRadius::same(8))
                                .inner_margin(Margin::symmetric(12, 7))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.horizontal_wrapped(|ui| {
                                            ui.spacing_mut().item_spacing = egui::vec2(6.0, 2.0);
                                            ui.label(
                                                RichText::new(&item.id)
                                                    .font(theme::code_font(11.0))
                                                    .color(theme::TEXT_PRIMARY),
                                            );
                                            chip(ui, cl, cc);
                                            if item.gated {
                                                chip(ui, "Gated", preset.warn_color());
                                            }
                                            ui.label(
                                                RichText::new(format!("{} dl", format_count(item.downloads)))
                                                    .font(theme::code_font(10.0))
                                                    .color(theme::TEXT_MUTED),
                                            );
                                        });
                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            let btn_lbl = if is_selected { "Viewing" } else { "Inspect" };
                                            if hub_glass_btn(ui, btn_lbl).clicked() {
                                                inspect_repo = Some(item.id.clone());
                                            }
                                        });
                                    });
                                });
                        }
                    }
                });
        });

    if clear_selected_repo {
        hub.hf_selected_repo = None;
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
    if let Some((repo, file)) = dl_req {
        hub.download_hf_file(&repo, &file);
    }
}
