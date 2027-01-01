//! Local HTTP/SSE control plane & daemon supervising `wininfer_cli serve` over NDJSON,
//! local model registry scanning, and Hugging Face search/repo/single-file download.

use llm::{format_qwen_chat_prompt, ChatRequest};
use models::{scan_local_models, DownloadProgress, EngineCaps, HfClient};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum EngineState {
    Stopped,
    Starting,
    Loading,
    Ready,
    Generating,
    Error,
}

#[derive(Debug, Clone)]
struct EngineConfig {
    cli_path: String,
    mock: bool,
    shards: Vec<String>,
    mtp: Option<String>,
    threads: u32,
    max_seq: u32,
    enable_cuda: bool,
    moe_topk: Option<u32>,
    moe_topk_profile: Option<String>,
}

impl EngineConfig {
    fn to_args(&self) -> Vec<String> {
        if self.mock {
            return vec!["serve".into(), "--mock".into()];
        }
        let mut args = vec!["serve".into()];
        for s in &self.shards {
            args.push("--model".into());
            args.push(s.clone());
        }
        if let Some(ref mtp) = self.mtp {
            if !mtp.trim().is_empty() {
                args.push("--mtp".into());
                args.push(mtp.clone());
                args.push("--mtp-drafts".into());
                args.push("3".into());
            }
        }
        // Avoid hard SetThreadAffinityMask pinning on Windows desktops so OS/IDE/background
        // threads never trigger spin-barrier convoy stalls during prefill or decode.
        args.push("--no-pin".into());
        args.push("--threads".into());
        args.push(self.threads.max(1).to_string());
        // Leave logical headroom for the 2-thread GpuMoeOffload staging pipeline during prefill
        // (8 threads beat 12 threads on a 6C/12T CPU by avoiding contention with NT staging).
        let logical_cpus = std::thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or(self.threads.max(1));
        if logical_cpus >= 10 && self.threads <= 8 {
            let pf_threads = (logical_cpus.saturating_sub(4)).max(self.threads.max(1)).min(8);
            args.push("--prefill-threads".into());
            args.push(pf_threads.to_string());
        }
        args.push("--max-seq".into());
        args.push(self.max_seq.max(256).to_string());
        if !self.enable_cuda {
            args.push("--no-cuda".into());
        }
        args
    }
}

struct RunningEngine {
    child: Child,
    stdin: Arc<Mutex<ChildStdin>>,
    active_tx: Arc<Mutex<Option<Sender<Value>>>>,
}

impl RunningEngine {
    fn send_json(&self, v: &Value) -> Result<(), String> {
        let mut line = serde_json::to_string(v).map_err(|e| e.to_string())?;
        line.push('\n');
        let mut stdin = self.stdin.lock().unwrap();
        stdin
            .write_all(line.as_bytes())
            .and_then(|_| stdin.flush())
            .map_err(|e| format!("child write error: {e}"))
    }

    fn shutdown(&mut self) {
        let _ = self.send_json(&json!({"op": "shutdown"}));
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(3) {
            if matches!(self.child.try_wait(), Ok(Some(_))) {
                return;
            }
            thread::sleep(Duration::from_millis(50));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct SharedInner {
    state: EngineState,
    model_name: String,
    mock: bool,
    load_ms: u64,
    free_vram_mib: u64,
    tok_s_last: f64,
    last_error: Option<String>,
    config: EngineConfig,
    engine: Option<RunningEngine>,
    logs: VecDeque<String>,
    subscribers: Vec<Sender<Arc<str>>>,
    active_download: Option<DownloadProgress>,
}

pub struct HostState {
    inner: Mutex<SharedInner>,
    lifecycle_mu: Mutex<()>,
    token: String,
    models_root: PathBuf,
    caps: EngineCaps,
    req_seq: AtomicU64,
    dl_cancel: Arc<AtomicBool>,
    dl_running: AtomicBool,
}

fn push_log(inner: &mut SharedInner, line: impl Into<String>) {
    let s = line.into();
    if inner.logs.len() >= 120 {
        inner.logs.pop_front();
    }
    inner.logs.push_back(s.clone());
    broadcast_event(inner, &json!({"event": "log", "line": s}).to_string());
}

fn broadcast_event(inner: &mut SharedInner, payload: &str) {
    if inner.subscribers.is_empty() {
        return;
    }
    let shared: Arc<str> = Arc::from(payload);
    inner.subscribers.retain(|tx| tx.send(Arc::clone(&shared)).is_ok());
}

fn status_json(inner: &SharedInner, caps: &EngineCaps) -> Value {
    let (total_ram_mib, free_ram_mib) = query_system_ram_mib();
    json!({
        "state": inner.state,
        "model": inner.model_name,
        "mock": inner.mock,
        "load_ms": inner.load_ms,
        "free_vram_mib": inner.free_vram_mib,
        "rss_mb": query_self_rss_mb(),
        "total_ram_mib": total_ram_mib,
        "free_ram_mib": free_ram_mib,
        "tok_s_last": inner.tok_s_last,
        "error": inner.last_error,
        "threads": inner.config.threads,
        "max_seq": inner.config.max_seq,
        "enable_cuda": inner.config.enable_cuda,
        "caps": caps,
        "logs": inner.logs.iter().cloned().collect::<Vec<_>>(),
        "active_download": inner.active_download,
    })
}

fn notify_status(state: &Arc<HostState>) {
    let mut inner = state.inner.lock().unwrap();
    let payload = json!({
        "event": "status",
        "status": status_json(&inner, &state.caps)
    })
    .to_string();
    broadcast_event(&mut inner, &payload);
}

#[cfg(windows)]
fn query_system_ram_mib() -> (u64, u64) {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut ms = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    let ok = unsafe { GlobalMemoryStatusEx(&mut ms) };
    if ok != 0 {
        (ms.ull_total_phys / (1024 * 1024), ms.ull_avail_phys / (1024 * 1024))
    } else {
        (32768, 16384)
    }
}

#[cfg(not(windows))]
fn query_system_ram_mib() -> (u64, u64) {
    (32768, 16384)
}

#[cfg(windows)]
fn query_self_rss_mb() -> f64 {
    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
    }
    #[link(name = "psapi")]
    extern "system" {
        fn GetProcessMemoryInfo(
            process: *mut std::ffi::c_void,
            ppsmem_counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }
    let mut pmc = ProcessMemoryCounters {
        cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
        page_fault_count: 0,
        peak_working_set_size: 0,
        working_set_size: 0,
        quota_peak_paged_pool_usage: 0,
        quota_paged_pool_usage: 0,
        quota_peak_non_paged_pool_usage: 0,
        quota_non_paged_pool_usage: 0,
        pagefile_usage: 0,
        peak_pagefile_usage: 0,
    };
    let ok = unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) };
    if ok != 0 {
        pmc.working_set_size as f64 / (1024.0 * 1024.0)
    } else {
        0.0
    }
}

#[cfg(not(windows))]
fn query_self_rss_mb() -> f64 {
    0.0
}

fn query_engine_caps(cli_path: &str) -> EngineCaps {
    if let Ok(out) = Command::new(cli_path).arg("caps").output() {
        if out.status.success() {
            if let Ok(txt) = String::from_utf8(out.stdout) {
                if let Ok(c) = EngineCaps::from_json(&txt) {
                    return c;
                }
            }
        }
    }
    EngineCaps::default()
}

/// Reaps an engine that closed its output by itself and says how it ended.
fn describe_exit(mut child: Child) -> String {
    let start = Instant::now();
    while matches!(child.try_wait(), Ok(None)) && start.elapsed() < Duration::from_secs(5) {
        thread::sleep(Duration::from_millis(50));
    }
    let _ = child.kill();
    match child.wait().ok().and_then(|s| s.code()) {
        Some(code) => format!("The model engine exited unexpectedly (exit code 0x{:08X}).", code as u32),
        None => "The model engine exited unexpectedly.".to_string(),
    }
}

fn stop_engine_locked(state: &Arc<HostState>) {
    let eng_opt = {
        let mut inner = state.inner.lock().unwrap();
        let e = inner.engine.take();
        inner.state = EngineState::Stopped;
        inner.last_error = None;
        if e.is_some() {
            push_log(&mut inner, "[host] stopping engine...");
        }
        e
    };
    if let Some(mut e) = eng_opt {
        e.shutdown();
    }
    {
        let mut inner = state.inner.lock().unwrap();
        push_log(&mut inner, "[host] engine stopped");
    }
    notify_status(state);
}

fn stop_engine(state: &Arc<HostState>) {
    let _lifecycle = state.lifecycle_mu.lock().unwrap_or_else(|e| e.into_inner());
    stop_engine_locked(state);
}

fn start_engine(state: &Arc<HostState>, override_cfg: Option<EngineConfig>) -> Result<(), String> {
    let _lifecycle = state.lifecycle_mu.lock().unwrap_or_else(|e| e.into_inner());
    stop_engine_locked(state);
    let cfg = {
        let mut inner = state.inner.lock().unwrap();
        if let Some(c) = override_cfg {
            inner.config = c;
        }
        inner.state = EngineState::Starting;
        inner.last_error = None;
        inner.mock = inner.config.mock;
        let log_line = format!(
            "[host] spawning {} {}",
            inner.config.cli_path,
            inner.config.to_args().join(" ")
        );
        push_log(&mut inner, log_line);
        inner.config.clone()
    };
    notify_status(state);

    let t0 = Instant::now();
    let mut cmd = Command::new(&cfg.cli_path);
    cmd.args(cfg.to_args())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if cfg.enable_cuda {
        cmd.env_remove("WININFER_GPU_DENSE_V2_C056");
        cmd.env("WININFER_PREFAULT_C053", "1");
        cmd.env("WININFER_GPU_LMHEAD_C057", "1");
        cmd.env("WININFER_GPU_KERNELS_C060", "preq");
        cmd.env("WININFER_GPU_SHARED_C062", "1");
        cmd.env("WININFER_GPU_DELTANET_C064", "1");
        cmd.env("WININFER_DN_GRAPHS_C065", "1");
        cmd.env("WININFER_DN_KICK_C065", "1");
        cmd.env("WININFER_GPU_HC_C066", "1");
        cmd.env("WININFER_GPU_CHAIN_E2", "1");
    } else {
        cmd.env_remove("WININFER_GPU_DENSE_V2_C056");
        cmd.env("WININFER_PREFAULT_C053", "1");
        cmd.env_remove("WININFER_GPU_LMHEAD_C057");
        cmd.env_remove("WININFER_GPU_KERNELS_C060");
        cmd.env_remove("WININFER_GPU_SHARED_C062");
        cmd.env_remove("WININFER_GPU_DELTANET_C064");
        cmd.env_remove("WININFER_DN_GRAPHS_C065");
        cmd.env_remove("WININFER_DN_KICK_C065");
        cmd.env_remove("WININFER_GPU_HC_C066");
        cmd.env_remove("WININFER_GPU_CHAIN_E2");
    }
    // Pure-CPU prefetch and MoE scheduling optimizations stay enabled in both CUDA and CPU-only modes.
    cmd.env("WININFER_PREFETCH_V3_C058", "off");
    cmd.env("WININFER_Q8_PREFETCH_C058", "nta256");
    cmd.env("WININFER_HC_PREFETCH_C059", "nta512");
    cmd.env("WININFER_ENABLE_MOE_DYNAMIC_SCHED_C048", "1");
    cmd.env("WININFER_ENABLE_SWIGLU_AMAX_C048", "1");
    cmd.env("WININFER_ENABLE_Q4K_VEC_EPILOGUE_C047", "1");
    cmd.env("WININFER_ENABLE_C039_OPT", "1");
    cmd.env("WININFER_ENABLE_SNAKE_LPT", "1");
    if let Some(tk) = cfg.moe_topk {
        cmd.env("WININFER_MOE_TOPK_C058", tk.to_string());
    } else {
        cmd.env_remove("WININFER_MOE_TOPK_C058");
    }
    if let Some(ref prof) = cfg.moe_topk_profile {
        if !prof.trim().is_empty() {
            cmd.env("WININFER_MOE_TOPK_PROFILE_C065", prof);
        } else {
            cmd.env_remove("WININFER_MOE_TOPK_PROFILE_C065");
        }
    } else {
        cmd.env_remove("WININFER_MOE_TOPK_PROFILE_C065");
    }
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            let msg = format!("failed to spawn {}: {e}", cfg.cli_path);
            let mut inner = state.inner.lock().unwrap();
            inner.state = EngineState::Error;
            inner.last_error = Some(msg.clone());
            push_log(&mut inner, format!("[host] {msg}"));
            drop(inner);
            notify_status(state);
            return Err(msg);
        }
    };

    let stdin = child.stdin.take().ok_or("missing child stdin")?;
    let stdout = child.stdout.take().ok_or("missing child stdout")?;
    let stderr = child.stderr.take();

    // Forward stderr lines to host log ring buffer & SSE subscribers.
    if let Some(se) = stderr {
        let st_err = Arc::clone(state);
        thread::spawn(move || {
            let reader = BufReader::new(se);
            for line in reader.lines().map_while(Result::ok) {
                let mut inner = st_err.inner.lock().unwrap();
                push_log(&mut inner, format!("[engine] {line}"));
            }
        });
    }

    {
        let mut inner = state.inner.lock().unwrap();
        inner.state = EngineState::Loading;
    }
    notify_status(state);

    // Read the ready JSON line before declaring Ready.
    let mut reader = BufReader::new(stdout);
    let mut ready_line = String::new();
    match reader.read_line(&mut ready_line) {
        Ok(0) => {
            let _ = child.wait();
            let msg = "engine exited before ready event".to_string();
            let mut inner = state.inner.lock().unwrap();
            inner.state = EngineState::Error;
            inner.last_error = Some(msg.clone());
            push_log(&mut inner, format!("[host] {msg}"));
            drop(inner);
            notify_status(state);
            return Err(msg);
        }
        Err(e) => {
            let _ = child.kill();
            let msg = format!("failed reading ready event: {e}");
            let mut inner = state.inner.lock().unwrap();
            inner.state = EngineState::Error;
            inner.last_error = Some(msg.clone());
            push_log(&mut inner, format!("[host] {msg}"));
            drop(inner);
            notify_status(state);
            return Err(msg);
        }
        Ok(_) => {}
    }

    let val: Value = serde_json::from_str(ready_line.trim()).map_err(|e| {
        let _ = child.kill();
        let msg = format!("bad ready JSON `{}`: {e}", ready_line.trim());
        let mut inner = state.inner.lock().unwrap();
        inner.state = EngineState::Error;
        inner.last_error = Some(msg.clone());
        push_log(&mut inner, format!("[host] {msg}"));
        msg
    })?;

    let model_name = val
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("qwen4-35b-a3b")
        .to_string();
    let is_mock = val.get("mock").and_then(|v| v.as_bool()).unwrap_or(cfg.mock);
    let free_vram_mib = val.get("vram_free_mib").and_then(|v| v.as_u64()).unwrap_or(0);
    let load_ms = t0.elapsed().as_millis() as u64;
    let active_tx: Arc<Mutex<Option<Sender<Value>>>> = Arc::new(Mutex::new(None));
    let active_tx_reader = Arc::clone(&active_tx);
    let st_reader = Arc::clone(state);

    // Background stdout reader thread keeps stdin/cancel 100% non-blocking during generation.
    // Read raw bytes with `read_until(b'\n')` so partial multi-byte UTF-8 tokens (e.g. emojis)
    // can never trigger `InvalidData` and be mistaken for `engine EOF`.
    thread::spawn(move || {
        let mut raw_line: Vec<u8> = Vec::with_capacity(256);
        loop {
            raw_line.clear();
            let line = match reader.read_until(b'\n', &mut raw_line) {
                Ok(0) => {
                    // A requested stop takes the engine before shutting it down, so finding it
                    // here means it exited on its own.
                    // Bind first: the lock must be released before the block below takes it again.
                    let own_exit = st_reader.inner.lock().unwrap().engine.take();
                    let crashed = own_exit.map(|eng| {
                        let message = describe_exit(eng.child);
                        let mut inner = st_reader.inner.lock().unwrap();
                        inner.state = EngineState::Error;
                        inner.last_error = Some(message.clone());
                        push_log(&mut inner, format!("[host] {message}"));
                        message
                    });
                    if let Some(tx) = active_tx_reader.lock().unwrap().take() {
                        let message = crashed.as_deref().unwrap_or("engine stopped");
                        let _ = tx.send(json!({"event": "error", "message": message}));
                    }
                    notify_status(&st_reader);
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::InvalidData => {
                    continue;
                }
                Err(e) => {
                    let msg = format!("engine read error: {e}");
                    if let Some(tx) = active_tx_reader.lock().unwrap().take() {
                        let _ = tx.send(json!({"event": "error", "message": msg}));
                    }
                    let mut child_to_kill = None;
                    {
                        let mut inner = st_reader.inner.lock().unwrap();
                        if inner.state != EngineState::Stopped {
                            inner.state = EngineState::Stopped;
                            push_log(&mut inner, format!("[host] {msg} — cleaning up engine process"));
                        }
                        if let Some(eng) = inner.engine.take() {
                            child_to_kill = Some(eng.child);
                        }
                    }
                    if let Some(mut c) = child_to_kill {
                        let _ = c.kill();
                        let _ = c.wait();
                    }
                    notify_status(&st_reader);
                    break;
                }
                Ok(_) => String::from_utf8_lossy(&raw_line).into_owned(),
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(ev) = serde_json::from_str::<Value>(trimmed) {
                let kind = ev.get("event").and_then(|v| v.as_str()).unwrap_or("");
                if kind == "cancelled" {
                    // Ack event goes to logs; don't disturb active token stream.
                    let mut inner = st_reader.inner.lock().unwrap();
                    push_log(&mut inner, format!("[host] cancel ack: {trimmed}"));
                    continue;
                }
                if kind == "done" {
                    if let Some(tps) = ev
                        .get("stats")
                        .and_then(|s| s.get("decode_tok_s"))
                        .and_then(|v| v.as_f64())
                    {
                        let mut inner = st_reader.inner.lock().unwrap();
                        inner.tok_s_last = tps;
                    }
                }
                let is_terminal = matches!(kind, "done" | "warm_done" | "error" | "shutdown");
                let maybe_tx = active_tx_reader.lock().unwrap().clone();
                if let Some(tx) = maybe_tx {
                    let _ = tx.send(ev);
                }
                if is_terminal {
                    active_tx_reader.lock().unwrap().take();
                }
            }
        }
    });

    {
        let mut inner = state.inner.lock().unwrap();
        inner.state = EngineState::Ready;
        inner.model_name = model_name.clone();
        inner.mock = is_mock;
        inner.load_ms = load_ms;
        inner.free_vram_mib = free_vram_mib;
        inner.engine = Some(RunningEngine {
            child,
            stdin: Arc::new(Mutex::new(stdin)),
            active_tx,
        });
        push_log(
            &mut inner,
            format!("[host] ready in {load_ms}ms (mock={is_mock}, model={model_name})"),
        );
    }
    notify_status(state);
    Ok(())
}

fn generate_token() -> String {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(42);
    format!("wininfer-{t:x}-{}", std::process::id())
}

fn parse_http_request(
    stream: &mut TcpStream,
) -> Result<(String, String, Option<String>, Vec<u8>), String> {
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).map_err(|e| e.to_string())? == 0 {
        return Err("empty request".into());
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Err("malformed request line".into());
    }
    let method = parts[0].to_string();
    let path = parts[1].to_string();
    let mut content_length = 0usize;
    let mut auth = None;
    loop {
        let mut hdr = String::new();
        let n = reader.read_line(&mut hdr).map_err(|e| e.to_string())?;
        if n == 0 || hdr.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = hdr.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let val = v.trim();
            if kl == "content-length" {
                content_length = val.parse::<usize>().unwrap_or(0);
            } else if kl == "authorization" {
                auth = Some(val.to_string());
            }
        }
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body).map_err(|e| e.to_string())?;
    }
    Ok((method, path, auth, body))
}

fn write_json_response(stream: &mut TcpStream, status: &str, body: &Value) {
    let text = serde_json::to_string(body).unwrap_or_else(|_| "{}".into());
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}",
        text.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn write_sse(stream: &mut TcpStream, payload: &str) -> bool {
    let chunk = format!("data: {payload}\n\n");
    stream.write_all(chunk.as_bytes()).is_ok() && stream.flush().is_ok()
}

fn acquire_stream_slot(state: &Arc<HostState>, op: Value) -> Result<Receiver<Value>, String> {
    let (tx, rx) = mpsc::channel::<Value>();
    let mut inner = state.inner.lock().unwrap();
    let Some(ref eng) = inner.engine else {
        return Err("engine is stopped; start or load a model first".into());
    };
    {
        let mut slot = eng.active_tx.lock().unwrap();
        if slot.is_some() {
            return Err("engine busy with another generation".into());
        }
        *slot = Some(tx);
    }
    if let Err(e) = eng.send_json(&op) {
        eng.active_tx.lock().unwrap().take();
        return Err(e);
    }
    inner.state = EngineState::Generating;
    Ok(rx)
}

fn release_stream_slot(state: &Arc<HostState>) {
    {
        let mut inner = state.inner.lock().unwrap();
        if let Some(ref eng) = inner.engine {
            eng.active_tx.lock().unwrap().take();
        }
        if inner.state == EngineState::Generating {
            inner.state = EngineState::Ready;
        }
    }
    notify_status(state);
}

fn handle_client(mut stream: TcpStream, state: Arc<HostState>) {
    let Ok((method, path, auth, body)) = parse_http_request(&mut stream) else {
        return;
    };

    if method == "GET" && path == "/health" {
        let inner = state.inner.lock().unwrap();
        write_json_response(
            &mut stream,
            "200 OK",
            &json!({"ok": true, "state": inner.state, "model": inner.model_name, "mock": inner.mock}),
        );
        return;
    }

    let expected_auth = format!("Bearer {}", state.token);
    if auth.as_deref() != Some(expected_auth.as_str()) {
        write_json_response(
            &mut stream,
            "401 Unauthorized",
            &json!({"error": {"message": "missing or invalid bearer token"}}),
        );
        return;
    }

    // ── Control plane routes ───────────────────────────────────────────────
    if method == "GET" && path == "/control/status" {
        let inner = state.inner.lock().unwrap();
        write_json_response(&mut stream, "200 OK", &status_json(&inner, &state.caps));
        return;
    }

    if method == "POST" && path == "/control/start" {
        match start_engine(&state, None) {
            Ok(()) => {
                let inner = state.inner.lock().unwrap();
                write_json_response(&mut stream, "200 OK", &status_json(&inner, &state.caps));
            }
            Err(e) => write_json_response(
                &mut stream,
                "500 Internal Server Error",
                &json!({"error": {"message": e}}),
            ),
        }
        return;
    }

    if method == "POST" && path == "/control/stop" {
        stop_engine(&state);
        let inner = state.inner.lock().unwrap();
        write_json_response(&mut stream, "200 OK", &status_json(&inner, &state.caps));
        return;
    }

    if method == "POST" && path == "/control/restart" {
        match start_engine(&state, None) {
            Ok(()) => {
                let inner = state.inner.lock().unwrap();
                write_json_response(&mut stream, "200 OK", &status_json(&inner, &state.caps));
            }
            Err(e) => write_json_response(
                &mut stream,
                "500 Internal Server Error",
                &json!({"error": {"message": e}}),
            ),
        }
        return;
    }

    if method == "POST" && path == "/control/load" {
        let Ok(val) = serde_json::from_slice::<Value>(&body) else {
            write_json_response(
                &mut stream,
                "400 Bad Request",
                &json!({"error": {"message": "invalid load JSON"}}),
            );
            return;
        };
        let mut cfg = state.inner.lock().unwrap().config.clone();
        if let Some(m) = val.get("mock").and_then(|v| v.as_bool()) {
            cfg.mock = m;
        }
        if let Some(arr) = val.get("shards").and_then(|v| v.as_array()) {
            cfg.shards = arr
                .iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect();
            cfg.mock = false;
        } else if let Some(mp) = val.get("model_path").and_then(|v| v.as_str()) {
            if !mp.trim().is_empty() {
                cfg.shards = vec![mp.to_string()];
                cfg.mock = false;
            }
        }
        if let Some(mtp) = val.get("mtp").and_then(|v| v.as_str()) {
            cfg.mtp = (!mtp.trim().is_empty()).then(|| mtp.to_string());
        }
        if let Some(t) = val.get("threads").and_then(|v| v.as_u64()) {
            cfg.threads = t.clamp(1, 32) as u32;
        }
        if let Some(ms) = val.get("max_seq").and_then(|v| v.as_u64()) {
            cfg.max_seq = ms.clamp(256, 131072) as u32;
        }
        if let Some(cu) = val.get("enable_cuda").and_then(|v| v.as_bool()) {
            cfg.enable_cuda = cu;
        }
        if let Some(tk) = val.get("moe_topk").and_then(|v| v.as_u64()) {
            cfg.moe_topk = Some(tk.clamp(1, 16) as u32);
        } else if val.get("moe_topk").is_some_and(|v| v.is_null()) {
            cfg.moe_topk = None;
        }
        if let Some(prof) = val.get("moe_topk_profile").and_then(|v| v.as_str()) {
            cfg.moe_topk_profile = (!prof.trim().is_empty()).then(|| prof.to_string());
        } else if val.get("moe_topk_profile").is_some_and(|v| v.is_null()) {
            cfg.moe_topk_profile = None;
        }
        match start_engine(&state, Some(cfg)) {
            Ok(()) => {
                let inner = state.inner.lock().unwrap();
                write_json_response(&mut stream, "200 OK", &status_json(&inner, &state.caps));
            }
            Err(e) => write_json_response(
                &mut stream,
                "500 Internal Server Error",
                &json!({"error": {"message": e}}),
            ),
        }
        return;
    }

    if method == "GET" && path == "/control/events" {
        let (tx, rx) = mpsc::channel::<Arc<str>>();
        let initial = {
            let mut inner = state.inner.lock().unwrap();
            inner.subscribers.push(tx);
            json!({"event": "status", "status": status_json(&inner, &state.caps)}).to_string()
        };
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        if stream.write_all(hdr.as_bytes()).is_err() || !write_sse(&mut stream, &initial) {
            return;
        }
        while let Ok(ev) = rx.recv() {
            if !write_sse(&mut stream, &ev) {
                break;
            }
        }
        return;
    }

    if method == "GET" && path == "/control/models" {
        let (total_ram_mib, free_ram_mib) = query_system_ram_mib();
        let max_seq = state.inner.lock().unwrap().config.max_seq as u64;
        let models = scan_local_models(
            &state.models_root,
            &state.caps,
            total_ram_mib,
            free_ram_mib,
            max_seq,
        );
        write_json_response(
            &mut stream,
            "200 OK",
            &json!({
                "models_root": state.models_root,
                "total_ram_mib": total_ram_mib,
                "free_ram_mib": free_ram_mib,
                "caps": state.caps,
                "models": models,
            }),
        );
        return;
    }

    if method == "POST" && path == "/control/models/delete" {
        let val: Value = serde_json::from_slice(&body).unwrap_or(json!({}));
        let Some(shards) = val.get("shards").and_then(|v| v.as_array()) else {
            write_json_response(
                &mut stream,
                "400 Bad Request",
                &json!({"error": {"message": "missing shards array"}}),
            );
            return;
        };
        let root_canon = match std::fs::canonicalize(&state.models_root) {
            Ok(p) => p,
            Err(e) => {
                write_json_response(
                    &mut stream,
                    "500 Internal Server Error",
                    &json!({"error": {"message": format!("models root error: {e}")}}),
                );
                return;
            }
        };
        let active_model = {
            let inner = state.inner.lock().unwrap();
            if matches!(inner.state, EngineState::Ready | EngineState::Loading | EngineState::Generating)
                && !inner.mock
            {
                inner.model_name.clone()
            } else {
                String::new()
            }
        };
        let mut to_delete: Vec<PathBuf> = Vec::new();
        for s in shards {
            let Some(raw) = s.as_str() else { continue };
            let p = PathBuf::from(raw);
            if !active_model.is_empty() && raw.ends_with(&active_model) {
                write_json_response(
                    &mut stream,
                    "409 Conflict",
                    &json!({"error": {"message": "Unload this model before deleting it"}}),
                );
                return;
            }
            let canon = match std::fs::canonicalize(&p) {
                Ok(c) => c,
                Err(_) => continue,
            };
            if !canon.starts_with(&root_canon) || !canon.is_file() {
                write_json_response(
                    &mut stream,
                    "403 Forbidden",
                    &json!({"error": {"message": "Refusing to delete file outside models directory"}}),
                );
                return;
            }
            to_delete.push(canon);
        }
        let mut deleted = 0usize;
        let mut last_err: Option<String> = None;
        for f in &to_delete {
            match std::fs::remove_file(f) {
                Ok(()) => {
                    deleted += 1;
                    if let Some(parent) = f.parent() {
                        if parent != root_canon && parent.starts_with(&root_canon) {
                            let _ = std::fs::remove_dir(parent);
                        }
                    }
                }
                Err(e) => {
                    last_err = Some(format!("failed to delete {}: {e}", f.display()));
                }
            }
        }
        let (total_ram_mib, free_ram_mib) = query_system_ram_mib();
        let max_seq = state.inner.lock().unwrap().config.max_seq as u64;
        let models = scan_local_models(
            &state.models_root,
            &state.caps,
            total_ram_mib,
            free_ram_mib,
            max_seq,
        );
        if let Some(err) = last_err {
            write_json_response(
                &mut stream,
                "500 Internal Server Error",
                &json!({"error": {"message": err}, "deleted": deleted, "models": models}),
            );
        } else {
            write_json_response(
                &mut stream,
                "200 OK",
                &json!({"deleted": deleted, "models": models}),
            );
        }
        return;
    }

    if method == "POST" && path == "/control/hf/search" {
        let val: Value = serde_json::from_slice(&body).unwrap_or(json!({}));
        let query = val.get("query").and_then(|v| v.as_str()).unwrap_or("");
        let limit = val.get("limit").and_then(|v| v.as_u64()).unwrap_or(15) as usize;
        let tok = std::env::var("HF_TOKEN").ok();
        let base = std::env::var("WININFER_HF_URL")
            .unwrap_or_else(|_| "https://huggingface.co".to_string());
        match HfClient::new(base, tok).and_then(|c| c.search_gguf(query, limit, &state.caps)) {
            Ok(results) => {
                write_json_response(&mut stream, "200 OK", &json!({"results": results}));
            }
            Err(e) => write_json_response(
                &mut stream,
                "502 Bad Gateway",
                &json!({"error": {"message": e}}),
            ),
        }
        return;
    }

    if method == "POST" && path == "/control/hf/repo" {
        let val: Value = serde_json::from_slice(&body).unwrap_or(json!({}));
        let repo_id = val.get("repo_id").and_then(|v| v.as_str()).unwrap_or("");
        if repo_id.trim().is_empty() {
            write_json_response(
                &mut stream,
                "400 Bad Request",
                &json!({"error": {"message": "missing repo_id"}}),
            );
            return;
        }
        let (total_ram_mib, free_ram_mib) = query_system_ram_mib();
        let max_seq = state.inner.lock().unwrap().config.max_seq as u64;
        let tok = std::env::var("HF_TOKEN").ok();
        let base = std::env::var("WININFER_HF_URL")
            .unwrap_or_else(|_| "https://huggingface.co".to_string());
        match HfClient::new(base, tok).and_then(|c| {
            c.repo_info(repo_id, &state.caps, total_ram_mib, free_ram_mib, max_seq)
        }) {
            Ok(info) => write_json_response(&mut stream, "200 OK", &json!(info)),
            Err(e) => write_json_response(
                &mut stream,
                "502 Bad Gateway",
                &json!({"error": {"message": e}}),
            ),
        }
        return;
    }

    if method == "POST" && path == "/control/hf/download" {
        let val: Value = serde_json::from_slice(&body).unwrap_or(json!({}));
        let get = |k: &str| {
            val.get(k)
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string()
        };
        let repo_id = get("repo_id");
        let rfilename = get("rfilename");
        let group_key = get("group_key");
        if repo_id.is_empty() || (rfilename.is_empty() && group_key.is_empty()) {
            write_json_response(
                &mut stream,
                "400 Bad Request",
                &json!({"error": {"message": "missing repo_id and rfilename or group_key"}}),
            );
            return;
        }
        if repo_id.contains("..") || rfilename.contains("..") {
            write_json_response(
                &mut stream,
                "400 Bad Request",
                &json!({"error": {"message": "invalid path"}}),
            );
            return;
        }
        if state.dl_running.swap(true, Ordering::SeqCst) {
            write_json_response(
                &mut stream,
                "409 Conflict",
                &json!({"error": {"message": "another download is already in progress"}}),
            );
            return;
        }
        let tok = std::env::var("HF_TOKEN").ok();
        let base = std::env::var("WININFER_HF_URL")
            .unwrap_or_else(|_| "https://huggingface.co".to_string());
        let planned = HfClient::new(base, tok).and_then(|c| {
            let plan = if group_key.is_empty() {
                models::DownloadPlan {
                    repo_id: repo_id.clone(),
                    group_key: rfilename.clone(),
                    items: vec![models::PlanItem {
                        rfilename: rfilename.clone(),
                        size: 0,
                        link_as: Vec::new(),
                    }],
                    total_bytes: 0,
                    notes: Vec::new(),
                }
            } else {
                c.plan_group_download(&repo_id, &group_key)?
            };
            Ok((c, plan))
        });
        let (client, plan) = match planned {
            Ok(v) => v,
            Err(e) => {
                state.dl_running.store(false, Ordering::SeqCst);
                write_json_response(
                    &mut stream,
                    "502 Bad Gateway",
                    &json!({"error": {"message": e}}),
                );
                return;
            }
        };
        state.dl_cancel.store(false, Ordering::Relaxed);
        let st_bg = Arc::clone(&state);
        let dest_dir = state
            .models_root
            .join("hf")
            .join(repo_id.replace('/', "__"));
        let plan_bg = plan.clone();
        thread::spawn(move || {
            let cancel = Arc::clone(&st_bg.dl_cancel);
            {
                let mut inner = st_bg.inner.lock().unwrap();
                for n in &plan_bg.notes {
                    push_log(&mut inner, format!("[hf] {n}"));
                }
            }
            let res = client.download_plan(&plan_bg, &dest_dir, &cancel, |p| {
                let mut inner = st_bg.inner.lock().unwrap();
                inner.active_download = Some(p.clone());
                broadcast_event(
                    &mut inner,
                    &json!({"event": "download", "progress": p}).to_string(),
                );
            });
            {
                let mut inner = st_bg.inner.lock().unwrap();
                match res {
                    Ok(paths) => {
                        for path in paths {
                            push_log(&mut inner, format!("[hf] downloaded {}", path.display()));
                        }
                    }
                    Err(e) => {
                        let mut p = inner.active_download.clone().unwrap_or_default();
                        p.filename = if p.filename.is_empty() {
                            plan_bg.group_key.clone()
                        } else {
                            p.filename
                        };
                        p.speed_bps = 0;
                        p.eta_s = 0.0;
                        p.done = false;
                        p.error = Some(e.clone());
                        inner.active_download = Some(p.clone());
                        broadcast_event(
                            &mut inner,
                            &json!({"event": "download", "progress": p}).to_string(),
                        );
                        push_log(&mut inner, format!("[hf] download error: {e}"));
                    }
                }
            }
            st_bg.dl_running.store(false, Ordering::SeqCst);
            notify_status(&st_bg);
        });
        write_json_response(
            &mut stream,
            "202 Accepted",
            &json!({"ok": true, "plan": plan}),
        );
        return;
    }
    if method == "POST" && path == "/control/hf/cancel" {
        state.dl_cancel.store(true, Ordering::Relaxed);
        write_json_response(&mut stream, "200 OK", &json!({"ok": true}));
        return;
    }

    // ── Inference routes (OpenAI-compat + WinInfer SSE) ────────────────────
    if method == "GET" && path == "/v1/models" {
        let model = state.inner.lock().unwrap().model_name.clone();
        write_json_response(
            &mut stream,
            "200 OK",
            &json!({
                "object": "list",
                "data": [{"id": model, "object": "model", "owned_by": "wininfer"}]
            }),
        );
        return;
    }

    if method == "POST" && path.starts_with("/v1/cancel/") {
        let id = path.trim_start_matches("/v1/cancel/");
        // Non-blocking: sends directly over stdin Arc<Mutex<ChildStdin>> without locking generation loop.
        let stdin_opt = {
            let inner = state.inner.lock().unwrap();
            inner.engine.as_ref().map(|e| Arc::clone(&e.stdin))
        };
        match stdin_opt {
            Some(stdin_arc) => {
                let mut line =
                    serde_json::to_string(&json!({"op": "cancel", "id": id})).unwrap_or_default();
                line.push('\n');
                let res = {
                    let mut stdin = stdin_arc.lock().unwrap();
                    stdin.write_all(line.as_bytes()).and_then(|_| stdin.flush())
                };
                match res {
                    Ok(()) => {
                        write_json_response(&mut stream, "200 OK", &json!({"ok": true, "id": id}));
                    }
                    Err(e) => write_json_response(
                        &mut stream,
                        "500 Internal Server Error",
                        &json!({"error": {"message": e.to_string()}}),
                    ),
                }
            }
            None => write_json_response(
                &mut stream,
                "409 Conflict",
                &json!({"error": {"message": "engine is stopped"}}),
            ),
        }
        return;
    }

    if method == "POST" && path == "/v1/warm" {
        let Ok(val) = serde_json::from_slice::<Value>(&body) else {
            write_json_response(
                &mut stream,
                "400 Bad Request",
                &json!({"error": {"message": "invalid warm JSON"}}),
            );
            return;
        };
        let session = val
            .get("session")
            .and_then(|v| v.as_str())
            .unwrap_or("default")
            .to_string();
        let prompt = val
            .get("prompt")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let req_id = format!("warm-{}", state.req_seq.fetch_add(1, Ordering::Relaxed) + 1);
        let rx = match acquire_stream_slot(
            &state,
            json!({"op": "warm", "id": req_id, "session": session, "prompt": prompt}),
        ) {
            Ok(rx) => rx,
            Err(e) => {
                write_json_response(
                    &mut stream,
                    "409 Conflict",
                    &json!({"error": {"message": e}}),
                );
                return;
            }
        };
        notify_status(&state);

        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        if stream.write_all(hdr.as_bytes()).is_ok() {
            let _ = stream.flush();
            while let Ok(ev) = rx.recv() {
                let kind = ev.get("event").and_then(|v| v.as_str()).unwrap_or("");
                let _ = write_sse(&mut stream, &json!({"wininfer": ev}).to_string());
                if kind == "warm_done" || kind == "error" {
                    let _ = write_sse(&mut stream, "[DONE]");
                    break;
                }
            }
        }
        release_stream_slot(&state);
        return;
    }

    if method == "POST" && path == "/v1/chat/completions" {
        let Ok(req) = serde_json::from_slice::<ChatRequest>(&body) else {
            write_json_response(
                &mut stream,
                "400 Bad Request",
                &json!({"error": {"message": "invalid ChatRequest JSON"}}),
            );
            return;
        };
        let req_id = format!("req-{}", state.req_seq.fetch_add(1, Ordering::Relaxed) + 1);
        let mut prompt = format_qwen_chat_prompt(&req.messages);
        if !req.enable_thinking {
            // Skip Qwen4's hidden <think>...</think> preamble for snappy direct IDE replies.
            prompt.push_str("<think>\n\n</think>\n\n");
        }
        let gen_cmd = json!({
            "op": "generate",
            "id": req_id,
            "session": req.session,
            "prompt": prompt,
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
            "repeat_penalty": req.repeat_penalty.unwrap_or(1.12),
            "presence_penalty": req.presence_penalty.unwrap_or(0.05),
            "repeat_last_n": req.repeat_last_n.unwrap_or(128),
        });
        let rx = match acquire_stream_slot(&state, gen_cmd) {
            Ok(rx) => rx,
            Err(e) => {
                let code = if e.contains("busy") {
                    "409 Conflict"
                } else {
                    "503 Service Unavailable"
                };
                write_json_response(
                    &mut stream,
                    code,
                    &json!({"error": {"message": e}}),
                );
                return;
            }
        };
        notify_status(&state);

        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        let mut client_gone = stream.write_all(hdr.as_bytes()).is_err();
        if !client_gone {
            let _ = stream.flush();
            while let Ok(ev) = rx.recv() {
                let kind = ev.get("event").and_then(|v| v.as_str()).unwrap_or("");
                match kind {
                    "started" | "prefill_progress" => {
                        if !write_sse(&mut stream, &json!({"wininfer": ev}).to_string()) {
                            client_gone = true;
                            break;
                        }
                    }
                    "token" => {
                        let text = ev.get("text").and_then(|v| v.as_str()).unwrap_or("");
                        let chunk = json!({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "choices": [{"index": 0, "delta": {"content": text}}]
                        });
                        if !write_sse(&mut stream, &chunk.to_string()) {
                            client_gone = true;
                            break;
                        }
                    }
                    "done" => {
                        let _ = write_sse(&mut stream, &json!({"wininfer": ev}).to_string());
                        let _ = write_sse(&mut stream, "[DONE]");
                        break;
                    }
                    "error" => {
                        let msg = ev
                            .get("message")
                            .and_then(|v| v.as_str())
                            .unwrap_or("error");
                        let _ =
                            write_sse(&mut stream, &json!({"error": {"message": msg}}).to_string());
                        break;
                    }
                    _ => {}
                }
            }
        }
        if client_gone {
            if let Some(ref eng) = state.inner.lock().unwrap().engine {
                let _ = eng.send_json(&json!({"op": "cancel", "id": req_id}));
            }
        }
        release_stream_slot(&state);
        return;
    }

    write_json_response(
        &mut stream,
        "404 Not Found",
        &json!({"error": {"message": "route not found"}}),
    );
}

fn build_state(
    cfg: EngineConfig,
    token: String,
    models_root: PathBuf,
    caps: EngineCaps,
) -> Arc<HostState> {
    Arc::new(HostState {
        inner: Mutex::new(SharedInner {
            state: EngineState::Stopped,
            model_name: String::new(),
            mock: cfg.mock,
            load_ms: 0,
            free_vram_mib: 0,
            tok_s_last: 0.0,
            last_error: None,
            config: cfg,
            engine: None,
            logs: VecDeque::new(),
            subscribers: Vec::new(),
            active_download: None,
        }),
        lifecycle_mu: Mutex::new(()),
        token,
        models_root,
        caps,
        req_seq: AtomicU64::new(0),
        dl_cancel: Arc::new(AtomicBool::new(false)),
        dl_running: AtomicBool::new(false),
    })
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut bind_addr = "127.0.0.1:8787".to_string();
    let mut cli_path = std::env::var("WININFER_CLI")
        .unwrap_or_else(|_| r"D:\WinInfer\build\release\wininfer_cli.exe".to_string());
    let mut models_root = PathBuf::from(
        std::env::var("WININFER_MODELS_DIR").unwrap_or_else(|_| r"D:\WinInfer\models".to_string()),
    );
    let mut token_file: Option<PathBuf> = None;
    let mut mock = false;
    let mut autostart = true;
    let mut shards = Vec::new();
    let mut mtp: Option<String> = None;
    let mut threads = 6u32;
    let mut max_seq = 16384u32;
    let mut enable_cuda = true;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--bind" if i + 1 < args.len() => {
                bind_addr = args[i + 1].clone();
                i += 2;
            }
            "--cli" if i + 1 < args.len() => {
                cli_path = args[i + 1].clone();
                i += 2;
            }
            "--models-dir" if i + 1 < args.len() => {
                models_root = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--token-file" if i + 1 < args.len() => {
                token_file = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--mock" => {
                mock = true;
                i += 1;
            }
            "--no-autostart" => {
                autostart = false;
                i += 1;
            }
            "--model" if i + 1 < args.len() => {
                shards.push(args[i + 1].clone());
                i += 2;
            }
            "--mtp" if i + 1 < args.len() => {
                mtp = Some(args[i + 1].clone());
                i += 2;
            }
            "--threads" if i + 1 < args.len() => {
                threads = args[i + 1].parse().unwrap_or(6);
                i += 2;
            }
            "--max-seq" if i + 1 < args.len() => {
                max_seq = args[i + 1].parse().unwrap_or(16384);
                i += 2;
            }
            "--no-cuda" => {
                enable_cuda = false;
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    let caps = query_engine_caps(&cli_path);
    let token = std::env::var("WININFER_HOST_TOKEN").unwrap_or_else(|_| generate_token());
    if let Some(ref tf) = token_file {
        if let Some(p) = tf.parent() {
            let _ = fs::create_dir_all(p);
        }
        let _ = fs::write(tf, &token);
    }

    let cfg = EngineConfig {
        cli_path,
        mock,
        shards,
        mtp,
        threads,
        max_seq,
        enable_cuda,
        moe_topk: None,
        moe_topk_profile: None,
    };
    let state = build_state(cfg, token, models_root, caps);

    if autostart {
        if let Err(e) = start_engine(&state, None) {
            eprintln!("[wininfer-host] initial start warning: {e}");
        }
    }

    let listener = match TcpListener::bind(&bind_addr) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("[wininfer-host] bind failed on {bind_addr}: {e}");
            std::process::exit(1);
        }
    };
    let actual_addr = listener
        .local_addr()
        .map(|a| a.to_string())
        .unwrap_or(bind_addr);
    let (st_label, model_name) = {
        let inner = state.inner.lock().unwrap();
        (format!("{:?}", inner.state), inner.model_name.clone())
    };
    eprintln!(
        "[wininfer-host] listening on http://{actual_addr} (state={st_label}, model={model_name})"
    );

    for incoming in listener.incoming().flatten() {
        let _ = incoming.set_nodelay(true);
        let st = Arc::clone(&state);
        thread::spawn(move || handle_client(incoming, st));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn http_call(addr: &str, method: &str, path: &str, token: &str, body: &str) -> (u16, String) {
        let mut s = TcpStream::connect(addr).unwrap();
        let req = format!(
            "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        s.write_all(req.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut raw = String::new();
        let _ = s.read_to_string(&mut raw);
        let code = raw
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|c| c.parse::<u16>().ok())
            .unwrap_or(0);
        let body_part = raw.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("");
        (code, body_part.to_string())
    }

    #[test]
    fn engine_that_dies_on_its_own_is_reported_as_an_error() {
        let cli = r"D:\WinInfer\build\release\wininfer_cli.exe";
        if !PathBuf::from(cli).exists() {
            return;
        }
        let cfg = EngineConfig {
            cli_path: cli.to_string(),
            mock: true,
            shards: Vec::new(),
            mtp: None,
            threads: 2,
            max_seq: 4096,
            enable_cuda: false,
            moe_topk: None,
            moe_topk_profile: None,
        };
        let state = build_state(cfg, "t".into(), PathBuf::from(r"D:\WinInfer\models"), query_engine_caps(cli));
        start_engine(&state, None).unwrap();
        let pid = state.inner.lock().unwrap().engine.as_ref().unwrap().child.id();
        // Kill it behind the host's back, as a crash would.
        let killed = Command::new("taskkill").args(["/F", "/PID", &pid.to_string()]).output().unwrap();
        assert!(killed.status.success());
        let start = Instant::now();
        while state.inner.lock().unwrap().state != EngineState::Error && start.elapsed() < Duration::from_secs(10) {
            thread::sleep(Duration::from_millis(50));
        }
        let inner = state.inner.lock().unwrap();
        assert_eq!(inner.state, EngineState::Error);
        assert!(inner.last_error.as_deref().unwrap_or("").contains("exited unexpectedly"), "{:?}", inner.last_error);
    }

    #[test]
    fn control_plane_mock_lifecycle_and_chat() {
        let cli = r"D:\WinInfer\build\release\wininfer_cli.exe";
        if !PathBuf::from(cli).exists() {
            return;
        }
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let cfg = EngineConfig {
            cli_path: cli.to_string(),
            mock: true,
            shards: Vec::new(),
            mtp: None,
            threads: 2,
            max_seq: 4096,
            enable_cuda: false,
            moe_topk: None,
            moe_topk_profile: None,
        };
        let caps = query_engine_caps(cli);
        let state = build_state(
            cfg,
            "test-tok".into(),
            PathBuf::from(r"D:\WinInfer\models"),
            caps,
        );
        let st_srv = Arc::clone(&state);
        thread::spawn(move || {
            for incoming in listener.incoming().flatten() {
                let s = Arc::clone(&st_srv);
                thread::spawn(move || handle_client(incoming, s));
            }
        });

        let (code, body) = http_call(&addr, "GET", "/control/status", "test-tok", "");
        assert_eq!(code, 200);
        assert!(body.contains(r#""state":"stopped""#), "got {body}");

        let (code, body) = http_call(&addr, "POST", "/control/start", "test-tok", "{}");
        assert_eq!(code, 200);
        assert!(body.contains(r#""state":"ready""#), "got {body}");

        let (code, body) = http_call(&addr, "GET", "/control/models", "test-tok", "");
        assert_eq!(code, 200);
        assert!(body.contains("qwen4exp"), "got {body}");

        let chat_body = r#"{"model":"mock","session":"s1","messages":[{"role":"user","content":"hi"}],"max_tokens":16,"temperature":0.0,"stream":true}"#;
        let (code, body) = http_call(&addr, "POST", "/v1/chat/completions", "test-tok", chat_body);
        assert_eq!(code, 200);
        assert!(body.contains("[DONE]"), "got {body}");

        let (code, body) = http_call(&addr, "POST", "/control/stop", "test-tok", "{}");
        assert_eq!(code, 200);
        assert!(body.contains(r#""state":"stopped""#), "got {body}");
    }
}
