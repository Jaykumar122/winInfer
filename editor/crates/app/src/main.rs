#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
//! WinInfer — Antigravity-style multi-modal AI app (eframe/egui on wgpu LowPower adapter).
//! Pure Rust frontend preserving the existing local inference host and workspace agent backend.

mod agent;
mod antigravity_ui;
mod chat_view;
mod edits;
mod icons;
mod models_ui;
mod settings;
mod skills;
mod sys_stats;
mod terminal;
mod theme;
mod win32_snap;

use agent::{
    fenced_files_from_reply, parse_tool_call, parse_tool_calls, resolve_hunk, AgentStatus,
    AgentToolCall, ContextItem, MockAgentBackend, PendingHunk, PermissionRequest, PlanStep,
    ProblemItem,
};
use context::{estimate_tokens, pack_context, FileSnippet, PackInput};
use editor_core::TextBuffer;
use eframe::egui::{self, Key, Rect};
use icons::Icon;
use llm::{ChatMessage, ChatRequest, HostBackend, LlmBackend, StreamEvent, UsageStats};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::thread;
use syntax::Language;
use workspace::{
    git_diff_file, git_status, open_utf8_file, save_utf8_file, scan_workspace, search_workspace,
    FileEntry, GitFileStatus,
};

const MAX_AGENT_WRITE_CONTINUATIONS: usize = 3;

/// Builds a child process that never flashes a console window on Windows.
fn hidden(mut cmd: Command) -> Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    cmd
}

fn shell_command(command_text: &str) -> Command {
    #[cfg(windows)]
    {
        let mut cmd = hidden(Command::new("powershell.exe"));
        cmd.args([
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            command_text,
        ]);
        cmd
    }
    #[cfg(not(windows))]
    {
        let mut cmd = Command::new("sh");
        cmd.args(["-c", command_text]);
        cmd
    }
}

fn forward_child_output<R: Read>(stream: R, tx: &mpsc::Sender<BgCmdMsg>) {
    let mut reader = BufReader::new(stream);
    loop {
        let mut bytes = Vec::new();
        match reader.read_until(b'\n', &mut bytes) {
            Ok(0) => break,
            Ok(_) => {
                let line = String::from_utf8_lossy(&bytes).into_owned();
                let _ = tx.send(BgCmdMsg::Line(line));
            }
            Err(e) => {
                let _ = tx.send(BgCmdMsg::Line(format!("[output read failed: {e}]\n")));
                break;
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AgentMode {
    Act,
    Plan,
}

struct EditorTab {
    path: PathBuf,
    rel_path: String,
    lang: Language,
    buffer: TextBuffer,
    text_shadow: String,
    shadow_dirty: bool,
    cached_galley: Option<(u64, Arc<egui::Galley>)>,
    cached_gutter: (usize, String),
}

fn fast_hash_str(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

impl EditorTab {
    fn from_file(root: &Path, path: PathBuf, content: String) -> Self {
        let rel_path = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        let lang = Language::from_path(&path);
        let buffer = TextBuffer::new(&content);
        let text_shadow = buffer.text().to_string();
        Self {
            path,
            rel_path,
            lang,
            buffer,
            text_shadow,
            shadow_dirty: false,
            cached_galley: None,
            cached_gutter: (0, String::new()),
        }
    }

    fn sync_from_shadow(&mut self) {
        if !self.shadow_dirty {
            return;
        }
        self.shadow_dirty = false;
        let old = self.buffer.text();
        let new = self.text_shadow.as_str();
        if old == new {
            return;
        }
        let mut prefix = 0usize;
        for (a, b) in old.bytes().zip(new.bytes()) {
            if a != b {
                break;
            }
            prefix += 1;
        }
        while prefix > 0 && (!old.is_char_boundary(prefix) || !new.is_char_boundary(prefix)) {
            prefix -= 1;
        }
        let mut old_end = old.len();
        let mut new_end = new.len();
        while old_end > prefix && new_end > prefix {
            if old.as_bytes()[old_end - 1] != new.as_bytes()[new_end - 1] {
                break;
            }
            old_end -= 1;
            new_end -= 1;
        }
        while old_end < old.len() && !old.is_char_boundary(old_end) {
            old_end += 1;
        }
        while new_end < new.len() && !new.is_char_boundary(new_end) {
            new_end += 1;
        }
        let replacement = new[prefix..new_end].to_string();
        self.buffer.begin_undo_group();
        if old_end > prefix {
            self.buffer.delete_range(prefix, old_end);
        }
        if !replacement.is_empty() {
            self.buffer.insert_at(prefix, &replacement);
        }
        self.buffer.end_undo_group();
    }

    #[allow(dead_code)]
    fn sync_to_shadow(&mut self) {
        self.text_shadow = self.buffer.text().to_string();
        self.shadow_dirty = false;
        self.cached_galley = None;
    }

    fn replace_text(&mut self, content: &str) {
        let new_text = content.replace("\r\n", "\n");
        if self.buffer.text() != new_text {
            let len = self.buffer.len_bytes();
            self.buffer.begin_undo_group();
            self.buffer.delete_range(0, len);
            if !new_text.is_empty() {
                self.buffer.insert_at(0, &new_text);
            }
            self.buffer.end_undo_group();
        }
        self.buffer.mark_saved();
        self.sync_to_shadow();
    }
}

#[derive(Debug, Clone)]
struct ChatEntry {
    #[allow(dead_code)]
    role: String,
    content: String,
    #[allow(dead_code)]
    stats: Option<UsageStats>,
    finish_reason: Option<String>,
}

enum BgChatMsg {
    Event(StreamEvent),
    Finished,
    Error(String),
}

enum BgCmdMsg {
    Line(String),
    Done(Option<i32>),
    Error(String),
}

fn file_icon(rel_path: &str) -> Icon {
    let lower = rel_path.to_ascii_lowercase();
    if lower.ends_with(".rs")
        || lower.ends_with(".cpp")
        || lower.ends_with(".hpp")
        || lower.ends_with(".h")
        || lower.ends_with(".py")
        || lower.ends_with(".cu")
    {
        Icon::FileCode
    } else if lower.ends_with(".toml") || lower.ends_with(".json") || lower.ends_with(".gitignore")
    {
        Icon::FileSettings
    } else {
        Icon::FileText
    }
}

fn truncate_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        format!(
            "{}...",
            s.chars().take(max.saturating_sub(3)).collect::<String>()
        )
    }
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes.min(s.len());
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}\n[output truncated]", &s[..end])
}

fn merge_incomplete_write(previous: &str, continuation: &str) -> String {
    // A continuation that is complete on its own (the model rewrote the block instead of
    // continuing) replaces the cut-off reply; otherwise it is the missing tail.
    if matches!(parse_tool_calls(continuation), Ok(ref c) if !c.is_empty()) {
        continuation.to_string()
    } else {
        format!("{previous}{continuation}")
    }
}

fn task_requests_workspace_change(task: &str) -> bool {
    let task = task.trim().to_ascii_lowercase();
    if [
        "how ",
        "why ",
        "explain ",
        "what is ",
        "what does ",
        "tell me how ",
    ]
    .iter()
    .any(|prefix| task.starts_with(prefix))
    {
        return false;
    }
    [
        "create ",
        "make ",
        "build ",
        "write ",
        "generate ",
        "implement ",
        "edit ",
        "modify ",
        "change ",
        "fix ",
        "update ",
        "add ",
        "remove ",
        "delete ",
        "rename ",
        "scaffold ",
    ]
    .iter()
    .any(|verb| task.contains(verb))
}

fn plural_files(n: usize) -> &'static str {
    if n == 1 {
        "file"
    } else {
        "files"
    }
}

struct AppState {
    root: PathBuf,
    entries: Vec<FileEntry>,
    git_map: HashMap<String, GitFileStatus>,
    tabs: Vec<EditorTab>,
    active_tab: Option<usize>,

    perm_decision_note: Option<(String, bool)>,
    collapsed_dirs: HashSet<String>,

    run_cmd_input: String,
    terminal_lines: String,
    run_exit_code: Option<i32>,
    active_cmd_rx: Option<Receiver<BgCmdMsg>>,
    active_cmd_child: Arc<Mutex<Option<Child>>>,
    problems: Vec<ProblemItem>,
    output_log: String,

    backend: MockAgentBackend,
    agent_mode: AgentMode,
    agent_status: AgentStatus,
    agent_task: String,
    plan_steps: Vec<PlanStep>,
    pending_hunks: Vec<PendingHunk>,
    permission: Option<PermissionRequest>,
    pending_agent_tool: Option<AgentToolCall>,
    /// Remaining actions from the current model reply, executed in order.
    agent_call_queue: std::collections::VecDeque<AgentToolCall>,
    /// Results of already-executed actions from the current reply, sent back together.
    agent_batch_results: Vec<String>,
    /// Workspace files the current agent task created or edited ("View changes").
    agent_changed_files: Vec<String>,
    /// Set by Cancel: the reply that is still streaming must not run any action.
    agent_cancelled: bool,
    agent_tool_calls: usize,
    agent_continuing: bool,
    agent_action_retry_used: bool,
    agent_workspace_changed: bool,
    handled_agent_mutations: Vec<AgentToolCall>,
    incomplete_agent_write: Option<String>,
    incomplete_agent_write_entry: Option<usize>,
    incomplete_agent_write_attempts: usize,
    auto_run_tests: bool,
    full_access: bool,
    agent_command_capture: Option<String>,
    selected_model: String,
    model_tok_per_s: f64,

    context_budget: usize,
    max_reply_tokens: u32, // 0 = Unlimited (up to context window)
    context_items: Vec<ContextItem>,
    skills: Vec<skills::Skill>,
    enabled_skills: HashSet<String>,
    new_skill_name: String,

    host_addr: String,
    bearer_token: String,
    chat_input: String,
    chat_history: Vec<ChatEntry>,
    turns_cache_sig: Option<u64>,
    turns_cache: Vec<chat_view::Turn>,
    active_stream_rx: Option<Receiver<BgChatMsg>>,
    active_req_id: Option<String>,
    last_reused: u64,
    last_prefill: u64,
    last_ttft_ms: f64,
    last_tok_s: f64,
    stream_started_at: Option<std::time::Instant>,
    stream_first_tok_at: Option<std::time::Instant>,
    stream_tok_count: u64,
    stream_edits_collected: bool,
    attach_file_ctx: bool,
    think_mode: bool,

    status_msg: String,
    sys_stats: Arc<Mutex<sys_stats::SysSnapshot>>,
    sys_stats_gate: Arc<sys_stats::SysStatsGate>,
    theme_preset: theme::ThemePreset,
    theme_mode: theme::ThemeMode,
    custom_theme_enabled: bool,
    custom_theme: theme::CustomTheme,
    last_icon_sig: Option<(u32, u32, bool)>,
    prefill_progress: Option<(u64, u64, f64, f64)>,
    git_diff_preview: String,
    recent_projects: Vec<PathBuf>,
    new_entry_kind: Option<bool>,
    new_entry_name: String,
    new_entry_parent: Option<String>,
    rename_entry: Option<(String, PathBuf, bool)>,
    rename_entry_name: String,
    confirm_delete_entry: Option<(String, PathBuf, bool)>,
    code_font_size: f32,
    word_wrap: bool,
    cmd_history: Vec<String>,
    cmd_hist_idx: Option<usize>,
    agent_fresh: bool,
    denied_perm: Option<PermissionRequest>,
    hub: models_ui::HubState,
    backend_badge_rect: Option<Rect>,
    has_folder: bool,
    terminals: terminal::TerminalManager,
    settings: settings::Settings,
    theme_applied: bool,
    auto_save: bool,
    last_edit_at: Option<std::time::Instant>,
    steering_cache: (u64, String),
    ui: antigravity_ui::UiState,
}

impl AppState {
    fn new(root: PathBuf, host_addr: String, token: String) -> Self {
        let cli_args: Vec<String> = std::env::args().collect();
        // A plain launch (no folder argument) starts with no folder, like --empty.
        let empty_mode = cli_args.iter().any(|a| a == "--empty")
            || cli_args.iter().skip(1).all(|a| a.starts_with("--"));
        let (git_map, entries) = if empty_mode {
            (HashMap::new(), Vec::new())
        } else {
            let gm = git_status(&root);
            let es = scan_workspace(&root, &gm).unwrap_or_default();
            (gm, es)
        };
        let backend = MockAgentBackend::default();

        let initial_task = String::new();
        let plan_steps = Vec::new();
        let pending_hunks = Vec::new();

        let (sys_stats, sys_stats_gate) = sys_stats::spawn_collector();
        let hub_addr = host_addr.clone();
        let hub_tok = token.clone();
        let open_log = if empty_mode {
            "[wininfer] ready\n".to_string()
        } else {
            format!("[wininfer] opened {}\n", root.display())
        };
        let mut ui_state = antigravity_ui::UiState::default();
        if cli_args.iter().any(|a| a == "--models") {
            ui_state.mode = antigravity_ui::AppMode::Models;
        }
        let mut app = Self {
            root,
            entries,
            git_map,
            tabs: Vec::new(),
            active_tab: None,

            perm_decision_note: None,
            collapsed_dirs: HashSet::new(),

            run_cmd_input: String::new(),
            terminal_lines: String::new(),
            run_exit_code: None,
            active_cmd_rx: None,
            active_cmd_child: Arc::new(Mutex::new(None)),
            problems: Vec::new(),
            output_log: open_log,

            backend,
            agent_mode: AgentMode::Act,
            agent_status: AgentStatus::Done,
            agent_task: initial_task,
            plan_steps,
            pending_hunks,
            permission: None,
            pending_agent_tool: None,
            agent_call_queue: std::collections::VecDeque::new(),
            agent_batch_results: Vec::new(),
            agent_changed_files: Vec::new(),
            agent_cancelled: false,
            agent_tool_calls: 0,
            agent_continuing: false,
            agent_action_retry_used: false,
            agent_workspace_changed: false,
            handled_agent_mutations: Vec::new(),
            incomplete_agent_write: None,
            incomplete_agent_write_entry: None,
            incomplete_agent_write_attempts: 0,
            auto_run_tests: false,
            full_access: true,
            agent_command_capture: None,
            selected_model: "qwen4-35b-a3b-q4km".to_string(),
            model_tok_per_s: 0.0,

            context_budget: 32_000,
            max_reply_tokens: 0,
            context_items: Vec::new(),
            skills: Vec::new(),
            enabled_skills: HashSet::new(),
            new_skill_name: String::new(),

            host_addr,
            bearer_token: token,
            chat_input: String::new(),
            chat_history: Vec::new(),
            turns_cache_sig: None,
            turns_cache: Vec::new(),
            active_stream_rx: None,
            active_req_id: None,
            last_reused: 0,
            last_prefill: 0,
            last_ttft_ms: 0.0,
            last_tok_s: 0.0,
            stream_started_at: None,
            stream_first_tok_at: None,
            stream_tok_count: 0,
            stream_edits_collected: false,
            attach_file_ctx: false,
            think_mode: false,

            status_msg: "Ready".to_string(),
            sys_stats,
            sys_stats_gate,
            theme_preset: {
                let mut p = theme::ThemePreset::Twilight;
                let args: Vec<String> = std::env::args().collect();
                for w in args.windows(2) {
                    if w[0] == "--theme" {
                        p = match w[1].to_ascii_lowercase().as_str() {
                            "lagoon" | "slate" => theme::ThemePreset::Lagoon,
                            "rosewood" | "dusk" => theme::ThemePreset::Rosewood,
                            _ => theme::ThemePreset::Twilight,
                        };
                    }
                }
                p
            },
            theme_mode: {
                let args: Vec<String> = std::env::args().collect();
                if args.iter().any(|a| a == "--dark") {
                    theme::ThemeMode::Dark
                } else {
                    theme::ThemeMode::Light
                }
            },
            custom_theme_enabled: false,
            custom_theme: theme::CustomTheme::default(),
            last_icon_sig: None,
            prefill_progress: None,
            git_diff_preview: String::new(),
            recent_projects: Self::load_recent_projects(),
            new_entry_kind: None,
            new_entry_name: String::new(),
            new_entry_parent: None,
            rename_entry: None,
            rename_entry_name: String::new(),
            confirm_delete_entry: None,
            code_font_size: 12.0,
            word_wrap: false,
            cmd_history: vec!["cargo check -p llm".to_string(), "cargo test --workspace".to_string()],
            cmd_hist_idx: None,
            agent_fresh: true,
            denied_perm: None,
            hub: models_ui::HubState::new(
                hub_addr,
                hub_tok,
                cli_args.iter().any(|a| a == "--models"),
            ),
            backend_badge_rect: None,
            has_folder: !empty_mode,
            terminals: terminal::TerminalManager::default(),
            settings: settings::Settings::load(),
            theme_applied: false,
            auto_save: false,
            last_edit_at: None,
            steering_cache: (0, String::new()),
            ui: ui_state,
        };
        app.apply_saved_settings();

        let no_auto_open = empty_mode || std::env::args().any(|a| a == "--no-auto-open");
        if !no_auto_open {
            if let Some(first) = app
                .entries
                .iter()
                .find(|e| !e.is_dir && e.rel_path.ends_with("lib.rs"))
                .or_else(|| app.entries.iter().find(|e| !e.is_dir))
                .map(|e| e.path.clone())
            {
                app.open_file(first);
            }
        }
        app
    }

    /// Where new shells start: the open folder, or the user's home when none is open.
    pub(crate) fn terminal_cwd(&self) -> PathBuf {
        match std::env::var_os("USERPROFILE") {
            Some(home) if !self.has_folder => PathBuf::from(home),
            _ => self.root.clone(),
        }
    }
    fn refresh_workspace(&mut self) {
        self.git_map = git_status(&self.root);
        self.entries = scan_workspace(&self.root, &self.git_map).unwrap_or_default();
        self.output_log.push_str(&format!(
            "[workspace] scanned {} entries\n",
            self.entries.len()
        ));
    }

    fn recent_projects_file() -> PathBuf {
        PathBuf::from(r"D:\WinInfer\editor\.recent-projects")
    }

    fn load_recent_projects() -> Vec<PathBuf> {
        let Ok(text) = fs::read_to_string(Self::recent_projects_file()) else {
            return Vec::new();
        };
        text.lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(PathBuf::from)
            .filter(|p| p.is_dir())
            .take(8)
            .collect()
    }

    fn record_recent_project(&mut self, dir: &Path) {
        self.recent_projects.retain(|p| p != dir);
        self.recent_projects.insert(0, dir.to_path_buf());
        self.recent_projects.truncate(8);
        let body: String = self
            .recent_projects
            .iter()
            .map(|p| p.to_string_lossy())
            .collect::<Vec<_>>()
            .join("\n");
        let _ = fs::write(Self::recent_projects_file(), body);
    }

    fn open_project_folder(&mut self, dir: PathBuf) {
        self.settings.set("workspace.default_dir", dir.to_string_lossy().to_string());
        if let Some(request_id) = self.active_req_id.as_deref() {
            let backend = HostBackend::new(
                self.host_addr.clone(),
                (!self.bearer_token.is_empty()).then(|| self.bearer_token.clone()),
            );
            let _ = backend.cancel(request_id);
        }
        self.active_stream_rx = None;
        self.active_req_id = None;
        self.stop_command();
        self.agent_command_capture = None;
        self.record_recent_project(&dir);
        self.root = dir;
        self.has_folder = true;
        self.tabs.clear();
        self.active_tab = None;
        self.collapsed_dirs.clear();
        self.context_items.clear();
        self.git_diff_preview.clear();
        self.chat_history.clear();
        self.pending_hunks.clear();
        self.plan_steps.clear();
        self.permission = None;
        self.pending_agent_tool = None;
        self.agent_tool_calls = 0;
        self.agent_continuing = false;
        self.agent_action_retry_used = false;
        self.agent_workspace_changed = false;
        self.handled_agent_mutations.clear();
        self.incomplete_agent_write = None;
        self.incomplete_agent_write_entry = None;
        self.incomplete_agent_write_attempts = 0;
        self.denied_perm = None;
        self.perm_decision_note = None;
        self.problems.clear();
        self.terminal_lines.clear();
        // Shells keep the cwd they were spawned with; restart them so the terminal panel
        // reopens in the new project folder (ensure_session respawns at `self.root`).
        self.terminals.close_all();
        self.agent_task.clear();
        self.agent_fresh = true;
        self.agent_status = AgentStatus::Done;
        self.new_entry_kind = None;
        self.new_entry_name.clear();
        self.output_log = format!("[wininfer] opened {}\n", self.root.display());
        self.refresh_workspace();
        if let Some(first) = self
            .entries
            .iter()
            .find(|e| !e.is_dir)
            .map(|e| e.path.clone())
        {
            self.open_file(first);
        }
        self.status_msg = format!("Opened project: {}", self.root.display());
    }

    fn spawn_empty_window(&mut self) {
        match std::env::current_exe() {
            Ok(exe) => match Command::new(exe).arg("--empty").spawn() {
                Ok(_) => {
                    self.status_msg = "Launched empty new window".to_string();
                }
                Err(e) => {
                    self.status_msg = format!("New window failed: {e}");
                }
            },
            Err(e) => {
                self.status_msg = format!("Cannot locate binary: {e}");
            }
        }
    }

    fn spawn_new_window(&mut self, dir: &Path) {
        match std::env::current_exe() {
            Ok(exe) => {
                match Command::new(exe).arg(dir).spawn() {
                    Ok(_) => {
                        self.status_msg = format!("Launched new window: {}", dir.display());
                    }
                    Err(e) => {
                        self.status_msg = format!("New window failed: {e}");
                    }
                }
            }
            Err(e) => {
                self.status_msg = format!("Cannot locate binary: {e}");
            }
        }
    }

    pub(crate) fn open_code_drawer(&mut self) {
        self.ui.drawer_open = true;
        self.ui.drawer_tab = antigravity_ui::DrawerTab::Code;
    }

    fn apply_saved_settings(&mut self) {
        self.auto_save = self.settings.get_bool("auto_save", false);
        theme::set_ui_scale(self.settings.get_f32("ui.text_scale", 1.18).clamp(0.90, 1.45));
        self.code_font_size = self.settings.get_f32("editor.font_size", 12.0).clamp(10.0, 22.0);
        self.terminals.font_size = self
            .settings
            .get_f32("terminal.font_size", (self.code_font_size + 0.5).clamp(10.0, 22.0))
            .clamp(10.0, 22.0);
        self.word_wrap = self.settings.get_bool("editor.word_wrap", self.word_wrap);
        self.context_budget = self
            .settings
            .get("chat.context_budget")
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| (4_000..=128_000).contains(&v))
            .unwrap_or(32_000);
        self.max_reply_tokens = self
            .settings
            .get("chat.max_reply_tokens")
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(0);
        self.think_mode = self.settings.get_bool("chat.think_mode", self.think_mode);
        self.attach_file_ctx = self.settings.get_bool("chat.attach_file_ctx", self.attach_file_ctx);
        self.full_access = self.settings.get_bool("agent.full_access", self.full_access);
        self.auto_run_tests = self.settings.get_bool("agent.auto_run_tests", self.auto_run_tests);
        if let Some(m) = self.settings.get("agent.default_mode") {
            self.agent_mode = if m == "plan" { AgentMode::Plan } else { AgentMode::Act };
        }
        self.ui.sidebar_open = self.settings.get_bool("ui.sidebar_open", self.ui.sidebar_open);
        if let Some(st) = self.settings.get("ui.sidebar_tab") {
            self.ui.sidebar_tab = if st == "chats" {
                antigravity_ui::SidebarTab::Chats
            } else {
                antigravity_ui::SidebarTab::HuggingFace
            };
        }
        if let Some(v) = self.settings.get("hub.cfg_threads").and_then(|v| v.parse::<u32>().ok()) {
            self.hub.cfg_threads = v.clamp(1, 32);
        }
        self.hub.cfg_cuda = self.settings.get_bool("hub.cfg_cuda", self.hub.cfg_cuda);
        if let Some(v) = self.settings.get("hub.cfg_speed").and_then(|v| v.parse::<u8>().ok()) {
            self.hub.cfg_speed = v.min(3);
        }
        if let Some(v) = self.settings.get("hub.cfg_max_seq").and_then(|v| v.parse::<u32>().ok()) {
            self.hub.cfg_max_seq = v.clamp(4096, 131072);
        }
        self.hub.hf_compatible_only = self.settings.get_bool("hub.hf_compatible_only", self.hub.hf_compatible_only);
        if let Some(ep) = self.settings.get("studio.image_endpoint") {
            self.ui.img_endpoint = ep.to_string();
        }
        if let Some(ep) = self.settings.get("studio.video_endpoint") {
            self.ui.vid_endpoint = ep.to_string();
        }
        if let Some(ep) = self.settings.get("studio.3d_endpoint") {
            self.ui.d3_endpoint = ep.to_string();
        }
        if let Some(v) = self.settings.get("studio.img_aspect").and_then(|s| s.parse().ok()) {
            self.ui.img_aspect = v;
        }
        if let Some(v) = self.settings.get("studio.img_style").and_then(|s| s.parse().ok()) {
            self.ui.img_style = v;
        }
        if let Some(v) = self.settings.get("studio.img_steps").and_then(|s| s.parse::<u32>().ok()) {
            self.ui.img_steps = v.clamp(1, 100);
        }
        self.ui.img_cfg = self.settings.get_f32("studio.img_cfg", self.ui.img_cfg).clamp(1.0, 20.0);
        if let Some(v) = self.settings.get("studio.img_batch").and_then(|s| s.parse::<u32>().ok()) {
            self.ui.img_batch = v.clamp(1, 8);
        }
        if let Some(v) = self.settings.get("studio.vid_aspect").and_then(|s| s.parse().ok()) {
            self.ui.vid_aspect = v;
        }
        if let Some(v) = self.settings.get("studio.vid_duration").and_then(|s| s.parse::<u32>().ok()) {
            self.ui.vid_duration = v.clamp(1, 30);
        }
        if let Some(v) = self.settings.get("studio.vid_fps").and_then(|s| s.parse::<u32>().ok()) {
            self.ui.vid_fps = v.clamp(8, 60);
        }
        if let Some(v) = self.settings.get("studio.vid_motion").and_then(|s| s.parse().ok()) {
            self.ui.vid_motion = v;
        }
        if let Some(v) = self.settings.get("studio.d3_style").and_then(|s| s.parse().ok()) {
            self.ui.d3_style = v;
        }
        if let Some(v) = self.settings.get("studio.d3_poly").and_then(|s| s.parse().ok()) {
            self.ui.d3_poly = v;
        }
        if let Some(v) = self.settings.get("studio.d3_format").and_then(|s| s.parse().ok()) {
            self.ui.d3_format = v;
        }
        self.ui.voice_enabled = self.settings.get_bool("voice.enabled", self.ui.voice_enabled);
        self.ui.voice_auto_send = self.settings.get_bool("voice.auto_send", self.ui.voice_auto_send);
        if let Some(v) = self.settings.get("voice.language").and_then(|s| s.parse().ok()) {
            self.ui.voice_language = v;
        }
        self.ui.voice_tts = self.settings.get_bool("voice.tts", self.ui.voice_tts);
        self.ui.voice_rate = self.settings.get_f32("voice.rate", self.ui.voice_rate).clamp(0.5, 2.0);
        if let Some(ep) = self.settings.get("voice.endpoint") {
            self.ui.voice_endpoint = ep.to_string();
        }
        self.ui.notify_enabled = self.settings.get_bool("notify.enabled", self.ui.notify_enabled);
        self.ui.notify_reply = self.settings.get_bool("notify.on_reply", self.ui.notify_reply);
        self.ui.notify_approval = self.settings.get_bool("notify.on_approval", self.ui.notify_approval);
        self.ui.notify_errors = self.settings.get_bool("notify.on_errors", self.ui.notify_errors);
        self.ui.notify_sound = self.settings.get_bool("notify.sound", self.ui.notify_sound);
        self.skills = crate::skills::load_skills(&self.root, self.has_folder);
        if !self.has_folder && !std::env::args().any(|a| a == "--empty") {
            if let Some(def) = self.settings.get("workspace.default_dir").map(PathBuf::from) {
                if def.is_dir() {
                    self.root = def;
                    self.has_folder = true;
                    self.refresh_workspace();
                    self.skills = crate::skills::load_skills(&self.root, true);
                }
            }
        }
        self.enabled_skills = self
            .settings
            .get("chat.enabled_skills")
            .map(|v| {
                v.split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
    }

    fn sync_window_icon(&mut self, ctx: &egui::Context) {
        let light = self.theme_mode.is_light();
        let (front, back) = if self.custom_theme_enabled {
            (self.custom_theme.purple, self.custom_theme.accent)
        } else {
            let (_, accent, bright) = self.theme_preset.mode_palette(self.theme_mode);
            let f = if light { bright } else { self.theme_preset.purple_color() };
            (f, accent)
        };
        let pack = |c: egui::Color32| u32::from_le_bytes(c.to_array());
        let sig = (pack(front), pack(back), light);
        if self.last_icon_sig != Some(sig) {
            self.last_icon_sig = Some(sig);
            let icon = icons::app_icon_data_themed(front, back, light);
            ctx.send_viewport_cmd(egui::ViewportCommand::Icon(Some(Arc::new(icon))));
        }
    }

    fn save_hub_sampling_if_dirty(&mut self) {
        if self.hub.cfg_sampling_dirty {
            self.hub.cfg_sampling_dirty = false;
            self.settings.set("hub.cfg_temperature", format!("{:.2}", self.hub.cfg_temperature));
            self.settings.set("hub.cfg_repeat_penalty", format!("{:.2}", self.hub.cfg_repeat_penalty));
            self.settings.set("hub.cfg_presence_penalty", format!("{:.2}", self.hub.cfg_presence_penalty));
            self.settings.set("hub.cfg_repeat_last_n", self.hub.cfg_repeat_last_n.to_string());
        }
        if self.hub.cfg_hw_dirty {
            self.hub.cfg_hw_dirty = false;
            self.settings.set("hub.cfg_threads", self.hub.cfg_threads.to_string());
            self.settings.set("hub.cfg_max_seq", self.hub.cfg_max_seq.to_string());
            self.settings.set("hub.cfg_cuda", if self.hub.cfg_cuda { "1" } else { "0" });
            self.settings.set("hub.cfg_speed", self.hub.cfg_speed.to_string());
        }
    }

    fn first_frame(&mut self, ctx: &egui::Context) {
        if self.theme_applied {
            return;
        }
        self.theme_applied = true;
        let args: Vec<String> = std::env::args().collect();
        if !args.iter().any(|a| a == "--light" || a == "--dark") {
            if let Some(m) = self.settings.get("ui.theme_mode") {
                self.theme_mode = if m.eq_ignore_ascii_case("light") {
                    theme::ThemeMode::Light
                } else {
                    theme::ThemeMode::Dark
                };
            }
        }
        if !args.iter().any(|a| a == "--theme") {
            if let Some(v) = self.settings.get("color_theme").map(str::to_string) {
                if let Some(p) = v.strip_prefix("preset:") {
                    self.theme_preset = match p {
                        "Lagoon" | "Slate" => theme::ThemePreset::Lagoon,
                        "Rosewood" | "Dusk" => theme::ThemePreset::Rosewood,
                        _ => theme::ThemePreset::Twilight,
                    };
                }
            }
        }
        self.custom_theme_enabled = self.settings.get_bool("theme.custom_enabled", false);
        let mut ct = theme::CustomTheme::from_preset_mode(self.theme_preset, self.theme_mode);
        let parse_s = |key: &str, dst: &mut eframe::egui::Color32| {
            if let Some(hex) = self.settings.get(key) {
                if let Some(c) = theme::parse_hex(hex) {
                    *dst = c;
                }
            }
        };
        parse_s("theme.custom.bg_base", &mut ct.bg_base);
        parse_s("theme.custom.panel", &mut ct.panel);
        parse_s("theme.custom.card", &mut ct.card);
        parse_s("theme.custom.border", &mut ct.border);
        parse_s("theme.custom.code_box", &mut ct.code_box);
        parse_s("theme.custom.accent", &mut ct.accent);
        parse_s("theme.custom.purple", &mut ct.purple);
        parse_s("theme.custom.text_primary", &mut ct.text_primary);
        parse_s("theme.custom.text_muted", &mut ct.text_muted);
        parse_s("theme.custom.success", &mut ct.success);
        parse_s("theme.custom.warning", &mut ct.warning);
        parse_s("theme.custom.removed", &mut ct.removed);
        if let Some(cs) = self.settings.get("theme.corner_style").and_then(|v| v.parse::<u8>().ok()) {
            ct.corner_style = cs.min(2);
        }
        self.custom_theme = ct;
        theme::apply_theme_custom(
            ctx,
            self.theme_preset,
            self.theme_mode,
            self.custom_theme_enabled.then_some(&self.custom_theme),
        );
    }

    fn tick_auto_save(&mut self, ctx: &egui::Context) {
        if !self.auto_save {
            return;
        }
        let dirty = self.tabs.iter().any(|t| t.shadow_dirty || t.buffer.is_dirty());
        if !dirty {
            self.last_edit_at = None;
            return;
        }
        let since = *self.last_edit_at.get_or_insert_with(std::time::Instant::now);
        if since.elapsed() >= std::time::Duration::from_millis(1000) {
            for tab in &mut self.tabs {
                tab.sync_from_shadow();
                if tab.buffer.is_dirty()
                    && tab.path.parent().is_some_and(|p| p.is_dir())
                    && save_utf8_file(&tab.path, tab.buffer.text()).is_ok()
                {
                    tab.buffer.mark_saved();
                }
            }
            self.last_edit_at = None;
        } else {
            ctx.request_repaint_after(std::time::Duration::from_millis(1000));
        }
    }

    fn steering_text(&mut self) -> String {
        let dirs = [self.root.join(".kiro").join("steering"), self.root.join(".wininfer").join("steering")];
        let mut files: Vec<PathBuf> = Vec::new();
        for d in &dirs {
            if let Ok(rd) = fs::read_dir(d) {
                for e in rd.flatten() {
                    let p = e.path();
                    if p.extension().is_some_and(|x| x == "md") {
                        files.push(p);
                    }
                }
            }
        }
        for f in ["AGENTS.md", ".kiro/AGENTS.md"] {
            let p = self.root.join(f);
            if p.is_file() {
                files.push(p);
            }
        }
        files.sort();
        let stamp: u64 = files
            .iter()
            .filter_map(|p| fs::metadata(p).ok()?.modified().ok())
            .filter_map(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs())
            .fold(files.len() as u64, |a, b| a.wrapping_mul(31).wrapping_add(b));
        if self.steering_cache.0 == stamp {
            return self.steering_cache.1.clone();
        }
        let mut out = String::new();
        for p in &files {
            if let Ok(t) = fs::read_to_string(p) {
                if t.starts_with("---") && t.lines().take(8).any(|l| l.trim() == "inclusion: manual") {
                    continue;
                }
                let rel = p.strip_prefix(&self.root).unwrap_or(p).display().to_string();
                out.push_str(&format!("## Steering: {rel}\n{}\n\n", truncate_utf8_bytes(t.trim(), 6000)));
            }
        }
        self.steering_cache = (stamp, out.clone());
        out
    }

    fn open_file(&mut self, path: PathBuf) {
        self.hub.models_tab_focused = false;
        if let Some(idx) = self.tabs.iter().position(|t| t.path == path) {
            self.active_tab = Some(idx);
            return;
        }
        match open_utf8_file(&path) {
            Ok(content) => {
                let toks = estimate_tokens(&content);
                let tab = EditorTab::from_file(&self.root, path, content);
                let rel = tab.rel_path.clone();
                if !self.context_items.iter().any(|c| c.rel_path == rel) {
                    self.context_items.push(ContextItem {
                        rel_path: rel.clone(),
                        tokens: toks,
                    });
                }
                self.tabs.push(tab);
                self.active_tab = Some(self.tabs.len() - 1);
                self.status_msg = format!("Opened {rel}");
            }
            Err(e) => self.status_msg = format!("Open failed: {e}"),
        }
    }

    fn save_all(&mut self) {
        let mut saved = 0usize;
        for tab in &mut self.tabs {
            tab.sync_from_shadow();
            if !tab.buffer.is_dirty() && tab.path.exists() {
                continue;
            }
            if save_utf8_file(&tab.path, tab.buffer.text()).is_ok() {
                tab.buffer.mark_saved();
                saved += 1;
            }
        }
        self.refresh_workspace();
        self.status_msg = format!("Saved {saved} {}", plural_files(saved));
    }

    fn rename_workspace_entry(
        &mut self,
        rel: &str,
        full: &std::path::Path,
        new_name: &str,
        is_dir: bool,
    ) -> Result<String, String> {
        let trimmed = new_name.trim();
        if trimmed.is_empty() || trimmed == "." || trimmed == ".." || trimmed.contains(['/', '\\']) {
            return Err("Invalid file or folder name".to_string());
        }
        let root_canon = fs::canonicalize(&self.root)
            .map_err(|e| format!("Failed to resolve workspace root: {e}"))?;
        let src_canon = fs::canonicalize(full)
            .map_err(|e| format!("Failed to resolve {rel}: {e}"))?;
        if !src_canon.starts_with(&root_canon) || src_canon == root_canon {
            return Err(format!("Refusing to rename path outside workspace: {rel}"));
        }
        let parent = src_canon
            .parent()
            .ok_or_else(|| "Cannot rename root directory".to_string())?;
        let dst = parent.join(trimmed);
        if dst.exists() {
            return Err(format!("'{trimmed}' already exists"));
        }
        fs::rename(&src_canon, &dst)
            .map_err(|e| format!("Failed to rename {rel}: {e}"))?;
        let new_rel = match rel.rsplit_once('/') {
            Some((dir, _)) => format!("{dir}/{trimmed}"),
            None => trimmed.to_string(),
        };
        let old_prefix = format!("{rel}/");
        for tab in &mut self.tabs {
            if tab.rel_path == rel || tab.path == full || tab.path == src_canon {
                tab.rel_path = new_rel.clone();
                tab.path = dst.clone();
            } else if is_dir && tab.rel_path.starts_with(&old_prefix) {
                let tail = tab.rel_path[old_prefix.len()..].to_string();
                tab.rel_path = format!("{new_rel}/{tail}");
                tab.path = dst.join(&tail);
            }
        }
        if is_dir && self.collapsed_dirs.remove(rel) {
            self.collapsed_dirs.insert(new_rel.clone());
        }
        self.refresh_workspace();
        self.status_msg = format!("Renamed {rel} → {new_rel}");
        Ok(new_rel)
    }

    fn duplicate_workspace_file(
        &mut self,
        full: &std::path::Path,
        rel: &str,
    ) -> Result<PathBuf, String> {
        let root_canon = fs::canonicalize(&self.root)
            .map_err(|e| format!("Failed to resolve workspace root: {e}"))?;
        let src_canon = fs::canonicalize(full)
            .map_err(|e| format!("Failed to resolve {rel}: {e}"))?;
        if !src_canon.starts_with(&root_canon) || !src_canon.is_file() {
            return Err(format!("Cannot duplicate {rel}"));
        }
        let parent = src_canon.parent().unwrap_or(&root_canon);
        let stem = src_canon
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("file");
        let ext = src_canon
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| format!(".{e}"))
            .unwrap_or_default();
        let mut dst = parent.join(format!("{stem} copy{ext}"));
        let mut n = 2usize;
        while dst.exists() {
            dst = parent.join(format!("{stem} copy {n}{ext}"));
            n += 1;
        }
        fs::copy(&src_canon, &dst)
            .map_err(|e| format!("Failed to duplicate {rel}: {e}"))?;
        self.refresh_workspace();
        let name = dst.file_name().and_then(|s| s.to_str()).unwrap_or("copy");
        self.status_msg = format!("Created {name}");
        Ok(dst)
    }

    fn delete_workspace_entry(
        &mut self,
        rel: &str,
        full: &std::path::Path,
        is_dir: bool,
    ) -> Result<String, String> {
        let root_canon = fs::canonicalize(&self.root)
            .map_err(|e| format!("Failed to resolve workspace root: {e}"))?;
        let target_canon = fs::canonicalize(full)
            .map_err(|e| format!("Failed to resolve {rel}: {e}"))?;
        if !target_canon.starts_with(&root_canon) || target_canon == root_canon {
            return Err(format!("Refusing to delete path outside workspace: {rel}"));
        }
        if is_dir {
            fs::remove_dir_all(&target_canon)
                .map_err(|e| format!("Failed to delete folder {rel}: {e}"))?;
        } else {
            fs::remove_file(&target_canon)
                .map_err(|e| format!("Failed to delete file {rel}: {e}"))?;
        }
        let dir_prefix = format!("{rel}/");
        self.tabs.retain(|t| {
            let matches_file = t.rel_path == rel || t.path == full || t.path == target_canon;
            let inside_dir = is_dir && t.rel_path.starts_with(&dir_prefix);
            !(matches_file || inside_dir)
        });
        if self.active_tab.is_some_and(|i| i >= self.tabs.len()) {
            self.active_tab = if self.tabs.is_empty() {
                None
            } else {
                Some(self.tabs.len() - 1)
            };
        }
        self.collapsed_dirs.remove(rel);
        self.refresh_workspace();
        self.status_msg = format!("Deleted {rel}");
        Ok(format!("Deleted: {rel}"))
    }

    fn reveal_active_in_explorer(&mut self) {
        let Some(idx) = self.active_tab else {
            let _ = Command::new("explorer").arg(&self.root).spawn();
            return;
        };
        let path = self.tabs[idx].path.clone();
        #[cfg(windows)]
        {
            let _ = Command::new("explorer")
                .arg(format!("/select,{}", path.display()))
                .spawn();
        }
        #[cfg(not(windows))]
        {
            let _ = path;
        }
        self.status_msg = "Revealed in Explorer".to_string();
    }

    fn open_external_terminal(&mut self) {
        #[cfg(windows)]
        let result = Command::new("powershell.exe")
            .args(["-NoLogo", "-NoProfile", "-NoExit"])
            .current_dir(&self.root)
            .spawn();
        #[cfg(not(windows))]
        let result = Command::new("x-terminal-emulator")
            .current_dir(&self.root)
            .spawn();

        self.status_msg = match result {
            Ok(_) => format!("Opened terminal at {}", self.root.display()),
            Err(e) => format!("Could not open external terminal: {e}"),
        };
    }

    fn trim_trailing_whitespace(&mut self) {
        if let Some(idx) = self.active_tab {
            let tab = &mut self.tabs[idx];
            let trimmed: String = tab
                .text_shadow
                .split('\n')
                .map(|line| line.trim_end_matches([' ', '\t', '\r']))
                .collect::<Vec<_>>()
                .join("\n");
            tab.text_shadow = trimmed;
            tab.shadow_dirty = true;
            tab.cached_galley = None;
            tab.sync_from_shadow();
            self.status_msg = "Trimmed trailing whitespace".to_string();
        }
    }

    fn convert_line_endings(&mut self, to_crlf: bool) {
        if let Some(idx) = self.active_tab {
            let tab = &mut self.tabs[idx];
            let lf = tab.text_shadow.replace("\r\n", "\n");
            tab.text_shadow = if to_crlf {
                lf.replace('\n', "\r\n")
            } else {
                lf
            };
            tab.shadow_dirty = true;
            tab.cached_galley = None;
            tab.sync_from_shadow();
            self.status_msg = if to_crlf {
                "Converted line endings to CRLF".to_string()
            } else {
                "Converted line endings to LF".to_string()
            };
        }
    }

    fn format_active_file(&mut self) {
        let Some(idx) = self.active_tab else {
            return;
        };
        let path = self.tabs[idx].path.clone();
        if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            self.save_active();
            let _ = hidden(Command::new("rustfmt")).arg(&path).output();
            self.reload_active_file();
            self.status_msg = "Formatted with rustfmt".to_string();
        } else if path.extension().and_then(|e| e.to_str()) == Some("json") {
            let tab = &mut self.tabs[idx];
            match serde_json::from_str::<serde_json::Value>(&tab.text_shadow)
                .and_then(|v| serde_json::to_string_pretty(&v))
            {
                Ok(pretty) => {
                    tab.text_shadow = pretty;
                    tab.shadow_dirty = true;
                    tab.cached_galley = None;
                    tab.sync_from_shadow();
                    self.status_msg = "Formatted JSON".to_string();
                }
                Err(e) => {
                    self.status_msg = format!("JSON format error: {e}");
                }
            }
        } else {
            self.status_msg = "No formatter for this file type".to_string();
        }
    }

    fn reload_active_file(&mut self) {
        if let Some(idx) = self.active_tab {
            let path = self.tabs[idx].path.clone();
            if let Ok(content) = open_utf8_file(&path) {
                let tab = &mut self.tabs[idx];
                tab.buffer = TextBuffer::new(&content);
                tab.text_shadow = content;
                tab.shadow_dirty = false;
                tab.cached_galley = None;
                self.status_msg = format!("Reloaded {}", tab.rel_path);
            }
        }
    }

    fn save_active(&mut self) {
        let Some(idx) = self.active_tab else { return };
        let tab = &mut self.tabs[idx];
        tab.sync_from_shadow();
        match save_utf8_file(&tab.path, tab.buffer.text()) {
            Ok(()) => {
                tab.buffer.mark_saved();
                self.status_msg = format!("Saved {}", tab.rel_path);
                self.refresh_workspace();
            }
            Err(e) => self.status_msg = format!("Save failed: {e}"),
        }
    }

    fn start_command(&mut self, cmd_text: String) {
        let trimmed = cmd_text.trim();
        if self.active_cmd_rx.is_some() || trimmed.is_empty() {
            return;
        }
        self.run_cmd_input = cmd_text.clone();
        if self.cmd_history.last().map(String::as_str) != Some(trimmed) {
            self.cmd_history.push(trimmed.to_string());
        }
        self.cmd_hist_idx = None;
        self.run_exit_code = None;
        if trimmed == "clear" {
            self.terminal_lines.clear();
            self.run_cmd_input.clear();
            return;
        }
        if trimmed == "help" {
            let shell = if cfg!(windows) { "PowerShell" } else { "sh" };
            self.terminal_lines.push_str(&format!(
                "\n$ help\nRun {shell} commands in the workspace; clear clears this panel. Example: cargo test -p llm\n"
            ));
            return;
        }
        self.terminal_lines.push_str(&format!("\n$ {cmd_text}\n"));

        self.start_child_command(shell_command(&cmd_text));
    }

    fn start_child_command(&mut self, mut cmd: Command) {
        let (tx, rx) = mpsc::channel();
        self.active_cmd_rx = Some(rx);
        let child_slot = Arc::clone(&self.active_cmd_child);
        let cwd = self.root.clone();

        thread::spawn(move || {
            cmd.current_dir(&cwd)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            let mut child = match cmd.spawn() {
                Ok(c) => c,
                Err(e) => {
                    let _ = tx.send(BgCmdMsg::Error(format!("spawn failed: {e}")));
                    return;
                }
            };
            let stdout = child.stdout.take();
            let stderr = child.stderr.take();
            *child_slot.lock().unwrap() = Some(child);

            let tx_out = tx.clone();
            let h_out = stdout.map(|s| {
                thread::spawn(move || {
                    forward_child_output(s, &tx_out);
                })
            });
            let tx_err = tx.clone();
            let h_err = stderr.map(|s| {
                thread::spawn(move || {
                    forward_child_output(s, &tx_err);
                })
            });
            if let Some(h) = h_out {
                let _ = h.join();
            }
            if let Some(h) = h_err {
                let _ = h.join();
            }
            let code = child_slot
                .lock()
                .unwrap()
                .take()
                .and_then(|mut c| c.wait().ok())
                .and_then(|s| s.code());
            let _ = tx.send(BgCmdMsg::Done(code));
        });
    }

    fn start_agent_action(&mut self, action: AgentToolCall) {
        if self.active_cmd_rx.is_some() {
            self.resume_agent_with_result(
                "Tool not run: another command is still active.".to_string(),
            );
            return;
        }
        let command = match action {
            AgentToolCall::RunCommand { command } => {
                self.run_cmd_input = command.clone();
                shell_command(&command)
            }
            AgentToolCall::GitStage { path } => {
                self.run_cmd_input = format!("git add -- {path}");
                let mut cmd = hidden(Command::new("git"));
                cmd.args(["add", "--", &path]);
                cmd
            }
            AgentToolCall::GitCommit { message } => {
                self.run_cmd_input = format!("git commit -m {message:?}");
                let mut cmd = hidden(Command::new("git"));
                cmd.args(["commit", "-m", &message]);
                cmd
            }
            AgentToolCall::DeleteFile { path } => {
                let res = self.resolve_agent_path(&path).and_then(|(rel, full)| {
                    self.delete_workspace_entry(&rel, &full, full.is_dir())
                });
                match res {
                    Ok(msg) => self.resume_agent_with_result(msg),
                    Err(e) => self.resume_agent_with_result(format!("Tool failed: {e}")),
                }
                return;
            }
            _ => return,
        };
        let display = self.run_cmd_input.clone();
        if self.cmd_history.last().map(String::as_str) != Some(display.as_str()) {
            self.cmd_history.push(display.clone());
        }
        self.cmd_hist_idx = None;
        self.run_exit_code = None;
        self.terminal_lines.push_str(&format!("\n$ {display}\n"));
        self.agent_command_capture = Some(String::new());
        self.start_child_command(command);
    }

    fn stop_command(&mut self) {
        if let Some(ref mut child) = *self.active_cmd_child.lock().unwrap() {
            let _ = child.kill();
            self.status_msg = "Stopped command".to_string();
        }
    }

    fn poll_command(&mut self) {
        let Some(ref rx) = self.active_cmd_rx else {
            return;
        };
        let mut done = false;
        while let Ok(msg) = rx.try_recv() {
            match msg {
                BgCmdMsg::Line(l) => {
                    self.terminal_lines.push_str(&l);
                    if let Some(capture) = self.agent_command_capture.as_mut() {
                        for ch in l.chars() {
                            if capture.len() + ch.len_utf8() > 64 * 1024 {
                                break;
                            }
                            capture.push(ch);
                        }
                    }
                }
                BgCmdMsg::Done(code) => {
                    self.run_exit_code = code;
                    self.terminal_lines.push_str(&format!(
                        "[exit {}]\n",
                        code.map_or("killed".to_string(), |c| c.to_string())
                    ));
                    done = true;
                }
                BgCmdMsg::Error(e) => {
                    self.terminal_lines.push_str(&format!("[error] {e}\n"));
                    if let Some(capture) = self.agent_command_capture.as_mut() {
                        capture.push_str(&format!("[error] {e}\n"));
                    }
                    done = true;
                }
            }
        }
        if done {
            self.active_cmd_rx = None;
            if let Some(output) = self.agent_command_capture.take() {
                self.resume_agent_with_result(format!(
                    "Command finished with exit code {}.\nOutput:\n{}",
                    self.run_exit_code
                        .map_or_else(|| "unknown".to_string(), |code| code.to_string()),
                    output
                ));
            }
        }
    }

    fn send_chat(&mut self) {
        let question = self.chat_input.trim().to_string();
        if question.is_empty() || self.active_stream_rx.is_some() {
            return;
        }
        let continuing = std::mem::take(&mut self.agent_continuing);
        if !continuing {
            self.agent_tool_calls = 0;
            self.agent_action_retry_used = false;
            self.agent_workspace_changed = false;
            self.handled_agent_mutations.clear();
            self.incomplete_agent_write = None;
            self.incomplete_agent_write_entry = None;
            self.incomplete_agent_write_attempts = 0;
            self.pending_agent_tool = None;
            self.agent_call_queue.clear();
            self.agent_batch_results.clear();
            self.agent_changed_files.clear();
            self.agent_cancelled = false;
            self.permission = None;
            self.denied_perm = None;
        }
        if self.active_cmd_rx.is_some() && !continuing {
            self.status_msg = "Wait for the active terminal command to finish.".to_string();
            return;
        }
        self.chat_input.clear();
        if !continuing {
            self.agent_task = question.clone();
        }
        self.agent_fresh = false;
        self.plan_steps.clear();

        if matches!(self.hub.status.state.as_str(), "starting" | "loading") {
            self.chat_history.push(ChatEntry {
                role: "user".to_string(),
                content: question,
                stats: None,
                finish_reason: None,
            });
            self.chat_history.push(ChatEntry {
                role: "assistant".to_string(),
                content: "Your model is still loading. Please wait a moment and try again.".to_string(),
                stats: None,
                finish_reason: None,
            });
            self.agent_status = AgentStatus::Paused;
            return;
        }
        if !self.hub.status.reachable || matches!(self.hub.status.state.as_str(), "stopped" | "error") {
            self.chat_history.push(ChatEntry {
                role: "user".to_string(),
                content: question,
                stats: None,
                finish_reason: None,
            });
            self.chat_history.push(ChatEntry {
                role: "assistant".to_string(),
                content: "No model is loaded yet. Pick a model from the selector below or open Models (Ctrl+5) to load one.".to_string(),
                stats: None,
                finish_reason: None,
            });
            self.agent_status = AgentStatus::Paused;
            return;
        }

        self.agent_status = AgentStatus::Working;

        let q_low = question.to_ascii_lowercase();
        let active_name_mentioned = self.active_tab.is_some_and(|idx| {
            let tab = &self.tabs[idx];
            let fname = tab
                .path
                .file_name()
                .map(|n| n.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_default();
            !fname.is_empty() && q_low.contains(&fname)
        });
        let active_tab_small = self.active_tab.is_some_and(|idx| {
            self.tabs[idx].buffer.len_bytes() <= 24_000
        });
        let needs_file_ctx = self.attach_file_ctx
            || active_name_mentioned
            || active_tab_small
            || question.starts_with("/fix")
            || question.starts_with("/test")
            || question.starts_with("/explain")
            || question.starts_with("/commit")
            || q_low.contains("this file")
            || q_low.contains("current file")
            || q_low.contains("open file")
            || q_low.contains("line ")
            || q_low.contains("bug")
            || q_low.contains("fix ")
            || q_low.contains("write ")
            || q_low.contains("implement")
            || q_low.contains("create ")
            || q_low.contains("make ")
            || q_low.contains("build ")
            || q_low.contains("style")
            || q_low.contains("css")
            || q_low.contains("html")
            || q_low.contains("add ")
            || q_low.contains("edit ")
            || q_low.contains("modify")
            || q_low.contains("change ")
            || q_low.contains("replace ")
            || q_low.contains("remove ")
            || q_low.contains("delete ")
            || q_low.contains("refactor")
            || q_low.contains("update ")
            || q_low.contains("rename ");
        let current_file = if needs_file_ctx {
            self.active_tab.map(|idx| {
                let tab = &self.tabs[idx];
                FileSnippet {
                    rel_path: tab.rel_path.clone(),
                    content: tab.buffer.text().to_string(),
                }
            })
        } else {
            None
        };
        let history: Vec<ChatMessage> = self
            .chat_history
            .iter()
            .map(|c| {
                let completed_mutation = c.role == "assistant"
                    && parse_tool_call(&c.content)
                        .ok()
                        .flatten()
                        .is_some_and(|call| self.handled_agent_mutations.contains(&call));
                ChatMessage {
                    role: c.role.clone(),
                    content: if completed_mutation {
                        "[The IDE already handled this workspace action. Use its following result; do not repeat it.]"
                            .to_string()
                    } else {
                        c.content.clone()
                    },
                }
            })
            .collect();
        // Always supply a compact listing of the opened project folder so questions like
        // "what is in this folder?" work accurately without bloating prompt prefill.
        let mut top_entries: Vec<String> = self
            .entries
            .iter()
            .filter(|e| !e.rel_path.contains('/') && !e.rel_path.contains('\\'))
            .take(24)
            .map(|e| {
                if e.is_dir {
                    format!("{}/", e.rel_path)
                } else {
                    e.rel_path.clone()
                }
            })
            .collect();
        if top_entries.is_empty() {
            top_entries = self
                .entries
                .iter()
                .take(24)
                .map(|e| e.rel_path.clone())
                .collect();
        }
        let repo_map: Vec<String> = self
            .entries
            .iter()
            .filter(|e| !e.is_dir)
            .take(if needs_file_ctx { 80 } else { 24 })
            .map(|e| e.rel_path.clone())
            .collect();
        let proj_name = self
            .root
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| self.root.display().to_string());
        let tool_protocol = if self.full_access && self.agent_mode == AgentMode::Act {
            "You are a local coding agent with FULL workspace access. When asked to create or change files, do it now in this reply; never answer with only a plan, a promise, or a markdown code block. The workspace folder already exists: never create it, and write a file before running it. Write each new or fully rewritten file as a raw block (no JSON, no escaping, no markdown fences):\n<write_file path=\"relative/path.ext\">\n...complete file contents...\n</write_file>\nYou may write several files in one reply, one block per file. For a small change to an existing file, use an <edit path=\"relative/path\"> block with <<<<<<< SEARCH / ======= / >>>>>>> REPLACE. For other actions use <tool_call>{\"name\":\"tool_name\",\"arguments\":{...}}</tool_call>. Tools: read_file(path), create_dir(path), rename_file(from, to), delete_file(path), search_workspace(query, regex optional boolean), git_status(), git_diff(path optional), run_command(command), git_stage(path), git_commit(message). Paths are relative to the open workspace. Write complete, working code with no placeholders. Do not claim success before the IDE reports the result; after the result, finish the task or give a one-line summary."
        } else {
            "You are a local coding agent. To create or fully rewrite a file, write it as a raw block (no JSON, no markdown fences): <write_file path=\"relative/path.ext\">complete file contents</write_file>; several blocks per reply are allowed and each file is queued for user review. For other tools use this exact wrapper and JSON shape: <tool_call>{\"name\":\"rename_file\",\"arguments\":{\"from\":\"login.html\",\"to\":\"hello.html\"}}</tool_call>. Available tools: read_file(path), create_file(path, content), create_dir(path), rename_file(from, to), delete_file(path), search_workspace(query, regex optional boolean), git_status(), git_diff(path optional), run_command(command), git_stage(path), git_commit(message). File paths must be relative to the open workspace. ALWAYS use rename_file(from, to) to rename or move a file/folder — never copy contents with create_file. create_file creates parent folders automatically and queues the file for user Accept/Reject review. create_dir creates a folder immediately. delete_file, run_command, git_stage, and git_commit require the user's approval, except exact allowlisted cargo test/check/clippy commands when the user has enabled auto-run in IDE settings. Never claim a tool ran without receiving its result. After a tool result, continue the original task. For file edits, emit reviewed hunks in this format:\n<edit path=\"relative/path\">\n<<<<<<< SEARCH\nexact old lines from the file\n=======\nreplacement lines\n>>>>>>> REPLACE\n</edit>\nSEARCH must match existing text; leave SEARCH empty only when creating a file. Explain the edits briefly. Never request paths outside the open workspace."
        };
        let mode_instruction = if self.agent_mode == AgentMode::Plan {
            "Plan mode: do not request run_command, git_stage, or git_commit, and do not emit edit blocks."
        } else if self.full_access {
            "Act mode (Full access): write, edit, rename, delete, and run commands directly inside the open workspace without asking for permission or the folder location."
        } else {
            "Act mode: use available tools when needed; edits remain pending until the user reviews them."
        };
        let sys_prompt = if !self.has_folder {
            format!("You are WinInfer, a concise coding agent. No folder open. {mode_instruction}")
        } else if top_entries.is_empty() {
            format!(
                "You are WinInfer, a concise coding agent. Open workspace folder: {} (empty, already connected — do NOT ask for the folder path; write files directly here using relative paths like \"index.html\").\n{tool_protocol}\n{mode_instruction}",
                self.root.display(),
            )
        } else {
            format!(
                "You are WinInfer, a concise coding agent. Open workspace folder: {} ({}, already connected — do NOT ask for the folder path; write files directly here using relative paths). Items: {}.\n{tool_protocol}\n{mode_instruction}",
                proj_name,
                self.root.display(),
                top_entries.join(", "),
            )
        };
        // Kiro-style steering files (.kiro/steering/*.md, AGENTS.md) and active skills.
        let steering = if self.has_folder { self.steering_text() } else { String::new() };
        let (mut slash_skills, effective_question) = skills::extract_slash_skills(&question, &self.skills);
        let writes_code = self.agent_mode == AgentMode::Act
            && self.has_folder
            && task_requests_workspace_change(&self.agent_task);
        if writes_code && !slash_skills.iter().any(|s| s == skills::CODE_WRITER_ID) {
            slash_skills.push(skills::CODE_WRITER_ID.to_string());
        }
        let active_skills_text = skills::format_active_skills(&self.skills, &self.enabled_skills, &slash_skills);
        let mut sys_prompt = if steering.is_empty() {
            sys_prompt
        } else {
            format!("{sys_prompt}\n\nProject steering (follow these rules):\n{steering}")
        };
        if !active_skills_text.is_empty() {
            sys_prompt = format!("{sys_prompt}\n\nActive skills (follow these instructions):\n{active_skills_text}");
        }
        let max_seq = self.hub.cfg_max_seq.max(self.context_budget as u32).max(256);
        let reserve = if self.max_reply_tokens == 0 {
            // Unlimited replies still need room in the context window.
            8192.min(max_seq / 4)
        } else {
            self.max_reply_tokens.min(max_seq.saturating_sub(256))
        };
        let prompt_budget = self
            .context_budget
            .min(max_seq.saturating_sub(reserve) as usize)
            .max(256);
        let packed = pack_context(&PackInput {
            system_prompt: sys_prompt,
            repo_map,
            pinned_files: Vec::new(),
            history,
            current_file,
            question: effective_question,
            token_budget: prompt_budget,
        });
        let prompt_tokens = packed.estimated_tokens as u32;
        let max_tokens = if self.max_reply_tokens == 0 {
            0u32
        } else {
            let available_reply = max_seq.saturating_sub(prompt_tokens.saturating_add(16)).max(128);
            self.max_reply_tokens.min(available_reply)
        };

        self.chat_history.push(ChatEntry {
            role: "user".to_string(),
            content: question,
            stats: None,
            finish_reason: None,
        });
        self.chat_history.push(ChatEntry {
            role: "assistant".to_string(),
            content: String::new(),
            stats: None,
            finish_reason: None,
        });

        let req = ChatRequest {
            model: self.selected_model.clone(),
            session: "ide-main".to_string(),
            messages: packed.messages,
            max_tokens,
            temperature: self.hub.cfg_temperature,
            stream: true,
            enable_thinking: self.think_mode,
            repeat_penalty: Some(self.hub.cfg_repeat_penalty),
            presence_penalty: Some(self.hub.cfg_presence_penalty),
            repeat_last_n: Some(self.hub.cfg_repeat_last_n),
        };
        if !self.hub.host_token.is_empty() {
            self.bearer_token = self.hub.host_token.clone();
        }
        let addr = self.host_addr.clone();
        let token = if self.bearer_token.is_empty() {
            None
        } else {
            Some(self.bearer_token.clone())
        };
        let (tx, rx) = mpsc::channel();
        self.active_stream_rx = Some(rx);
        self.stream_started_at = Some(std::time::Instant::now());
        self.stream_first_tok_at = None;
        self.stream_tok_count = 0;
        self.stream_edits_collected = false;
        self.status_msg = "Agent streaming...".to_string();
        self.hub.refresh_status();

        thread::spawn(move || {
            let backend = HostBackend::new(addr, token);
            let res = backend.chat_stream(&req, &mut |ev| {
                let _ = tx.send(BgChatMsg::Event(ev));
            });
            match res {
                Ok(()) => {
                    let _ = tx.send(BgChatMsg::Finished);
                }
                Err(e) => {
                    let _ = tx.send(BgChatMsg::Error(e));
                }
            }
        });
    }

    /// Stops the agent: cancels the streaming reply, a running agent command and queued actions.
    fn cancel_agent(&mut self) {
        // Keep this marker until the current receiver is fully drained. The host can emit
        // Started after the user clicks Cancel, so the reply must never be parsed into actions.
        if self.active_stream_rx.is_some() {
            self.agent_cancelled = true;
        }
        if let Some(ref rid) = self.active_req_id {
            let bk = HostBackend::new(
                self.host_addr.clone(),
                (!self.bearer_token.is_empty()).then(|| self.bearer_token.clone()),
            );
            let _ = bk.cancel(rid);
        }
        if self.agent_command_capture.take().is_some() {
            self.stop_command();
        }
        self.agent_call_queue.clear();
        self.agent_batch_results.clear();
        self.permission = None;
        self.pending_agent_tool = None;
        self.incomplete_agent_write = None;
        self.agent_status = AgentStatus::Paused;
        self.status_msg = "Agent cancelled".to_string();
    }

    fn note_changed_file(&mut self, rel: &str) {
        if !self.agent_changed_files.iter().any(|f| f == rel) {
            self.agent_changed_files.push(rel.to_string());
        }
    }

    fn resume_agent_with_result(&mut self, result: String) {
        if let Some(next) = self.agent_call_queue.pop_front() {
            self.agent_batch_results.push(result);
            self.execute_agent_tool(next);
            return;
        }
        let mut results = std::mem::take(&mut self.agent_batch_results);
        results.push(result);
        let joined = results.join(chat_view::RESULT_SEP);
        let result = truncate_utf8_bytes(&joined, 48 * 1024);
        let label = if results.len() > 1 { "results" } else { "result" };
        self.chat_input = format!(
            "[IDE action {label} — this is information, not a new request]\n{result}\n\nContinue the original task from this. Do not repeat an action that succeeded. If one failed, fix the cause and retry it. If all requested workspace changes are complete, reply with a one-line summary and no further actions."
        );
        self.agent_continuing = true;
        self.send_chat();
    }

    fn retry_workspace_action(&mut self, reason: &str) {
        self.agent_action_retry_used = true;
        self.output_log
            .push_str(&format!("[agent action retry] {reason}\n"));
        self.chat_input = format!(
            "Your previous reply did not perform a workspace action ({reason}). Continue the original request now; do not describe a plan. For a new or fully rewritten file, output one complete <write_file path=\"relative/path\">...</write_file> block. For a directory, output <tool_call>{{\"name\":\"create_dir\",\"arguments\":{{\"path\":\"relative/path\"}}}}</tool_call>. Use paths relative to the already-open workspace. Wait for the IDE result before saying the action succeeded."
        );
        self.agent_continuing = true;
        self.send_chat();
    }

    fn continue_incomplete_agent_write(&mut self) {
        self.incomplete_agent_write_attempts += 1;
        self.output_log.push_str(&format!(
            "[agent file continuation {}/{}]\n",
            self.incomplete_agent_write_attempts, MAX_AGENT_WRITE_CONTINUATIONS
        ));
        self.chat_input = "Your previous reply was cut off. Continue from the exact last character of it. Do not repeat anything already written. Output only the remaining text and close the open block with its closing tag (`</write_file>`, `</parameter></function></tool_call>`, or `\"}}</tool_call>`). Do not add a new opening tag, explanation, or markdown fence.".to_string();
        self.agent_continuing = true;
        self.send_chat();
    }

    fn execute_agent_tool(&mut self, call: AgentToolCall) {
        let max_calls = if self.full_access { 32 } else { 8 };
        if self.agent_tool_calls >= max_calls {
            self.agent_status = AgentStatus::Paused;
            self.status_msg = format!("Agent tool limit reached ({max_calls} calls per task)");
            return;
        }
        self.agent_tool_calls += 1;
        let call = match call {
            AgentToolCall::GitStage { path } => match edits::sanitize_rel_path(&path) {
                Ok(path) => AgentToolCall::GitStage { path },
                Err(error) => {
                    self.resume_agent_with_result(format!("Invalid workspace path: {error}"));
                    return;
                }
            },
            other => other,
        };

        if self.handled_agent_mutations.contains(&call) {
            let target = match &call {
                AgentToolCall::CreateFile { path, .. } | AgentToolCall::CreateDir { path } => {
                    path.as_str()
                }
                AgentToolCall::RenameFile { to, .. } => to.as_str(),
                _ => "",
            };
            if !self.agent_call_queue.is_empty() || !self.agent_batch_results.is_empty() {
                self.resume_agent_with_result(format!("Skipped repeated action (already done): {target}"));
                return;
            }
            self.agent_status = AgentStatus::Paused;
            self.status_msg = format!("Skipped repeated workspace action (already handled): {target}");
            if let Some(last) = self.chat_history.last_mut() {
                last.content.push_str(
                    "\n\n[The IDE skipped this repeated action; the identical operation was already handled.]",
                );
            }
            return;
        }

        if !self.has_folder {
            self.resume_agent_with_result(
                "Tool unavailable: open a workspace folder first.".to_string(),
            );
            return;
        }
        if self.agent_mode == AgentMode::Plan
            && matches!(
                &call,
                AgentToolCall::RunCommand { .. }
                    | AgentToolCall::GitStage { .. }
                    | AgentToolCall::GitCommit { .. }
                    | AgentToolCall::CreateFile { .. }
                    | AgentToolCall::CreateDir { .. }
                    | AgentToolCall::RenameFile { .. }
                    | AgentToolCall::DeleteFile { .. }
            )
        {
            self.resume_agent_with_result(
                "Tool denied: Plan mode does not execute write or shell actions.".to_string(),
            );
            return;
        }

        if let Some(command) = call.approval_prompt() {
            let auto_full = self.full_access && self.agent_mode == AgentMode::Act;
            let is_auto_test = self.auto_run_tests
                && self.agent_mode == AgentMode::Act
                && call.is_bounded_test_command();
            if auto_full || is_auto_test {
                self.start_agent_action(call);
            } else {
                self.pending_agent_tool = Some(call);
                self.permission = Some(PermissionRequest {
                    command,
                    reason: "This action was requested by the local agent and needs your approval."
                        .to_string(),
                });
                self.agent_status = AgentStatus::Waiting;
                self.status_msg = "Agent is waiting for action approval".to_string();
            }
            return;
        }

        let executed_call = call.clone();
        let result = match call {
            AgentToolCall::ReadFile { path } => self.read_agent_file(&path),
            AgentToolCall::CreateDir { path }
                if matches!(path.trim().trim_end_matches(['/', '\\']), "" | ".") =>
            {
                Ok("The workspace folder already exists. Write files directly with relative paths such as \"hello.py\".".to_string())
            }
            AgentToolCall::CreateDir { path } => match self.resolve_agent_path(&path) {
                Ok((rel, full)) => match fs::create_dir_all(&full) {
                    Ok(()) => {
                        self.refresh_workspace();
                        self.agent_workspace_changed = true;
                        self.status_msg = format!("Created folder {rel}");
                        Ok(format!("Created folder: {rel}"))
                    }
                    Err(e) => Err(format!("Failed to create folder {rel}: {e}")),
                },
                Err(e) => Err(e),
            },
            AgentToolCall::RenameFile { from, to } => {
                match (self.resolve_agent_path(&from), self.resolve_agent_path(&to)) {
                    (Ok((rel_from, src)), Ok((rel_to, dst))) => {
                        if !src.exists() {
                            Err(format!("Source does not exist: {rel_from}"))
                        } else if dst.exists() && dst != src {
                            Err(format!("Destination already exists: {rel_to}"))
                        } else {
                            if let Some(parent) = dst.parent() {
                                if let Err(e) = fs::create_dir_all(parent) {
                                    return self.resume_agent_with_result(format!(
                                        "Tool failed: Failed to create parent folder for {rel_to}: {e}"
                                    ));
                                }
                            }
                            match fs::rename(&src, &dst) {
                                Ok(()) => {
                                    for tab in &mut self.tabs {
                                        if tab.rel_path == rel_from || tab.path == src {
                                            tab.path = dst.clone();
                                            tab.rel_path = rel_to.clone();
                                        }
                                    }
                                    self.refresh_workspace();
                                    self.agent_workspace_changed = true;
                                    self.note_changed_file(&rel_to);
                                    self.status_msg = format!("Renamed {rel_from} → {rel_to}");
                                    Ok(format!("Renamed `{rel_from}` to `{rel_to}`."))
                                }
                                Err(e) => Err(format!("Failed to rename {rel_from} to {rel_to}: {e}")),
                            }
                        }
                    }
                    (Err(e), _) | (_, Err(e)) => Err(e),
                }
            }
            AgentToolCall::DeleteFile { .. } => {
                Err("Delete should have required approval".to_string())
            }
            AgentToolCall::CreateFile { path, content } => match self.resolve_agent_path(&path) {
                Ok((rel, full)) if self.full_access && self.agent_mode == AgentMode::Act => {
                    if let Some(parent) = full.parent() {
                        if let Err(e) = fs::create_dir_all(parent) {
                            return self.resume_agent_with_result(format!(
                                "Tool failed: Failed to create parent folder for {rel}: {e}"
                            ));
                        }
                    }
                    match fs::write(&full, content.as_bytes()) {
                        Ok(()) => {
                            self.refresh_workspace();
                            if let Some(idx) = self.tabs.iter().position(|tab| tab.path == full) {
                                self.tabs[idx].replace_text(&content);
                                self.active_tab = Some(idx);
                            } else {
                                self.open_file(full);
                            }
                            self.agent_workspace_changed = true;
                            self.note_changed_file(&rel);
                            self.status_msg = format!("Created {rel}");
                            Ok(format!("Created file immediately: {rel} ({} bytes)", content.len()))
                        }
                        Err(e) => Err(format!("Failed to write file {rel}: {e}")),
                    }
                }
                Ok((rel, _full)) => {
                    let next_id = self.pending_hunks.iter().map(|h| h.id).max().unwrap_or(0) + 1;
                    let added_lines: Vec<String> = if content.is_empty() {
                        Vec::new()
                    } else {
                        content.replace("\r\n", "\n").lines().map(str::to_string).collect()
                    };
                    self.pending_hunks.push(PendingHunk {
                        id: next_id,
                        file_rel: rel.clone(),
                        start_line: 1,
                        removed_lines: Vec::new(),
                        added_lines,
                    });
                    self.agent_status = AgentStatus::Waiting;
                    self.note_changed_file(&rel);
                    self.status_msg = format!("New file ready to accept: {rel}");
                    Ok(format!(
                        "Queued new file `{rel}` for user Accept/Reject review ({} lines).",
                        content.lines().count()
                    ))
                }
                Err(e) => Err(e),
            },
            AgentToolCall::SearchWorkspace { query, regex } => {
                self.search_agent_workspace(&query, regex)
            }
            AgentToolCall::GitStatus => {
                self.git_map = git_status(&self.root);
                let mut entries: Vec<_> = self.git_map.iter().collect();
                entries.sort_by(|a, b| a.0.cmp(b.0));
                if entries.is_empty() {
                    Ok("Working tree is clean.".to_string())
                } else {
                    Ok(entries
                        .into_iter()
                        .map(|(path, status)| format!("{status:?} {path}"))
                        .collect::<Vec<_>>()
                        .join("\n"))
                }
            }
            AgentToolCall::GitDiff { path } => {
                self.git_map = git_status(&self.root);
                let diff = if let Some(path) = path {
                    match edits::sanitize_rel_path(&path) {
                        Ok(rel) => git_diff_file(&self.root, &rel),
                        Err(e) => format!("Invalid workspace path: {e}"),
                    }
                } else {
                    let mut paths: Vec<_> = self.git_map.keys().cloned().collect();
                    paths.sort();
                    paths
                        .into_iter()
                        .take(10)
                        .map(|rel| format!("## {rel}\n{}", git_diff_file(&self.root, &rel)))
                        .collect::<Vec<_>>()
                        .join("\n")
                };
                Ok(diff)
            }
            AgentToolCall::GitStage { .. } => {
                Err("Git stage should have required approval".to_string())
            }
            AgentToolCall::GitCommit { message } => {
                self.pending_agent_tool = Some(AgentToolCall::GitCommit {
                    message: message.clone(),
                });
                self.permission = Some(PermissionRequest {
                    command: format!("git commit -m {message:?}"),
                    reason: "Creating a Git commit modifies repository history.".to_string(),
                });
                self.agent_status = AgentStatus::Waiting;
                self.status_msg = "Agent is waiting for Git approval".to_string();
                return;
            }
            AgentToolCall::RunCommand { .. } => unreachable!("command actions are handled above"),
        };
        match result {
            Ok(output) => {
                if matches!(
                    &executed_call,
                    AgentToolCall::CreateFile { .. }
                        | AgentToolCall::CreateDir { .. }
                        | AgentToolCall::RenameFile { .. }
                ) {
                    self.handled_agent_mutations.push(executed_call);
                }
                self.resume_agent_with_result(output);
            }
            Err(error) => self.resume_agent_with_result(format!("Tool failed: {error}")),
        }
    }

    fn read_agent_file(&self, raw_path: &str) -> Result<String, String> {
        let (rel, path) = self.resolve_agent_path(raw_path)?;
        let path = fs::canonicalize(&path).map_err(|e| format!("file error: {e}"))?;
        if !path.is_file() {
            return Err("Path is not a regular file".to_string());
        }
        let content = open_utf8_file(&path)?;
        Ok(format!(
            "File: {rel}\n{}",
            truncate_utf8_bytes(&content, 32 * 1024)
        ))
    }

    fn resolve_agent_path(&self, raw_path: &str) -> Result<(String, PathBuf), String> {
        let root = fs::canonicalize(&self.root).map_err(|e| format!("workspace error: {e}"))?;
        let trimmed = raw_path.trim().trim_matches('"').trim_matches('\'');
        let raw_pb = PathBuf::from(trimmed);
        // If the model passes an absolute path inside the open workspace, convert it to relative.
        let normalized_rel = if raw_pb.is_absolute() {
            let root_norm = self
                .root
                .to_string_lossy()
                .replace('\\', "/")
                .trim_end_matches('/')
                .to_ascii_lowercase();
            let raw_norm = trimmed.replace('\\', "/");
            let raw_lc = raw_norm.to_ascii_lowercase();
            if raw_lc == root_norm {
                return Err("Path points to workspace root directory".to_string());
            } else if raw_lc.starts_with(&format!("{root_norm}/")) {
                raw_norm[root_norm.len() + 1..].to_string()
            } else {
                let canon_str = root.to_string_lossy().replace('\\', "/");
                let canon_clean = canon_str.strip_prefix("//?/").unwrap_or(&canon_str);
                let canon_lc = canon_clean.trim_end_matches('/').to_ascii_lowercase();
                if raw_lc.starts_with(&format!("{canon_lc}/")) {
                    raw_norm[canon_lc.len() + 1..].to_string()
                } else {
                    return Err("Path is outside the open workspace".to_string());
                }
            }
        } else {
            trimmed.to_string()
        };
        let rel = edits::sanitize_rel_path(&normalized_rel)?;
        let path = root.join(&rel);
        if let Ok(meta) = fs::symlink_metadata(&path) {
            if meta.file_type().is_symlink() {
                return Err("Symbolic links are not available to the agent".to_string());
            }
            let canonical = fs::canonicalize(&path).map_err(|e| format!("path error: {e}"))?;
            if !canonical.starts_with(&root) {
                return Err("Path is outside the open workspace".to_string());
            }
            return Ok((rel, canonical));
        }

        let mut ancestor = path.parent();
        while let Some(parent) = ancestor {
            if parent.exists() {
                let canonical = fs::canonicalize(parent).map_err(|e| format!("path error: {e}"))?;
                if !canonical.starts_with(&root) {
                    return Err("Path is outside the open workspace".to_string());
                }
                return Ok((rel, path));
            }
            ancestor = parent.parent();
        }
        Err("Could not resolve a workspace path".to_string())
    }

    fn search_agent_workspace(&self, query: &str, regex: bool) -> Result<String, String> {
        let root = fs::canonicalize(&self.root).map_err(|e| format!("workspace error: {e}"))?;
        let entries: Vec<FileEntry> = self
            .entries
            .iter()
            .filter(|entry| !entry.is_dir)
            .filter(|entry| {
                fs::canonicalize(&entry.path)
                    .map(|path| path.starts_with(&root) && path.is_file())
                    .unwrap_or(false)
            })
            .cloned()
            .collect();
        let hits = search_workspace(&entries, query, regex, 40)?;
        if hits.is_empty() {
            return Ok("No matching workspace files.".to_string());
        }
        Ok(hits
            .iter()
            .map(|hit| format!("{}:{}: {}", hit.rel_path, hit.line, hit.snippet))
            .collect::<Vec<_>>()
            .join("\n"))
    }

    fn poll_chat(&mut self) {
        let mut msgs = Vec::new();
        if let Some(ref rx) = self.active_stream_rx {
            while let Ok(msg) = rx.try_recv() {
                msgs.push(msg);
            }
        } else {
            return;
        }
        let mut done = false;
        let mut tool_call_to_execute = None;
        let mut tool_parse_error = None;
        let mut action_retry_reason = None;
        let mut continue_incomplete_write = false;
        for msg in msgs {
            match msg {
                BgChatMsg::Event(StreamEvent::Started {
                    id,
                    reused_tokens,
                    prefill_tokens,
                    ..
                }) => {
                    self.active_req_id = Some(id.clone());
                    if self.agent_cancelled {
                        let backend = HostBackend::new(
                            self.host_addr.clone(),
                            (!self.bearer_token.is_empty()).then(|| self.bearer_token.clone()),
                        );
                        let _ = backend.cancel(&id);
                    }
                    self.last_reused = reused_tokens;
                    self.last_prefill = prefill_tokens;
                }
                BgChatMsg::Event(StreamEvent::PrefillProgress {
                    done,
                    total,
                    tok_s,
                    eta_s,
                    ..
                }) => {
                    self.prefill_progress = Some((done, total, tok_s, eta_s));
                }
                BgChatMsg::Event(StreamEvent::Token(t)) => {
                    self.prefill_progress = None;
                    if self.stream_first_tok_at.is_none() {
                        self.stream_first_tok_at = Some(std::time::Instant::now());
                    }
                    self.stream_tok_count += 1;
                    if let Some(last) = self.chat_history.last_mut() {
                        last.content.push_str(&t);
                    }
                }
                BgChatMsg::Event(StreamEvent::Done {
                    finish_reason,
                    stats,
                }) => {
                    self.last_ttft_ms = stats.ttft_ms;
                    self.last_tok_s = stats.decode_tok_s;
                    self.hub.status.tok_s_last = stats.decode_tok_s;
                    if let Some(last) = self.chat_history.last_mut() {
                        last.stats = Some(stats);
                        last.finish_reason = Some(finish_reason);
                    }
                    self.agent_status = if self.pending_hunks.is_empty() {
                        AgentStatus::Done
                    } else {
                        AgentStatus::Waiting
                    };
                    done = true;
                }
                BgChatMsg::Event(StreamEvent::Error(e)) | BgChatMsg::Error(e) => {
                    self.output_log.push_str(&format!("[host error] {e}\n"));
                    if let Some(last) = self.chat_history.last_mut() {
                        last.content.push_str(&format!("\n[Error: {e}]"));
                    }
                    self.agent_status = AgentStatus::Paused;
                    done = true;
                }
                BgChatMsg::Finished => {
                    if self.agent_status != AgentStatus::Waiting {
                        self.agent_status = AgentStatus::Done;
                    }
                    done = true;
                }
            }
        }
        if done {
            // A cancellation can precede StreamEvent::Started. Drain and show the response,
            // but do not parse it or allow it to schedule any workspace action.
            if !self.stream_edits_collected && !self.agent_cancelled {
                let response_text = self
                    .chat_history
                    .last()
                    .map(|c| c.content.clone())
                    .unwrap_or_default();
                let finish_reason = self
                    .chat_history
                    .last()
                    .and_then(|c| c.finish_reason.clone());
                let mut continued_write_entry = None;
                let text = if let Some(previous) = self.incomplete_agent_write.take() {
                    let entry = self.incomplete_agent_write_entry.take();
                    continued_write_entry = entry;
                    let combined = merge_incomplete_write(&previous, &response_text);
                    if let Some(index) = entry {
                        if let Some(original) = self.chat_history.get_mut(index) {
                            original.content = combined.clone();
                        }
                        let clear_current = index + 1 < self.chat_history.len();
                        if clear_current {
                            if let Some(current) = self.chat_history.last_mut() {
                                current.content.clear();
                            }
                        }
                    }
                    combined
                } else {
                    response_text
                };
                let can_continue_write = self.agent_mode == AgentMode::Act
                    && self.full_access
                    && self.has_folder
                    && task_requests_workspace_change(&self.agent_task)
                    && finish_reason.as_deref() != Some("cancelled");
                // Keep the latest raw replies for diagnosing agent/tool-format problems.
                {
                    let dir = settings::ide_home().join("logs");
                    if fs::create_dir_all(&dir).is_ok() {
                        let path = dir.join("agent-replies.log");
                        if fs::metadata(&path).map(|m| m.len()).unwrap_or(0) > 4 * 1024 * 1024 {
                            let _ = fs::remove_file(&path);
                        }
                        if let Ok(mut f) = fs::OpenOptions::new().create(true).append(true).open(&path) {
                            use std::io::Write as _;
                            let _ = writeln!(
                                f,
                                "===== reply (finish={}) task={:?}\n{text}\n",
                                finish_reason.as_deref().unwrap_or("?"),
                                truncate_chars(&self.agent_task, 120)
                            );
                        }
                    }
                }
                let writes_requested = self.agent_mode == AgentMode::Act
                    && self.has_folder
                    && task_requests_workspace_change(&self.agent_task);
                match parse_tool_calls(&text) {
                    Ok(calls) if !calls.is_empty() => {
                        let mut calls = std::collections::VecDeque::from(calls);
                        // Edit blocks next to file blocks are applied first.
                        self.collect_pending_edits(&text);
                        tool_call_to_execute = calls.pop_front();
                        self.agent_call_queue = calls;
                    }
                    Ok(_) => {
                        self.collect_pending_edits(&text);
                        if writes_requested && self.pending_hunks.is_empty() && !self.agent_workspace_changed {
                            let mut files = std::collections::VecDeque::from(
                                fenced_files_from_reply(&self.agent_task, &text),
                            );
                            if !files.is_empty() {
                                self.output_log.push_str(&format!(
                                    "[agent] reply used markdown code blocks; writing {} file(s)\n",
                                    files.len()
                                ));
                                tool_call_to_execute = files.pop_front();
                                self.agent_call_queue = files;
                            }
                        }
                    }
                    Err(error)
                        if error.starts_with("Incomplete") && can_continue_write =>
                    {
                        if self.incomplete_agent_write_attempts < MAX_AGENT_WRITE_CONTINUATIONS {
                            self.incomplete_agent_write = Some(text.clone());
                            self.incomplete_agent_write_entry = continued_write_entry.or_else(|| {
                                self.chat_history.len().checked_sub(1)
                            });
                            continue_incomplete_write = true;
                        } else {
                            let detail = format!(
                                "file output remained incomplete after {MAX_AGENT_WRITE_CONTINUATIONS} continuations"
                            );
                            self.output_log
                                .push_str(&format!("[agent file generation] {detail}\n"));
                            if let Some(last) = self.chat_history.last_mut() {
                                last.content
                                    .push_str(&format!("\n\n[File not created: {detail}.]"));
                            }
                            self.agent_action_retry_used = true;
                            self.agent_status = AgentStatus::Paused;
                            tool_parse_error = Some(detail);
                        }
                    }
                    Err(error) => {
                        self.output_log
                            .push_str(&format!("[agent tool call] {error}\n"));
                        self.agent_status = AgentStatus::Paused;
                        tool_parse_error = Some(error);
                    }
                }
                let change_requested = self.agent_mode == AgentMode::Act
                    && self.full_access
                    && self.has_folder
                    && task_requests_workspace_change(&self.agent_task)
                    && self.pending_hunks.is_empty()
                    && !self.agent_workspace_changed
                    && tool_call_to_execute.is_none()
                    && !continue_incomplete_write
                    && finish_reason.as_deref() != Some("cancelled");
                if change_requested {
                    if !self.agent_action_retry_used {
                        action_retry_reason = Some(
                            tool_parse_error
                                .take()
                                .unwrap_or_else(|| "no file or folder was created".to_string()),
                        );
                    } else {
                        let detail = tool_parse_error
                            .take()
                            .unwrap_or_else(|| "the model did not return a workspace action".to_string());
                        if let Some(last) = self.chat_history.last_mut() {
                            last.content.push_str(&format!(
                                "\n\n[Workspace action not completed: {detail}. No file or folder was created.]"
                            ));
                        }
                        self.agent_status = AgentStatus::Paused;
                        self.status_msg =
                            format!("Workspace action failed: {}", truncate_chars(&detail, 96));
                    }
                }
                self.stream_edits_collected = true;
            }
            let finish_reason = self
                .chat_history
                .last()
                .and_then(|c| c.finish_reason.clone());
            self.active_stream_rx = None;
            self.active_req_id = None;
            self.prefill_progress = None;
            self.stream_started_at = None;
            self.stream_first_tok_at = None;
            self.stream_tok_count = 0;
            self.status_msg = match finish_reason.as_deref() {
                Some("cancelled") => "Cancelled".to_string(),
                _ if !self.pending_hunks.is_empty() => {
                    format!("{} edit(s) ready to review", self.pending_hunks.len())
                }
                _ if self.agent_workspace_changed => "Workspace changes applied".to_string(),
                _ if self.agent_action_retry_used
                    && self.agent_mode == AgentMode::Act
                    && self.full_access
                    && task_requests_workspace_change(&self.agent_task)
                    && self.agent_status == AgentStatus::Paused =>
                {
                    "Workspace action not completed".to_string()
                }
                _ => "Ready".to_string(),
            };
            if let Some(error) = tool_parse_error {
                self.status_msg = format!("Invalid agent tool call: {error}");
            }
            self.hub.refresh_status();
            if std::mem::take(&mut self.agent_cancelled) || finish_reason.as_deref() == Some("cancelled") {
                self.agent_call_queue.clear();
                continue_incomplete_write = false;
                action_retry_reason = None;
                tool_call_to_execute = None;
                self.incomplete_agent_write = None;
                self.agent_status = AgentStatus::Paused;
            }
            if continue_incomplete_write {
                self.continue_incomplete_agent_write();
            } else if let Some(reason) = action_retry_reason {
                self.retry_workspace_action(&reason);
            } else if let Some(call) = tool_call_to_execute {
                self.execute_agent_tool(call);
            }
        }
    }

    fn collect_pending_edits(&mut self, text: &str) {
        let parsed = edits::parse_edit_hunks(text, Some(&self.root));
        if parsed.is_empty() {
            return;
        }
        if self.full_access && self.agent_mode == AgentMode::Act {
            let mut applied = 0usize;
            let mut failed = Vec::new();
            for hunk in parsed {
                match self.apply_hunk_to_workspace(&hunk) {
                    Ok(_) => {
                        applied += 1;
                        self.note_changed_file(&hunk.file_rel);
                    }
                    Err(error) => {
                        self.output_log
                            .push_str(&format!("[edit] {}: {error}\n", hunk.file_rel));
                        failed.push(hunk);
                    }
                }
            }
            if applied > 0 {
                self.agent_workspace_changed = true;
                self.status_msg = format!("Applied {applied} workspace edit(s)");
            }
            if !failed.is_empty() {
                let first_id = self.pending_hunks.iter().map(|h| h.id).max().unwrap_or(0) + 1;
                for (id, mut hunk) in (first_id..).zip(failed) {
                    hunk.id = id;
                    self.pending_hunks.push(hunk);
                }
                self.agent_status = AgentStatus::Waiting;
                self.status_msg = format!(
                    "{} edit(s) need review after an apply failure",
                    self.pending_hunks.len()
                );
            }
            return;
        }
        let mut next_id = self.pending_hunks.iter().map(|h| h.id).max().unwrap_or(0) + 1;
        let mut added = 0usize;
        for mut h in parsed {
            let dup = self.pending_hunks.iter().any(|p| {
                p.file_rel == h.file_rel
                    && p.start_line == h.start_line
                    && p.removed_lines == h.removed_lines
                    && p.added_lines == h.added_lines
            });
            if dup {
                continue;
            }
            h.id = next_id;
            next_id += 1;
            self.pending_hunks.push(h);
            added += 1;
        }
        if added > 0 {
            self.agent_status = AgentStatus::Waiting;
            self.status_msg = format!("{added} edit(s) ready to review");
        }
    }

    fn apply_hunk_to_workspace(&mut self, hunk: &PendingHunk) -> Result<String, String> {
        let (rel, path) = self.resolve_agent_path(&hunk.file_rel)?;
        if let Some(idx) = self
            .tabs
            .iter()
            .position(|t| t.rel_path == rel || t.path == path)
        {
            self.tabs[idx].sync_from_shadow();
            let current = self.tabs[idx].buffer.text().to_string();
            let updated = edits::apply_hunk_text(&current, hunk)?;
            save_utf8_file(&path, &updated)?;
            self.tabs[idx].replace_text(&updated);
            self.refresh_workspace();
            return Ok(format!("Applied edit to {rel}"));
        }
        let current = if path.exists() {
            open_utf8_file(&path)?
        } else {
            String::new()
        };
        let updated = edits::apply_hunk_text(&current, hunk)?;
        save_utf8_file(&path, &updated)?;
        self.open_file(path);
        self.refresh_workspace();
        Ok(format!("Applied edit to {rel}"))
    }

    /// Accept or reject a pending hunk. Accept mutates the open tab buffer and writes disk.
    fn apply_hunk_action(&mut self, id: usize, accept: bool) -> bool {
        let Some(hunk) = self
            .pending_hunks
            .iter()
            .find(|h| h.id == id)
            .cloned()
        else {
            return false;
        };
        if !accept {
            resolve_hunk(&mut self.pending_hunks, id);
            self.status_msg = format!("Rejected edit to {}", hunk.file_rel);
            if self.pending_hunks.is_empty() {
                self.agent_status = AgentStatus::Paused;
            }
            return true;
        }
        match self.apply_hunk_to_workspace(&hunk) {
            Ok(msg) => {
                resolve_hunk(&mut self.pending_hunks, id);
                self.agent_workspace_changed = true;
                self.status_msg = msg;
                if self.pending_hunks.is_empty() {
                    self.agent_status = AgentStatus::Done;
                }
                true
            }
            Err(e) => {
                self.status_msg = format!("Apply failed: {e}");
                self.output_log.push_str(&format!("[edit] {}: {e}\n", hunk.file_rel));
                false
            }
        }
    }

    fn accept_all_hunks(&mut self) {
        let hunks = std::mem::take(&mut self.pending_hunks);
        let total = hunks.len();
        let mut applied = 0usize;
        let mut failed = Vec::new();
        for h in hunks {
            match self.apply_hunk_to_workspace(&h) {
                Ok(_) => applied += 1,
                Err(e) => {
                    self.output_log
                        .push_str(&format!("[edit] {}: {e}\n", h.file_rel));
                    failed.push(h);
                }
            }
        }
        self.pending_hunks = failed;
        if self.pending_hunks.is_empty() {
            self.agent_workspace_changed |= applied > 0;
            self.agent_status = AgentStatus::Done;
            self.status_msg = if total <= 1 {
                "Accepted hunk".to_string()
            } else {
                format!("Accepted all {applied} hunks")
            };
        } else {
            self.agent_status = AgentStatus::Waiting;
            self.status_msg = format!(
                "Applied {applied}/{total} hunks, {} failed",
                self.pending_hunks.len()
            );
        }
    }

    fn reject_all_hunks(&mut self) {
        let total = self.pending_hunks.len();
        self.pending_hunks.clear();
        self.agent_status = AgentStatus::Paused;
        self.status_msg = if total <= 1 {
            "Rejected hunk".to_string()
        } else {
            format!("Rejected all {total} hunks")
        };
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        let term_focused = self.terminals.focused;
        if !term_focused && ctx.input(|i| i.key_pressed(Key::Escape)) {
            if self.hub.show_backend_popover {
                self.hub.show_backend_popover = false;
            } else if self.ui.show_quick_open {
                self.ui.show_quick_open = false;
            } else if self.ui.viewing_hf_repo {
                self.ui.viewing_hf_repo = false;
            } else if self.ui.drawer_open {
                self.ui.drawer_open = false;
            }
        }
        let (ctrl, shift) =
            ctx.input(|i| (i.modifiers.ctrl || i.modifiers.command, i.modifiers.shift));
        if !ctrl {
            return;
        }
        if term_focused {
            let allowed = ctx.input(|i| {
                i.events.iter().any(|e| {
                    matches!(e, egui::Event::Key { key, pressed: true, modifiers, .. }
                        if terminal::is_ide_shortcut(*key, *modifiers) && !(modifiers.shift && matches!(key, Key::C | Key::V)))
                })
            });
            if !allowed {
                return;
            }
        }
        if ctx.input(|i| i.key_pressed(Key::Equals) || i.key_pressed(Key::Plus)) {
            self.code_font_size = (self.code_font_size + 1.0).min(22.0);
        } else if ctx.input(|i| i.key_pressed(Key::Minus)) {
            self.code_font_size = (self.code_font_size - 1.0).max(10.0);
        } else if ctx.input(|i| i.key_pressed(Key::Num0)) {
            self.code_font_size = 12.0;
        } else if !shift && ctx.input(|i| i.key_pressed(Key::K)) {
            antigravity_ui::start_new_chat_pub(self);
        } else if !shift && ctx.input(|i| i.key_pressed(Key::P)) {
            self.ui.show_quick_open = !self.ui.show_quick_open;
        } else if shift && ctx.input(|i| i.key_pressed(Key::S)) {
            self.save_all();
        } else if !shift && ctx.input(|i| i.key_pressed(Key::S)) {
            self.save_active();
        } else if !shift && ctx.input(|i| i.key_pressed(Key::B)) {
            self.ui.sidebar_open = !self.ui.sidebar_open;
        } else if !shift && ctx.input(|i| i.key_pressed(Key::J) || i.key_pressed(Key::Backtick)) {
            self.ui.drawer_open = true;
            self.ui.drawer_tab = antigravity_ui::DrawerTab::Console;
        } else if !shift && ctx.input(|i| i.key_pressed(Key::O)) {
            if let Some(dir) = win32_snap::pick_folder("Open Workspace Folder") {
                self.open_project_folder(dir);
            }
        } else if !shift && ctx.input(|i| i.key_pressed(Key::Comma)) {
            if self.ui.mode == antigravity_ui::AppMode::Settings {
                self.ui.mode = self.ui.prev_mode;
            } else {
                self.ui.prev_mode = self.ui.mode;
                self.ui.mode = antigravity_ui::AppMode::Settings;
            }
            self.ui.viewing_hf_repo = false;
        } else if !shift && ctx.input(|i| i.key_pressed(Key::Num1)) {
            self.ui.mode = antigravity_ui::AppMode::Chat;
            self.ui.viewing_hf_repo = false;
        } else if !shift && ctx.input(|i| i.key_pressed(Key::Num2)) {
            self.ui.mode = antigravity_ui::AppMode::Image;
            self.ui.viewing_hf_repo = false;
        } else if !shift && ctx.input(|i| i.key_pressed(Key::Num3)) {
            self.ui.mode = antigravity_ui::AppMode::Video;
            self.ui.viewing_hf_repo = false;
        } else if !shift && ctx.input(|i| i.key_pressed(Key::Num4)) {
            self.ui.mode = antigravity_ui::AppMode::Model3d;
            self.ui.viewing_hf_repo = false;
        } else if !shift && ctx.input(|i| i.key_pressed(Key::Num5)) {
            self.ui.mode = antigravity_ui::AppMode::Models;
            self.ui.viewing_hf_repo = false;
        }
    }

    fn context_used_tokens(&self) -> usize {
        self.context_items.iter().map(|c| c.tokens).sum()
    }
}

impl eframe::App for AppState {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_chat();
        self.poll_command();
        self.hub.poll();
        self.first_frame(ctx);
        self.sync_window_icon(ctx);
        self.save_hub_sampling_if_dirty();
        self.handle_shortcuts(ctx);
        self.tick_auto_save(ctx);
        if !self.terminals.sessions.is_empty() {
            self.terminals.poll();
        }

        let show_gauges = (self.ui.sidebar_open && self.ui.sys_mon_open)
            || (self.ui.mode == antigravity_ui::AppMode::Settings
                && self.ui.settings_tab == antigravity_ui::SettingsTab::ModelUsage);
        self.sys_stats_gate.set_active(show_gauges);
        // Tight 120 FPS (8ms) pacing during active streaming/console/animations, calm idle otherwise.
        if self.prefill_progress.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(16));
        } else if self.active_stream_rx.is_some() || self.active_cmd_rx.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(8));
        } else if self.hub.is_active() {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        } else if show_gauges {
            ctx.request_repaint_after(std::time::Duration::from_millis(1000));
        } else {
            ctx.request_repaint_after(std::time::Duration::from_secs(2));
        }

        antigravity_ui::render(self, ctx);
    }
}

fn main() -> eframe::Result<()> {
    let root = std::env::args()
        .skip(1)
        .find(|a| !a.starts_with("--"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"D:\WinInfer\editor"));
    let host_addr =
        std::env::var("WININFER_HOST_ADDR").unwrap_or_else(|_| "127.0.0.1:8787".to_string());
    let token = std::env::var("WININFER_HOST_TOKEN").unwrap_or_else(|_| {
        fs::read_to_string(r"D:\WinInfer\editor\.host-token")
            .map(|s| s.trim().to_string())
            .unwrap_or_default()
    });

    let mut native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 740.0])
            .with_min_inner_size([860.0, 560.0])
            .with_decorations(false)
            .with_transparent(false)
            .with_icon(Arc::new(icons::app_icon_data()))
            .with_title("WinInfer"),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };
    native_options.wgpu_options.present_mode =
        if std::env::var("WININFER_VSYNC").as_deref() == Ok("1") {
            eframe::wgpu::PresentMode::AutoVsync
        } else {
            eframe::wgpu::PresentMode::AutoNoVsync
        };
    let backends = match std::env::var("WININFER_GPU_BACKEND")
        .unwrap_or_default()
        .to_ascii_lowercase()
        .as_str()
    {
        "vulkan" => eframe::wgpu::Backends::VULKAN,
        "dx12" => eframe::wgpu::Backends::DX12,
        "gl" => eframe::wgpu::Backends::GL,
        "all" => eframe::wgpu::Backends::all(),
        _ => eframe::wgpu::Backends::DX12 | eframe::wgpu::Backends::GL,
    };
    native_options.wgpu_options.wgpu_setup =
        eframe::egui_wgpu::WgpuSetup::CreateNew(eframe::egui_wgpu::WgpuSetupCreateNew {
            instance_descriptor: eframe::wgpu::InstanceDescriptor {
                backends,
                ..Default::default()
            },
            power_preference: eframe::wgpu::PowerPreference::LowPower,
            native_adapter_selector: Some(Arc::new(|adapters, _surface| {
                let pick = adapters
                    .iter()
                    .find(|a| {
                        let info = a.get_info();
                        info.vendor != 0x10de
                            && info.device_type == eframe::wgpu::DeviceType::IntegratedGpu
                    })
                    .or_else(|| adapters.iter().find(|a| a.get_info().vendor != 0x10de))
                    .or_else(|| adapters.first());
                match pick {
                    Some(adapter) => Ok(adapter.clone()),
                    None => Err("no compatible wgpu adapter found".to_string()),
                }
            })),
            ..Default::default()
        });

    eframe::run_native(
        "WinInfer",
        native_options,
        Box::new(move |cc| {
            theme::install_fonts(&cc.egui_ctx);
            theme::apply_theme(&cc.egui_ctx);
            let app = AppState::new(root, host_addr, token);
            theme::apply_theme_preset(&cc.egui_ctx, app.theme_preset);
            Ok(Box::new(app))
        }),
    )
}

/// True when the host scanner marked a local model as unable to run on WinInfer.
fn x_unsupported(m: &models_ui::LocalModel) -> bool {
    m.compat == "unsupported"
}

#[cfg(test)]
mod terminal_tests {
    use super::shell_command;

    #[test]
    fn incomplete_file_output_continues_without_repeating_the_prefix() {
        let partial = "<write_file path=\"index.html\">\n<html><body><h1>Hello";
        let continuation = "</h1></body></html>\n</write_file>";
        let merged = super::merge_incomplete_write(partial, continuation);

        assert_eq!(
            super::parse_tool_call(&merged).unwrap(),
            Some(crate::agent::AgentToolCall::CreateFile {
                path: "index.html".to_string(),
                content: "<html><body><h1>Hello</h1></body></html>\n".to_string(),
            })
        );
    }

    #[test]
    fn complete_file_retry_replaces_a_truncated_prefix() {
        let partial = "<write_file path=\"index.html\">\n<htm";
        let complete =
            "<write_file path=\"index.html\">\n<html></html>\n</write_file>";
        assert_eq!(
            super::merge_incomplete_write(partial, complete),
            complete
        );
    }

    #[test]
    fn workspace_action_intent_ignores_explanatory_questions() {
        assert!(super::task_requests_workspace_change(
            "Build a complete voxel scene with Three.js"
        ));
        assert!(super::task_requests_workspace_change(
            "Create a pagoda garden as a single HTML file"
        ));
        assert!(super::task_requests_workspace_change(
            "Please make a new folder and write the code"
        ));
        assert!(!super::task_requests_workspace_change(
            "How do I create a folder in the IDE?"
        ));
    }

    #[test]
    fn shell_executes_a_simple_command() {
        #[cfg(windows)]
        let mut command = shell_command("Write-Output 'terminal-ok'");
        #[cfg(not(windows))]
        let mut command = shell_command("printf terminal-ok");

        let output = command.output().expect("shell should start");
        assert!(
            output.status.success(),
            "shell failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&output.stdout).trim(),
            "terminal-ok"
        );
    }

    #[test]
    fn output_reader_continues_after_invalid_utf8() {
        let (tx, rx) = std::sync::mpsc::channel();
        super::forward_child_output(&[b'a', 0xff, b'\n', b'o', b'k', b'\n'][..], &tx);

        assert!(matches!(
            rx.recv().expect("first output line"),
            super::BgCmdMsg::Line(line) if line.starts_with("a") && line.ends_with('\n')
        ));
        assert!(matches!(
            rx.recv().expect("second output line"),
            super::BgCmdMsg::Line(line) if line == "ok\n"
        ));
    }
}
