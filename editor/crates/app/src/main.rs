#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
//! WinInfer — Antigravity-style multi-modal AI app (eframe/egui on wgpu LowPower adapter).
//! Pure Rust frontend preserving the existing local inference host and workspace agent backend.

mod agent;
mod antigravity_ui;
mod chat_store;
mod chat_view;
mod checks;
mod edits;
#[cfg(test)]
mod e2e_tests;
mod icons;
mod models_ui;
mod settings;
mod skills;
mod sys_stats;
mod terminal;
mod theme;
mod warm;
mod win32_snap;

#[cfg(test)]
use agent::parse_tool_call;
use agent::{
    fenced_files_from_reply, parse_tool_calls, resolve_hunk, AgentStatus, AgentToolCall,
    PendingHunk, PermissionRequest,
};
use context::{pack_context, FileSnippet, PackInput};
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
    /// What the model was actually sent for a user turn (content plus attached context). History
    /// reuses it so earlier turns stay byte-identical and the engine can keep its cache.
    sent: Option<String>,
}

impl ChatEntry {
    fn new(role: &str, content: impl Into<String>) -> Self {
        Self { role: role.to_string(), content: content.into(), stats: None, finish_reason: None, sent: None }
    }
}

/// File listing shown in the system prompt, taken when a chat starts.
#[derive(Debug, Clone, Default)]
struct Listing {
    root: PathBuf,
    top: Vec<String>,
    map: Vec<String>,
}

/// Repeated actions the model may be told about before the task is stopped.
const MAX_REPEATED_ACTIONS: u32 = 2;

/// Times per task the model is sent back to repair a file it wrote that does not parse.
const MAX_SYNTAX_FIXES: u32 = 3;

/// Keeps the start and the end of a long tool result; errors are usually at the end.
fn shorten_middle(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut head = max_bytes / 3;
    while !s.is_char_boundary(head) {
        head -= 1;
    }
    let mut tail = s.len() - (max_bytes - head);
    while !s.is_char_boundary(tail) {
        tail += 1;
    }
    format!("{}\n[... {} bytes omitted ...]\n{}", &s[..head], tail - head, &s[tail..])
}

/// One page of a file starting at 1-based `start_line`, at most `max_bytes` long, with a note
/// saying how to get the rest.
fn file_page(rel: &str, content: &str, start_line: usize, max_bytes: usize) -> String {
    let total = content.lines().count();
    let first = start_line.clamp(1, total.max(1));
    let mut body = String::new();
    let mut last = first - 1;
    for (i, line) in content.split_inclusive('\n').enumerate().skip(first - 1) {
        if !body.is_empty() && body.len() + line.len() > max_bytes {
            break;
        }
        body.push_str(line);
        last = i + 1;
    }
    let body = truncate_utf8_bytes(&body, max_bytes);
    if first == 1 && last >= total {
        return format!("File: {rel}\n{body}");
    }
    let more = if last < total {
        format!("\n[More below: call read_file with start_line={}, or search_workspace to find a symbol.]", last + 1)
    } else {
        String::new()
    };
    format!("File: {rel} (lines {first}-{last} of {total})\n{body}{more}")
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

const REPO_MAP_FILES: usize = 24;

/// Tokens the prompt may use, leaving room for the reply. The reply reserve is capped at a quarter
/// of the window so a large "max reply" setting cannot squeeze the prompt down to nothing.
fn prompt_budget(context_budget: usize, max_reply_tokens: u32, max_seq: u32) -> usize {
    let want = if max_reply_tokens == 0 { 8192 } else { max_reply_tokens };
    let reserve = want.min(max_seq / 4);
    context_budget.min(max_seq.saturating_sub(reserve) as usize).max(256)
}

/// Whether a request asks for files to be written or changed (as opposed to a question). Decides
/// whether the agent is pushed to write files, retried when it only talked, and allowed to turn
/// markdown code blocks into files.
fn task_requests_workspace_change(task: &str) -> bool {
    let task = task.trim().to_ascii_lowercase();
    let words: Vec<&str> = task
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '+' || c == '#'))
        .filter(|w| !w.is_empty())
        .collect();
    let has = |list: &[&str]| words.iter().any(|w| list.contains(w));
    const POLITE: [&str; 8] = ["can you ", "could you ", "would you ", "will you ", "please ", "pls ", "plz ", "kindly "];
    const QUESTION_STARTS: [&str; 18] = [
        "how ", "why ", "explain ", "what ", "what's ", "whats ", "where ", "when ", "who ", "which ",
        "is ", "are ", "does ", "tell me ", "describe ", "difference ", "should ", "can i ",
    ];
    let polite = POLITE.iter().any(|p| task.starts_with(p));
    let question = QUESTION_STARTS.iter().any(|p| task.starts_with(p)) || task.trim_end().ends_with('?');
    if question && !polite {
        return false;
    }
    // Imperatives (English plus common Hinglish ones).
    const VERBS: [&str; 43] = [
        "create", "make", "build", "write", "generate", "implement", "edit", "modify", "change",
        "fix", "update", "add", "remove", "delete", "rename", "scaffold", "develop", "design",
        "program", "refactor", "convert", "port", "rewrite", "redesign", "improve", "optimize",
        "optimise", "replace", "move", "insert", "append", "extend", "bootstrap", "initialize",
        "init", "setup", "debug", "translate", "banao", "bana", "banado", "likho", "likhdo",
    ];
    if has(&VERBS) || task.contains("set up") {
        return true;
    }
    // "snake game in python", "python code for a calculator": a thing to build plus a technology.
    const THINGS: [&str; 25] = [
        "app", "application", "game", "website", "site", "webpage", "page", "script", "program",
        "function", "class", "component", "api", "server", "bot", "calculator", "todo", "dashboard",
        "cli", "tool", "project", "module", "library", "landing", "code",
    ];
    const TECH: [&str; 30] = [
        "python", "py", "javascript", "js", "typescript", "ts", "html", "css", "react", "vue",
        "node", "rust", "go", "golang", "java", "kotlin", "c", "c++", "cpp", "c#", "csharp", "php",
        "ruby", "swift", "dart", "flutter", "pygame", "tkinter", "flask", "django",
    ];
    has(&THINGS) && has(&TECH)
}

/// `(prompt tokens, context window)` from the engine's "Prompt length N tokens exceeds
/// max_seq_len M" error.
fn parse_context_overflow(error: &str) -> Option<(u64, u64)> {
    let number_after = |key: &str| -> Option<u64> {
        let rest = &error[error.find(key)? + key.len()..];
        let digits: String = rest.trim_start().chars().take_while(char::is_ascii_digit).collect();
        digits.parse().ok()
    };
    if !error.contains("exceeds") {
        return None;
    }
    Some((number_after("Prompt length")?, number_after("max_seq_len")?))
}

/// A host or connection error in words a user can act on.
fn friendly_host_error(error: &str) -> String {
    let e = error.trim();
    if let Some((need, window)) = parse_context_overflow(e) {
        return format!(
            "The conversation ({need} tokens) does not fit the model's {window}-token context window. Start a new chat or load the model with a larger context window in Settings."
        );
    }
    if e.starts_with("connect error") {
        return "Cannot reach the local model host. Load the model again from the model picker.".to_string();
    }
    if e.contains("engine is stopped") {
        return "No model is loaded. Pick a model below and press Load.".to_string();
    }
    if e.contains("busy") {
        return "The model is still busy with another request. Try again in a moment.".to_string();
    }
    e.to_string()
}

/// "yes", "go ahead", "do it": a reply that approves what the agent proposed, so it belongs to
/// the task before it.
fn is_confirmation(text: &str) -> bool {
    let t: String = text
        .trim()
        .to_ascii_lowercase()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == ' ')
        .collect();
    matches!(
        t.trim(),
        "y" | "yes" | "yeah" | "yep" | "yup" | "ok" | "okay" | "sure" | "go" | "go ahead" | "do it"
            | "proceed" | "continue" | "yes please" | "please do" | "sounds good" | "lgtm"
            | "haan" | "han" | "ha" | "theek hai" | "thik hai" | "karo" | "kar do" | "yes do it"
            | "go on" | "carry on" | "ok do it" | "okay do it"
    )
}

/// `\\?\C:\dir` (what `canonicalize` returns on Windows) as the ordinary `C:\dir`, so paths built
/// from it compare equal to paths from the file tree and read well in the UI.
fn strip_verbatim(path: PathBuf) -> PathBuf {
    let text = path.to_string_lossy();
    if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
        return PathBuf::from(format!(r"\\{rest}"));
    }
    match text.strip_prefix(r"\\?\") {
        Some(rest) if rest.as_bytes().get(1) == Some(&b':') => PathBuf::from(rest),
        _ => path,
    }
}

/// An absolute, ordinary form of a folder the user picked or passed on the command line.
fn normalize_dir(dir: &Path) -> PathBuf {
    fs::canonicalize(dir).map(strip_verbatim).unwrap_or_else(|_| dir.to_path_buf())
}

/// Copies of agent-overwritten files that are kept.
const MAX_BACKUPS: usize = 200;

/// Copies `full` to `<IDE data folder>/backups/<time>/<rel>` before the agent replaces it, and
/// drops the oldest copies beyond [`MAX_BACKUPS`].
fn back_up_file(full: &Path, rel: &str) -> std::io::Result<PathBuf> {
    let root = settings::ide_home().join("backups");
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let copy = root.join(format!("{stamp:024}")).join(rel);
    if let Some(dir) = copy.parent() {
        fs::create_dir_all(dir)?;
    }
    fs::copy(full, &copy)?;
    let mut all: Vec<PathBuf> = fs::read_dir(&root)?.flatten().map(|e| e.path()).collect();
    all.sort();
    for old in all.iter().take(all.len().saturating_sub(MAX_BACKUPS)) {
        let _ = fs::remove_dir_all(old);
    }
    Ok(copy)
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
    output_log: String,
    agent_mode: AgentMode,
    agent_status: AgentStatus,
    agent_task: String,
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
    repeated_actions: u32,
    agent_syntax_fixes: u32,
    listing: Listing,
    incomplete_agent_write: Option<String>,
    incomplete_agent_write_entry: Option<usize>,
    incomplete_agent_write_attempts: usize,
    auto_run_tests: bool,
    full_access: bool,
    agent_command_capture: Option<String>,
    selected_model: String,
    /// Engine prompt tokens per estimated token (>= 1), learned from the host's counts.
    token_scale: f64,
    /// Estimated tokens of the prompt that is streaming now.
    last_prompt_estimate: usize,
    /// Whether the request that is streaming now was an IDE follow-up (tool result, retry).
    last_send_continuing: bool,
    /// A prompt that overflowed the context window is re-sent once, packed smaller.
    overflow_retry_used: bool,
    /// The model used up its reply reasoning: the rest of this task runs without thinking.
    agent_no_think: bool,
    /// Oldest history messages sent shortened / left out in this chat. Kept from one request to
    /// the next so the start of the prompt stays the same and the engine can reuse its cache.
    pack_compacted: usize,
    pack_dropped: usize,
    /// Identifies the chat those two belong to (its first message), so a different chat starts over.
    pack_chat_sig: u64,
    /// Conversations changed since they were last written to disk.
    chats_dirty: bool,

    context_budget: usize,
    max_reply_tokens: u32, // 0 = Unlimited (up to context window)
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
    warmer: warm::Warmer,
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
        // A plain launch (no folder argument) starts with no folder, like --empty; so does a
        // folder argument that does not exist.
        let empty_mode = cli_args.iter().any(|a| a == "--empty")
            || cli_args.iter().skip(1).all(|a| a.starts_with("--"))
            || !root.is_dir();
        let root = if empty_mode { root } else { normalize_dir(&root) };
        let (git_map, entries) = if empty_mode {
            (HashMap::new(), Vec::new())
        } else {
            let gm = git_status(&root);
            let es = scan_workspace(&root, &gm).unwrap_or_default();
            (gm, es)
        };

        let initial_task = String::new();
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
        ui_state.saved_chats = chat_store::load();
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
            output_log: open_log,

            agent_mode: AgentMode::Act,
            agent_status: AgentStatus::Done,
            agent_task: initial_task,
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
            repeated_actions: 0,
            agent_syntax_fixes: 0,
            listing: Listing::default(),
            incomplete_agent_write: None,
            incomplete_agent_write_entry: None,
            incomplete_agent_write_attempts: 0,
            auto_run_tests: false,
            full_access: true,
            agent_command_capture: None,
            selected_model: "qwen4-35b-a3b-q4km".to_string(),
            token_scale: 1.0,
            last_prompt_estimate: 0,
            last_send_continuing: false,
            overflow_retry_used: false,
            agent_no_think: false,
            pack_compacted: 0,
            pack_dropped: 0,
            pack_chat_sig: 0,
            chats_dirty: false,

            context_budget: 32_000,
            max_reply_tokens: 0,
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
            warmer: warm::Warmer::default(),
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
        settings::ide_home().join(".recent-projects")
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
        let dir = normalize_dir(&dir);
        if !dir.is_dir() {
            self.status_msg = format!("Folder not found: {}", dir.display());
            return;
        }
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
        // The conversation belongs to the old folder; keep it in the Chats list.
        self.archive_current_chat();
        self.persist_chats();
        self.root = dir;
        self.has_folder = true;
        self.tabs.clear();
        self.active_tab = None;
        self.collapsed_dirs.clear();
        self.git_diff_preview.clear();
        self.chat_history.clear();
        self.pending_hunks.clear();
        self.permission = None;
        self.pending_agent_tool = None;
        self.agent_tool_calls = 0;
        self.agent_continuing = false;
        self.agent_action_retry_used = false;
        self.agent_workspace_changed = false;
        self.agent_call_queue.clear();
        self.agent_batch_results.clear();
        self.agent_changed_files.clear();
        self.agent_cancelled = false;
        self.agent_no_think = false;
        self.repeated_actions = 0;
        self.agent_syntax_fixes = 0;
        self.handled_agent_mutations.clear();
        self.incomplete_agent_write = None;
        self.incomplete_agent_write_entry = None;
        self.incomplete_agent_write_attempts = 0;
        self.denied_perm = None;
        self.perm_decision_note = None;
        self.terminal_lines.clear();
        // The new folder has its own listing, steering files and skills.
        self.listing = Listing::default();
        self.steering_cache = (u64::MAX, String::new());
        self.warmer = warm::Warmer::default();
        self.turns_cache_sig = None;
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
        self.skills = skills::load_skills(&self.root, true);
        self.status_msg = format!("Opened project: {}", self.root.display());
    }

    /// Moves the open conversation to the top of the Chats list.
    pub(crate) fn archive_current_chat(&mut self) {
        if self.chat_history.is_empty() {
            return;
        }
        let title = antigravity_ui::chat_title(&self.chat_history);
        self.ui.saved_chats.insert(
            0,
            antigravity_ui::SavedChat {
                title,
                messages: std::mem::take(&mut self.chat_history),
                changed_files: std::mem::take(&mut self.agent_changed_files),
            },
        );
        self.ui.saved_chats.truncate(chat_store::MAX_CHATS);
        self.chats_dirty = true;
    }

    /// Writes the open conversation and the Chats list to disk.
    pub(crate) fn persist_chats(&mut self) {
        self.chats_dirty = false;
        let current = (!self.chat_history.is_empty()).then(|| antigravity_ui::SavedChat {
            title: antigravity_ui::chat_title(&self.chat_history),
            messages: self.chat_history.clone(),
            changed_files: self.agent_changed_files.clone(),
        });
        if let Err(e) = chat_store::save(current.as_ref(), &self.ui.saved_chats) {
            self.output_log.push_str(&format!("[chats] could not save conversations: {e}\n"));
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
            self.ui.sidebar_tab = if st == "hf" {
                antigravity_ui::SidebarTab::HuggingFace
            } else {
                antigravity_ui::SidebarTab::Chats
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
                    self.root = normalize_dir(&def);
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
                let tab = EditorTab::from_file(&self.root, path, content);
                let rel = tab.rel_path.clone();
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

    pub(crate) fn reveal_active_in_explorer(&mut self) {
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

    pub(crate) fn format_active_file(&mut self) {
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

    pub(crate) fn reload_active_file(&mut self) {
        if let Some(idx) = self.active_tab {
            let path = self.tabs[idx].path.clone();
            if let Ok(content) = open_utf8_file(&path) {
                let tab = &mut self.tabs[idx];
                tab.buffer = TextBuffer::new(&content);
                // The buffer stores LF line endings; the editor text must match it exactly.
                tab.text_shadow = tab.buffer.text().to_string();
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

    /// Runs a typed command with captured output (the agent's runner; the UI uses the terminal).
    #[cfg(test)]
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
                    Ok(msg) => {
                        self.agent_workspace_changed = true;
                        self.resume_agent_with_result(msg);
                    }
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
            // Killing only the shell would leave what it started running and holding the output
            // pipes, so the command would never finish.
            #[cfg(windows)]
            let _ = hidden(Command::new("taskkill"))
                .args(["/T", "/F", "/PID", &child.id().to_string()])
                .output();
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
                        capture.push_str(&l);
                        // Bounded, but keeps the end of long output, where errors usually are.
                        if capture.len() > 128 * 1024 {
                            *capture = shorten_middle(capture, 64 * 1024);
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
                // Count commands that committed or added/removed files, so the model is not told
                // it did nothing and asked to repeat the work.
                let before: Vec<String> = self.entries.iter().map(|e| e.rel_path.clone()).collect();
                self.refresh_workspace();
                let changed = !before.iter().eq(self.entries.iter().map(|e| &e.rel_path))
                    || ["git add ", "git commit "].iter().any(|p| self.run_cmd_input.starts_with(p));
                self.agent_workspace_changed |= changed && self.run_exit_code == Some(0);
                self.resume_agent_with_result(format!(
                    "Command finished with exit code {}.\nOutput:\n{}",
                    self.run_exit_code
                        .map_or_else(|| "unknown".to_string(), |code| code.to_string()),
                    output
                ));
            }
        }
    }

    fn current_listing(&self) -> Listing {
        // Always supply a compact listing of the opened project folder so questions like
        // "what is in this folder?" work accurately without bloating prompt prefill.
        let mut top: Vec<String> = self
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
        if top.is_empty() {
            top = self.entries.iter().take(24).map(|e| e.rel_path.clone()).collect();
        }
        let map = self
            .entries
            .iter()
            .filter(|e| !e.is_dir)
            .take(REPO_MAP_FILES)
            .map(|e| e.rel_path.clone())
            .collect();
        Listing { root: self.root.clone(), top, map }
    }

    /// The stable head of every chat prompt. It must not depend on the question being asked,
    /// so the engine can reuse (and pre-read) it.
    fn system_prompt_and_map(&mut self) -> (String, Vec<String>) {
        // The listing is a snapshot from the start of the chat: re-listing after every new file
        // would change the first tokens of the prompt and force the engine to re-read the chat.
        if self.chat_history.is_empty() || self.listing.root != self.root {
            self.listing = self.current_listing();
        }
        let top_entries = self.listing.top.clone();
        let repo_map = self.listing.map.clone();
        let proj_name = self
            .root
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| self.root.display().to_string());
        let tool_protocol = if self.full_access && self.agent_mode == AgentMode::Act {
            "You are a local coding agent with FULL workspace access. When asked to create or change files, do it now in this reply; never answer with only a plan, a promise, or a markdown code block. The workspace folder already exists: never create it, and write a file before running it. Write each new or fully rewritten file as a raw block (no JSON, no escaping, no markdown fences):\n<write_file path=\"relative/path.ext\">\n...complete file contents...\n</write_file>\nYou may write several files in one reply, one block per file. For a small change to an existing file, use an <edit path=\"relative/path\"> block with <<<<<<< SEARCH / ======= / >>>>>>> REPLACE. For other actions use exactly this format, one block per action:\n<tool_call>\n<function=rename_file>\n<parameter=from>\nlogin.html\n</parameter>\n<parameter=to>\nhello.html\n</parameter>\n</function>\n</tool_call>\nrun_command runs in Windows PowerShell 5.1 inside the workspace folder: never use && or ||; separate commands with ; instead. Tools: read_file(path, start_line optional), edit_file(path, search, replace), create_dir(path), rename_file(from, to), delete_file(path), search_workspace(query, regex optional boolean), git_status(), git_diff(path optional), run_command(command), git_stage(path), git_commit(message). Writing a file creates its folders, so create_dir is only needed for an empty folder. Paths are relative to the open workspace. Write complete, working code with no placeholders. Do not claim success before the IDE reports the result; after the result, finish the task or give a one-line summary."
        } else {
            "You are a local coding agent. To create or fully rewrite a file, write it as a raw block (no JSON, no markdown fences): <write_file path=\"relative/path.ext\">complete file contents</write_file>; several blocks per reply are allowed and each file is queued for user review. For other tools use exactly this format, one block per action:\n<tool_call>\n<function=rename_file>\n<parameter=from>\nlogin.html\n</parameter>\n<parameter=to>\nhello.html\n</parameter>\n</function>\n</tool_call>\nrun_command runs in Windows PowerShell 5.1 inside the workspace folder: never use && or ||; separate commands with ; instead. Available tools: read_file(path, start_line optional), create_file(path, content), edit_file(path, search, replace), create_dir(path), rename_file(from, to), delete_file(path), search_workspace(query, regex optional boolean), git_status(), git_diff(path optional), run_command(command), git_stage(path), git_commit(message). File paths must be relative to the open workspace. ALWAYS use rename_file(from, to) to rename or move a file/folder — never copy contents with create_file. create_file creates parent folders automatically and queues the file for user Accept/Reject review. create_dir creates a folder immediately. delete_file, run_command, git_stage, and git_commit require the user's approval, except exact allowlisted cargo test/check/clippy commands when the user has enabled auto-run in IDE settings. Never claim a tool ran without receiving its result. After a tool result, continue the original task. For file edits, emit reviewed hunks in this format:\n<edit path=\"relative/path\">\n<<<<<<< SEARCH\nexact old lines from the file\n=======\nreplacement lines\n>>>>>>> REPLACE\n</edit>\nSEARCH must match existing text; leave SEARCH empty only when creating a file. Explain the edits briefly. Never request paths outside the open workspace."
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
        // Kiro-style steering files (.kiro/steering/*.md, AGENTS.md) and enabled skills.
        let steering = if self.has_folder { self.steering_text() } else { String::new() };
        let mut sys_prompt = if steering.is_empty() {
            sys_prompt
        } else {
            format!("{sys_prompt}\n\nProject steering (follow these rules):\n{steering}")
        };
        let enabled = skills::format_active_skills(&self.skills, &self.enabled_skills, &[]);
        if !enabled.is_empty() {
            sys_prompt = format!("{sys_prompt}\n\nActive skills (follow these instructions):\n{enabled}");
        }
        (sys_prompt, repo_map)
    }

    /// The model's context window in tokens. A loaded engine keeps the size it was started with,
    /// even after the setting changes, so its own value wins.
    fn context_window(&self) -> u32 {
        let st = &self.hub.status;
        let loaded = st.reachable && matches!(st.state.as_str(), "ready" | "generating") && st.max_seq >= 256;
        if loaded {
            st.max_seq
        } else {
            self.hub.cfg_max_seq.max(256)
        }
    }

    /// (context window, estimated tokens the packed prompt may use). The packer estimates tokens
    /// from bytes; `token_scale` corrects for the engine counting more than estimated.
    fn prompt_limits(&self) -> (u32, usize) {
        let max_seq = self.context_window();
        let budget = prompt_budget(self.context_budget, self.max_reply_tokens, max_seq);
        let scaled = (budget as f64 / self.token_scale.max(1.0)) as usize;
        (max_seq, scaled.max(256))
    }

    /// Learns how far the byte-based estimate is from the engine's real prompt length.
    fn learn_token_scale(&mut self, real_tokens: u64) {
        if real_tokens == 0 || self.last_prompt_estimate == 0 {
            return;
        }
        let ratio = real_tokens as f64 / self.last_prompt_estimate as f64;
        let target = (ratio * 1.05).clamp(1.0, 3.0);
        self.token_scale = (self.token_scale * 0.5 + target * 0.5).clamp(1.0, 3.0);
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
            self.repeated_actions = 0;
            self.agent_syntax_fixes = 0;
            self.agent_no_think = false;
        }
        if self.active_cmd_rx.is_some() && !continuing {
            self.status_msg = "Wait for the active terminal command to finish.".to_string();
            return;
        }
        self.chat_input.clear();
        if !continuing {
            // "yes" / "go ahead" approves the previous proposal, so the earlier request still
            // decides whether files are expected.
            self.agent_task = if is_confirmation(&question) && !self.agent_task.is_empty() && !self.chat_history.is_empty() {
                format!("{}\n\n{question}", truncate_chars(&self.agent_task, 2000))
            } else {
                question.clone()
            };
        }
        self.agent_fresh = false;

        let unavailable = if matches!(self.hub.status.state.as_str(), "starting" | "loading") {
            Some("Your model is still loading. Please wait a moment and try again.".to_string())
        } else if !self.hub.status.reachable || matches!(self.hub.status.state.as_str(), "stopped" | "error") {
            let why = match &self.hub.status.error {
                Some(error) if self.hub.status.state == "error" => format!("{error} "),
                _ => "No model is loaded yet. ".to_string(),
            };
            Some(format!("{why}Pick a model from the selector below or open Models (Ctrl+5) to load one."))
        } else {
            None
        };
        if let Some(reply) = unavailable {
            self.chat_history.push(ChatEntry::new("user", question));
            self.chat_history.push(ChatEntry::new("assistant", reply));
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
        // The open file goes along when the user is looking at it in the Code drawer, names it,
        // or switched Ctx on. A file that merely happens to be open is not context for "make a game".
        let viewing_file = self.ui.drawer_open && self.ui.drawer_tab == antigravity_ui::DrawerTab::Code;
        let active_tab_small = self.active_tab.is_some_and(|idx| {
            self.tabs[idx].buffer.len_bytes() <= 24_000
        });
        let about_open_file = ["this file", "current file", "open file", "this code", "line "]
            .iter()
            .any(|k| q_low.contains(k));
        let needs_file_ctx = self.attach_file_ctx
            || active_name_mentioned
            || ["/fix", "/test", "/explain", "/commit"].iter().any(|c| question.starts_with(c))
            || (viewing_file && (active_tab_small || about_open_file));
        // The IDE's own follow-ups (tool results, retries) continue the conversation: the open file
        // and skills went out with the user's message, and sending them again costs prefill time.
        let mut oversized_file = None;
        let current_file = match self.active_tab {
            Some(idx) if needs_file_ctx && !continuing => {
                let tab = &self.tabs[idx];
                let content = tab.buffer.text();
                if content.len() <= self.tool_output_limit() {
                    Some(FileSnippet { rel_path: tab.rel_path.clone(), content: content.to_string() })
                } else {
                    oversized_file = Some(tab.rel_path.clone());
                    None
                }
            }
            _ => None,
        };
        let history: Vec<ChatMessage> = self
            .chat_history
            .iter()
            .map(|c| {
                let mut content = c.sent.clone().unwrap_or_else(|| c.content.clone());
                // A reply that was cut off while still reasoning has no answer; sending the
                // unfinished reasoning back only invites more of it.
                if c.role == "assistant" && content.contains("<think>") && agent::strip_reasoning(&content).trim().is_empty() {
                    content = "(No answer: the previous reply ran out of room while reasoning.)".to_string();
                }
                ChatMessage { role: c.role.clone(), content }
            })
            .collect();
        let history_compact: Vec<Option<String>> = self
            .chat_history
            .iter()
            .map(|c| chat_view::compact_for_history(&c.role, &c.content))
            .collect();
        let effective_question = if continuing {
            question.clone()
        } else {
            let (mut slash_skills, mut text) = skills::extract_slash_skills(&question, &self.skills);
            let writes_code = self.agent_mode == AgentMode::Act
                && self.has_folder
                && task_requests_workspace_change(&self.agent_task);
            if writes_code && !slash_skills.iter().any(|s| s == skills::CODE_WRITER_ID) {
                slash_skills.push(skills::CODE_WRITER_ID.to_string());
            }
            // Per-request skills go in the user turn: putting them in the system prompt would
            // change its tokens and force the engine to re-read the whole context.
            let turn_skills = skills::format_turn_skills(&self.skills, &self.enabled_skills, &slash_skills);
            if !turn_skills.is_empty() {
                text = format!("Active skills for this request (follow these instructions):\n{turn_skills}{text}");
            }
            if let Some(path) = oversized_file {
                text = format!("(The open file `{path}` is too large to include; use read_file to see it.)\n\n{text}");
            }
            text
        };
        let (sys_prompt, repo_map) = self.system_prompt_and_map();
        // Tell the model about workspace changes without altering the start of the prompt.
        let now = self.current_listing();
        let effective_question = if !continuing && now.top != self.listing.top {
            format!("(Workspace root now contains: {})\n\n{effective_question}", now.top.join(", "))
        } else {
            effective_question
        };
        let (max_seq, prompt_budget) = self.prompt_limits();
        let chat_sig = self.chat_history.first().map_or(0, |e| fast_hash_str(&e.content) | 1);
        if chat_sig != self.pack_chat_sig {
            self.pack_chat_sig = chat_sig;
            self.pack_compacted = 0;
            self.pack_dropped = 0;
        }
        let mut packed = pack_context(&PackInput {
            system_prompt: sys_prompt,
            repo_map,
            pinned_files: Vec::new(),
            history,
            history_compact,
            compacted_before: self.pack_compacted,
            dropped_before: self.pack_dropped,
            current_file,
            question: effective_question,
            token_budget: prompt_budget,
        });
        self.pack_compacted = packed.compacted_before;
        self.pack_dropped = packed.dropped_before;
        self.last_prompt_estimate = packed.estimated_tokens;
        self.last_send_continuing = continuing;
        // A long agent run can push the original request out of the window; repeat it then.
        if continuing && !packed.messages.iter().any(|m| m.content.contains(&self.agent_task)) {
            if let Some(last) = packed.messages.last_mut() {
                let task = truncate_chars(&self.agent_task, 600);
                last.content = format!("(Original task: {task})\n\n{}", last.content);
            }
        }
        let prompt_tokens = (packed.estimated_tokens as f64 * self.token_scale) as u32;
        let max_tokens = if self.max_reply_tokens == 0 {
            0u32
        } else {
            let available_reply = max_seq.saturating_sub(prompt_tokens.saturating_add(16)).max(128);
            self.max_reply_tokens.min(available_reply)
        };

        let mut user_entry = ChatEntry::new("user", question);
        user_entry.sent = packed.messages.last().map(|m| m.content.clone());
        self.chat_history.push(user_entry);
        self.chat_history.push(ChatEntry::new("assistant", String::new()));

        let req = ChatRequest {
            model: self.selected_model.clone(),
            session: "ide-main".to_string(),
            messages: packed.messages,
            max_tokens,
            temperature: self.hub.cfg_temperature,
            stream: true,
            enable_thinking: self.think_mode && !self.agent_no_think,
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

        let warming = self.warmer.take_pending();
        thread::spawn(move || {
            if let Some(handle) = warming {
                let _ = handle.join();
            }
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
        // Several results share the room one large result would get.
        let share = (self.tool_output_limit() * 4 / 3 / results.len()).max(1024);
        let result = results
            .iter()
            .map(|r| shorten_middle(r, share))
            .collect::<Vec<_>>()
            .join(chat_view::RESULT_SEP);
        let label = if results.len() > 1 { "results" } else { "result" };
        self.chat_input = format!(
            "[IDE action {label} — this is information, not a new request]\n{result}\n\nContinue the original task from this. Do not repeat an action that succeeded. If one failed, fix the cause and retry it. If all requested workspace changes are complete, reply with a one-line summary only: no file blocks, code or tool calls."
        );
        self.agent_continuing = true;
        self.send_chat();
    }

    fn retry_workspace_action(&mut self, reason: &str) {
        self.agent_action_retry_used = true;
        self.output_log
            .push_str(&format!("[agent action retry] {reason}\n"));
        self.chat_input = format!(
            "Your previous reply did not perform a workspace action ({reason}). Continue the original request now; do not describe a plan. For a new or fully rewritten file, output one complete <write_file path=\"relative/path\">...</write_file> block. For a directory, output <tool_call>\n<function=create_dir>\n<parameter=path>\nrelative/path\n</parameter>\n</function>\n</tool_call>. Use paths relative to the already-open workspace. Wait for the IDE result before saying the action succeeded."
        );
        self.agent_continuing = true;
        self.send_chat();
    }

    /// The prompt did not fit the engine's context window: the byte-based token estimate was too
    /// low, or the window is smaller than the IDE assumed. Learn both, then send the same message
    /// again with a smaller history.
    fn retry_after_overflow(&mut self, need: u64, window: u64) {
        self.overflow_retry_used = true;
        if self.last_prompt_estimate > 0 {
            let ratio = need as f64 / self.last_prompt_estimate as f64;
            self.token_scale = (ratio * 1.1).max(self.token_scale * 1.15).clamp(1.0, 3.0);
        }
        if window >= 256 && (window as u32) < self.context_window() {
            self.hub.status.max_seq = window as u32;
        }
        let _failed_reply = self.chat_history.pop();
        let Some(user) = self.chat_history.pop() else {
            return;
        };
        self.output_log.push_str(&format!(
            "[context] prompt was {need} tokens for a {window}-token window; sending it again with less history\n"
        ));
        self.chat_input = user.content;
        self.agent_continuing = self.last_send_continuing;
        self.send_chat();
        self.status_msg = "Conversation was too long for the context window; sent a shorter version".to_string();
    }

    /// The reply spent all its room on hidden reasoning. Ask again with reasoning switched off for
    /// the rest of the task.
    fn retry_without_reasoning(&mut self) {
        self.agent_no_think = true;
        self.output_log
            .push_str("[agent] reply ran out of room while reasoning; asking again without reasoning\n");
        let writes = self.agent_mode == AgentMode::Act && self.has_folder && task_requests_workspace_change(&self.agent_task);
        self.chat_input = if writes {
            "Your previous reply ran out of room while reasoning, so nothing was written. Do not reason at length: write the files now, each as one complete <write_file path=\"relative/path\">...</write_file> block."
        } else {
            "Your previous reply ran out of room while reasoning, before it gave an answer. Answer now, directly and briefly."
        }
        .to_string();
        self.agent_continuing = true;
        self.send_chat();
    }

    /// "Continue" under a reply that stopped at the length limit. A file block that was cut off is
    /// finished and written; otherwise the model simply carries on.
    pub(crate) fn continue_reply(&mut self) {
        if self.active_stream_rx.is_some() {
            return;
        }
        let cut_off_write = self.chat_history.len().checked_sub(1).filter(|&i| {
            let e = &self.chat_history[i];
            e.role == "assistant" && matches!(parse_tool_calls(&e.content), Err(ref err) if err.starts_with("Incomplete"))
        });
        self.agent_status = AgentStatus::Working;
        if let Some(i) = cut_off_write {
            self.incomplete_agent_write = Some(self.chat_history[i].content.clone());
            self.incomplete_agent_write_entry = Some(i);
            self.incomplete_agent_write_attempts = 0;
            self.continue_incomplete_agent_write();
        } else {
            self.chat_input = "Continue from exactly where you stopped.".to_string();
            self.agent_continuing = true;
            self.send_chat();
        }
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

        if self.is_repeated_action(&call) {
            let target = match &call {
                AgentToolCall::CreateFile { path, .. }
                | AgentToolCall::EditFile { path, .. }
                | AgentToolCall::CreateDir { path } => path.as_str(),
                AgentToolCall::RenameFile { to, .. } => to.as_str(),
                _ => "",
            };
            self.repeated_actions += 1;
            // The requested state is in place, so do not tell the model it did nothing.
            self.agent_workspace_changed = true;
            if !self.agent_call_queue.is_empty()
                || !self.agent_batch_results.is_empty()
                || self.repeated_actions <= MAX_REPEATED_ACTIONS
            {
                self.resume_agent_with_result(format!(
                    "Skipped repeated action: `{target}` is already done. Do not send it again; go on to the next step, or if none is left answer in one sentence with no code or tool blocks."
                ));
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
                    | AgentToolCall::EditFile { .. }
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
            AgentToolCall::ReadFile { path, start_line } => self.read_agent_file(&path, start_line),
            AgentToolCall::EditFile { path, hunks } => self.edit_agent_file(&path, hunks),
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
                    // Unsaved edits in the editor belong in the backup too.
                    if let Some(tab) = self.tabs.iter_mut().find(|tab| tab.path == full) {
                        tab.sync_from_shadow();
                        if tab.buffer.is_dirty() && save_utf8_file(&full, tab.buffer.text()).is_ok() {
                            tab.buffer.mark_saved();
                        }
                    }
                    // A model can pick the wrong file name, so keep what it replaces.
                    let previous = match fs::read(&full) {
                        Ok(old) if !old.is_empty() && old != content.as_bytes() => match back_up_file(&full, &rel) {
                            Ok(copy) => Some(copy),
                            Err(e) => {
                                return self.resume_agent_with_result(format!(
                                    "Tool failed: {rel} was not overwritten because backing it up failed: {e}"
                                ));
                            }
                        },
                        _ => None,
                    };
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
                            let mut done = format!("Created file immediately: {rel} ({} bytes)", content.len());
                            if let Some(copy) = previous {
                                self.output_log
                                    .push_str(&format!("[agent] replaced {rel}; old version: {}\n", copy.display()));
                                done.push_str(&format!("\nThe previous version is saved in {}", copy.display()));
                            }
                            Ok(done)
                        }
                        Err(e) => Err(format!("Failed to write file {rel}: {e}")),
                    }
                }
                Ok((rel, full)) => {
                    let current = match self.tabs.iter_mut().find(|tab| tab.path == full) {
                        Some(tab) => {
                            tab.sync_from_shadow();
                            Ok(tab.buffer.text().to_string())
                        }
                        None if full.is_file() => open_utf8_file(&full),
                        None => Ok(String::new()),
                    };
                    match current {
                        Ok(current) => {
                            let lines = |text: &str| -> Vec<String> {
                                text.replace("\r\n", "\n").lines().map(str::to_string).collect()
                            };
                            // A rewrite replaces whatever is still waiting for this file. The whole
                            // current text is the "search" side, so accepting swaps the file.
                            self.pending_hunks.retain(|h| h.file_rel != rel);
                            let next_id = self.pending_hunks.iter().map(|h| h.id).max().unwrap_or(0) + 1;
                            self.pending_hunks.push(PendingHunk {
                                id: next_id,
                                file_rel: rel.clone(),
                                start_line: 1,
                                removed_lines: lines(&current),
                                added_lines: lines(&content),
                            });
                            self.agent_status = AgentStatus::Waiting;
                            self.note_changed_file(&rel);
                            let what = if current.is_empty() { "new file" } else { "rewrite of" };
                            self.status_msg = format!("Ready to review: {what} {rel}");
                            Ok(format!(
                                "Queued {what} `{rel}` for user Accept/Reject review ({} lines).",
                                content.lines().count()
                            ))
                        }
                        Err(e) => Err(format!("Failed to read {rel} for review: {e}")),
                    }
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
            Ok(mut output) => {
                if let AgentToolCall::CreateFile { path, .. } | AgentToolCall::EditFile { path, .. } = &executed_call {
                    if let Some(note) = self.syntax_note(path) {
                        output.push_str(&note);
                    }
                }
                if matches!(
                    &executed_call,
                    AgentToolCall::CreateFile { .. }
                        | AgentToolCall::EditFile { .. }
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

    /// Added to the result of a write when the saved file does not parse, so the agent repairs it
    /// instead of reporting a finished task.
    fn syntax_note(&mut self, raw_path: &str) -> Option<String> {
        // In review mode nothing is on disk yet.
        if !(self.full_access && self.agent_mode == AgentMode::Act) {
            return None;
        }
        let (rel, full) = self.resolve_agent_path(raw_path).ok()?;
        let error = checks::syntax_error(&full)?;
        self.output_log.push_str(&format!("[syntax] {rel}: {error}\n"));
        let next = if self.agent_syntax_fixes < MAX_SYNTAX_FIXES {
            "Fix it with an <edit> block or rewrite the file, then continue."
        } else {
            "Do not try again. Tell the user about this error."
        };
        self.agent_syntax_fixes += 1;
        Some(format!("\nSyntax check failed: {rel} will not run as written, {error}\n{next}"))
    }

    /// Bytes one tool result may add to the prompt: about 60% of the prompt budget, so a large
    /// file or command output can never overflow the model's context window.
    fn tool_output_limit(&self) -> usize {
        let (_, token_budget) = self.prompt_limits();
        (token_budget * 3 / 2).clamp(4 * 1024, 32 * 1024)
    }

    /// An action that would change nothing: a write of what the file already holds, or a
    /// mutation that already happened in this task.
    fn is_repeated_action(&self, call: &AgentToolCall) -> bool {
        match call {
            // With full access the file is written at once, so what it holds now decides. In
            // review mode nothing is on disk yet, so go by what was already queued.
            AgentToolCall::CreateFile { path, content } if self.full_access && self.agent_mode == AgentMode::Act => self
                .resolve_agent_path(path)
                .is_ok_and(|(_, full)| fs::read_to_string(full).is_ok_and(|now| now == *content)),
            _ => self.handled_agent_mutations.contains(call),
        }
    }

    fn read_agent_file(&self, raw_path: &str, start_line: usize) -> Result<String, String> {
        let (rel, path) = self.resolve_agent_path(raw_path)?;
        let path = fs::canonicalize(&path).map_err(|e| format!("file error: {e}"))?;
        if !path.is_file() {
            return Err("Path is not a regular file".to_string());
        }
        let content = open_utf8_file(&path)?;
        Ok(file_page(&rel, &content, start_line, self.tool_output_limit()))
    }

    /// Applies `edit_file` in full-access mode, or queues it for review.
    fn edit_agent_file(&mut self, raw_path: &str, hunks: agent::Hunks) -> Result<String, String> {
        let (rel, _) = self.resolve_agent_path(raw_path)?;
        let next_id = self.pending_hunks.iter().map(|h| h.id).max().unwrap_or(0) + 1;
        let hunks: Vec<PendingHunk> = hunks
            .into_iter()
            .zip(next_id..)
            .map(|((removed_lines, added_lines), id)| PendingHunk {
                id,
                file_rel: rel.clone(),
                start_line: 1,
                removed_lines,
                added_lines,
            })
            .collect();
        if !(self.full_access && self.agent_mode == AgentMode::Act) {
            self.pending_hunks.extend(hunks);
            self.agent_status = AgentStatus::Waiting;
            self.note_changed_file(&rel);
            return Ok(format!("Queued edit of `{rel}` for user Accept/Reject review."));
        }
        let done = self.apply_hunks_to_workspace(&rel, &hunks).map_err(|e| {
            format!("{e}. Nothing was changed; call read_file and copy the SEARCH lines exactly.")
        })?;
        self.agent_workspace_changed = true;
        self.note_changed_file(&rel);
        self.status_msg = done.clone();
        Ok(done)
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
        // Checks use canonical paths; the result uses the workspace's own root so it matches the
        // paths of open editor tabs and the file tree.
        let friendly = self.root.join(&rel);
        if let Ok(meta) = fs::symlink_metadata(&path) {
            if meta.file_type().is_symlink() {
                return Err("Symbolic links are not available to the agent".to_string());
            }
            let canonical = fs::canonicalize(&path).map_err(|e| format!("path error: {e}"))?;
            if !canonical.starts_with(&root) {
                return Err("Path is outside the open workspace".to_string());
            }
            return Ok((rel, friendly));
        }

        let mut ancestor = path.parent();
        while let Some(parent) = ancestor {
            if parent.exists() {
                let canonical = fs::canonicalize(parent).map_err(|e| format!("path error: {e}"))?;
                if !canonical.starts_with(&root) {
                    return Err("Path is outside the open workspace".to_string());
                }
                return Ok((rel, friendly));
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
        let mut hits = search_workspace(&entries, query, regex, 40)?;
        if hits.is_empty() && !regex && query.contains('|') {
            // Models write `a|b` meaning "a or b" without asking for a regex.
            if let Ok(alternatives) = search_workspace(&entries, query, true, 40) {
                hits = alternatives;
            }
        }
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
        let mut overflow: Option<(u64, u64)> = None;
        let mut stream_failed = false;
        let mut reasoning_ran_out = false;
        for msg in msgs {
            match msg {
                BgChatMsg::Event(StreamEvent::Started {
                    id,
                    prompt_tokens,
                    reused_tokens,
                    prefill_tokens,
                }) => {
                    self.learn_token_scale(prompt_tokens);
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
                    self.overflow_retry_used = false;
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
                    stream_failed = true;
                    overflow = overflow.or_else(|| parse_context_overflow(&e));
                    if let Some(last) = self.chat_history.last_mut() {
                        last.content.push_str(&format!("\n[Error: {}]", friendly_host_error(&e)));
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
            self.chats_dirty = true;
            // A cancellation can precede StreamEvent::Started. Drain and show the response,
            // but do not parse it or allow it to schedule any workspace action. A failed request
            // has no reply to act on either.
            if stream_failed {
                self.stream_edits_collected = true;
            }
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
                        tool_call_to_execute = calls.pop_front();
                        self.agent_call_queue = calls;
                    }
                    // The reply hit the length limit before its reasoning ended: no answer at all.
                    Ok(_) if finish_reason.as_deref() == Some("length")
                        && text.rfind("<think>").is_some_and(|i| !text[i..].contains("</think>"))
                        && !self.agent_no_think =>
                    {
                        reasoning_ran_out = true;
                    }
                    Ok(_) => {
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
                    && !reasoning_ran_out
                    && finish_reason.as_deref() != Some("cancelled");
                // A malformed call is worth one more try even after earlier actions succeeded.
                let retry_malformed = tool_parse_error.is_some()
                    && !self.agent_action_retry_used
                    && self.agent_mode == AgentMode::Act
                    && self.full_access
                    && self.has_folder
                    && !continue_incomplete_write
                    && finish_reason.as_deref() != Some("cancelled");
                if change_requested || retry_malformed {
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
            if stream_failed {
                self.status_msg = "The model reported an error (see chat)".to_string();
            }
            self.hub.refresh_status();
            let cancelled = std::mem::take(&mut self.agent_cancelled) || finish_reason.as_deref() == Some("cancelled");
            if cancelled {
                self.agent_call_queue.clear();
                continue_incomplete_write = false;
                action_retry_reason = None;
                tool_call_to_execute = None;
                reasoning_ran_out = false;
                self.incomplete_agent_write = None;
                self.agent_status = AgentStatus::Paused;
            }
            let overflow_retry = overflow.filter(|_| !cancelled && !self.overflow_retry_used);
            if stream_failed && overflow_retry.is_none() {
                // A later reply must not be glued onto a file block from before the failure.
                self.incomplete_agent_write = None;
                self.incomplete_agent_write_entry = None;
            }
            if let Some((need, window)) = overflow_retry {
                self.retry_after_overflow(need, window);
            } else if continue_incomplete_write {
                self.continue_incomplete_agent_write();
            } else if reasoning_ran_out {
                self.retry_without_reasoning();
            } else if let Some(reason) = action_retry_reason {
                self.retry_workspace_action(&reason);
            } else if let Some(call) = tool_call_to_execute {
                self.execute_agent_tool(call);
            }
        }
    }

    fn apply_hunk_to_workspace(&mut self, hunk: &PendingHunk) -> Result<String, String> {
        self.apply_hunks_to_workspace(&hunk.file_rel, std::slice::from_ref(hunk))
    }

    /// Applies all hunks to one file, or none of them if any SEARCH block is missing.
    fn apply_hunks_to_workspace(&mut self, file_rel: &str, hunks: &[PendingHunk]) -> Result<String, String> {
        let (rel, path) = self.resolve_agent_path(file_rel)?;
        let tab = self.tabs.iter().position(|t| t.rel_path == rel || t.path == path);
        let mut text = match tab {
            Some(idx) => {
                self.tabs[idx].sync_from_shadow();
                self.tabs[idx].buffer.text().to_string()
            }
            None if path.exists() => open_utf8_file(&path)?,
            None => String::new(),
        };
        for hunk in hunks {
            text = edits::apply_hunk_text(&text, hunk)?;
        }
        save_utf8_file(&path, &text)?;
        match tab {
            Some(idx) => self.tabs[idx].replace_text(&text),
            None => self.open_file(path),
        }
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
}

impl eframe::App for AppState {
    fn on_exit(&mut self) {
        self.persist_chats();
    }

    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_chat();
        self.poll_command();
        // Save the conversation once the agent is idle again (not after every step).
        if self.chats_dirty && self.active_stream_rx.is_none() && self.active_cmd_rx.is_none() {
            self.persist_chats();
        }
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
        self.tick_warm();
        // The model produces about 20 tokens/s, so 30 FPS shows every one; redrawing faster only
        // takes CPU and GPU time away from inference.
        if self.prefill_progress.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        } else if self.active_stream_rx.is_some() || self.active_cmd_rx.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(33));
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
    // Without a folder argument the app starts with no folder open; the path is a placeholder.
    let root = std::env::args()
        .skip(1)
        .find(|a| !a.starts_with("--"))
        .map(PathBuf::from)
        .unwrap_or_else(settings::ide_home);
    let host_addr =
        std::env::var("WININFER_HOST_ADDR").unwrap_or_else(|_| "127.0.0.1:8787".to_string());
    let token = std::env::var("WININFER_HOST_TOKEN").unwrap_or_else(|_| {
        fs::read_to_string(settings::ide_home().join(".host-token"))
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


#[cfg(test)]
mod budget_tests {
    use super::prompt_budget;

    #[test]
    fn large_reply_setting_does_not_starve_the_prompt() {
        assert_eq!(prompt_budget(8000, 16384, 8192), 6144);
        assert_eq!(prompt_budget(8000, 0, 8192), 6144);
        assert_eq!(prompt_budget(12000, 1024, 32768), 12000);
    }

    #[test]
    fn large_files_are_paged_and_long_output_keeps_both_ends() {
        let content: String = (1..=100).map(|i| format!("line {i}\n")).collect();
        let page = super::file_page("a.txt", &content, 1, 80);
        assert!(page.starts_with("File: a.txt (lines 1-"), "{page}");
        let next: usize = page.split("start_line=").nth(1).unwrap().split(',').next().unwrap().parse().unwrap();
        assert!(super::file_page("a.txt", &content, next, 80).contains(&format!("\nline {next}\n")));
        assert_eq!(super::file_page("a.txt", "x\n", 1, 80), "File: a.txt\nx\n");

        let long = format!("head{}tail", "\u{e9}".repeat(10_000));
        let short = super::shorten_middle(&long, 300);
        assert!(short.starts_with("head") && short.ends_with("tail") && short.len() < 400, "{}", short.len());
    }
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
        // Requests without a leading verb, polite questions and Hinglish still ask for code.
        for task in [
            "snake game in python with pygame",
            "python code for a calculator",
            "can you make a todo app?",
            "calculator banao html me",
            "Design and create a voxel pagoda scene",
        ] {
            assert!(super::task_requests_workspace_change(task), "{task}");
        }
        for task in ["what port does the server use?", "review my code", "explain how the snake game works", "hi"] {
            assert!(!super::task_requests_workspace_change(task), "{task}");
        }
    }

    #[test]
    fn short_approvals_continue_the_previous_task() {
        for text in ["yes", "Go ahead!", "ok do it", "haan"] {
            assert!(super::is_confirmation(text), "{text}");
        }
        assert!(!super::is_confirmation("yes, but use react instead"));
    }

    #[test]
    fn context_overflow_errors_are_understood() {
        let e = "InvalidArgument: Prompt length 33681 tokens exceeds max_seq_len 32768";
        assert_eq!(super::parse_context_overflow(e), Some((33681, 32768)));
        assert_eq!(super::parse_context_overflow("connect error: refused"), None);
        assert!(super::friendly_host_error(e).contains("32768-token context window"));
        assert!(super::friendly_host_error("connect error: refused").contains("Cannot reach"));
    }

    #[test]
    fn verbatim_windows_paths_become_ordinary_paths() {
        use std::path::PathBuf;
        assert_eq!(super::strip_verbatim(PathBuf::from(r"\\?\E:\test")), PathBuf::from(r"E:\test"));
        assert_eq!(super::strip_verbatim(PathBuf::from(r"\\?\UNC\srv\share\x")), PathBuf::from(r"\\srv\share\x"));
        assert_eq!(super::strip_verbatim(PathBuf::from(r"C:\plain")), PathBuf::from(r"C:\plain"));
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
