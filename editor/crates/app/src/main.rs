#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
//! WinInfer Agent IDE — Pure Rust agent-first IDE (eframe/egui on wgpu LowPower adapter).
//! Zero hardcoded colors outside `theme.rs`; zero raw unicode icons outside `icons.rs`.

mod agent;
mod dev_tools;
mod edits;
mod extensions;
mod focus_view;
mod icons;
mod ide_actions;
mod models_ui;
mod sys_stats;
mod terminal;
mod vscode_theme;
mod settings;
mod skills;
mod snippets;
mod theme;
mod vsx;
mod win32_snap;

use agent::{
    apply_permission_decision, hunk_totals, parse_tool_call, resolve_hunk, AgentBackend,
    AgentSession, AgentStatus, AgentToolCall, Checkpoint, ContextItem, MockAgentBackend,
    PendingHunk, PermissionDecision, PermissionRequest, PlanStep, ProblemItem, StepState,
};
use context::{estimate_tokens, pack_context, FileSnippet, PackInput};
use editor_core::{Pos, TextBuffer};
use eframe::egui::{
    self, Align, CornerRadius, CursorIcon, Key, Layout, Margin, Rect, RichText, ScrollArea, Sense,
    Stroke, TextEdit, ViewportCommand,
};
use icons::{draw_icon, icon_button, paint_icon, Icon};
use ide_actions::TermToolbarAction;
use llm::{ChatMessage, ChatRequest, HostBackend, LlmBackend, StreamEvent, UsageStats};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::thread;
use syntax::{extract_symbols, highlight_document, Language};
use workspace::{
    fuzzy_filter, git_diff_file, git_stage, git_status, git_unstage, open_utf8_file,
    save_utf8_file, scan_workspace, search_workspace, FileEntry, GitFileStatus, SearchHit,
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
enum LeftTab {
    Files,
    Search,
    Git,
    RunDebug,
    Extensions,
    Agents,
    Outline,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BottomTab {
    Terminal,
    Tasks,
    Problems,
    Output,
    DebugConsole,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RightTab {
    Agent,
    Context,
    Checkpoints,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum FocusRightTab {
    LiveDiff,
    Terminal,
    Files,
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

fn format_chat_display(raw: &str, streaming: bool) -> (String, Option<String>) {
    let mut s = raw.to_string();
    // 1. Hide completed <think>...</think> blocks cleanly.
    while let Some(a) = s.find("<think>") {
        if let Some(b) = s[a..].find("</think>") {
            let end = a + b + "</think>".len();
            s.replace_range(a..end, "");
        } else {
            return (
                if streaming { "Thinking…".to_string() } else { s[..a].trim().to_string() },
                None,
            );
        }
    }
    // 2. Strip leaked fake Claude-style header lines like `**Tool Use: toolu_...**`.
    let cleaned_lines: Vec<&str> = s
        .lines()
        .filter(|ln| !ln.trim_start().starts_with("**Tool Use:"))
        .collect();
    let s = cleaned_lines.join("\n");

    // 3. Summarize <write_file path="...">...</write_file> as a clean badge.
    if let Some(wf) = s.find("<write_file ") {
        let before = s[..wf].trim().to_string();
        let after = &s[wf + "<write_file ".len()..];
        let path = after
            .split_once("path=\"")
            .and_then(|(_, r)| r.split_once('"').map(|(p, _)| p))
            .unwrap_or("file");
        let done = after.contains("</write_file>");
        let bytes = after
            .find('>')
            .map(|gt| {
                let body = &after[gt + 1..];
                body.find("</write_file>").unwrap_or(body.len())
            })
            .unwrap_or(0);
        let badge = if done {
            format!("write_file → {path} ({bytes} B)")
        } else {
            format!("Writing {path}… ({bytes} B)")
        };
        return (before, Some(badge));
    }

    // 4. Summarize <tool_call>{...} or bare {"name":"create_file",...} as a clean badge.
    let tool_pos = s.find("<tool_call>").or_else(|| {
        s.match_indices('{')
            .find(|(i, _)| {
                let slice = &s[*i..];
                slice.contains("\"name\"") && slice.contains("\"arguments\"")
            })
            .map(|(i, _)| i)
    });
    if let Some(tp) = tool_pos {
        let before = s[..tp].trim().to_string();
        let tail = &s[tp..];
        let json_slice = if let Some(json_start) = tail.find('{') {
            &tail[json_start..]
        } else {
            tail
        };
        let parsed = serde_json::Deserializer::from_str(json_slice)
            .into_iter::<serde_json::Value>()
            .next()
            .and_then(Result::ok);
        let tool_name = parsed
            .as_ref()
            .and_then(|v| v.get("name"))
            .and_then(serde_json::Value::as_str)
            .or_else(|| {
                let key = tail.find("\"name\"");
                key.and_then(|_| {
                    tail.split_once("\"name\"")
                        .and_then(|(_, rest)| rest.split_once('"'))
                        .and_then(|(_, rest)| rest.split_once('"').map(|(name, _)| name))
                })
            })
            .unwrap_or("tool");
        if tool_name == "tool" {
            return (before, None);
        }
        let target = parsed
            .as_ref()
            .and_then(|v| v.get("arguments"))
            .and_then(serde_json::Value::as_object)
            .and_then(|a| a.get("path"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let badge = if !target.is_empty() {
            if streaming {
                format!("{tool_name} → {target}… ({} B)", tail.len())
            } else {
                format!("{tool_name} → {target}")
            }
        } else {
            format!("tool: {tool_name}")
        };
        return (before, Some(badge));
    }

    (s.trim().to_string(), None)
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
    if matches!(
        parse_tool_call(continuation),
        Ok(Some(AgentToolCall::CreateFile { .. }))
    ) || continuation.contains("<write_file ")
    {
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

    focus_mode: bool,
    agent_focus_mode: bool,
    focus_right_tab: FocusRightTab,
    focus_autoscroll: bool,
    perm_decision_note: Option<(String, bool)>,
    left_panel_open: bool,
    right_panel_open: bool,
    bottom_panel_open: bool,
    left_tab: LeftTab,
    bottom_tab: BottomTab,
    right_tab: RightTab,
    collapsed_dirs: HashSet<String>,

    show_palette: bool,
    palette_query: String,
    palette_selected: usize,
    show_quick_open: bool,
    quick_open_query: String,
    show_find: bool,
    find_query: String,
    replace_query: String,
    find_regex: bool,
    find_status: String,
    show_goto_line: bool,
    goto_line_input: String,
    show_settings: bool,
    snap_hook_installed: bool,

    project_search_query: String,
    project_search_regex: bool,
    project_search_case: bool,
    project_search_hits: Vec<SearchHit>,
    project_search_status: String,

    commit_message: String,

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
    checkpoints: Vec<Checkpoint>,
    sessions: Vec<AgentSession>,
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
    sys_stats_active: Arc<AtomicBool>,
    theme_preset: theme::ThemePreset,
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
    show_minimap: bool,
    show_line_numbers: bool,
    dev_tools: dev_tools::DevToolsState,
    pomo_remaining_s: f64,
    pomo_running: bool,
    pomo_last_tick: std::time::Instant,
    explorer_section: &'static str,
    split_tab: Option<usize>,
    terminal_max: bool,
    show_review_modal: bool,
    show_themes_modal: bool,
    run_menu_open: bool,
    left_panel_w: f32,
    right_panel_w: f32,
    bottom_panel_h: f32,
    copied_cmd_until: Option<std::time::Instant>,
    collapsed_diffs: HashSet<String>,
    cmd_history: Vec<String>,
    cmd_hist_idx: Option<usize>,
    agent_fresh: bool,
    denied_perm: Option<PermissionRequest>,
    extensions: extensions::ExtensionsState,
    hub: models_ui::HubState,
    backend_badge_rect: Option<Rect>,
    has_folder: bool,
    terminals: terminal::TerminalManager,
    pending_editor_cmd: Option<ide_actions::EditorCmd>,
    pending_caret: Option<(usize, usize)>,
    reveal_caret: bool,
    snippets: snippets::SnippetIndex,
    settings: settings::Settings,
    vsx_themes: Vec<vscode_theme::ThemeRef>,
    active_vsx_theme: Option<String>,
    theme_applied: bool,
    show_about: bool,
    show_shortcuts: bool,
    show_welcome: bool,
    quick_pick: Option<ide_actions::QuickPickKind>,
    quick_pick_query: String,
    quick_pick_sel: usize,
    quick_pick_fresh: bool,
    nav_back: Vec<(PathBuf, usize)>,
    nav_fwd: Vec<(PathBuf, usize)>,
    problem_cursor: usize,
    auto_save: bool,
    last_edit_at: Option<std::time::Instant>,
    steering_cache: (u64, String),
    caret_line_col: (usize, usize),
    ectx: egui::Context,
}

impl AppState {
    fn new(root: PathBuf, host_addr: String, token: String) -> Self {
        let cli_args: Vec<String> = std::env::args().collect();
        let empty_mode = cli_args.iter().any(|a| a == "--empty");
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

        let (sys_stats, sys_stats_active) = sys_stats::spawn_collector();
        let mut extensions_state = extensions::ExtensionsState::new(&root);
        for w in cli_args.windows(2) {
            if w[0] == "--select-ext" {
                extensions_state.selected_id = Some(w[1].clone());
            }
        }
        let init_left_tab = if cli_args.iter().any(|a| a == "--extensions") {
            LeftTab::Extensions
        } else {
            LeftTab::Files
        };
        let hub_addr = host_addr.clone();
        let hub_tok = token.clone();
        let open_log = if empty_mode {
            "[wininfer-ide] empty window ready\n".to_string()
        } else {
            format!("[wininfer-ide] opened {}\n", root.display())
        };
        let mut app = Self {
            root,
            entries,
            git_map,
            tabs: Vec::new(),
            active_tab: None,

            focus_mode: false,
            agent_focus_mode: std::env::var("WININFER_START_FOCUS").as_deref() == Ok("1")
                || std::env::args().any(|a| a == "--focus"),
            focus_right_tab: FocusRightTab::LiveDiff,
            focus_autoscroll: true,
            perm_decision_note: None,
            left_panel_open: true,
            right_panel_open: true,
            bottom_panel_open: true,
            left_tab: init_left_tab,
            bottom_tab: BottomTab::Terminal,
            right_tab: RightTab::Agent,
            collapsed_dirs: HashSet::new(),

            show_palette: false,
            palette_query: String::new(),
            palette_selected: 0,
            show_quick_open: false,
            quick_open_query: String::new(),
            show_find: false,
            find_query: String::new(),
            replace_query: String::new(),
            find_regex: false,
            find_status: String::new(),
            show_goto_line: false,
            goto_line_input: String::new(),
            show_settings: false,
            snap_hook_installed: false,

            project_search_query: String::new(),
            project_search_regex: false,
            project_search_case: false,
            project_search_hits: Vec::new(),
            project_search_status: String::new(),

            commit_message: String::new(),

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
            checkpoints: Vec::new(),
            sessions: Vec::new(),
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
            sys_stats_active,
            theme_preset: {
                let mut p = theme::ThemePreset::Twilight;
                let args: Vec<String> = std::env::args().collect();
                for w in args.windows(2) {
                    if w[0] == "--theme" {
                        p = match w[1].to_ascii_lowercase().as_str() {
                            "lagoon" => theme::ThemePreset::Lagoon,
                            "rosewood" => theme::ThemePreset::Rosewood,
                            _ => theme::ThemePreset::Twilight,
                        };
                    }
                }
                p
            },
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
            show_minimap: true,
            show_line_numbers: true,
            dev_tools: dev_tools::DevToolsState::default(),
            pomo_remaining_s: 25.0 * 60.0,
            pomo_running: false,
            pomo_last_tick: std::time::Instant::now(),
            explorer_section: "",
            split_tab: None,
            terminal_max: false,
            show_review_modal: false,
            show_themes_modal: false,
            run_menu_open: std::env::args().any(|a| a == "--run-menu"),
            left_panel_w: theme::LEFT_PANEL_W,
            right_panel_w: theme::RIGHT_PANEL_W,
            bottom_panel_h: 155.0,
            copied_cmd_until: None,
            collapsed_diffs: HashSet::new(),
            cmd_history: vec!["cargo check -p llm".to_string(), "cargo test --workspace".to_string()],
            cmd_hist_idx: None,
            agent_fresh: true,
            denied_perm: None,
            extensions: extensions_state,
            hub: models_ui::HubState::new(
                hub_addr,
                hub_tok,
                cli_args.iter().any(|a| a == "--models"),
            ),
            backend_badge_rect: None,
            has_folder: !empty_mode,
            terminals: terminal::TerminalManager::default(),
            pending_editor_cmd: None,
            pending_caret: None,
            reveal_caret: false,
            snippets: snippets::SnippetIndex::default(),
            settings: settings::Settings::load(),
            vsx_themes: Vec::new(),
            active_vsx_theme: None,
            theme_applied: false,
            show_about: false,
            show_shortcuts: false,
            show_welcome: empty_mode,
            quick_pick: None,
            quick_pick_query: String::new(),
            quick_pick_sel: 0,
            quick_pick_fresh: false,
            nav_back: Vec::new(),
            nav_fwd: Vec::new(),
            problem_cursor: 0,
            auto_save: false,
            last_edit_at: None,
            steering_cache: (0, String::new()),
            caret_line_col: (1, 1),
            ectx: egui::Context::default(),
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
        self.agent_task.clear();
        self.agent_fresh = true;
        self.agent_status = AgentStatus::Done;
        self.new_entry_kind = None;
        self.new_entry_name.clear();
        self.output_log = format!("[wininfer-ide] opened {}\n", self.root.display());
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

    fn open_file(&mut self, path: PathBuf) {
        self.hub.models_tab_focused = false;
        self.extensions.selected_id = None;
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
        if self.split_tab.is_some_and(|i| i >= self.tabs.len()) {
            self.split_tab = None;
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
            match dev_tools::format_json(&tab.text_shadow, true) {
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

    fn jump_to_line(&mut self, line_1based: usize) {
        if let Some(idx) = self.active_tab {
            let tab = &mut self.tabs[idx];
            let target = line_1based
                .saturating_sub(1)
                .min(tab.buffer.line_count().saturating_sub(1));
            let off = tab.buffer.pos_to_offset(Pos::new(target, 0));
            tab.buffer.set_caret(off);
            self.status_msg = format!("Jumped to {}:{}", tab.rel_path, target + 1);
            self.goto_line_col(target + 1, 0);
        }
    }

    fn run_project_search(&mut self) {
        if self.project_search_query.trim().is_empty() {
            self.project_search_hits.clear();
            self.project_search_status.clear();
            return;
        }
        let scan_limit = if self.project_search_case && !self.project_search_regex {
            2000
        } else {
            200
        };
        match search_workspace(
            &self.entries,
            &self.project_search_query,
            self.project_search_regex,
            scan_limit,
        ) {
            Ok(mut hits) => {
                if self.project_search_case && !self.project_search_regex {
                    let q = self.project_search_query.clone();
                    hits.retain(|h| h.snippet.contains(&q));
                    hits.truncate(200);
                }
                self.project_search_status = format!("{} hit(s)", hits.len());
                self.project_search_hits = hits;
            }
            Err(e) => {
                self.project_search_status = format!("Error: {e}");
                self.project_search_hits.clear();
            }
        }
    }

    fn start_command(&mut self, cmd_text: String) {
        let trimmed = cmd_text.trim();
        if self.active_cmd_rx.is_some() || trimmed.is_empty() {
            return;
        }
        self.bottom_panel_open = true;
        self.bottom_tab = BottomTab::Tasks;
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
        self.bottom_panel_open = true;
        self.bottom_tab = BottomTab::Tasks;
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
                content: "Model is still loading — please wait a few seconds and send again.".to_string(),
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
                content: "No model is loaded yet — pick a model below or click Load Model in Models Hub.".to_string(),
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
            "You are a local coding agent with FULL workspace access. When asked to create or change files, perform the change now; never reply with only a plan or a promise. For a new or fully rewritten file, emit the complete source inside this exact raw block (no JSON escaping):\n<write_file path=\"relative/path.html\">\n...complete file contents...\n</write_file>\nFor a directory, emit exactly: <tool_call>{\"name\":\"create_dir\",\"arguments\":{\"path\":\"relative/path\"}}</tool_call>. For other tools, emit exactly one request using <tool_call>{\"name\":\"tool_name\",\"arguments\":{...}}</tool_call>. Available tools: read_file(path), create_file(path, content), create_dir(path), rename_file(from, to), delete_file(path), search_workspace(query, regex optional boolean), git_status(), git_diff(path optional), run_command(command), git_stage(path), git_commit(message). All paths must be relative to the open workspace. Never invent tool IDs or claim an action succeeded before the IDE reports its result. After each result, continue the original task; summarize only when the requested changes are actually complete."
        } else {
            "You are a local coding agent. IDE tools are mediated by the host and bounded to the open workspace where applicable. When you need a tool, emit exactly one request and no other tool request in this response, using this exact wrapper and JSON shape: <tool_call>{\"name\":\"rename_file\",\"arguments\":{\"from\":\"login.html\",\"to\":\"hello.html\"}}</tool_call>. Available tools: read_file(path), create_file(path, content), create_dir(path), rename_file(from, to), delete_file(path), search_workspace(query, regex optional boolean), git_status(), git_diff(path optional), run_command(command), git_stage(path), git_commit(message). File paths must be relative to the open workspace. ALWAYS use rename_file(from, to) to rename or move a file/folder — never copy contents with create_file. create_file creates parent folders automatically and queues the file for user Accept/Reject review. create_dir creates a folder immediately. delete_file, run_command, git_stage, and git_commit require the user's approval, except exact allowlisted cargo test/check/clippy commands when the user has enabled auto-run in IDE settings. Never claim a tool ran without receiving its result. After a tool result, continue the original task. For file edits, emit reviewed hunks in this format:\n<edit path=\"relative/path\">\n<<<<<<< SEARCH\nexact old lines from the file\n=======\nreplacement lines\n>>>>>>> REPLACE\n</edit>\nSEARCH must match existing text; leave SEARCH empty only when creating a file. Explain the edits briefly. Never request paths outside the open workspace."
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
        let (slash_skills, effective_question) = skills::extract_slash_skills(&question, &self.skills);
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
            0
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
            temperature: 0.0,
            stream: true,
            enable_thinking: self.think_mode,
            repeat_penalty: Some(1.12),
            presence_penalty: Some(0.05),
            repeat_last_n: Some(128),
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

    fn resume_agent_with_result(&mut self, result: String) {
        let result = truncate_utf8_bytes(&result, 48 * 1024);
        self.chat_input = format!(
            "[IDE action result — this is information, not a new request]\n{result}\n\nContinue the original task from this result. Do not repeat an action that succeeded. If it failed, correct the cause before retrying. If all requested workspace changes are complete, give a short completion summary."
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
        self.chat_input = "Continue the incomplete file output from the exact last character in your previous reply. Do not repeat any code already written. Output only the remaining file contents and finish with `</write_file>`. Do not add a new opening tag, explanation, or markdown fence.".to_string();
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
                    self.active_req_id = Some(id);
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
            if !self.stream_edits_collected {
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
                match parse_tool_call(&text) {
                    Ok(Some(call)) => tool_call_to_execute = Some(call),
                    Ok(None) => self.collect_pending_edits(&text),
                    Err(error)
                        if error.starts_with("Incomplete <write_file> block")
                            && can_continue_write =>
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
                            .unwrap_or_else(|| "the model returned no IDE action".to_string());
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
                    Ok(_) => applied += 1,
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
                let mut next_id = self.pending_hunks.iter().map(|h| h.id).max().unwrap_or(0) + 1;
                for mut hunk in failed {
                    hunk.id = next_id;
                    next_id += 1;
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
        if !term_focused && self.quick_pick.is_none() && ctx.input(|i| i.key_pressed(Key::Escape)) {
            if self.run_menu_open {
                self.run_menu_open = false;
            } else if self.hub.show_backend_popover {
                self.hub.show_backend_popover = false;
            } else if self.show_themes_modal {
                self.show_themes_modal = false;
            } else if self.show_review_modal {
                self.show_review_modal = false;
            } else if self.show_palette {
                self.show_palette = false;
            } else if self.show_quick_open {
                self.show_quick_open = false;
            } else if self.show_goto_line {
                self.show_goto_line = false;
            } else if self.show_settings {
                self.show_settings = false;
            } else if self.dev_tools.open {
                self.dev_tools.open = false;
            } else if self.show_find {
                self.show_find = false;
            } else if self.hub.show_models_tab && self.hub.models_tab_focused {
                self.hub.models_tab_focused = false;
            } else if self.extensions.selected_id.is_some() {
                self.extensions.selected_id = None;
            } else if self.agent_focus_mode {
                self.agent_focus_mode = false;
            }
        }
        if !term_focused && ctx.input(|i| i.modifiers.alt && !i.modifiers.ctrl && i.key_pressed(Key::Z)) {
            self.word_wrap = !self.word_wrap;
            for t in &mut self.tabs {
                t.cached_galley = None;
            }
            self.status_msg = format!(
                "Word wrap: {}",
                if self.word_wrap { "ON" } else { "OFF" }
            );
        }
        let (ctrl, shift) =
            ctx.input(|i| (i.modifiers.ctrl || i.modifiers.command, i.modifiers.shift));
        if !ctrl {
            return;
        }
        let alt = ctx.input(|i| i.modifiers.alt);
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
            self.code_font_size = (self.code_font_size + 1.0).min(24.0);
            for t in &mut self.tabs {
                t.cached_galley = None;
            }
            self.status_msg = format!("Font size: {:.0}px", self.code_font_size);
        } else if ctx.input(|i| i.key_pressed(Key::Minus)) {
            self.code_font_size = (self.code_font_size - 1.0).max(9.0);
            for t in &mut self.tabs {
                t.cached_galley = None;
            }
            self.status_msg = format!("Font size: {:.0}px", self.code_font_size);
        } else if ctx.input(|i| i.key_pressed(Key::Num0)) {
            self.code_font_size = 12.0;
            for t in &mut self.tabs {
                t.cached_galley = None;
            }
            self.status_msg = "Font size: 12px (reset)".to_string();
        } else if !shift && ctx.input(|i| i.key_pressed(Key::W)) {
            self.close_active_editor();
        } else if ctx.input(|i| i.key_pressed(Key::Tab)) {
            if !self.tabs.is_empty() {
                let cur = self.active_tab.unwrap_or(0);
                self.active_tab = Some((cur + 1) % self.tabs.len());
            }
        } else if !shift && ctx.input(|i| i.key_pressed(Key::K)) {
            self.show_palette = !self.show_palette;
            self.palette_query.clear();
            self.palette_selected = 0;
        } else if !shift && ctx.input(|i| i.key_pressed(Key::P)) {
            self.show_quick_open = !self.show_quick_open;
        } else if shift && !alt && ctx.input(|i| i.key_pressed(Key::S)) {
            self.save_all();
        } else if !shift && !alt && ctx.input(|i| i.key_pressed(Key::S)) {
            self.save_active();
        } else if !shift && !alt && ctx.input(|i| i.key_pressed(Key::B)) {
            self.left_panel_open = !self.left_panel_open;
        } else if !shift && ctx.input(|i| i.key_pressed(Key::J) || i.key_pressed(Key::Backtick)) {
            self.bottom_panel_open = !self.bottom_panel_open;
        } else if shift && !alt && ctx.input(|i| i.key_pressed(Key::N)) {
            self.spawn_empty_window();
        } else if !shift && ctx.input(|i| i.key_pressed(Key::O)) {
            if let Some(dir) = win32_snap::pick_folder("Open Folder") {
                self.open_project_folder(dir);
            }
        } else if shift && ctx.input(|i| i.key_pressed(Key::T)) {
            self.dev_tools.open = !self.dev_tools.open;
        } else if shift && ctx.input(|i| i.key_pressed(Key::Space)) {
            self.agent_focus_mode = !self.agent_focus_mode;
        } else if shift && ctx.input(|i| i.key_pressed(Key::A)) {
            self.right_panel_open = !self.right_panel_open;
        } else if shift && ctx.input(|i| i.key_pressed(Key::X)) {
            self.left_panel_open = true;
            self.left_tab = LeftTab::Extensions;
        } else if shift && ctx.input(|i| i.key_pressed(Key::F)) {
            self.left_panel_open = true;
            self.left_tab = LeftTab::Search;
        } else if !shift && !alt && ctx.input(|i| i.key_pressed(Key::F)) {
            self.show_find = !self.show_find;
        } else if !shift && ctx.input(|i| i.key_pressed(Key::G)) {
            self.show_goto_line = !self.show_goto_line;
        }
    }

    fn execute_palette_action(&mut self, action: &str) {
        match action {
            "Ask agent" => {
                self.right_panel_open = true;
                self.right_tab = RightTab::Agent;
            }
            "Go to file" => self.show_quick_open = true,
            "Run tests" => self.start_command("cargo test --workspace".to_string()),
            "New agent in worktree" => {
                let n = self.sessions.len() + 1;
                self.sessions.push(AgentSession {
                    name: format!("agent-{n}"),
                    worktree: format!("wt/task-{n}"),
                    status: AgentStatus::Working,
                });
                self.left_panel_open = true;
                self.left_tab = LeftTab::Agents;
            }
            "Toggle plan mode" => {
                self.agent_mode = if self.agent_mode == AgentMode::Act {
                    AgentMode::Plan
                } else {
                    AgentMode::Act
                };
            }
            "Restore checkpoint" => {
                if let Some(cp) = self.checkpoints.first().cloned() {
                    let (hunks, st) = self.backend.restore(&cp);
                    self.pending_hunks = hunks;
                    self.agent_status = st;
                    self.status_msg = format!("Restored {}", cp.label);
                }
            }
            "Refresh workspace" => self.refresh_workspace(),
            "Open folder..." => {
                if let Some(dir) = win32_snap::pick_folder("Open Project Folder") {
                    self.open_project_folder(dir);
                }
            }
            "Open folder in new window..." => {
                if let Some(dir) = win32_snap::pick_folder("Open Project in New Window") {
                    self.spawn_new_window(&dir);
                }
            }
            "New window" => {
                self.spawn_empty_window();
            }
            "Save active file" => self.save_active(),
            "Save all files" => self.save_all(),
            "Reveal active file in Explorer" => self.reveal_active_in_explorer(),
            "Open external terminal" => self.open_external_terminal(),
            "Open developer tools" => self.dev_tools.open = true,
            "Trim trailing whitespace" => self.trim_trailing_whitespace(),
            "Convert line endings to LF" => self.convert_line_endings(false),
            "Convert line endings to CRLF" => self.convert_line_endings(true),
            "Format active file" => self.format_active_file(),
            "Reload active file" => self.reload_active_file(),
            "Close all tabs" => {
                self.tabs.clear();
                self.active_tab = None;
            }
            "New folder..." => {
                self.left_panel_open = true;
                self.left_tab = LeftTab::Files;
                self.new_entry_kind = Some(true);
                self.new_entry_name.clear();
            }
            "Toggle minimap" => self.show_minimap = !self.show_minimap,
            "Toggle line numbers" => self.show_line_numbers = !self.show_line_numbers,
            "Find & replace" => self.show_find = !self.show_find,
            "Search project" => {
                self.left_panel_open = true;
                self.left_tab = LeftTab::Search;
            }
            "Extensions" => {
                self.left_panel_open = true;
                self.left_tab = LeftTab::Extensions;
            }
            "Go to line" => self.show_goto_line = true,
            "Toggle terminal" => self.bottom_panel_open = !self.bottom_panel_open,
            "Toggle agent panel" => self.right_panel_open = !self.right_panel_open,
            "Toggle focus mode" => self.focus_mode = !self.focus_mode,
            "Toggle agent focus mode" => self.agent_focus_mode = !self.agent_focus_mode,
            "Toggle word wrap" => {
                self.word_wrap = !self.word_wrap;
                for t in &mut self.tabs {
                    t.cached_galley = None;
                }
            }
            "Zoom in" => {
                self.code_font_size = (self.code_font_size + 1.0).min(24.0);
                for t in &mut self.tabs {
                    t.cached_galley = None;
                }
            }
            "Zoom out" => {
                self.code_font_size = (self.code_font_size - 1.0).max(9.0);
                for t in &mut self.tabs {
                    t.cached_galley = None;
                }
            }
            "Reset zoom" => self.set_font_size(12.0),
            "Preferences: Color Theme" => {
                self.refresh_vsx_themes();
                self.show_palette = false;
                self.open_quick_pick(ide_actions::QuickPickKind::Theme);
                return;
            }
            "Terminal: New Terminal" => {
                let ctx = self.ectx.clone();
                self.show_terminal_panel();
                self.terminals.new_session(&ctx, &self.root.clone(), None);
            }
            "Terminal: Select Default Profile" => {
                self.show_palette = false;
                self.open_quick_pick(ide_actions::QuickPickKind::TerminalProfile);
                return;
            }
            "Terminal: Run Selected Text" => {
                let ctx = self.ectx.clone();
                if let Some(t) = self.editor_selection_text(&ctx) {
                    self.run_in_terminal(&ctx, &t);
                }
            }
            "Terminal: Clear" => {
                if let Some(s) = self.terminals.active_mut() {
                    s.clear();
                }
            }
            "Tasks: Run Task" => {
                self.show_palette = false;
                self.open_quick_pick(ide_actions::QuickPickKind::Task);
                return;
            }
            "Tasks: Run Build Task" => {
                let ctx = self.ectx.clone();
                self.run_task_group(&ctx, ide_actions::TaskGroup::Build);
            }
            "Tasks: Run Test Task" => {
                let ctx = self.ectx.clone();
                self.run_task_group(&ctx, ide_actions::TaskGroup::Test);
            }
            "Tasks: Configure Tasks" => self.configure_tasks_json(),
            "Run: Run Active File" => {
                let ctx = self.ectx.clone();
                self.run_active_file(&ctx);
            }
            "Run: Run Project" => {
                let ctx = self.ectx.clone();
                self.run_project(&ctx);
            }
            "Run: Stop" => self.stop_running(),
            "Snippets: Insert Snippet" => {
                self.show_palette = false;
                self.open_quick_pick(ide_actions::QuickPickKind::Snippet);
                return;
            }
            "Go to Symbol in Editor" => {
                self.show_palette = false;
                self.open_quick_pick(ide_actions::QuickPickKind::Symbol);
                return;
            }
            "File: New Text File" => self.new_untitled_file(),
            "File: Open File..." => {
                if let Some(p) = win32_snap::pick_file("Open File") {
                    self.open_file(p);
                }
            }
            "File: Save As..." => self.save_active_as(),
            "File: Toggle Auto Save" => {
                self.auto_save = !self.auto_save;
                self.settings.set("auto_save", if self.auto_save { "1" } else { "0" });
                self.status_msg = format!("Auto Save: {}", if self.auto_save { "on" } else { "off" });
            }
            "Editor: Toggle Line Comment" => self.pending_editor_cmd = Some(ide_actions::EditorCmd::ToggleLineComment),
            "Editor: Toggle Block Comment" => self.pending_editor_cmd = Some(ide_actions::EditorCmd::ToggleBlockComment),
            "Editor: Sort Lines Ascending" => self.pending_editor_cmd = Some(ide_actions::EditorCmd::SortLines),
            "Editor: Transform to Uppercase" => self.pending_editor_cmd = Some(ide_actions::EditorCmd::UpperCase),
            "Editor: Transform to Lowercase" => self.pending_editor_cmd = Some(ide_actions::EditorCmd::LowerCase),
            "Agent: Create Steering File" => self.create_steering_file(),
            "Models: Load Local Model" => self.hub.quick_load_first(&mut self.selected_model),
            "Models: Unload Model" => self.hub.post_control("/control/stop", serde_json::json!({})),
            "Models: Manage Models" => {
                self.hub.show_models_tab = true;
self.hub.models_tab_focused = true;
                self.hub.refresh_local_models();
            }
            "Help: Keyboard Shortcuts" => self.show_shortcuts = true,
            "Help: Welcome" => self.show_welcome = true,
            "Help: About" => self.show_about = true,
            "Developer: Reload Snippets and Themes" => {
                self.snippets = snippets::SnippetIndex::load(&self.extensions.local_dir.join("vsx"), &self.root);
                self.refresh_vsx_themes();
                self.status_msg = format!("Loaded {} snippets, {} color themes", self.snippets.count(), self.vsx_themes.len());
            }
            _ => {}
        }
        self.show_palette = false;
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
        self.extensions.poll();
        self.first_frame(ctx);
        self.handle_shortcuts(ctx);
        self.handle_ide_shortcuts(ctx);
        self.tick_auto_save(ctx);
        if !self.terminals.sessions.is_empty() {
            self.terminals.poll();
        }

        if !self.snap_hook_installed {
            win32_snap::install("WinInfer Agent IDE");
            self.snap_hook_installed = true;
        }

        let win_w = ctx.screen_rect().width();
        let show_left = !self.focus_mode && !self.agent_focus_mode && self.left_panel_open;
        let show_right = !self.focus_mode
            && !self.agent_focus_mode
            && self.right_panel_open
            && win_w >= theme::AUTO_COLLAPSE_W;

        // Keep minimum center editor width so tabs, inline diff, and Terminal never crush.
        const MIN_CENTER_W: f32 = 480.0;
        let avail_side_w = (win_w - theme::RAIL_W - MIN_CENTER_W).max(0.0);
        const MIN_RIGHT_W: f32 = 312.0;
        if show_left && show_right {
            let max_left = (avail_side_w - MIN_RIGHT_W).max(180.0);
            self.left_panel_w = self.left_panel_w.clamp(180.0, max_left);
            let max_right = (avail_side_w - self.left_panel_w).max(MIN_RIGHT_W);
            self.right_panel_w = self.right_panel_w.clamp(MIN_RIGHT_W, max_right);
        } else if show_left {
            self.left_panel_w = self.left_panel_w.clamp(180.0, avail_side_w.max(180.0));
        } else if show_right {
            self.right_panel_w = self.right_panel_w.clamp(MIN_RIGHT_W, avail_side_w.max(MIN_RIGHT_W));
        }

        if self.pomo_running {
            let dt = self.pomo_last_tick.elapsed().as_secs_f64();
            self.pomo_last_tick = std::time::Instant::now();
            self.pomo_remaining_s = (self.pomo_remaining_s - dt).max(0.0);
            if self.pomo_remaining_s <= 0.0 {
                self.pomo_running = false;
                self.status_msg = "Focus timer complete!".to_string();
            }
            ctx.request_repaint_after(std::time::Duration::from_millis(500));
        } else {
            self.pomo_last_tick = std::time::Instant::now();
        }
        let show_gauges = (show_right && self.right_tab == RightTab::Agent) || self.agent_focus_mode;
        self.sys_stats_active.store(show_gauges, Ordering::Relaxed);
        if self.prefill_progress.is_some() {
            // Keep wgpu idle during heavy CUDA prefill (progress updates per chunk, not per frame).
            ctx.request_repaint_after(std::time::Duration::from_millis(80));
        } else if self.active_stream_rx.is_some() {
            // 40 FPS smoothly renders ~18-20 tok/s without stealing 17% GTX 1650 time slices.
            ctx.request_repaint_after(std::time::Duration::from_millis(25));
        } else if self.active_cmd_rx.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(16));
        } else if self.hub.is_active() {
            ctx.request_repaint_after(std::time::Duration::from_millis(250));
        } else if show_gauges {
            ctx.request_repaint_after(std::time::Duration::from_millis(1200));
        } else {
            ctx.request_repaint_after(std::time::Duration::from_secs(2));
        }

        // Focus mode uses solid base color (exact Figma `.focused` look, zero corner notch);
        // Normal IDE mode uses the cached smooth gradient backdrop.
        let full_rect = ctx.screen_rect();
        if self.agent_focus_mode {
            ctx.layer_painter(egui::LayerId::background()).rect_filled(
                full_rect,
                CornerRadius::ZERO,
                self.theme_preset.palette().0,
            );
        } else {
            theme::paint_backdrop_preset(
                ctx,
                &ctx.layer_painter(egui::LayerId::background()),
                full_rect,
                self.theme_preset,
            );
        }

        // 1. Custom Frameless Title Bar (Focus Mode exact Image 3 header vs Normal Mode IDE header)
        if self.agent_focus_mode {
            egui::TopBottomPanel::top("focus_title_bar")
                .exact_height(50.0)
                .show_separator_line(false)
                .frame(egui::Frame::new().inner_margin(Margin::symmetric(20, 4)))
                .show(ctx, |ui| {
                    let bar_rect = ui.max_rect();
                    let header_full = Rect::from_min_max(
                        full_rect.left_top(),
                        egui::pos2(full_rect.right(), bar_rect.bottom()),
                    );
                    ui.painter()
                        .rect_filled(header_full, CornerRadius::ZERO, self.theme_preset.palette().0);
                    ui.painter().line_segment(
                        [
                            egui::pos2(full_rect.left(), bar_rect.bottom()),
                            egui::pos2(full_rect.right(), bar_rect.bottom()),
                        ],
                        Stroke::new(1.0_f32, self.theme_preset.border_color()),
                    );
                    let drag_resp = ui.interact(
                        bar_rect,
                        ui.id().with("focus_title_drag"),
                        Sense::click_and_drag(),
                    );
                    if drag_resp.drag_started() {
                        ctx.send_viewport_cmd(ViewportCommand::StartDrag);
                    }
                    if drag_resp.double_clicked() {
                        let is_max = ctx.input(|i| i.viewport().maximized.unwrap_or(false));
                        ctx.send_viewport_cmd(ViewportCommand::Maximized(!is_max));
                    }

                    ui.horizontal_centered(|ui| {
                        // Left: exact Image 1 ribbon "W" logo + WinInfer | git-branch main
                        let (lr, _) =
                            ui.allocate_exact_size(egui::vec2(26.0, 20.0), Sense::hover());
                        icons::paint_wininfer_logo(
                            ui.painter(),
                            lr,
                            self.theme_preset.purple_color(),
                            self.theme_preset.accent_color(),
                        );
                        ui.add_space(2.0);
                        ui.label(
                            RichText::new("WinInfer")
                                .font(theme::ui_font(15.5))
                                .strong()
                                .color(theme::TEXT_PRIMARY()),
                        );
                        ui.add_space(6.0);
                        let (dv, _) =
                            ui.allocate_exact_size(egui::vec2(1.0, 18.0), Sense::hover());
                        ui.painter().line_segment(
                            [dv.center_top(), dv.center_bottom()],
                            Stroke::new(1.0_f32, self.theme_preset.border_color()),
                        );
                        ui.add_space(6.0);
                        draw_icon(ui, Icon::GitBranch, 13.0, theme::TEXT_MUTED());
                        ui.label(
                            RichText::new("main")
                                .font(theme::code_font(12.0))
                                .color(theme::TEXT_MUTED()),
                        );

                        // Right: inline CPU/RAM/GPU sparklines + Palette icon + Exit Focus [Esc]
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            // Window controls (frameless window): Close | Maximize/Restore | Minimize
                            ui.spacing_mut().item_spacing.x = 3.0;
                            let is_max = ctx.input(|i| i.viewport().maximized.unwrap_or(false));
                            if icon_button(
                                ui,
                                Icon::Close,
                                28.0,
                                13.0,
                                egui::Color32::TRANSPARENT,
                                theme::CLOSE_HOVER,
                                Stroke::NONE,
                                theme::TEXT_PRIMARY(),
                                6.0,
                            )
                            .on_hover_text("Close")
                            .clicked()
                            {
                                ctx.send_viewport_cmd(ViewportCommand::Close);
                            }
                            let max_resp = icon_button(
                                ui,
                                Icon::Copy,
                                28.0,
                                12.0,
                                egui::Color32::TRANSPARENT,
                                theme::WIN_CTRL_HOVER,
                                Stroke::NONE,
                                theme::TEXT_PRIMARY(),
                                6.0,
                            )
                            .on_hover_text(if is_max { "Restore" } else { "Maximize" });
                            win32_snap::update_max_button_rect(max_resp.rect, ctx.pixels_per_point());
                            if max_resp.clicked() {
                                ctx.send_viewport_cmd(ViewportCommand::Maximized(!is_max));
                            }
                            if icon_button(
                                ui,
                                Icon::Minus,
                                28.0,
                                13.0,
                                egui::Color32::TRANSPARENT,
                                theme::WIN_CTRL_HOVER,
                                Stroke::NONE,
                                theme::TEXT_PRIMARY(),
                                6.0,
                            )
                            .on_hover_text("Minimize")
                            .clicked()
                            {
                                ctx.send_viewport_cmd(ViewportCommand::Minimized(true));
                            }
                            ui.add_space(6.0);
                            let (dv, _) = ui.allocate_exact_size(egui::vec2(1.0, 20.0), Sense::hover());
                            ui.painter().line_segment(
                                [dv.center_top(), dv.center_bottom()],
                                Stroke::new(1.0_f32, theme::GLASS_BORDER()),
                            );
                            ui.add_space(6.0);
                            ui.spacing_mut().item_spacing.x = 12.0;
                            let (exit_r, exit_resp) =
                                ui.allocate_exact_size(egui::vec2(126.0, 32.0), Sense::click());
                            let bg = if exit_resp.hovered() {
                                theme::GLASS_FILL_SELECTED()
                            } else {
                                theme::DARK_RESOURCE_BG()
                            };
                            ui.painter().rect_filled(exit_r, CornerRadius::same(7), bg);
                            ui.painter().rect_stroke(
                                exit_r,
                                CornerRadius::same(7),
                                Stroke::new(0.8_f32, theme::GLASS_BORDER_BRIGHT()),
                                egui::StrokeKind::Inside,
                            );
                            icons::paint_icon(
                                ui.painter(),
                                Rect::from_center_size(
                                    egui::pos2(exit_r.left() + 14.0, exit_r.center().y),
                                    egui::vec2(13.0, 13.0),
                                ),
                                Icon::ArrowsMinimize,
                                theme::TEXT_PRIMARY(),
                            );
                            ui.painter().text(
                                egui::pos2(exit_r.left() + 26.0, exit_r.center().y),
                                egui::Align2::LEFT_CENTER,
                                "Exit Focus",
                                theme::ui_font(12.0),
                                theme::TEXT_PRIMARY(),
                            );
                            let esc_r = Rect::from_center_size(
                                egui::pos2(exit_r.right() - 18.0, exit_r.center().y),
                                egui::vec2(26.0, 18.0),
                            );
                            ui.painter().rect_filled(
                                esc_r,
                                CornerRadius::same(4),
                                theme::KEY_BADGE_BG(),
                            );
                            ui.painter().text(
                                esc_r.center(),
                                egui::Align2::CENTER_CENTER,
                                "Esc",
                                theme::ui_font(10.0),
                                theme::TEXT_MUTED(),
                            );
                            if exit_resp.hovered() {
                                ctx.set_cursor_icon(CursorIcon::PointingHand);
                            }
                            if exit_resp.clicked() {
                                self.agent_focus_mode = false;
                            }

                            if icon_button(
                                ui,
                                Icon::Palette,
                                28.0,
                                15.0,
                                egui::Color32::TRANSPARENT,
                                theme::WIN_CTRL_HOVER,
                                Stroke::NONE,
                                self.theme_preset.purple_color(),
                                6.0,
                            )
                            .on_hover_text("Color Theme")
                            .clicked()
                            {
                                self.show_themes_modal = !self.show_themes_modal;
                            }

                            focus_view::render_focus_header_stats(self, ui);
                        });
                    });
                });
        } else {
        egui::TopBottomPanel::top("title_bar")
            .exact_height(theme::TITLE_BAR_H)
            .show_separator_line(false)
            .frame(egui::Frame::new().inner_margin(Margin::symmetric(12, 4)))
            .show(ctx, |ui| {
                let bar_rect = ui.max_rect();
                let header_full = Rect::from_min_max(
                    full_rect.left_top(),
                    egui::pos2(full_rect.right(), bar_rect.bottom()),
                );
                theme::paint_bar_wash(ui.painter(), header_full, self.theme_preset);
                ui.painter().line_segment(
                    [
                        egui::pos2(full_rect.left(), bar_rect.bottom()),
                        egui::pos2(full_rect.right(), bar_rect.bottom()),
                    ],
                    Stroke::new(1.0_f32, theme::DIVIDER_SUBTLE()),
                );
                let drag_resp = ui.interact(
                    bar_rect,
                    ui.id().with("title_drag"),
                    Sense::click_and_drag(),
                );
                if drag_resp.drag_started() {
                    ctx.send_viewport_cmd(ViewportCommand::StartDrag);
                }
                if drag_resp.double_clicked() {
                    let is_max = ctx.input(|i| i.viewport().maximized.unwrap_or(false));
                    ctx.send_viewport_cmd(ViewportCommand::Maximized(!is_max));
                }

                ui.horizontal_centered(|ui| {
                    // Left exact two-tone folded ribbon "W" logo + WinInfer (Image 1)
                    let (lr, _) = ui.allocate_exact_size(egui::vec2(24.0, 19.0), Sense::hover());
                    icons::paint_wininfer_logo(
                        ui.painter(),
                        lr,
                        self.theme_preset.purple_color(),
                        self.theme_preset.accent_color(),
                    );
                    ui.add_space(2.0);
                    ui.label(
                        RichText::new("WinInfer")
                            .font(theme::ui_font(14.5))
                            .strong()
                            .color(theme::TEXT_PRIMARY()),
                    );
                    ui.add_space(6.0);
                    // VS Code-style File menu right in the title bar
                    ui.scope(|ui| {
                        let v = ui.visuals_mut();
                        v.widgets.inactive.weak_bg_fill = egui::Color32::TRANSPARENT;
                        v.widgets.inactive.bg_fill = egui::Color32::TRANSPARENT;
                        v.widgets.inactive.bg_stroke = Stroke::NONE;
                        v.widgets.hovered.weak_bg_fill = theme::GLASS_FILL_HOVER();
                        v.widgets.hovered.bg_fill = theme::GLASS_FILL_HOVER();
                        v.widgets.open.weak_bg_fill = theme::GLASS_FILL_STRONG();
                        v.widgets.open.bg_fill = theme::GLASS_FILL_STRONG();

                        let compact_menus = bar_rect.width() < 1120.0;
                        self.render_menu_bar(ui, ctx, compact_menus);
                    });

                    // Glass command bar pill — truly centered in the title bar
                    let menus_right = ui.min_rect().right() + 14.0;
                    let pill_space = (bar_rect.right() - 390.0 - menus_right).max(0.0);
                    let pill_w = 240.0_f32.min(pill_space);
                    let pill_cx = bar_rect
                        .center()
                        .x
                        .max(menus_right + pill_w / 2.0)
                        .min(bar_rect.right() - 390.0 - pill_w / 2.0);
                    let pill_rect = if pill_w >= 130.0 {
                        Rect::from_center_size(egui::pos2(pill_cx, bar_rect.center().y), egui::vec2(pill_w, 26.0))
                    } else {
                        Rect::NOTHING
                    };
                    let pill_resp =
                        ui.interact(pill_rect, ui.id().with("cmd_pill"), Sense::click());
                    let pill_fill = if pill_resp.hovered() {
                        theme::GLASS_FILL_STRONG()
                    } else {
                        theme::GLASS_FILL()
                    };
                    if pill_w >= 130.0 {
                    ui.painter().rect_filled(
                        pill_rect,
                        CornerRadius::same(theme::RADIUS_PILL),
                        pill_fill,
                    );
                    ui.painter().rect_stroke(
                        pill_rect,
                        CornerRadius::same(theme::RADIUS_PILL),
                        Stroke::new(1.0_f32, theme::GLASS_BORDER()),
                        egui::StrokeKind::Inside,
                    );
                    paint_icon(
                        ui.painter(),
                        Rect::from_center_size(
                            egui::pos2(pill_rect.left() + 16.0, pill_rect.center().y),
                            egui::vec2(14.0, 14.0),
                        ),
                        Icon::Sparkles,
                        theme::WARNING(),
                    );
                    ui.painter().text(
                        egui::pos2(pill_rect.left() + 30.0, pill_rect.center().y),
                        egui::Align2::LEFT_CENTER,
                        "Ask agent or search",
                        theme::ui_font(11.5),
                        theme::TEXT_BODY(),
                    );
                    let kbd_rect = Rect::from_center_size(
                        egui::pos2(pill_rect.right() - 28.0, pill_rect.center().y),
                        egui::vec2(40.0, 18.0),
                    );
                    ui.painter().rect_filled(
                        kbd_rect,
                        CornerRadius::same(5),
                        theme::GLASS_FILL_STRONG(),
                    );
                    ui.painter().text(
                        kbd_rect.center(),
                        egui::Align2::CENTER_CENTER,
                        "Ctrl K",
                        theme::ui_font(10.5),
                        theme::TEXT_PRIMARY(),
                    );
                    }
                    if pill_resp.hovered() {
                        ctx.set_cursor_icon(CursorIcon::PointingHand);
                    }
                    if pill_resp.clicked() {
                        self.show_palette = true;
                        self.palette_query.clear();
                        self.palette_selected = 0;
                    }

                    // Right group: Settings | green Run | divider | flat window controls
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 3.0;
                        let is_max = ctx.input(|i| i.viewport().maximized.unwrap_or(false));
                        let none_st = Stroke::NONE;

                        if icon_button(
                            ui,
                            Icon::Close,
                            26.0,
                            13.0,
                            egui::Color32::TRANSPARENT,
                            theme::CLOSE_HOVER,
                            none_st,
                            theme::TEXT_PRIMARY(),
                            6.0,
                        )
                        .on_hover_text("Close")
                        .clicked()
                        {
                            ctx.send_viewport_cmd(ViewportCommand::Close);
                        }
                        let max_resp = icon_button(
                            ui,
                            Icon::Copy,
                            26.0,
                            12.0,
                            egui::Color32::TRANSPARENT,
                            theme::WIN_CTRL_HOVER,
                            none_st,
                            theme::TEXT_PRIMARY(),
                            6.0,
                        )
                        .on_hover_text(if is_max {
                            "Restore"
                        } else {
                            "Maximize"
                        });
                        win32_snap::update_max_button_rect(max_resp.rect, ctx.pixels_per_point());
                        if max_resp.clicked() {
                            ctx.send_viewport_cmd(ViewportCommand::Maximized(!is_max));
                        }
                        if icon_button(
                            ui,
                            Icon::Minus,
                            26.0,
                            13.0,
                            egui::Color32::TRANSPARENT,
                            theme::WIN_CTRL_HOVER,
                            none_st,
                            theme::TEXT_PRIMARY(),
                            6.0,
                        )
                        .on_hover_text("Minimize")
                        .clicked()
                        {
                            ctx.send_viewport_cmd(ViewportCommand::Minimized(true));
                        }
                        if icon_button(
                            ui,
                            Icon::SidebarRight,
                            26.0,
                            14.0,
                            if show_right {
                                theme::WIN_CTRL_ACTIVE
                            } else {
                                egui::Color32::TRANSPARENT
                            },
                            theme::WIN_CTRL_HOVER,
                            none_st,
                            theme::TEXT_PRIMARY(),
                            6.0,
                        )
                        .on_hover_text("Toggle Agent Panel (Ctrl+Shift+A)")
                        .clicked()
                        {
                            self.right_panel_open = !self.right_panel_open;
                        }
                        if icon_button(
                            ui,
                            Icon::PanelBottom,
                            26.0,
                            14.0,
                            if self.bottom_panel_open {
                                theme::WIN_CTRL_ACTIVE
                            } else {
                                egui::Color32::TRANSPARENT
                            },
                            theme::WIN_CTRL_HOVER,
                            none_st,
                            theme::TEXT_PRIMARY(),
                            6.0,
                        )
                        .on_hover_text("Toggle Terminal Panel (Ctrl+J)")
                        .clicked()
                        {
                            self.bottom_panel_open = !self.bottom_panel_open;
                            self.terminal_max = false;
                        }
                        if icon_button(
                            ui,
                            Icon::SidebarLeft,
                            26.0,
                            14.0,
                            if show_left {
                                theme::WIN_CTRL_ACTIVE
                            } else {
                                egui::Color32::TRANSPARENT
                            },
                            theme::WIN_CTRL_HOVER,
                            none_st,
                            theme::TEXT_PRIMARY(),
                            6.0,
                        )
                        .on_hover_text("Toggle Primary Sidebar (Ctrl+B)")
                        .clicked()
                        {
                            self.left_panel_open = !self.left_panel_open;
                        }

                        // Thin vertical divider
                        let (div_r, _) =
                            ui.allocate_exact_size(egui::vec2(10.0, 16.0), Sense::hover());
                        ui.painter().line_segment(
                            [
                                egui::pos2(div_r.center().x, div_r.top()),
                                egui::pos2(div_r.center().x, div_r.bottom()),
                            ],
                            Stroke::new(1.0_f32, theme::GLASS_BORDER()),
                        );

                        // Exact Figma Make split gradient `▶ Run | ⌄` capsule (`radius 8`, smooth corner arcs)
                        let (cap_r, _) =
                            ui.allocate_exact_size(egui::vec2(98.0, 28.0), Sense::hover());
                        let split_x = cap_r.right() - 28.0;
                        let run_half = Rect::from_min_max(cap_r.min, egui::pos2(split_x, cap_r.bottom()));
                        let drop_half = Rect::from_min_max(egui::pos2(split_x, cap_r.top()), cap_r.max);
                        let run_resp = ui.interact(run_half, ui.id().with("run_main_btn"), Sense::click());
                        let drop_resp = ui.interact(drop_half, ui.id().with("run_drop_btn"), Sense::click());
                        theme::paint_glow_pill(
                            ui.painter(),
                            cap_r,
                            8,
                            self.theme_preset,
                            run_resp.hovered() || drop_resp.hovered() || self.run_menu_open,
                        );
                        // Subtle per-half hover feedback
                        if run_resp.hovered() {
                            ui.painter().rect_filled(
                                run_half,
                                CornerRadius {
                                    nw: 8,
                                    ne: 0,
                                    sw: 8,
                                    se: 0,
                                },
                                theme::WIN_CTRL_HOVER,
                            );
                        } else if drop_resp.hovered() || self.run_menu_open {
                            ui.painter().rect_filled(
                                drop_half,
                                CornerRadius {
                                    nw: 0,
                                    ne: 8,
                                    sw: 0,
                                    se: 8,
                                },
                                theme::WIN_CTRL_HOVER,
                            );
                        }
                        // Crisp full-height hairline divider between Run and chevron
                        ui.painter().line_segment(
                            [egui::pos2(split_x, cap_r.top() + 1.0), egui::pos2(split_x, cap_r.bottom() - 1.0)],
                            Stroke::new(1.0_f32, theme::PILL_DIVIDER),
                        );
                        // Balanced play triangle + crisp "Run"
                        let tri_c = egui::pos2(run_half.left() + 19.0, run_half.center().y);
                        ui.painter().add(egui::Shape::convex_polygon(
                            vec![
                                egui::pos2(tri_c.x - 3.5, tri_c.y - 4.6),
                                egui::pos2(tri_c.x + 4.8, tri_c.y),
                                egui::pos2(tri_c.x - 3.5, tri_c.y + 4.6),
                            ],
                            theme::ACCENT_PILL_TEXT(),
                            Stroke::NONE,
                        ));
                        ui.painter().text(
                            egui::pos2(run_half.left() + 31.0, run_half.center().y),
                            egui::Align2::LEFT_CENTER,
                            "Run",
                            theme::ui_font(12.5),
                            theme::ACCENT_PILL_TEXT(),
                        );
                        paint_icon(
                            ui.painter(),
                            Rect::from_center_size(drop_half.center(), egui::vec2(12.0, 12.0)),
                            Icon::ChevronDown,
                            theme::ACCENT_PILL_TEXT(),
                        );
                        let drop_hovered = drop_resp.hovered();
                        if run_resp.hovered() || drop_hovered {
                            ctx.set_cursor_icon(CursorIcon::PointingHand);
                        }
                        if run_resp.on_hover_text("Run project (F5) — Ctrl+F5 runs the active file").clicked() {
                            self.run_menu_open = false;
                            self.run_project(ctx);
                        }
                        if drop_resp.on_hover_text("Run options").clicked() {
                            self.run_menu_open = !self.run_menu_open;
                        }
                        let run_popup_anchor = egui::pos2(cap_r.right() - 238.0, cap_r.bottom() + 8.0);
                        if self.run_menu_open {
                            let mut picked_cmd: Option<&str> = None;
                            let area_resp = egui::Area::new(egui::Id::new("run_dropdown_popup"))
                                .order(egui::Order::Foreground)
                                .fixed_pos(run_popup_anchor)
                                .show(ctx, |ui| {
                                    egui::Frame::new()
                                        .fill(self.theme_preset.panel_color())
                                        .stroke(Stroke::new(1.0_f32, self.theme_preset.border_color()))
                                        .corner_radius(CornerRadius::same(10))
                                        .shadow(egui::Shadow {
                                            offset: [0, 10],
                                            blur: 24,
                                            spread: 0,
                                            color: theme::DARK_RESOURCE_BG(),
                                        })
                                        .inner_margin(Margin::symmetric(8, 8))
                                        .show(ui, |ui| {
                                            ui.set_width(220.0);
                                            ui.spacing_mut().item_spacing.y = 2.0;
                                            for (label, cmd) in [
                                                ("Run Project   F5", "@run"),
                                                ("Run Active File   Ctrl+F5", "@file"),
                                                ("Run Build Task   Ctrl+Shift+B", "@build"),
                                                ("Run Test Task", "@test"),
                                                ("Run Task...", "@pick"),
                                                ("Stop   Shift+F5", "@stop"),
                                            ] {
                                                let (ir, resp) = ui.allocate_exact_size(
                                                    egui::vec2(ui.available_width(), 30.0),
                                                    Sense::click(),
                                                );
                                                if resp.hovered() {
                                                    ui.painter().rect_filled(
                                                        ir,
                                                        CornerRadius::same(6),
                                                        theme::GLASS_FILL_HOVER(),
                                                    );
                                                    ctx.set_cursor_icon(CursorIcon::PointingHand);
                                                }
                                                ui.painter().text(
                                                    egui::pos2(ir.left() + 10.0, ir.center().y),
                                                    egui::Align2::LEFT_CENTER,
                                                    label,
                                                    theme::ui_font(12.5),
                                                    theme::TEXT_PRIMARY(),
                                                );
                                                if resp.clicked() {
                                                    picked_cmd = Some(cmd);
                                                }
                                            }
                                        });
                                });
                            if let Some(cmd) = picked_cmd {
                                self.run_menu_open = false;
                                match cmd {
                                    "@run" => self.run_project(ctx),
                                    "@file" => self.run_active_file(ctx),
                                    "@build" => self.run_task_group(ctx, ide_actions::TaskGroup::Build),
                                    "@test" => self.run_task_group(ctx, ide_actions::TaskGroup::Test),
                                    "@pick" => self.open_quick_pick(ide_actions::QuickPickKind::Task),
                                    "@stop" => self.stop_running(),
                                    other => self.start_command(other.to_string()),
                                }
                            } else if ctx.input(|i| i.pointer.any_click())
                                && !drop_hovered
                                && !area_resp.response.hovered()
                            {
                                self.run_menu_open = false;
                            }
                        }

                        ui.add_space(6.0);
                        // Square Agent Focus toggle icon button (`[ ⤢ ]`)
                        if icon_button(
                            ui,
                            Icon::Scan,
                            30.0,
                            14.0,
                            if self.agent_focus_mode {
                                theme::GLASS_FILL_ACTIVE()
                            } else {
                                theme::DARK_CODE_BOX()
                            },
                            theme::GLASS_FILL_HOVER(),
                            Stroke::new(1.0_f32, self.theme_preset.border_color()),
                            self.theme_preset.purple_color(),
                            7.0,
                        )
                        .on_hover_text("Agent Focus (Ctrl+Shift+Space)")
                        .clicked()
                        {
                            self.agent_focus_mode = !self.agent_focus_mode;
                        }

                        ui.add_space(6.0);
                        // Palette theme toggle icon button
                        if icon_button(
                            ui,
                            Icon::Palette,
                            28.0,
                            15.0,
                            egui::Color32::TRANSPARENT,
                            theme::WIN_CTRL_HOVER,
                            Stroke::NONE,
                            self.theme_preset.purple_color(),
                            7.0,
                        )
                        .on_hover_text("Color Theme (Twilight / Lagoon / Rosewood)")
                        .clicked()
                        {
                            self.show_themes_modal = !self.show_themes_modal;
                        }

                        // Top-bar live tok/s speedometer pill (always visible at a glance)
                        ui.add_space(6.0);
                        let (live_tps, is_streaming) = match self.stream_first_tok_at {
                            Some(t0) if self.active_stream_rx.is_some() && self.stream_tok_count > 0 => {
                                let secs = t0.elapsed().as_secs_f64().max(0.05);
                                (self.stream_tok_count as f64 / secs, true)
                            }
                            _ => (self.hub.status.tok_s_last.max(self.last_tok_s), false),
                        };
                        let tps_color = if live_tps >= 15.0 {
                            theme::SUCCESS()
                        } else if live_tps >= 10.0 {
                            theme::WARNING()
                        } else if live_tps > 0.0 {
                            theme::REMOVED()
                        } else {
                            theme::TEXT_MUTED()
                        };
                        let tps_text = if live_tps > 0.0 {
                            if is_streaming {
                                format!("● {live_tps:.1} tok/s")
                            } else {
                                format!("{live_tps:.1} tok/s")
                            }
                        } else {
                            "— tok/s".to_string()
                        };
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(tps_text)
                                        .font(theme::code_font(11.0))
                                        .color(tps_color),
                                )
                                .fill(theme::DARK_CODE_BOX())
                                .stroke(Stroke::new(1.0_f32, theme::GLASS_BORDER()))
                                .corner_radius(CornerRadius::same(7))
                                .min_size(egui::vec2(0.0, 26.0)),
                            )
                            .on_hover_text("Token generation speed (click to open Models Hub)")
                            .clicked()
                        {
                            self.hub.show_models_tab = true;
self.hub.models_tab_focused = true;
                            self.hub.models_tab_focused = true;
                        }
                    });
                });
            });
        }

        // 9. Status Bar (20px)
        let (hunk_files, hunk_add, hunk_rem) = hunk_totals(&self.pending_hunks);
        egui::TopBottomPanel::bottom("status_bar")
            .exact_height(theme::STATUS_BAR_H)
            .show_separator_line(false)
            .frame(egui::Frame::new().inner_margin(Margin::symmetric(12, 2)))
            .show(ctx, |ui| {
                let sb_rect = ui.max_rect();
                let sb_full = Rect::from_min_max(
                    egui::pos2(full_rect.left(), sb_rect.top()),
                    full_rect.right_bottom(),
                );
                theme::paint_bar_wash(ui.painter(), sb_full, self.theme_preset);
                ui.painter().line_segment(
                    [
                        egui::pos2(full_rect.left(), sb_rect.top()),
                        egui::pos2(full_rect.right(), sb_rect.top()),
                    ],
                    Stroke::new(1.0_f32, theme::DIVIDER_SUBTLE()),
                );
                ui.horizontal_centered(|ui| {
                    draw_icon(ui, Icon::GitBranch, 12.0, theme::PURPLE());
                    if ui
                        .add(
                            egui::Label::new(
                                RichText::new(if !self.has_folder {
                                    "No folder"
                                } else if !self.git_map.is_empty() || hunk_files > 0 {
                                    "main*"
                                } else {
                                    "main"
                                })
                                .font(theme::ui_font(11.0))
                                .color(theme::PURPLE()),
                            )
                            .sense(Sense::click()),
                        )
                        .on_hover_text("Open Source Control")
                        .clicked()
                    {
                        self.left_panel_open = true;
                        self.left_tab = LeftTab::Git;
                    }
                    ui.add_space(8.0);
                    if ui
                        .add(
                            egui::Label::new(
                                RichText::new(format!("{} problems", self.problems.len()))
                                    .font(theme::ui_font(11.0))
                                    .color(if self.problems.is_empty() {
                                        theme::TEXT_MUTED()
                                    } else {
                                        theme::WARNING()
                                    }),
                            )
                            .sense(Sense::click()),
                        )
                        .on_hover_text("Open Problems panel")
                        .clicked()
                    {
                        self.bottom_panel_open = true;
                        self.bottom_tab = BottomTab::Problems;
                    }
                    ui.add_space(8.0);
                    ui.label(
                        RichText::new(format!(
                            "{} {}",
                            self.git_map.len() + hunk_files,
                            if self.git_map.len() + hunk_files == 1 {
                                "change"
                            } else {
                                "changes"
                            }
                        ))
                        .font(theme::ui_font(11.0))
                        .color(theme::WARNING()),
                    );
                    let done_steps = self
                        .plan_steps
                        .iter()
                        .filter(|s| s.state == StepState::Done)
                        .count();
                    ui.add_space(8.0);
                    ui.label(
                        RichText::new(format!(
                            "Agent: {}/{} steps ({})",
                            done_steps,
                            self.plan_steps.len(),
                            self.agent_status.label()
                        ))
                        .font(theme::ui_font(11.0))
                        .color(theme::TEXT_BODY()),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if icon_button(
                            ui,
                            Icon::Bell,
                            18.0,
                            12.0,
                            egui::Color32::TRANSPARENT,
                            theme::GLASS_FILL_HOVER(),
                            Stroke::NONE,
                            if self.pending_hunks.is_empty() {
                                theme::TEXT_MUTED()
                            } else {
                                theme::PURPLE()
                            },
                            4.0,
                        )
                        .on_hover_text("Review agent edits")
                        .clicked()
                        {
                            self.show_review_modal = !self.show_review_modal;
                        }
                        ui.add_space(6.0);
                        let bk_label = if self.hub.status.tok_s_last > 0.0 && self.hub.status.reachable {
                            format!("{} · {:.1} tok/s", self.hub.status.short_label(), self.hub.status.tok_s_last)
                        } else {
                            self.hub.status.short_label().to_string()
                        };
                        let bk_col = if !self.hub.status.reachable {
                            theme::TEXT_MUTED()
                        } else if self.hub.status.state == "ready" {
                            theme::SUCCESS()
                        } else if self.hub.status.state == "error" {
                            theme::REMOVED()
                        } else {
                            self.theme_preset.warn_color()
                        };
                        if ui
                            .add(
                                egui::Label::new(
                                    RichText::new(bk_label)
                                        .font(theme::ui_font(10.5))
                                        .color(bk_col),
                                )
                                .sense(Sense::click()),
                            )
                            .on_hover_text("Open Models Hub / Backend control")
                            .clicked()
                        {
                            self.hub.show_models_tab = true;
self.hub.models_tab_focused = true;
                            self.hub.refresh_local_models();
                        }
                        if let Some(ref dl) = self.hub.status.active_download {
                            if !dl.done && dl.error.is_none() && dl.total_bytes > 0 {
                                let pct = (dl.bytes_done as f64 / dl.total_bytes as f64 * 100.0) as u32;
                                let mb = dl.speed_bps as f64 / (1024.0 * 1024.0);
                                ui.add_space(6.0);
                                if ui
                                    .add(
                                        egui::Label::new(
                                            RichText::new(format!("{pct}% · {mb:.1} MB/s"))
                                                .font(theme::ui_font(10.5))
                                                .color(self.theme_preset.purple_color()),
                                        )
                                        .sense(Sense::click()),
                                    )
                                    .on_hover_text("View download in Models Hub")
                                    .clicked()
                                {
                                    self.hub.show_models_tab = true;
self.hub.models_tab_focused = true;
                                }
                            }
                        }
                        ui.add_space(6.0);
                        if ui
                            .add(
                                egui::Label::new(
                                    RichText::new("WinInfer")
                                        .font(theme::ui_font(10.5))
                                        .color(self.theme_preset.purple_color()),
                                )
                                .sense(Sense::click()),
                            )
                            .on_hover_text("Toggle Agent panel")
                            .clicked()
                        {
                            self.right_panel_open = !self.right_panel_open;
                        }
                        ui.add_space(8.0);
                        ui.label(
                            RichText::new("UTF-8")
                                .font(theme::ui_font(11.0))
                                .color(theme::TEXT_MUTED()),
                        );
                        ui.add_space(8.0);
                        ui.label(
                            RichText::new("LF")
                                .font(theme::ui_font(11.0))
                                .color(theme::TEXT_MUTED()),
                        );
                        ui.add_space(8.0);
                        ui.label(
                            RichText::new("Spaces: 4")
                                .font(theme::ui_font(11.0))
                                .color(theme::TEXT_MUTED()),
                        );
                        ui.add_space(8.0);
                        ui.label(
                            RichText::new("Rust Analyzer")
                                .font(theme::ui_font(10.5))
                                .color(theme::SUCCESS()),
                        );
                        ui.add_space(8.0);
                        let wrap_lbl = if self.word_wrap { "Wrap: ON" } else { "Wrap: OFF" };
                        if ui
                            .add(
                                egui::Label::new(
                                    RichText::new(wrap_lbl)
                                        .font(theme::ui_font(10.5))
                                        .color(if self.word_wrap {
                                            theme::SUCCESS()
                                        } else {
                                            theme::TEXT_MUTED()
                                        }),
                                )
                                .sense(Sense::click()),
                            )
                            .on_hover_text("Toggle Word Wrap (Alt+Z)")
                            .clicked()
                        {
                            self.word_wrap = !self.word_wrap;
                            for t in &mut self.tabs {
                                t.cached_galley = None;
                            }
                        }
                        if (self.code_font_size - 12.0).abs() > 0.1 {
                            ui.add_space(8.0);
                            if ui
                                .add(
                                    egui::Label::new(
                                        RichText::new(format!("{:.0}px", self.code_font_size))
                                            .font(theme::ui_font(10.5))
                                            .color(theme::WARNING()),
                                    )
                                    .sense(Sense::click()),
                                )
                                .on_hover_text("Click to reset font size (Ctrl+0)")
                                .clicked()
                            {
                                self.code_font_size = 12.0;
                                for t in &mut self.tabs {
                                    t.cached_galley = None;
                                }
                            }
                        }
                        if let Some(idx) = self.active_tab {
                            let tab = &self.tabs[idx];
                            let (ln, col) = self.caret_line_col;
                            ui.add_space(8.0);
                            ui.label(
                                RichText::new(tab.lang.display_name())
                                    .font(theme::ui_font(11.0))
                                    .color(theme::TEXT_MUTED()),
                            );
                            ui.add_space(8.0);
                            ui.label(
                                RichText::new(format!("Ln {ln}, Col {col}"))
                                    .font(theme::ui_font(11.0))
                                    .color(theme::TEXT_MUTED()),
                            );
                        }
                    });
                });
            });

        // 2a. Figma Make Vertical Activity Bar (`rail`, 50px wide)
        let mut rail_right = full_rect.left();
        if !self.focus_mode && !self.agent_focus_mode {
            let dirty_count = self.git_map.len() + hunk_files;
            let rail_resp = egui::SidePanel::left("activity_rail")
                .exact_width(theme::RAIL_W)
                .show_separator_line(false)
                .frame(
                    egui::Frame::new()
                        .fill(theme::RAIL_BG())
                        .inner_margin(Margin::symmetric(6, 10)),
                )
                .show(ctx, |ui| {
                    let rr = ui.max_rect();
                    ui.painter().line_segment(
                        [
                            egui::pos2(rr.right(), full_rect.top() + theme::TITLE_BAR_H),
                            egui::pos2(rr.right(), full_rect.bottom() - theme::STATUS_BAR_H),
                        ],
                        Stroke::new(1.0_f32, theme::DIVIDER_SUBTLE()),
                    );
                    ui.vertical_centered(|ui| {
                        ui.spacing_mut().item_spacing.y = 6.0;
                        for (icon, tab, tip) in [
                            (Icon::Files, LeftTab::Files, "Explorer"),
                            (Icon::Search, LeftTab::Search, "Search (Ctrl+Shift+F)"),
                            (Icon::GitBranch, LeftTab::Git, "Source Control"),
                            (Icon::BugPlay, LeftTab::RunDebug, "Run and Debug"),
                            (Icon::Blocks, LeftTab::Extensions, "Extensions"),
                            (Icon::Robot, LeftTab::Agents, "Agents"),
                            (Icon::FileCode, LeftTab::Outline, "Outline"),
                        ] {
                            let act = show_left && self.left_tab == tab;
                            let bg = if act {
                                theme::GLASS_FILL_ACTIVE()
                            } else {
                                egui::Color32::TRANSPARENT
                            };
                            let fg = if act {
                                self.theme_preset.purple_color()
                            } else {
                                theme::TEXT_MUTED()
                            };
                            let resp = icon_button(
                                ui,
                                icon,
                                38.0,
                                18.0,
                                bg,
                                theme::GLASS_FILL_HOVER(),
                                Stroke::NONE,
                                fg,
                                10.0,
                            )
                            .on_hover_text(tip);
                            if tab == LeftTab::Git && dirty_count > 0 {
                                let bc = egui::pos2(resp.rect.right() - 6.0, resp.rect.bottom() - 6.0);
                                ui.painter().circle_filled(bc, 7.5, self.theme_preset.accent_color());
                                ui.painter().text(
                                    bc,
                                    egui::Align2::CENTER_CENTER,
                                    dirty_count.min(99).to_string(),
                                    theme::ui_font(9.0),
                                    theme::TEXT_PRIMARY(),
                                );
                            }
                            if resp.clicked() {
                                if act {
                                    self.left_panel_open = false;
                                } else {
                                    self.left_panel_open = true;
                                    self.left_tab = tab;
                                }
                            }
                        }

                        ui.with_layout(Layout::bottom_up(Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.y = 6.0;
                            if icon_button(
                                ui,
                                Icon::Settings,
                                38.0,
                                18.0,
                                egui::Color32::TRANSPARENT,
                                theme::GLASS_FILL_HOVER(),
                                Stroke::NONE,
                                theme::TEXT_MUTED(),
                                10.0,
                            )
                            .on_hover_text("Settings")
                            .clicked()
                            {
                                self.show_settings = !self.show_settings;
                            }
                            if icon_button(
                                ui,
                                Icon::Sparkles,
                                38.0,
                                18.0,
                                egui::Color32::TRANSPARENT,
                                theme::GLASS_FILL_HOVER(),
                                Stroke::NONE,
                                theme::PURPLE(),
                                10.0,
                            )
                            .on_hover_text("Agent Focus Mode (Ctrl+Shift+Space)")
                            .clicked()
                            {
                                self.agent_focus_mode = true;
                            }
                        });
                    });
                });
            rail_right = rail_resp.response.rect.right();
        }

        // 2b. Left Glass Panel (Explorer / Search / Git / Agents / Outline)
        if show_left {
            let active_path = self.active_tab.map(|i| self.tabs[i].path.clone());
            let left_resp = egui::SidePanel::left("left_panel")
                .exact_width(self.left_panel_w)
                .show_separator_line(false)
                .frame(egui::Frame::new().inner_margin(Margin {
                    left: 6,
                    right: 4,
                    top: 6,
                    bottom: 6,
                }))
                .show(ctx, |ui| {
                    theme::glass_frame().show(ui, |ui| {
                        ui.set_height(ui.available_height());

                        match self.left_tab {
                            LeftTab::Files => {
                                // VS Code-style EXPLORER toolbar header
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new("EXPLORER")
                                            .font(theme::ui_font(10.0))
                                            .color(theme::TEXT_MUTED()),
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        ui.spacing_mut().item_spacing.x = 2.0;
                                        if icon_button(
                                            ui,
                                            Icon::Folder,
                                            20.0,
                                            12.0,
                                            egui::Color32::TRANSPARENT,
                                            theme::GLASS_FILL_HOVER(),
                                            Stroke::NONE,
                                            theme::TEXT_MUTED(),
                                            4.0,
                                        )
                                        .on_hover_text("Open Folder... (Ctrl+O)")
                                        .clicked()
                                        {
                                            if let Some(dir) =
                                                win32_snap::pick_folder("Open Folder")
                                            {
                                                self.open_project_folder(dir);
                                            }
                                        }
                                        if icon_button(
                                            ui,
                                            Icon::Copy,
                                            20.0,
                                            11.0,
                                            egui::Color32::TRANSPARENT,
                                            theme::GLASS_FILL_HOVER(),
                                            Stroke::NONE,
                                            theme::TEXT_MUTED(),
                                            4.0,
                                        )
                                        .on_hover_text("New Window (Ctrl+Shift+N)")
                                        .clicked()
                                        {
                                            self.spawn_empty_window();
                                        }
                                        if icon_button(
                                            ui,
                                            Icon::ChevronRight,
                                            20.0,
                                            12.0,
                                            egui::Color32::TRANSPARENT,
                                            theme::GLASS_FILL_HOVER(),
                                            Stroke::NONE,
                                            theme::TEXT_MUTED(),
                                            4.0,
                                        )
                                        .on_hover_text("Collapse Folders in Explorer")
                                        .clicked()
                                        {
                                            for e in &self.entries {
                                                if e.is_dir {
                                                    self.collapsed_dirs.insert(e.rel_path.clone());
                                                }
                                            }
                                        }
                                        if icon_button(
                                            ui,
                                            Icon::FolderPlus,
                                            20.0,
                                            12.0,
                                            egui::Color32::TRANSPARENT,
                                            theme::GLASS_FILL_HOVER(),
                                            Stroke::NONE,
                                            theme::TEXT_MUTED(),
                                            4.0,
                                        )
                                        .on_hover_text("New Folder...")
                                        .clicked()
                                        {
                                            self.new_entry_kind = Some(true);
                                            self.new_entry_parent = None;
                                            self.new_entry_name.clear();
                                        }
                                        if icon_button(
                                            ui,
                                            Icon::FileText,
                                            20.0,
                                            12.0,
                                            egui::Color32::TRANSPARENT,
                                            theme::GLASS_FILL_HOVER(),
                                            Stroke::NONE,
                                            theme::TEXT_MUTED(),
                                            4.0,
                                        )
                                        .on_hover_text("New File...")
                                        .clicked()
                                        {
                                            self.new_entry_kind = Some(false);
                                            self.new_entry_parent = None;
                                            self.new_entry_name.clear();
                                        }
                                    });
                                });

                                // VS Code-style empty state when launched via File -> New Window (--empty)
                                if !self.has_folder {
                                    ui.add_space(10.0);
                                    ui.label(
                                        RichText::new("NO FOLDER OPENED")
                                            .font(theme::ui_font(10.0))
                                            .strong()
                                            .color(theme::TEXT_MUTED()),
                                    );
                                    ui.add_space(6.0);
                                    ui.label(
                                        RichText::new("You have not yet opened a folder.")
                                            .font(theme::ui_font(11.0))
                                            .color(theme::TEXT_MUTED()),
                                    );
                                    ui.add_space(8.0);
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new("Open Folder")
                                                    .font(theme::ui_font(11.5))
                                                    .color(theme::ACCENT_PILL_TEXT()),
                                            )
                                            .fill(self.theme_preset.accent_color())
                                            .min_size(egui::vec2(ui.available_width(), 28.0)),
                                        )
                                        .clicked()
                                    {
                                        if let Some(dir) =
                                            win32_snap::pick_folder("Open Project Folder")
                                        {
                                            self.open_project_folder(dir);
                                        }
                                    }
                                    if !self.recent_projects.is_empty() {
                                        ui.add_space(12.0);
                                        ui.label(
                                            RichText::new("RECENT")
                                                .font(theme::ui_font(9.5))
                                                .color(theme::TEXT_DIM()),
                                        );
                                        ui.add_space(2.0);
                                        let recents = self.recent_projects.clone();
                                        for rdir in recents {
                                            let rname = rdir
                                                .file_name()
                                                .map(|n| n.to_string_lossy().to_string())
                                                .unwrap_or_else(|| rdir.display().to_string());
                                            if ui
                                                .selectable_label(false, truncate_chars(&rname, 22))
                                                .on_hover_text(rdir.display().to_string())
                                                .clicked()
                                            {
                                                self.open_project_folder(rdir);
                                            }
                                        }
                                    }
                                } else {
                                // VS Code-style bold uppercase project root row
                                let proj_name = self
                                    .root
                                    .file_name()
                                    .map(|n| n.to_string_lossy().to_ascii_uppercase())
                                    .unwrap_or_else(|| self.root.to_string_lossy().to_string());
                                ui.label(
                                    RichText::new(truncate_chars(&proj_name, 24))
                                        .font(theme::ui_font(10.5))
                                        .strong()
                                        .color(theme::TEXT_PRIMARY()),
                                );

                                // Inline New File / Folder input (Enter creates, Esc cancels)
                                if let Some(is_dir) = self.new_entry_kind {
                                    let parent_rel = self.new_entry_parent.clone();
                                    if let Some(ref p) = parent_rel {
                                        ui.label(
                                            RichText::new(format!("in {p}/"))
                                                .font(theme::code_font(9.5))
                                                .color(theme::TEXT_DIM()),
                                        );
                                    }
                                    let resp = ui.add(
                                        TextEdit::singleline(&mut self.new_entry_name)
                                            .text_color(theme::TEXT_PRIMARY())
                                            .hint_text(
                                                RichText::new(if is_dir {
                                                    "new folder name..."
                                                } else {
                                                    "new file name..."
                                                })
                                                .color(theme::TEXT_MUTED()),
                                            ),
                                    );
                                    resp.request_focus();
                                    if ctx.input(|i| i.key_pressed(Key::Escape)) {
                                        self.new_entry_kind = None;
                                        self.new_entry_parent = None;
                                        self.new_entry_name.clear();
                                    } else if ctx.input(|i| i.key_pressed(Key::Enter)) {
                                        let name = self.new_entry_name.trim().to_string();
                                        if !name.is_empty() {
                                            let base = match parent_rel {
                                                Some(ref pr) if !pr.is_empty() => self.root.join(pr),
                                                _ => self.root.clone(),
                                            };
                                            let target = base.join(&name);
                                            if is_dir {
                                                let _ = fs::create_dir_all(&target);
                                                if let Some(ref pr) = parent_rel {
                                                    self.collapsed_dirs.remove(pr);
                                                }
                                            } else {
                                                if let Some(parent) = target.parent() {
                                                    let _ = fs::create_dir_all(parent);
                                                }
                                                let _ = fs::write(&target, "");
                                                if let Some(ref pr) = parent_rel {
                                                    self.collapsed_dirs.remove(pr);
                                                }
                                                self.open_file(target);
                                            }
                                            self.refresh_workspace();
                                        }
                                        self.new_entry_kind = None;
                                        self.new_entry_parent = None;
                                        self.new_entry_name.clear();
                                    }
                                }

                                // Inline Rename input (Enter renames, Esc cancels)
                                if let Some((r_rel, r_path, r_dir)) = self.rename_entry.clone() {
                                    let kind = if r_dir { "folder" } else { "file" };
                                    ui.label(
                                        RichText::new(format!("Rename {kind}: {r_rel}"))
                                            .font(theme::code_font(9.5))
                                            .color(self.theme_preset.purple_color()),
                                    );
                                    let r_resp = ui.add(
                                        TextEdit::singleline(&mut self.rename_entry_name)
                                            .text_color(theme::TEXT_PRIMARY()),
                                    );
                                    r_resp.request_focus();
                                    if ctx.input(|i| i.key_pressed(Key::Escape)) {
                                        self.rename_entry = None;
                                        self.rename_entry_name.clear();
                                    } else if ctx.input(|i| i.key_pressed(Key::Enter)) {
                                        let nn = self.rename_entry_name.clone();
                                        self.rename_entry = None;
                                        self.rename_entry_name.clear();
                                        if let Err(e) = self.rename_workspace_entry(&r_rel, &r_path, &nn, r_dir) {
                                            self.status_msg = e;
                                        }
                                    }
                                }
                                ui.add_space(2.0);

                                let mut to_open = None;
                                let mut to_open_side: Option<PathBuf> = None;
                                let mut to_reveal: Option<PathBuf> = None;
                                let mut to_copy_text: Option<(String, String)> = None;
                                let mut to_duplicate: Option<(PathBuf, String)> = None;
                                let mut to_open_term: Option<PathBuf> = None;
                                let mut exec_delete: Option<(String, PathBuf, bool)> = None;
                                let mut cancel_delete = false;

                                if let Some((d_rel, d_path, d_dir)) = self.confirm_delete_entry.clone() {
                                    egui::Frame::new()
                                        .fill(theme::REMOVED_LINE_BG)
                                        .stroke(Stroke::new(0.8_f32, theme::REMOVED()))
                                        .corner_radius(CornerRadius::same(7))
                                        .inner_margin(Margin::symmetric(8, 6))
                                        .show(ui, |ui| {
                                            ui.set_width(ui.available_width());
                                            let kind = if d_dir { "folder" } else { "file" };
                                            ui.label(
                                                RichText::new(format!("Delete {kind} '{d_rel}'?"))
                                                    .font(theme::ui_font(10.5))
                                                    .strong()
                                                    .color(theme::TEXT_PRIMARY()),
                                            );
                                            ui.add_space(4.0);
                                            ui.horizontal(|ui| {
                                                if ui
                                                    .add(
                                                        egui::Button::new(
                                                            RichText::new("Delete")
                                                                .font(theme::ui_font(10.0))
                                                                .strong()
                                                                .color(theme::TEXT_PRIMARY()),
                                                        )
                                                        .fill(theme::CLOSE_HOVER)
                                                        .corner_radius(CornerRadius::same(5))
                                                        .min_size(egui::vec2(54.0, 22.0)),
                                                    )
                                                    .clicked()
                                                {
                                                    exec_delete = Some((d_rel.clone(), d_path.clone(), d_dir));
                                                }
                                                if ui.button("Cancel").clicked() {
                                                    cancel_delete = true;
                                                }
                                            });
                                        });
                                    ui.add_space(4.0);
                                }

                                ScrollArea::vertical()
                                    .id_salt("files_tree")
                                    .max_height((ui.available_height() - 266.0).max(80.0))
                                    .show(ui, |ui| {
                                        for entry in &self.entries {
                                            let depth = entry.rel_path.matches('/').count();
                                            let indent = (depth as f32) * 12.0;
                                            let short = entry
                                                .rel_path
                                                .rsplit('/')
                                                .next()
                                                .unwrap_or(&entry.rel_path);

                                            if entry.is_dir {
                                                let open =
                                                    !self.collapsed_dirs.contains(&entry.rel_path);
                                                let (row_r, row_resp) = ui.allocate_exact_size(
                                                    egui::vec2(ui.available_width(), 24.0),
                                                    Sense::click(),
                                                );
                                                if row_resp.hovered() {
                                                    ui.painter().rect_filled(
                                                        row_r,
                                                        CornerRadius::same(6),
                                                        theme::GLASS_FILL_HOVER(),
                                                    );
                                                    ctx.set_cursor_icon(CursorIcon::PointingHand);
                                                }
                                                paint_icon(
                                                    ui.painter(),
                                                    Rect::from_center_size(
                                                        egui::pos2(
                                                            row_r.left() + 8.0 + indent,
                                                            row_r.center().y,
                                                        ),
                                                        egui::vec2(12.0, 12.0),
                                                    ),
                                                    if open {
                                                        Icon::ChevronDown
                                                    } else {
                                                        Icon::ChevronRight
                                                    },
                                                    theme::TEXT_MUTED(),
                                                );
                                                paint_icon(
                                                    ui.painter(),
                                                    Rect::from_center_size(
                                                        egui::pos2(
                                                            row_r.left() + 22.0 + indent,
                                                            row_r.center().y,
                                                        ),
                                                        egui::vec2(14.0, 14.0),
                                                    ),
                                                    Icon::Folder,
                                                    theme::folder_color(short),
                                                );
                                                ui.painter().text(
                                                    egui::pos2(
                                                        row_r.left() + 34.0 + indent,
                                                        row_r.center().y,
                                                    ),
                                                    egui::Align2::LEFT_CENTER,
                                                    short,
                                                    theme::ui_font(12.0),
                                                    theme::TEXT_TREE(),
                                                );
                                                let d_rel = entry.rel_path.clone();
                                                let d_path = entry.path.clone();
                                                let d_name = short.to_string();
                                                let ptr_in_dir = ui.input(|i| {
                                                    i.pointer
                                                        .hover_pos()
                                                        .is_some_and(|p| row_r.contains(p))
                                                });
                                                let mut dir_action_clicked = false;
                                                if ptr_in_dir {
                                                    let plus_r = Rect::from_center_size(
                                                        egui::pos2(row_r.right() - 30.0, row_r.center().y),
                                                        egui::vec2(17.0, 17.0),
                                                    );
                                                    let plus_resp = ui.interact(
                                                        plus_r,
                                                        ui.id().with(("exp_newf", &entry.rel_path)),
                                                        Sense::click(),
                                                    );
                                                    if plus_resp.hovered() {
                                                        ui.painter().rect_filled(plus_r, CornerRadius::same(4), theme::GLASS_FILL_ACTIVE());
                                                        ctx.set_cursor_icon(CursorIcon::PointingHand);
                                                    }
                                                    paint_icon(
                                                        ui.painter(),
                                                        Rect::from_center_size(plus_r.center(), egui::vec2(10.0, 10.0)),
                                                        Icon::Plus,
                                                        if plus_resp.hovered() { theme::TEXT_PRIMARY() } else { theme::TEXT_MUTED() },
                                                    );
                                                    if plus_resp.on_hover_text("New File in folder").clicked() {
                                                        self.new_entry_kind = Some(false);
                                                        self.new_entry_parent = Some(d_rel.clone());
                                                        self.new_entry_name.clear();
                                                        dir_action_clicked = true;
                                                    }

                                                    let del_r = Rect::from_center_size(
                                                        egui::pos2(row_r.right() - 12.0, row_r.center().y),
                                                        egui::vec2(17.0, 17.0),
                                                    );
                                                    let del_resp = ui.interact(
                                                        del_r,
                                                        ui.id().with(("exp_deld", &entry.rel_path)),
                                                        Sense::click(),
                                                    );
                                                    if del_resp.hovered() {
                                                        ui.painter().rect_filled(del_r, CornerRadius::same(4), theme::REMOVED_LINE_BG);
                                                        ctx.set_cursor_icon(CursorIcon::PointingHand);
                                                    }
                                                    paint_icon(
                                                        ui.painter(),
                                                        Rect::from_center_size(del_r.center(), egui::vec2(10.5, 10.5)),
                                                        Icon::Trash,
                                                        if del_resp.hovered() { theme::REMOVED() } else { theme::TEXT_MUTED() },
                                                    );
                                                    if del_resp.on_hover_text("Delete folder").clicked() {
                                                        self.confirm_delete_entry = Some((d_rel.clone(), d_path.clone(), true));
                                                        dir_action_clicked = true;
                                                    }
                                                }
                                                if !dir_action_clicked && row_resp.clicked() {
                                                    if open {
                                                        self.collapsed_dirs
                                                            .insert(entry.rel_path.clone());
                                                    } else {
                                                        self.collapsed_dirs.remove(&entry.rel_path);
                                                    }
                                                }
                                                row_resp.context_menu(|ui| {
                                                    if ui.button(if open { "Collapse Folder" } else { "Expand Folder" }).clicked() {
                                                        if open {
                                                            self.collapsed_dirs.insert(d_rel.clone());
                                                        } else {
                                                            self.collapsed_dirs.remove(&d_rel);
                                                        }
                                                        ui.close_menu();
                                                    }
                                                    ui.separator();
                                                    if ui.button("New File…").clicked() {
                                                        self.new_entry_kind = Some(false);
                                                        self.new_entry_parent = Some(d_rel.clone());
                                                        self.new_entry_name.clear();
                                                        ui.close_menu();
                                                    }
                                                    if ui.button("New Folder…").clicked() {
                                                        self.new_entry_kind = Some(true);
                                                        self.new_entry_parent = Some(d_rel.clone());
                                                        self.new_entry_name.clear();
                                                        ui.close_menu();
                                                    }
                                                    ui.separator();
                                                    if ui.button("Open in Integrated Terminal").clicked() {
                                                        to_open_term = Some(d_path.clone());
                                                        ui.close_menu();
                                                    }
                                                    if ui.button("Reveal in File Explorer").clicked() {
                                                        to_reveal = Some(d_path.clone());
                                                        ui.close_menu();
                                                    }
                                                    ui.separator();
                                                    if ui.button("Copy Path").clicked() {
                                                        to_copy_text = Some((d_path.display().to_string(), "path".into()));
                                                        ui.close_menu();
                                                    }
                                                    if ui.button("Copy Relative Path").clicked() {
                                                        to_copy_text = Some((d_rel.clone(), "relative path".into()));
                                                        ui.close_menu();
                                                    }
                                                    ui.separator();
                                                    if ui.button("Rename…").clicked() {
                                                        self.rename_entry = Some((d_rel.clone(), d_path.clone(), true));
                                                        self.rename_entry_name = d_name.clone();
                                                        ui.close_menu();
                                                    }
                                                    if ui.button(RichText::new("Delete Folder").color(theme::REMOVED())).clicked() {
                                                        self.confirm_delete_entry = Some((d_rel.clone(), d_path.clone(), true));
                                                        ui.close_menu();
                                                    }
                                                });
                                                continue;
                                            }
                                            if self
                                                .collapsed_dirs
                                                .iter()
                                                .any(|d| entry.rel_path.starts_with(d))
                                            {
                                                continue;
                                            }

                                            let is_active =
                                                active_path.as_ref() == Some(&entry.path);
                                            let (row_r, row_resp) = ui.allocate_exact_size(
                                                egui::vec2(ui.available_width(), 24.0),
                                                Sense::click(),
                                            );
                                            if is_active {
                                                ui.painter().rect_filled(
                                                    row_r,
                                                    CornerRadius::same(6),
                                                    theme::GLASS_FILL_SELECTED(),
                                                );
                                            } else if row_resp.hovered() {
                                                ui.painter().rect_filled(
                                                    row_r,
                                                    CornerRadius::same(6),
                                                    theme::GLASS_FILL_HOVER(),
                                                );
                                            }
                                            if row_resp.hovered() {
                                                ctx.set_cursor_icon(CursorIcon::PointingHand);
                                            }
                                            paint_icon(
                                                ui.painter(),
                                                Rect::from_center_size(
                                                    egui::pos2(
                                                        row_r.left() + 14.0 + indent,
                                                        row_r.center().y,
                                                    ),
                                                    egui::vec2(14.0, 14.0),
                                                ),
                                                file_icon(&entry.rel_path),
                                                if is_active {
                                                    theme::PURPLE()
                                                } else {
                                                    theme::file_icon_color(&entry.rel_path)
                                                },
                                            );
                                            if is_active {
                                                ui.painter().rect_filled(
                                                    Rect::from_min_size(
                                                        row_r.min,
                                                        egui::vec2(3.0, row_r.height()),
                                                    ),
                                                    CornerRadius::ZERO,
                                                    theme::PURPLE(),
                                                );
                                            }
                                            ui.painter().text(
                                                egui::pos2(
                                                    row_r.left() + 26.0 + indent,
                                                    row_r.center().y,
                                                ),
                                                egui::Align2::LEFT_CENTER,
                                                truncate_chars(short, 18),
                                                theme::ui_font(12.0),
                                                if is_active {
                                                    theme::TEXT_PRIMARY()
                                                } else {
                                                    theme::git_color(entry.git_status)
                                                },
                                            );
                                            let side_rect = Rect::from_center_size(
                                                egui::pos2(row_r.right() - 30.0, row_r.center().y),
                                                egui::vec2(17.0, 17.0),
                                            );
                                            let del_rect = Rect::from_center_size(
                                                egui::pos2(row_r.right() - 12.0, row_r.center().y),
                                                egui::vec2(17.0, 17.0),
                                            );
                                            let pointer_in_row = ui.input(|i| {
                                                i.pointer
                                                    .hover_pos()
                                                    .is_some_and(|p| row_r.contains(p))
                                            });
                                            let mut row_action_clicked = false;
                                            if pointer_in_row {
                                                let side_resp = ui.interact(
                                                    side_rect,
                                                    ui.id().with(("exp_side", &entry.rel_path)),
                                                    Sense::click(),
                                                );
                                                if side_resp.hovered() {
                                                    ui.painter().rect_filled(
                                                        side_rect,
                                                        CornerRadius::same(4),
                                                        theme::GLASS_FILL_ACTIVE(),
                                                    );
                                                    ctx.set_cursor_icon(CursorIcon::PointingHand);
                                                }
                                                paint_icon(
                                                    ui.painter(),
                                                    Rect::from_center_size(
                                                        side_rect.center(),
                                                        egui::vec2(10.5, 10.5),
                                                    ),
                                                    Icon::Columns,
                                                    if side_resp.hovered() {
                                                        theme::TEXT_PRIMARY()
                                                    } else {
                                                        theme::TEXT_MUTED()
                                                    },
                                                );
                                                if side_resp.on_hover_text("Open to the Side").clicked() {
                                                    to_open_side = Some(entry.path.clone());
                                                    row_action_clicked = true;
                                                }

                                                let del_resp = ui.interact(
                                                    del_rect,
                                                    ui.id().with(("exp_del", &entry.rel_path)),
                                                    Sense::click(),
                                                );
                                                if del_resp.hovered() {
                                                    ui.painter().rect_filled(
                                                        del_rect,
                                                        CornerRadius::same(4),
                                                        theme::REMOVED_LINE_BG,
                                                    );
                                                    ctx.set_cursor_icon(CursorIcon::PointingHand);
                                                }
                                                paint_icon(
                                                    ui.painter(),
                                                    Rect::from_center_size(
                                                        del_rect.center(),
                                                        egui::vec2(11.0, 11.0),
                                                    ),
                                                    Icon::Trash,
                                                    if del_resp.hovered() {
                                                        theme::REMOVED()
                                                    } else {
                                                        theme::TEXT_MUTED()
                                                    },
                                                );
                                                if del_resp.on_hover_text("Delete file").clicked() {
                                                    self.confirm_delete_entry = Some((
                                                        entry.rel_path.clone(),
                                                        entry.path.clone(),
                                                        false,
                                                    ));
                                                    row_action_clicked = true;
                                                }
                                            }
                                            if !row_action_clicked && row_resp.clicked() {
                                                to_open = Some(entry.path.clone());
                                            }
                                            let f_rel = entry.rel_path.clone();
                                            let f_path = entry.path.clone();
                                            let f_name = short.to_string();
                                            let f_parent_rel = f_rel
                                                .rsplit_once('/')
                                                .map(|(d, _)| d.to_string());
                                            row_resp.context_menu(|ui| {
                                                if ui.button("Open").clicked() {
                                                    to_open = Some(f_path.clone());
                                                    ui.close_menu();
                                                }
                                                if ui.button("Open to the Side").clicked() {
                                                    to_open_side = Some(f_path.clone());
                                                    ui.close_menu();
                                                }
                                                ui.separator();
                                                if ui.button("Reveal in File Explorer").clicked() {
                                                    to_reveal = Some(f_path.clone());
                                                    ui.close_menu();
                                                }
                                                if ui.button("Open in Integrated Terminal").clicked() {
                                                    let dir = f_path
                                                        .parent()
                                                        .map(PathBuf::from)
                                                        .unwrap_or_else(|| self.root.clone());
                                                    to_open_term = Some(dir);
                                                    ui.close_menu();
                                                }
                                                ui.separator();
                                                if ui.button("Copy Path").clicked() {
                                                    to_copy_text = Some((f_path.display().to_string(), "path".into()));
                                                    ui.close_menu();
                                                }
                                                if ui.button("Copy Relative Path").clicked() {
                                                    to_copy_text = Some((f_rel.clone(), "relative path".into()));
                                                    ui.close_menu();
                                                }
                                                if ui.button("Copy Name").clicked() {
                                                    to_copy_text = Some((f_name.clone(), "name".into()));
                                                    ui.close_menu();
                                                }
                                                ui.separator();
                                                if ui.button("New File in Folder…").clicked() {
                                                    self.new_entry_kind = Some(false);
                                                    self.new_entry_parent = f_parent_rel.clone();
                                                    self.new_entry_name.clear();
                                                    ui.close_menu();
                                                }
                                                if ui.button("New Folder in Folder…").clicked() {
                                                    self.new_entry_kind = Some(true);
                                                    self.new_entry_parent = f_parent_rel.clone();
                                                    self.new_entry_name.clear();
                                                    ui.close_menu();
                                                }
                                                ui.separator();
                                                if ui.button("Duplicate").clicked() {
                                                    to_duplicate = Some((f_path.clone(), f_rel.clone()));
                                                    ui.close_menu();
                                                }
                                                if ui.button("Rename…").clicked() {
                                                    self.rename_entry = Some((f_rel.clone(), f_path.clone(), false));
                                                    self.rename_entry_name = f_name.clone();
                                                    ui.close_menu();
                                                }
                                                if ui.button(RichText::new("Delete File").color(theme::REMOVED())).clicked() {
                                                    self.confirm_delete_entry = Some((f_rel.clone(), f_path.clone(), false));
                                                    ui.close_menu();
                                                }
                                            });
                                        }
                                    });
                                if cancel_delete {
                                    self.confirm_delete_entry = None;
                                }
                                if let Some((d_rel, d_path, d_dir)) = exec_delete {
                                    self.confirm_delete_entry = None;
                                    if let Err(e) = self.delete_workspace_entry(&d_rel, &d_path, d_dir) {
                                        self.status_msg = e;
                                    }
                                }
                                if let Some((dp, dr)) = to_duplicate {
                                    if let Err(e) = self.duplicate_workspace_file(&dp, &dr) {
                                        self.status_msg = e;
                                    }
                                }
                                if let Some((val, kind)) = to_copy_text {
                                    ctx.copy_text(val.clone());
                                    self.status_msg = format!("Copied {kind}: {val}");
                                }
                                if let Some(dir) = to_open_term {
                                    self.bottom_panel_open = true;
                                    self.bottom_tab = BottomTab::Terminal;
                                    let cmd = format!("cd \"{}\"", dir.display());
                                    self.terminals.run_in_terminal(ctx, &dir, &cmd);
                                }
                                if let Some(rp) = to_reveal {
                                    #[cfg(target_os = "windows")]
                                    {
                                        let arg = format!("/select,{}", rp.display());
                                        let _ = Command::new("explorer").arg(arg).spawn();
                                    }
                                }
                                if let Some(p) = to_open_side {
                                    self.open_file(p);
                                    if let Some(ai) = self.active_tab {
                                        self.split_tab = Some(ai);
                                    }
                                }
                                if let Some(p) = to_open {
                                    self.open_file(p);
                                }
                                ui.add_space(6.0);
                                ui.painter().line_segment(
                                    [
                                        egui::pos2(ui.min_rect().left(), ui.cursor().top()),
                                        egui::pos2(ui.max_rect().right(), ui.cursor().top()),
                                    ],
                                    Stroke::new(0.5_f32, theme::GLASS_BORDER()),
                                );
                                ui.add_space(6.0);
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new("Agent changes")
                                            .font(theme::ui_font(11.0))
                                            .color(theme::TEXT_MUTED()),
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        theme::pill_frame(theme::GLASS_FILL_STRONG()).show(
                                            ui,
                                            |ui| {
                                                ui.label(
                                                    RichText::new(hunk_files.to_string())
                                                        .font(theme::ui_font(10.0))
                                                        .color(theme::TEXT_PRIMARY()),
                                                );
                                            },
                                        );
                                    });
                                });
                                for h in &self.pending_hunks {
                                    let short =
                                        h.file_rel.rsplit('/').next().unwrap_or(&h.file_rel);
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new("M")
                                                .font(theme::ui_font(11.0))
                                                .strong()
                                                .color(theme::WARNING()),
                                        );
                                        ui.label(
                                            RichText::new(short)
                                                .font(theme::ui_font(11.0))
                                                .color(theme::TEXT_PRIMARY()),
                                        );
                                        ui.label(
                                            RichText::new(format!("+{}", h.added_count()))
                                                .font(theme::ui_font(10.5))
                                                .color(theme::SUCCESS()),
                                        );
                                        ui.label(
                                            RichText::new(format!("-{}", h.removed_count()))
                                                .font(theme::ui_font(10.5))
                                                .color(theme::REMOVED()),
                                        );
                                    });
                                }
                                }
                                // Collapsible OUTLINE & TIMELINE sections (Figma Make `App.tsx`)
                                let active_syms: Vec<String> = self
                                    .active_tab
                                    .map(|idx| {
                                        extract_symbols(
                                            self.tabs[idx].lang,
                                            &self.tabs[idx].text_shadow,
                                        )
                                        .into_iter()
                                        .take(6)
                                        .map(|s| format!("{} (L{})", s.name, s.line + 1))
                                        .collect()
                                    })
                                    .unwrap_or_default();
                                for sec in ["Outline", "Timeline"] {
                                    let is_open = self.explorer_section == sec;
                                    ui.painter().line_segment(
                                        [
                                            egui::pos2(
                                                ui.available_rect_before_wrap().left(),
                                                ui.cursor().top(),
                                            ),
                                            egui::pos2(
                                                ui.available_rect_before_wrap().right(),
                                                ui.cursor().top(),
                                            ),
                                        ],
                                        Stroke::new(0.8_f32, theme::DIVIDER_SUBTLE()),
                                    );
                                    if ui
                                        .horizontal(|ui| {
                                            ui.set_height(26.0);
                                            draw_icon(
                                                ui,
                                                if is_open {
                                                    Icon::ChevronDown
                                                } else {
                                                    Icon::ChevronRight
                                                },
                                                12.0,
                                                theme::TEXT_MUTED(),
                                            );
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(sec.to_ascii_uppercase())
                                                        .font(theme::ui_font(10.5))
                                                        .strong()
                                                        .color(theme::TEXT_BODY()),
                                                )
                                                .sense(Sense::click()),
                                            )
                                        })
                                        .inner
                                        .clicked()
                                    {
                                        self.explorer_section = if is_open { "" } else { sec };
                                    }
                                    if is_open {
                                        if sec == "Timeline" {
                                            let note = if self.git_map.is_empty()
                                                && self.pending_hunks.is_empty()
                                            {
                                                "Original file"
                                            } else {
                                                "Modified in workspace"
                                            };
                                            ui.label(
                                                RichText::new(format!("  {note}"))
                                                    .font(theme::ui_font(10.5))
                                                    .color(theme::TEXT_MUTED()),
                                            );
                                        } else if active_syms.is_empty() {
                                            ui.label(
                                                RichText::new("  No symbols")
                                                    .font(theme::ui_font(10.5))
                                                    .color(theme::TEXT_MUTED()),
                                            );
                                        } else {
                                            for sym in &active_syms {
                                                ui.label(
                                                    RichText::new(format!("  {sym}"))
                                                        .font(theme::code_font(10.0))
                                                        .color(theme::SYN_FUNCTION()),
                                                );
                                            }
                                        }
                                    }
                                }
                                ui.add_space(6.0);
                                if self.extensions.is_enabled("wininfer.pomodoro-focus") {
                                // Figma Make `<Landscape />` Focus 25:00 card
                                let total_s = self.pomo_remaining_s.ceil() as u64;
                                let mins = total_s / 60;
                                let secs = total_s % 60;
                                let card_h = 116.0_f32;
                                let (card_r, _) = ui.allocate_exact_size(
                                    egui::vec2(ui.available_width(), card_h),
                                    Sense::hover(),
                                );
                                theme::paint_landscape_card(
                                    ctx,
                                    ui.painter(),
                                    card_r,
                                    self.theme_preset,
                                );
                                let show_reset = total_s != 1500;
                                let reset_w = if show_reset { 28.0 } else { 0.0 };
                                let pill_gap = if show_reset { 6.0 } else { 0.0 };
                                let bar_r = Rect::from_min_max(
                                    egui::pos2(card_r.left() + 8.0, card_r.bottom() - 37.0),
                                    egui::pos2(card_r.right() - 8.0 - reset_w - pill_gap, card_r.bottom() - 8.0),
                                );
                                let btn_resp = ui.interact(
                                    bar_r,
                                    ui.id().with("pomo_pill_btn"),
                                    Sense::click(),
                                );
                                // Solid frosted dark glass pill so pine silhouettes never bleed across text
                                ui.painter().rect_filled(
                                    bar_r,
                                    CornerRadius::same(8),
                                    if btn_resp.hovered() {
                                        self.theme_preset.panel_color()
                                    } else {
                                        theme::DARK_CODE_BOX()
                                    },
                                );
                                ui.painter().rect_stroke(
                                    bar_r,
                                    CornerRadius::same(8),
                                    Stroke::new(0.8_f32, self.theme_preset.border_color()),
                                    egui::StrokeKind::Inside,
                                );
                                // Exact Figma layout: "Focus 25:00" grouped on left, outlined play triangle on right
                                ui.painter().text(
                                    egui::pos2(bar_r.left() + 10.0, bar_r.center().y),
                                    egui::Align2::LEFT_CENTER,
                                    format!("Focus  {mins:02}:{secs:02}"),
                                    theme::code_font(11.5),
                                    theme::TEXT_PRIMARY(),
                                );
                                icons::paint_icon(
                                    ui.painter(),
                                    Rect::from_center_size(
                                        egui::pos2(bar_r.right() - 16.0, bar_r.center().y),
                                        egui::vec2(12.0, 12.0),
                                    ),
                                    if self.pomo_running {
                                        Icon::Pause
                                    } else {
                                        Icon::Play
                                    },
                                    theme::TEXT_PRIMARY(),
                                );
                                if btn_resp.hovered() {
                                    ctx.set_cursor_icon(CursorIcon::PointingHand);
                                }
                                if btn_resp.on_hover_text("Start / pause 25m focus timer").clicked() {
                                    self.pomo_running = !self.pomo_running;
                                    self.pomo_last_tick = std::time::Instant::now();
                                }
                                if show_reset {
                                    let rr = Rect::from_min_max(
                                        egui::pos2(bar_r.right() + pill_gap, bar_r.top()),
                                        egui::pos2(card_r.right() - 8.0, bar_r.bottom()),
                                    );
                                    let rresp = ui.interact(
                                        rr,
                                        ui.id().with("pomo_reset_btn"),
                                        Sense::click(),
                                    );
                                    ui.painter().rect_filled(
                                        rr,
                                        CornerRadius::same(7),
                                        if rresp.hovered() {
                                            theme::GLASS_FILL_SELECTED()
                                        } else {
                                            theme::FOCUS_BTN_GLASS
                                        },
                                    );
                                    ui.painter().rect_stroke(
                                        rr,
                                        CornerRadius::same(7),
                                        Stroke::new(0.6_f32, theme::GLASS_BORDER_BRIGHT()),
                                        egui::StrokeKind::Inside,
                                    );
                                    icons::paint_icon(
                                        ui.painter(),
                                        Rect::from_center_size(rr.center(), egui::vec2(11.0, 11.0)),
                                        Icon::History,
                                        theme::TEXT_PRIMARY(),
                                    );
                                    if rresp.hovered() {
                                        ctx.set_cursor_icon(CursorIcon::PointingHand);
                                    }
                                    if rresp.on_hover_text("Reset timer").clicked() {
                                        self.pomo_running = false;
                                        self.pomo_remaining_s = 25.0 * 60.0;
                                    }
                                }
                                }
                            }
                            LeftTab::Search => {
                                let sr = ui.add(
                                    TextEdit::singleline(&mut self.project_search_query)
                                        .desired_width(f32::INFINITY)
                                        .text_color(theme::TEXT_PRIMARY())
                                        .hint_text(
                                            RichText::new("Search files...")
                                                .color(theme::TEXT_MUTED()),
                                        ),
                                );
                                let enter_pressed =
                                    sr.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                                let query_changed = sr.changed();
                                let mut run_now = enter_pressed;
                                if query_changed
                                    && (self.project_search_query.is_empty()
                                        || self.project_search_query.len() >= 2)
                                {
                                    run_now = true;
                                }
                                ui.horizontal(|ui| {
                                    if ui.checkbox(&mut self.project_search_case, "Aa").changed()
                                        && !self.project_search_query.is_empty()
                                    {
                                        run_now = true;
                                    }
                                    if ui.checkbox(&mut self.project_search_regex, ".*").changed()
                                        && !self.project_search_query.is_empty()
                                    {
                                        run_now = true;
                                    }
                                    if ui.small_button("Go").clicked() {
                                        run_now = true;
                                    }
                                });
                                if run_now {
                                    self.run_project_search();
                                }
                                if !self.project_search_status.is_empty() {
                                    ui.label(
                                        RichText::new(&self.project_search_status)
                                            .font(theme::ui_font(10.5))
                                            .color(theme::TEXT_MUTED()),
                                    );
                                }
                                let mut open_hit = None;
                                ScrollArea::vertical()
                                    .id_salt("search_results")
                                    .max_height((ui.available_height() - 40.0).max(60.0))
                                    .show(ui, |ui| {
                                        for hit in &self.project_search_hits {
                                            let short = hit
                                                .rel_path
                                                .rsplit('/')
                                                .next()
                                                .unwrap_or(&hit.rel_path);
                                            if ui
                                                .selectable_label(
                                                    false,
                                                    RichText::new(format!(
                                                        "{}:{} {}",
                                                        short, hit.line, hit.snippet
                                                    ))
                                                    .font(theme::ui_font(10.5))
                                                    .color(theme::TEXT_BODY()),
                                                )
                                                .clicked()
                                            {
                                                open_hit = Some((hit.path.clone(), hit.line));
                                            }
                                        }
                                    });
                                if let Some((p, ln)) = open_hit {
                                    self.open_file(p);
                                    self.jump_to_line(ln);
                                }
                                if !self.project_search_hits.is_empty()
                                    && ui.small_button("Ask agent about these").clicked()
                                {
                                    self.chat_input = format!(
                                        "Review search results for '{}'",
                                        self.project_search_query
                                    );
                                    self.right_panel_open = true;
                                    self.right_tab = RightTab::Agent;
                                }
                            }
                            LeftTab::Git => {
                                ui.horizontal(|ui| {
                                    draw_icon(ui, Icon::GitFork, 14.0, theme::TEXT_MUTED());
                                    ui.label(
                                        RichText::new("main")
                                            .font(theme::ui_font(12.0))
                                            .strong()
                                            .color(theme::TEXT_PRIMARY()),
                                    );
                                });
                                ui.label(
                                    RichText::new(format!("{} changed", self.git_map.len()))
                                        .font(theme::ui_font(11.0))
                                        .color(theme::WARNING()),
                                );
                                let mut stage_p = None;
                                let mut unstage_p = None;
                                let mut diff_p = None;
                                ScrollArea::vertical().max_height(150.0).show(ui, |ui| {
                                    for (p, st) in self.git_map.iter().take(24) {
                                        let is_dir = p.ends_with('/');
                                        let trimmed = p.trim_end_matches('/');
                                        let base = trimmed.rsplit('/').next().unwrap_or(trimmed);
                                        let display = if base.is_empty() {
                                            p.as_str()
                                        } else if is_dir {
                                            trimmed
                                        } else {
                                            base
                                        };
                                        let short_label = if is_dir {
                                            format!("{}/", truncate_chars(display.rsplit('/').next().unwrap_or(display), 16))
                                        } else {
                                            truncate_chars(display, 18)
                                        };
                                        ui.horizontal(|ui| {
                                            ui.spacing_mut().item_spacing.x = 3.0;
                                            let row_w = ui.available_width();
                                            let btns_w = 56.0;
                                            let lbl_w = (row_w - btns_w - 4.0).max(60.0);
                                            ui.allocate_ui_with_layout(
                                                egui::vec2(lbl_w, 18.0),
                                                Layout::left_to_right(Align::Center),
                                                |ui| {
                                                    ui.set_clip_rect(ui.max_rect().intersect(ui.clip_rect()));
                                                    ui.label(
                                                        RichText::new(format!(
                                                            "{} {}",
                                                            theme::git_letter(Some(*st)),
                                                            short_label
                                                        ))
                                                        .font(theme::ui_font(10.5))
                                                        .color(theme::git_color(Some(*st))),
                                                    )
                                                    .on_hover_text(p);
                                                },
                                            );
                                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                                ui.spacing_mut().item_spacing.x = 2.0;
                                                if ui
                                                    .add(
                                                        egui::Button::new(
                                                            RichText::new("Δ")
                                                                .font(theme::code_font(10.0))
                                                                .color(theme::TEXT_BODY()),
                                                        )
                                                        .fill(theme::GLASS_FILL())
                                                        .stroke(Stroke::NONE)
                                                        .min_size(egui::vec2(17.0, 16.0)),
                                                    )
                                                    .on_hover_text("View diff")
                                                    .clicked()
                                                {
                                                    diff_p = Some(p.clone());
                                                }
                                                if ui
                                                    .add(
                                                        egui::Button::new(
                                                            RichText::new("-")
                                                                .font(theme::code_font(10.0))
                                                                .color(theme::TEXT_BODY()),
                                                        )
                                                        .fill(theme::GLASS_FILL())
                                                        .stroke(Stroke::NONE)
                                                        .min_size(egui::vec2(17.0, 16.0)),
                                                    )
                                                    .on_hover_text("Unstage")
                                                    .clicked()
                                                {
                                                    unstage_p = Some(p.clone());
                                                }
                                                if ui
                                                    .add(
                                                        egui::Button::new(
                                                            RichText::new("+")
                                                                .font(theme::code_font(10.0))
                                                                .color(theme::TEXT_BODY()),
                                                        )
                                                        .fill(theme::GLASS_FILL())
                                                        .stroke(Stroke::NONE)
                                                        .min_size(egui::vec2(17.0, 16.0)),
                                                    )
                                                    .on_hover_text("Stage")
                                                    .clicked()
                                                {
                                                    stage_p = Some(p.clone());
                                                }
                                            });
                                        });
                                    }
                                });
                                if let Some(p) = stage_p {
                                    let _ = git_stage(&self.root, &p);
                                    self.refresh_workspace();
                                }
                                if let Some(p) = unstage_p {
                                    let _ = git_unstage(&self.root, &p);
                                    self.refresh_workspace();
                                }
                                if let Some(p) = diff_p {
                                    self.git_diff_preview = git_diff_file(&self.root, &p);
                                }
                                if !self.git_diff_preview.is_empty() {
                                    theme::pill_frame(theme::DARK_CODE_BOX()).show(ui, |ui| {
                                        ScrollArea::vertical()
                                            .id_salt("git_diff_scroll")
                                            .max_height(80.0)
                                            .show(ui, |ui| {
                                                for line in self.git_diff_preview.lines().take(60) {
                                                    let col = if line.starts_with('+') {
                                                        theme::SUCCESS()
                                                    } else if line.starts_with('-') {
                                                        theme::REMOVED()
                                                    } else {
                                                        theme::TEXT_MUTED()
                                                    };
                                                    ui.label(
                                                        RichText::new(line)
                                                            .font(theme::code_font(9.5))
                                                            .color(col),
                                                    );
                                                }
                                            });
                                    });
                                }
                                ui.add(
                                    TextEdit::multiline(&mut self.commit_message)
                                        .desired_rows(2)
                                        .text_color(theme::TEXT_PRIMARY())
                                        .hint_text(
                                            RichText::new("Commit message")
                                                .color(theme::TEXT_MUTED()),
                                        ),
                                );
                                ui.horizontal(|ui| {
                                    if ui.small_button("Generate").clicked() {
                                        self.commit_message =
                                            "feat: agent-reviewed changes".to_string();
                                    }
                                    if ui.small_button("Commit").clicked() {
                                        self.start_command(format!(
                                            "git commit -m \"{}\"",
                                            self.commit_message.replace('"', "'")
                                        ));
                                    }
                                });
                            }
                            LeftTab::Agents => {
                                for s in &self.sessions {
                                    theme::pill_frame(theme::GLASS_FILL()).show(ui, |ui| {
                                        ui.set_width(ui.available_width());
                                        ui.horizontal(|ui| {
                                            draw_icon(ui, Icon::Robot, 14.0, theme::TEXT_PRIMARY());
                                            ui.label(
                                                RichText::new(&s.name)
                                                    .font(theme::ui_font(11.5))
                                                    .strong()
                                                    .color(theme::TEXT_PRIMARY()),
                                            );
                                        });
                                        ui.label(
                                            RichText::new(format!(
                                                "{} · {}",
                                                s.worktree,
                                                s.status.label()
                                            ))
                                            .font(theme::ui_font(10.0))
                                            .color(theme::TEXT_MUTED()),
                                        );
                                    });
                                    ui.add_space(4.0);
                                }
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new("+ New agent")
                                                .font(theme::ui_font(11.0))
                                                .color(theme::TEXT_PRIMARY()),
                                        )
                                        .fill(theme::GLASS_FILL_STRONG())
                                        .stroke(Stroke::new(0.5_f32, theme::GLASS_BORDER())),
                                    )
                                    .clicked()
                                {
                                    let n = self.sessions.len() + 1;
                                    self.sessions.push(AgentSession {
                                        name: format!("agent-{n}"),
                                        worktree: format!("wt/task-{n}"),
                                        status: AgentStatus::Working,
                                    });
                                }
                            }
                            LeftTab::Outline => {
                                ui.label(
                                    RichText::new("Outline")
                                        .font(theme::ui_font(11.5))
                                        .color(theme::TEXT_MUTED()),
                                );
                                let mut jump = None;
                                if let Some(idx) = self.active_tab {
                                    let syms = extract_symbols(
                                        self.tabs[idx].lang,
                                        self.tabs[idx].buffer.text(),
                                    );
                                    if syms.is_empty() {
                                        ui.label(
                                            RichText::new("No symbols found")
                                                .font(theme::ui_font(10.5))
                                                .color(theme::TEXT_DIM()),
                                        );
                                    } else {
                                        ScrollArea::vertical().id_salt("outline_scroll").show(
                                            ui,
                                            |ui| {
                                                for s in syms {
                                                    if ui
                                                        .selectable_label(
                                                            false,
                                                            RichText::new(format!(
                                                                "{} {} :{}",
                                                                s.kind, s.name, s.line
                                                            ))
                                                            .font(theme::code_font(10.5))
                                                            .color(theme::TEXT_BODY()),
                                                        )
                                                        .clicked()
                                                    {
                                                        jump = Some(s.line);
                                                    }
                                                }
                                            },
                                        );
                                    }
                                }
                                if let Some(ln) = jump {
                                    self.jump_to_line(ln);
                                }
                            }
                            LeftTab::RunDebug => {
                                ui.label(
                                    RichText::new("RUN AND DEBUG")
                                        .font(theme::ui_font(10.0))
                                        .color(theme::TEXT_MUTED()),
                                );
                                ui.add_space(6.0);
                                for (lbl, cmd) in [
                                    ("Test llm", "cargo test -p llm"),
                                    ("Test workspace", "cargo test --workspace"),
                                    ("Check llm", "cargo check -p llm"),
                                    ("Check workspace", "cargo check --workspace"),
                                ] {
                                    if ui
                                        .horizontal(|ui| {
                                            draw_icon(ui, Icon::Play, 12.0, theme::PURPLE());
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(lbl)
                                                        .font(theme::ui_font(12.0))
                                                        .color(theme::TEXT_PRIMARY()),
                                                )
                                                .sense(Sense::click()),
                                            )
                                        })
                                        .inner
                                        .on_hover_text(cmd)
                                        .clicked()
                                    {
                                        self.start_command(cmd.to_string());
                                    }
                                    ui.add_space(4.0);
                                }
                            }
                            LeftTab::Extensions => {
                                let (act, msg, cmd) = extensions::render_extensions_sidebar(
                                    &mut self.extensions,
                                    ui,
                                    self.theme_preset,
                                );
                                self.apply_extension_action(ctx, act, msg, cmd);
                            }
                        }
                    });
                });
            let edge_x = left_resp.response.rect.right();
            let top_y = full_rect.top() + theme::TITLE_BAR_H;
            let bot_y = full_rect.bottom() - theme::STATUS_BAR_H;
            let h = (bot_y - top_y).max(40.0);
            egui::Area::new(egui::Id::new("left_panel_resize_handle"))
                .order(egui::Order::Foreground)
                .fixed_pos(egui::pos2(edge_x - 6.0, top_y))
                .show(ctx, |ui| {
                    let (r, resp) =
                        ui.allocate_exact_size(egui::vec2(12.0, h), Sense::click_and_drag());
                    if resp.hovered() || resp.dragged() {
                        ctx.set_cursor_icon(CursorIcon::ResizeHorizontal);
                        ui.painter().line_segment(
                            [
                                egui::pos2(r.center().x, r.top()),
                                egui::pos2(r.center().x, r.bottom()),
                            ],
                            Stroke::new(2.0_f32, self.theme_preset.accent_color()),
                        );
                    }
                    if resp.dragged() {
                        if let Some(pos) = ctx.input(|i| i.pointer.latest_pos()) {
                            let right_reserve = if show_right { self.right_panel_w } else { 0.0 };
                            let max_w = (full_rect.width() - theme::RAIL_W - right_reserve - MIN_CENTER_W)
                                .max(180.0);
                            self.left_panel_w = (pos.x - rail_right).clamp(180.0, max_w);
                        }
                    }
                    if resp.double_clicked() {
                        self.left_panel_w = theme::LEFT_PANEL_W;
                    }
                });
        }

        // 7. Right Glass Agent Panel
        if show_right {
            let right_resp = egui::SidePanel::right("right_panel")
                .exact_width(self.right_panel_w)
                .show_separator_line(false)
                .frame(egui::Frame::new().inner_margin(Margin {
                    left: (theme::GAP / 2.0) as i8,
                    right: theme::GAP as i8,
                    top: 0,
                    bottom: 4,
                }))
                .show(ctx, |ui| {
                    theme::glass_frame().show(ui, |ui| {
                        ui.set_height(ui.available_height());
                        // Exact Image 2 single-row header: Sparkles | Agent Context Checkpoints   + History
                        let hdr_resp = ui.horizontal(|ui| {
                            ui.set_height(30.0);
                            ui.spacing_mut().item_spacing.x = 12.0;
                            draw_icon(ui, Icon::Sparkles, 15.0, self.theme_preset.purple_color());
                            let mut active_tab_rect: Option<Rect> = None;
                            for (lbl, t) in [
                                ("Agent", RightTab::Agent),
                                ("Context", RightTab::Context),
                                ("Checkpoints", RightTab::Checkpoints),
                            ] {
                                let act = self.right_tab == t;
                                let resp = ui.add(
                                    egui::Label::new(
                                        RichText::new(lbl)
                                            .font(theme::ui_font(12.0))
                                            .strong()
                                            .color(if act {
                                                self.theme_preset.purple_color()
                                            } else {
                                                theme::TEXT_MUTED()
                                            }),
                                    )
                                    .sense(Sense::click()),
                                );
                                if act {
                                    active_tab_rect = Some(resp.rect);
                                }
                                if resp.hovered() {
                                    ctx.set_cursor_icon(CursorIcon::PointingHand);
                                }
                                if resp.clicked() {
                                    self.right_tab = t;
                                }
                            }
                            let models_act = self.hub.show_models_tab;
                            let m_resp = ui.add(
                                egui::Label::new(
                                    RichText::new("Models")
                                        .font(theme::ui_font(12.0))
                                        .strong()
                                        .color(if models_act {
                                            self.theme_preset.purple_color()
                                        } else {
                                            theme::TEXT_MUTED()
                                        }),
                                )
                                .sense(Sense::click()),
                            )
                            .on_hover_text("Open Models Hub");
                            if m_resp.hovered() {
                                ctx.set_cursor_icon(CursorIcon::PointingHand);
                            }
                            if m_resp.clicked() {
                                self.hub.show_models_tab = true;
self.hub.models_tab_focused = true;
                                self.hub.refresh_local_models();
                            }
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.spacing_mut().item_spacing.x = 4.0;
                                if icon_button(
                                    ui,
                                    Icon::History,
                                    22.0,
                                    13.0,
                                    egui::Color32::TRANSPARENT,
                                    theme::WIN_CTRL_HOVER,
                                    Stroke::NONE,
                                    theme::TEXT_MUTED(),
                                    5.0,
                                )
                                .on_hover_text("Previous conversation")
                                .clicked()
                                {
                                    self.agent_fresh = false;
                                    self.right_tab = RightTab::Agent;
                                }
                                if icon_button(
                                    ui,
                                    Icon::Plus,
                                    22.0,
                                    13.0,
                                    egui::Color32::TRANSPARENT,
                                    theme::WIN_CTRL_HOVER,
                                    Stroke::NONE,
                                    theme::TEXT_MUTED(),
                                    5.0,
                                )
                                .on_hover_text("New chat")
                                .clicked()
                                {
                                    self.agent_fresh = true;
                                    self.chat_history.clear();
                                    self.right_tab = RightTab::Agent;
                                }
                            });
                            active_tab_rect
                        });
                        let hdr_y = hdr_resp.response.rect.bottom() + 4.0;
                        ui.painter().line_segment(
                            [
                                egui::pos2(hdr_resp.response.rect.left() - 6.0, hdr_y),
                                egui::pos2(hdr_resp.response.rect.right() + 6.0, hdr_y),
                            ],
                            Stroke::new(1.0_f32, theme::DIVIDER_SUBTLE()),
                        );
                        if let Some(ar) = hdr_resp.inner {
                            ui.painter().line_segment(
                                [
                                    egui::pos2(ar.left(), hdr_y),
                                    egui::pos2(ar.right(), hdr_y),
                                ],
                                Stroke::new(2.0_f32, self.theme_preset.purple_color()),
                            );
                        }
                        ui.add_space(12.0);

                        match self.right_tab {
                            RightTab::Agent => {
                                // Figma Make 4-column `.stats` sparkline card
                                focus_view::render_stats_box(self, ui);
                                if let Some((done, total, tok_s, eta_s)) = self.prefill_progress {
                                    ui.add_space(4.0);
                                    let frac = (done as f32 / total.max(1) as f32).clamp(0.0, 1.0);
                                    ui.add(egui::ProgressBar::new(frac).fill(theme::SUCCESS()));
                                    ui.label(
                                        RichText::new(format!(
                                            "Prefill {done}/{total} · {tok_s:.1} tok/s · ETA {eta_s:.0} s"
                                        ))
                                        .font(theme::code_font(10.0))
                                        .color(theme::TEXT_MUTED()),
                                    );
                                }
                                ui.add_space(8.0);

                                let mut pending_perm_action: Option<AgentToolCall> = None;
                                ScrollArea::vertical()
                                    .id_salt("agent_scroll")
                                    .max_height((ui.available_height() - 148.0).max(80.0))
                                    .show(ui, |ui| {
                                        if self.agent_fresh {
                                            ui.add_space(36.0);
                                            ui.vertical_centered(|ui| {
                                                draw_icon(ui, Icon::Sparkles, 24.0, theme::PURPLE());
                                                ui.add_space(8.0);
                                                ui.label(
                                                    RichText::new("What would you like to work on?")
                                                        .font(theme::ui_font(14.0))
                                                        .strong()
                                                        .color(theme::TEXT_PRIMARY()),
                                                );
                                                ui.add_space(4.0);
                                                ui.label(
                                                    RichText::new(
                                                        "Ask a question or pick a slash command below.",
                                                    )
                                                    .font(theme::ui_font(11.5))
                                                    .color(theme::TEXT_MUTED()),
                                                );
                                                ui.add_space(12.0);
                                                let st = self.hub.status.state.as_str();
                                                let is_loading = matches!(st, "starting" | "loading") || self.hub.busy;
                                                let is_ready = self.hub.status.reachable && matches!(st, "ready" | "generating");
                                                if is_ready {
                                                    ui.horizontal(|ui| {
                                                        ui.label(
                                                            RichText::new(format!(
                                                                "LLM Ready · {}",
                                                                if self.hub.status.mock {
                                                                    "Mock"
                                                                } else {
                                                                    "Qwen4"
                                                                }
                                                            ))
                                                            .font(theme::ui_font(11.0))
                                                            .color(theme::SUCCESS()),
                                                        );
                                                        if ui.small_button("Unload").clicked() {
                                                            self.hub.post_control("/control/stop", serde_json::json!({}));
                                                        }
                                                    });
                                                } else if is_loading {
                                                    ui.label(
                                                        RichText::new("Loading LLM...")
                                                            .font(theme::ui_font(11.5))
                                                            .color(theme::WARNING()),
                                                    );
                                                } else {
                                                    let btn = ui.add(
                                                        egui::Button::new(
                                                            RichText::new("Load LLM")
                                                                .font(theme::ui_font(12.0))
                                                                .strong()
                                                                .color(theme::ACCENT_PILL_TEXT()),
                                                        )
                                                        .fill(self.theme_preset.accent_color())
                                                        .corner_radius(CornerRadius::same(7))
                                                        .min_size(egui::vec2(124.0, 30.0)),
                                                    );
                                                    if btn.clicked() {
                                                        self.hub.quick_load_first(&mut self.selected_model);
                                                    }
                                                }
                                            });
                                            return;
                                        }
                                        // Figma Make `.bubble` user prompt bubble
                                        egui::Frame::new()
                                            .fill(theme::BUBBLE_BG)
                                            .stroke(Stroke::new(0.8_f32, theme::BUBBLE_BORDER))
                                            .corner_radius(CornerRadius {
                                                nw: 12,
                                                ne: 12,
                                                sw: 12,
                                                se: 2,
                                            })
                                            .inner_margin(Margin::symmetric(12, 9))
                                            .show(ui, |ui| {
                                                ui.set_width(ui.available_width());
                                                ui.label(
                                                    RichText::new(&self.agent_task)
                                                        .font(theme::ui_font(12.0))
                                                        .color(theme::TEXT_PRIMARY()),
                                                );
                                            });
                                        ui.add_space(8.0);
                                        // `Sparkles  WinInfer  ● Waiting` row (`Agent.tsx`)
                                        ui.horizontal(|ui| {
                                            draw_icon(
                                        ui,
                                        Icon::Sparkles,
                                        14.0,
                                        self.theme_preset.purple_color(),
                                    );
                                            ui.label(
                                                RichText::new("WinInfer")
                                                    .font(theme::ui_font(12.5))
                                                    .strong()
                                                    .color(theme::TEXT_PRIMARY()),
                                            );
                                            self.backend_badge_rect = Some(models_ui::render_backend_badge(
                                                &mut self.hub,
                                                ui,
                                                self.theme_preset,
                                            ));
                                            ui.with_layout(
                                                Layout::right_to_left(Align::Center),
                                                |ui| {
                                                    let (st_col, st_bg) = match self.agent_status {
                                                        AgentStatus::Done => (
                                                            theme::SUCCESS(),
                                                            theme::FOCUS_BADGE_DONE_BG,
                                                        ),
                                                        AgentStatus::Paused
                                                        | AgentStatus::Fixing => (
                                                            theme::REMOVED(),
                                                            theme::REMOVED_LINE_BG,
                                                        ),
                                                        _ => (
                                                            theme::WARNING(),
                                                            theme::FOCUS_WAIT_BG,
                                                        ),
                                                    };
                                                    egui::Frame::new()
                                                        .fill(st_bg)
                                                        .corner_radius(CornerRadius::same(99))
                                                        .inner_margin(Margin::symmetric(8, 2))
                                                        .show(ui, |ui| {
                                                            ui.label(
                                                                RichText::new(
                                                                    self.agent_status.label(),
                                                                )
                                                                .font(theme::ui_font(10.5))
                                                                .color(st_col),
                                                            );
                                                        });
                                                },
                                            );
                                        });
                                        ui.add_space(8.0);

                                        // Plan steps with vertical connecting line (`index.css` .step)
                                        let scount = self.plan_steps.len();
                                        for (si, step) in self.plan_steps.iter().enumerate() {
                                            let last_step = si + 1 == scount;
                                            ui.horizontal_top(|ui| {
                                                let (ir, _) = ui.allocate_exact_size(
                                                    egui::vec2(18.0, 22.0),
                                                    Sense::hover(),
                                                );
                                                let dc = egui::pos2(ir.center().x, ir.top() + 8.0);
                                                if !last_step {
                                                    ui.painter().line_segment(
                                                        [
                                                            egui::pos2(dc.x, dc.y + 9.0),
                                                            egui::pos2(dc.x, ir.bottom() + 14.0),
                                                        ],
                                                        Stroke::new(1.0_f32, theme::TIMELINE_LINE),
                                                    );
                                                }
                                                match step.state {
                                                    StepState::Done => {
                                                        ui.painter().circle_filled(
                                                            dc,
                                                            7.5,
                                                            theme::FOCUS_OK_DOT,
                                                        );
                                                        paint_icon(
                                                            ui.painter(),
                                                            Rect::from_center_size(
                                                                dc,
                                                                egui::vec2(10.0, 10.0),
                                                            ),
                                                            Icon::Check,
                                                            theme::SUCCESS_DARK_TEXT,
                                                        );
                                                    }
                                                    StepState::Running => {
                                                        ui.painter().circle_filled(
                                                            dc,
                                                            7.5,
                                                            theme::WARNING(),
                                                        );
                                                        paint_icon(
                                                            ui.painter(),
                                                            Rect::from_center_size(
                                                                dc,
                                                                egui::vec2(10.0, 10.0),
                                                            ),
                                                            if self.permission.is_some() {
                                                                Icon::Pause
                                                            } else {
                                                                Icon::Loader
                                                            },
                                                            theme::FOCUS_ACCEPT_FG,
                                                        );
                                                    }
                                                    StepState::Pending => {
                                                        ui.painter().circle_stroke(
                                                            dc,
                                                            7.0,
                                                            Stroke::new(
                                                                1.0_f32,
                                                                theme::TIMELINE_LINE,
                                                            ),
                                                        );
                                                    }
                                                }
                                                ui.vertical(|ui| {
                                                    ui.spacing_mut().item_spacing.y = 1.0;
                                                    ui.label(
                                                        RichText::new(&step.title)
                                                            .font(theme::ui_font(12.0))
                                                            .color(
                                                                if step.state == StepState::Pending {
                                                                    theme::TEXT_MUTED()
                                                                } else {
                                                                    theme::TEXT_PRIMARY()
                                                                },
                                                            ),
                                                    );
                                                    ui.label(
                                                        RichText::new(&step.tool_detail)
                                                            .font(theme::code_font(10.5))
                                                            .color(
                                                                if step.state == StepState::Running {
                                                                    theme::WARNING()
                                                                } else {
                                                                    theme::TEXT_MUTED()
                                                                },
                                                            ),
                                                    );
                                                });
                                            });
                                            ui.add_space(4.0);
                                        }

                                        // Permission card ("Run command?")
                                        if let Some(perm) = self.permission.clone() {
                                            ui.add_space(6.0);
                                            let mut decision: Option<PermissionDecision> = None;
                                            egui::Frame::new()
                                                .fill(theme::GLASS_FILL_HOVER())
                                                .stroke(Stroke::new(
                                                    0.8_f32,
                                                    theme::GLASS_BORDER_BRIGHT(),
                                                ))
                                                .corner_radius(CornerRadius::same(11))
                                                .inner_margin(Margin::same(10))
                                                .show(ui, |ui| {
                                                    ui.set_width(ui.available_width());
                                                    ui.horizontal(|ui| {
                                                        draw_icon(
                                                            ui,
                                                            Icon::ShieldLock,
                                                            14.0,
                                                            theme::PURPLE(),
                                                        );
                                                        ui.label(
                                                            RichText::new("Approve agent action?")
                                                                .font(theme::ui_font(12.0))
                                                                .strong()
                                                                .color(theme::TEXT_PRIMARY()),
                                                        );
                                                    });
                                                    ui.label(
                                                        RichText::new(&perm.reason)
                                                            .font(theme::ui_font(10.5))
                                                            .color(theme::TEXT_MUTED()),
                                                    );
                                                    ui.add_space(6.0);
                                                    egui::Frame::new()
                                                        .fill(theme::DARK_CODE_BOX())
                                                        .stroke(Stroke::new(
                                                            0.6_f32,
                                                            theme::GLASS_BORDER(),
                                                        ))
                                                        .corner_radius(CornerRadius::same(6))
                                                        .inner_margin(Margin::symmetric(8, 6))
                                                        .show(ui, |ui| {
                                                            ui.set_width(ui.available_width());
                                                            ui.horizontal(|ui| {
                                                                ui.label(
                                                                    RichText::new(&perm.command)
                                                                        .font(theme::code_font(11.0))
                                                                        .color(theme::TEXT_PRIMARY()),
                                                                );
                                                                ui.with_layout(
                                                                    Layout::right_to_left(
                                                                        Align::Center,
                                                                    ),
                                                                    |ui| {
                                                                        let is_copied = self
                                                                            .copied_cmd_until
                                                                            .map(|t| {
                                                                                std::time::Instant::now()
                                                                                    < t
                                                                            })
                                                                            .unwrap_or(false);
                                                                        if icon_button(
                                                                            ui,
                                                                            if is_copied {
                                                                                Icon::Check
                                                                            } else {
                                                                                Icon::Copy
                                                                            },
                                                                            18.0,
                                                                            11.0,
                                                                            egui::Color32::TRANSPARENT,
                                                                            theme::GLASS_FILL_HOVER(),
                                                                            Stroke::NONE,
                                                                            if is_copied {
                                                                                theme::SUCCESS()
                                                                            } else {
                                                                                theme::TEXT_MUTED()
                                                                            },
                                                                            4.0,
                                                                        )
                                                                        .on_hover_text(if is_copied {
                                                                            "Copied!"
                                                                        } else {
                                                                            "Copy command"
                                                                        })
                                                                        .clicked()
                                                                        {
                                                                            ctx.copy_text(
                                                                                perm.command
                                                                                    .clone(),
                                                                            );
                                                                            self.copied_cmd_until =
                                                                                Some(
                                                                                    std::time::Instant::now()
                                                                                        + std::time::Duration::from_millis(1500),
                                                                                );
                                                                            ctx.request_repaint_after(
                                                                                std::time::Duration::from_millis(1550),
                                                                            );
                                                                        }
                                                                    },
                                                                );
                                                            });
                                                        });
                                                    ui.add_space(7.0);
                                                    ui.horizontal(|ui| {
                                                        if ui
                                                            .add(
                                                                egui::Button::new(
                                                                    RichText::new("Allow once")
                                                                        .font(theme::ui_font(11.0))
                                                                        .color(
                                                                            theme::ACCENT_PILL_TEXT(),
                                                                        ),
                                                                )
                                                                .fill(self.theme_preset.accent_color())
                                                                .stroke(Stroke::NONE)
                                                                .min_size(egui::vec2(0.0, 26.0)),
                                                            )
                                                            .clicked()
                                                        {
                                                            decision =
                                                                Some(PermissionDecision::AllowOnce);
                                                        }
                                                        if ui
                                                            .add(
                                                                egui::Button::new(
                                                                    RichText::new("Deny")
                                                                        .font(theme::ui_font(11.0))
                                                                        .color(theme::REMOVED()),
                                                                )
                                                                .fill(theme::GLASS_FILL_STRONG())
                                                                .min_size(egui::vec2(0.0, 24.0)),
                                                            )
                                                            .clicked()
                                                        {
                                                            decision =
                                                                Some(PermissionDecision::Deny);
                                                        }
                                                    });
                                                });
                                            if let Some(d) = decision {
                                                    let (run, st) = apply_permission_decision(d);
                                                self.agent_status = st;
                                                self.permission = None;
                                                if run {
                                                    self.denied_perm = None;
                                                        pending_perm_action =
                                                            self.pending_agent_tool.take();
                                                } else {
                                                    self.denied_perm = Some(perm);
                                                }
                                            }
                                        } else if let Some(ref denied) = self.denied_perm.clone() {
                                            ui.add_space(4.0);
                                            if ui
                                                .add(
                                                    egui::Button::new(
                                                        RichText::new("Review command")
                                                            .font(theme::ui_font(11.0))
                                                            .color(theme::TEXT_PRIMARY()),
                                                    )
                                                    .fill(theme::GLASS_FILL_STRONG())
                                                    .corner_radius(CornerRadius::same(6)),
                                                )
                                                .clicked()
                                            {
                                                self.permission = Some(denied.clone());
                                                self.denied_perm = None;
                                                self.agent_status = AgentStatus::Waiting;
                                            }
                                        }

                                        let chat_len = self.chat_history.len();
                                        let is_streaming_now = self.active_stream_rx.is_some();
                                        let live_tok_s = if let (Some(t0), cnt) =
                                            (self.stream_first_tok_at, self.stream_tok_count)
                                        {
                                            let dt = t0.elapsed().as_secs_f64();
                                            if dt > 0.05 && cnt > 0 {
                                                cnt as f64 / dt
                                            } else {
                                                0.0
                                            }
                                        } else {
                                            0.0
                                        };
                                        let mut send_continue = false;
                                        for (ci, entry) in self.chat_history.iter().enumerate() {
                                            ui.add_space(4.0);
                                            let is_user = entry.role == "user";
                                            let is_last_assistant =
                                                !is_user && ci + 1 == chat_len && is_streaming_now;
                                            let card_fill = if is_user {
                                                theme::GLASS_FILL_STRONG()
                                            } else {
                                                theme::DARK_CODE_BOX()
                                            };
                                            theme::pill_frame(card_fill).show(ui, |ui| {
                                                ui.set_width(ui.available_width());
                                                ui.horizontal(|ui| {
                                                    ui.label(
                                                        RichText::new(if is_user {
                                                            "You"
                                                        } else {
                                                            "WinInfer"
                                                        })
                                                        .font(theme::ui_font(9.5))
                                                        .strong()
                                                        .color(if is_user {
                                                            theme::WARNING()
                                                        } else {
                                                            theme::SUCCESS()
                                                        }),
                                                    );
                                                    if !is_user {
                                                        ui.with_layout(
                                                            Layout::right_to_left(Align::Center),
                                                            |ui| {
                                                                if let Some(ref st) = entry.stats {
                                                                    ui.label(
                                                                        RichText::new(format!(
                                                                            "{:.1} tok/s",
                                                                            st.decode_tok_s
                                                                        ))
                                                                        .font(theme::code_font(9.5))
                                                                        .strong()
                                                                        .color(theme::SUCCESS()),
                                                                    );
                                                                } else if is_last_assistant
                                                                    && self.stream_tok_count > 0
                                                                {
                                                                    ui.label(
                                                                        RichText::new(format!(
                                                                            "{live_tok_s:.1} tok/s · {} tok",
                                                                            self.stream_tok_count
                                                                        ))
                                                                        .font(theme::code_font(9.5))
                                                                        .color(theme::WARNING()),
                                                                    );
                                                                } else if is_last_assistant {
                                                                    let wait_s = self
                                                                        .stream_started_at
                                                                        .map(|t| t.elapsed().as_secs_f64())
                                                                        .unwrap_or(0.0);
                                                                    ui.label(
                                                                        RichText::new(format!(
                                                                            "prefill {wait_s:.1}s"
                                                                        ))
                                                                        .font(theme::code_font(9.5))
                                                                        .color(theme::WARNING()),
                                                                    );
                                                                }
                                                            },
                                                        );
                                                    }
                                                });
                                                let (display_text, tool_badge) = if entry.role == "assistant" {
                                                    format_chat_display(&entry.content, is_last_assistant && is_streaming_now)
                                                } else {
                                                    (entry.content.clone(), None)
                                                };
                                                if !display_text.is_empty() {
                                                    ui.label(
                                                        RichText::new(display_text)
                                                            .font(theme::ui_font(11.5))
                                                            .color(theme::TEXT_PRIMARY()),
                                                    );
                                                }
                                                if let Some(badge) = tool_badge {
                                                    egui::Frame::new()
                                                        .fill(theme::GLASS_FILL_ACTIVE())
                                                        .stroke(Stroke::new(0.7_f32, self.theme_preset.purple_color()))
                                                        .corner_radius(CornerRadius::same(6))
                                                        .inner_margin(Margin::symmetric(8, 4))
                                                        .show(ui, |ui| {
                                                            ui.horizontal(|ui| {
                                                                ui.spacing_mut().item_spacing.x = 5.0;
                                                                draw_icon(ui, Icon::FileCode, 12.0, self.theme_preset.purple_color());
                                                                ui.label(
                                                                    RichText::new(badge)
                                                                        .font(theme::code_font(10.0))
                                                                        .color(theme::TEXT_PRIMARY()),
                                                                );
                                                            });
                                                        });
                                                }
                                                if let Some(ref st) = entry.stats {
                                                    ui.add_space(3.0);
                                                    let reason =
                                                        entry.finish_reason.as_deref().unwrap_or("stop");
                                                    ui.label(
                                                        RichText::new(format!(
                                                            "{:.1} tok/s · TTFT {:.0} ms · {} tok · reused {} · {}",
                                                            st.decode_tok_s,
                                                            st.ttft_ms,
                                                            st.completion_tokens,
                                                            st.reused_tokens,
                                                            reason
                                                        ))
                                                        .font(theme::code_font(9.0))
                                                        .color(theme::TEXT_MUTED()),
                                                    );
                                                    if st.truncated_by_context || (reason == "length" && self.max_reply_tokens > 0) {
                                                        if !is_streaming_now {
                                                            ui.horizontal(|ui| {
                                                                if ui
                                                                    .small_button("Continue")
                                                                    .on_hover_text("Continue generating from where the reply stopped")
                                                                    .clicked()
                                                                {
                                                                    send_continue = true;
                                                                }
                                                            });
                                                        }
                                                    } else if reason == "cancelled" {
                                                        ui.label(
                                                            RichText::new("Generation cancelled.")
                                                                .font(theme::ui_font(10.0))
                                                                .color(theme::TEXT_MUTED()),
                                                        );
                                                    }
                                                }
                                            });
                                        }
                                        if send_continue {
                                            self.chat_input = "Continue from exactly where you stopped.".to_string();
                                            self.send_chat();
                                        }
                                    });
                                if let Some(action) = pending_perm_action {
                                    self.start_agent_action(action);
                                }

                                // Bottom Composer + Slash Chips
                                ui.with_layout(Layout::bottom_up(Align::Min), |ui| {
                                    egui::Frame::new()
                                        .fill(theme::DARK_CODE_BOX())
                                        .stroke(Stroke::new(1.0_f32, theme::GLASS_BORDER_BRIGHT()))
                                        .corner_radius(CornerRadius::same(theme::RADIUS_PANEL))
                                        .inner_margin(Margin::same(8))
                                        .show(ui, |ui| {
                                            // Enter sends, Shift+Enter inserts a newline (Kiro / VS Code chat behaviour).
                                            let chat_id = egui::Id::new("chat_composer");
                                            let enter_send = ui.ctx().memory(|m| m.has_focus(chat_id))
                                                && ui.input(|i| !i.modifiers.shift && !i.modifiers.ctrl && i.key_pressed(Key::Enter))
                                                && ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, Key::Enter));
                                            if enter_send && !self.chat_input.trim().is_empty() && self.active_stream_rx.is_none() {
                                                self.send_chat();
                                            }
                                            ui.add(
                                                TextEdit::multiline(&mut self.chat_input)
                                                    .id(chat_id)
                                                    .desired_rows(2)
                                                    .frame(false)
                                                    .font(theme::ui_font(12.0))
                                                    .text_color(theme::TEXT_PRIMARY())
                                                    .desired_width(f32::INFINITY)
                                                    .hint_text(
                                                        RichText::new("Give the agent a task (Enter to send, Shift+Enter for newline)")
                                                            .font(theme::ui_font(12.0))
                                                            .color(theme::TEXT_MUTED()),
                                                    ),
                                            );
                                            ui.add_space(4.0);
                                            ui.horizontal(|ui| {
                                                for (lbl, mode) in [
                                                    ("Act", AgentMode::Act),
                                                    ("Plan", AgentMode::Plan),
                                                ] {
                                                    let sel = self.agent_mode == mode;
                                                    if ui
                                                        .add(
                                                            egui::Button::new(
                                                                RichText::new(lbl)
                                                                    .font(theme::ui_font(10.5))
                                                                    .color(if sel {
                                                                        theme::ACCENT_PILL_TEXT()
                                                                    } else {
                                                                        theme::TEXT_PRIMARY()
                                                                    }),
                                                            )
                                                            .fill(if sel {
                                                                self.theme_preset.accent_color()
                                                            } else {
                                                                theme::GLASS_FILL()
                                                            })
                                                            .stroke(Stroke::NONE)
                                                            .min_size(egui::vec2(0.0, 22.0)),
                                                        )
                                                        .clicked()
                                                    {
                                                        self.agent_mode = mode;
                                                    }
                                                }
                                                {
                                                    let st = &self.hub.status;
                                                    let col = if !st.reachable {
                                                        theme::TEXT_DIM()
                                                    } else {
                                                        match st.state.as_str() {
                                                            "ready" | "generating" => theme::SUCCESS(),
                                                            "starting" | "loading" => theme::WARNING(),
                                                            "error" => theme::REMOVED(),
                                                            _ => theme::TEXT_DIM(),
                                                        }
                                                    };
                                                    let (dr, dresp) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), Sense::hover());
                                                    ui.painter().circle_filled(dr.center(), 4.0, col);
                                                    let tip = if st.reachable {
                                                        format!("Local model: {}{}", st.short_label(), if st.model.is_empty() { String::new() } else { format!(" — {}", st.model) })
                                                    } else {
                                                        "Local host offline (starts automatically on Load)".to_string()
                                                    };
                                                    dresp.on_hover_text(tip);
                                                }
                                                let short_model = if self.selected_model.starts_with("mock") {
                                                    "Mock Local".to_string()
                                                } else if self.selected_model.contains("Q4_K_M") {
                                                    if self.selected_model.starts_with("verified") {
                                                        "Q4_K_M (ver)".to_string()
                                                    } else if self.selected_model.starts_with("downloads") {
                                                        "Q4_K_M (dl)".to_string()
                                                    } else {
                                                        "Qwen4 Q4_K_M".to_string()
                                                    }
                                                } else {
                                                    truncate_chars(&self.selected_model, 12)
                                                };
                                                let combo_w = (ui.available_width() - 132.0).clamp(48.0, 160.0);
                                                egui::ComboBox::from_id_salt("model_picker")
                                                    .selected_text(short_model)
                                                    .width(combo_w)
                                                    .show_ui(ui, |ui| {
                                                        let locals = self.hub.local_models.clone();
                                                        for m in locals.iter().filter(|x| x.role == "model" || x.role == "shard") {
                                                            if x_unsupported(m) {
                                                                ui.add_enabled(false, egui::Button::new(format!("{}  (cannot run)", truncate_chars(&m.id, 30))))
                                                                    .on_disabled_hover_text(m.note.clone().unwrap_or_else(|| "Unsupported by WinInfer".to_string()));
                                                                continue;
                                                            }
                                                            let tag = format!("{} [{}]", truncate_chars(&m.id, 30), m.fit);
                                                            if ui
                                                                .selectable_value(
                                                                    &mut self.selected_model,
                                                                    m.id.clone(),
                                                                    tag,
                                                                )
                                                                .clicked()
                                                            {
                                                                self.hub.load_local(m);
                                                            }
                                                        }
                                                        ui.separator();
                                                        if self.hub.status.reachable
                                                            && !matches!(
                                                                self.hub.status.state.as_str(),
                                                                "stopped" | "error"
                                                            )
                                                            && ui
                                                                .button(
                                                                    RichText::new("Unload Model")
                                                                        .color(theme::REMOVED()),
                                                                )
                                                                .clicked()
                                                        {
                                                            self.hub.post_control(
                                                                "/control/stop",
                                                                serde_json::json!({}),
                                                            );
                                                        }
                                                        if ui.button("Browse Hugging Face…").clicked() {
                                                            self.hub.show_models_tab = true;
self.hub.models_tab_focused = true;
                                                            self.hub.refresh_local_models();
                                                        }
                                                        if ui.button("Manage models").clicked() {
                                                            self.hub.show_models_tab = true;
self.hub.models_tab_focused = true;
                                                            self.hub.refresh_local_models();
                                                        }
                                                    });
                                                {
                                                    // Inline model controls: Load / Loading… (cancel) / Unload.
                                                    let st = self.hub.status.state.clone();
                                                    let reachable = self.hub.status.reachable;
                                                    let (label, fill, tip, action) = if !reachable || matches!(st.as_str(), "stopped" | "error") {
                                                        ("Load", self.theme_preset.accent_color(), "Load the local LLM (picks the first compatible model)", 1)
                                                    } else if matches!(st.as_str(), "starting" | "loading") {
                                                        ("Loading…", theme::GLASS_FILL_STRONG(), "Model is loading — click to cancel", 2)
                                                    } else {
                                                        ("Unload", theme::GLASS_FILL_STRONG(), "Unload the model and free its RAM/VRAM", 2)
                                                    };
                                                    if ui
                                                        .add(
                                                            egui::Button::new(
                                                                RichText::new(label)
                                                                    .font(theme::ui_font(10.0))
                                                                    .color(if action == 1 { theme::ACCENT_PILL_TEXT() } else { theme::TEXT_PRIMARY() }),
                                                            )
                                                            .fill(fill)
                                                            .corner_radius(CornerRadius::same(6))
                                                            .min_size(egui::vec2(0.0, 22.0)),
                                                        )
                                                        .on_hover_text(tip)
                                                        .clicked()
                                                    {
                                                        if action == 1 {
                                                            self.hub.quick_load_first(&mut self.selected_model);
                                                        } else {
                                                            self.hub.post_control("/control/stop", serde_json::json!({}));
                                                        }
                                                    }
                                                }
                                                ui.with_layout(
                                                    Layout::right_to_left(Align::Center),
                                                    |ui| {
                                                        if self.active_stream_rx.is_some() {
                                                            if icon_button(
                                                                ui,
                                                                Icon::Close,
                                                                24.0,
                                                                12.0,
                                                                theme::CLOSE_HOVER,
                                                                theme::REMOVED_STRIPE,
                                                                Stroke::NONE,
                                                                theme::ACCENT_PILL_TEXT(),
                                                                12.0,
                                                            )
                                                            .on_hover_text("Stop generation")
                                                            .clicked()
                                                            {
                                                                if let Some(ref rid) = self.active_req_id {
                                                                    let bk = HostBackend::new(
                                                                        self.host_addr.clone(),
                                                                        (!self.bearer_token.is_empty()).then(|| self.bearer_token.clone()),
                                                                    );
                                                                    let _ = bk.cancel(rid);
                                                                }
                                                            }
                                                        } else if icon_button(
                                                            ui,
                                                            Icon::ArrowUp,
                                                            24.0,
                                                            13.0,
                                                            self.theme_preset.accent_color(),
                                                            theme::SUCCESS(),
                                                            Stroke::NONE,
                                                            theme::ACCENT_PILL_TEXT(),
                                                            12.0,
                                                        )
                                                        .on_hover_text("Send")
                                                        .clicked()
                                                        {
                                                            self.send_chat();
                                                        }
                                                    },
                                                );
                                            });
                                        });
                                    ui.add_space(4.0);
                                    ui.horizontal(|ui| {
                                        ui.checkbox(&mut self.full_access, "Full access")
                                            .on_hover_text("Allow the LLM to create/edit/delete files, run commands, and use git directly without approval prompts");
                                        ui.checkbox(&mut self.auto_run_tests, "Auto tests")
                                            .on_hover_text("Allow exact cargo test/check/clippy commands from the agent without a prompt");
                                        let ctx_on = self.attach_file_ctx;
                                        if ui
                                            .add(
                                                egui::Button::new(
                                                    RichText::new(if ctx_on { "+ctx" } else { "ctx" })
                                                        .font(theme::ui_font(10.5))
                                                        .color(if ctx_on {
                                                            theme::ACCENT_PILL_TEXT()
                                                        } else {
                                                            theme::TEXT_MUTED()
                                                        }),
                                                )
                                                .fill(if ctx_on {
                                                    self.theme_preset.accent_color()
                                                } else {
                                                    theme::GLASS_FILL()
                                                })
                                                .stroke(Stroke::new(0.5_f32, theme::GLASS_BORDER()))
                                                .min_size(egui::vec2(0.0, 22.0)),
                                            )
                                            .on_hover_text(
                                                "Attach open file + repo map (auto-on for /fix /test /explain /commit)",
                                            )
                                            .clicked()
                                        {
                                            self.attach_file_ctx = !self.attach_file_ctx;
                                        }
                                        let th_on = self.think_mode;
                                        if ui
                                            .add(
                                                egui::Button::new(
                                                    RichText::new(if th_on { "think+" } else { "think" })
                                                        .font(theme::ui_font(10.5))
                                                        .color(if th_on {
                                                            theme::ACCENT_PILL_TEXT()
                                                        } else {
                                                            theme::TEXT_MUTED()
                                                        }),
                                                )
                                                .fill(if th_on {
                                                    self.theme_preset.accent_color()
                                                } else {
                                                    theme::GLASS_FILL()
                                                })
                                                .stroke(Stroke::new(0.5_f32, theme::GLASS_BORDER()))
                                                .min_size(egui::vec2(0.0, 22.0)),
                                            )
                                            .on_hover_text(
                                                "Enable hidden <think> reasoning (off = faster direct answers)",
                                            )
                                            .clicked()
                                        {
                                            self.think_mode = !self.think_mode;
                                        }
                                    });
                                    ui.horizontal(|ui| {
                                        for chip in ["/fix", "/test", "/explain", "/commit"] {
                                            if ui
                                                .add(
                                                    egui::Button::new(
                                                        RichText::new(chip)
                                                            .font(theme::ui_font(11.0))
                                                            .color(theme::TEXT_PRIMARY()),
                                                    )
                                                    .fill(theme::GLASS_FILL())
                                                    .stroke(Stroke::new(
                                                        0.5_f32,
                                                        theme::GLASS_BORDER(),
                                                    ))
                                                    .min_size(egui::vec2(0.0, 22.0)),
                                                )
                                                .clicked()
                                            {
                                                self.chat_input.push_str(chip);
                                                self.chat_input.push(' ');
                                            }
                                        }
                                    });
                                });
                            }
                            RightTab::Context => {
                                let used = self.context_used_tokens();
                                let frac = (used as f32 / self.context_budget.max(1) as f32)
                                    .clamp(0.0, 1.0);
                                ui.label(
                                    RichText::new(format!(
                                        "{:.1}k / {}k",
                                        used as f32 / 1000.0,
                                        self.context_budget / 1000
                                    ))
                                    .font(theme::ui_font(12.5))
                                    .strong()
                                    .color(theme::TEXT_PRIMARY()),
                                );
                                ui.add(egui::ProgressBar::new(frac).fill(theme::SUCCESS()));
                                ui.add_space(4.0);
                                ui.horizontal_wrapped(|ui| {
                                    for (lbl, val) in [
                                        ("2k", 2_000),
                                        ("4k", 4_000),
                                        ("8k", 8_000),
                                        ("16k", 16_000),
                                        ("32k", 32_000),
                                        ("64k", 64_000),
                                        ("128k", 128_000),
                                    ] {
                                        let sel = self.context_budget == val;
                                        if ui
                                            .add(
                                                egui::Button::new(
                                                    RichText::new(lbl)
                                                        .font(theme::ui_font(11.0))
                                                        .color(if sel {
                                                            theme::ACCENT_PILL_TEXT()
                                                        } else {
                                                            theme::TEXT_PRIMARY()
                                                        }),
                                                )
                                                .fill(if sel {
                                                    self.theme_preset.accent_color()
                                                } else {
                                                    theme::GLASS_FILL()
                                                }),
                                            )
                                            .clicked()
                                        {
                                            self.context_budget = val;
                                            self.hub.cfg_max_seq = val as u32;
                                        }
                                    }
                                });
                                let kv_gb = (self.context_budget as f64 * 40_960.0)
                                    / (1024.0 * 1024.0 * 1024.0);
                                let tier = if self.context_budget <= 32_000 {
                                    "RAM"
                                } else {
                                    "SSD KV overflow"
                                };
                                let eff_tok_s = if self.last_tok_s > 0.0 {
                                    self.last_tok_s
                                } else {
                                    self.model_tok_per_s
                                };
                                let est_label = if eff_tok_s > 0.0 {
                                    format!(
                                        "KV cache ~{kv_gb:.2} GB FP32 ({tier}) · full prefill ~{:.0} s",
                                        self.context_budget as f64 / eff_tok_s
                                    )
                                } else {
                                    format!("KV cache ~{kv_gb:.2} GB FP32 ({tier}) · prefill ETA after first run")
                                };
                                ui.label(
                                    RichText::new(est_label)
                                    .font(theme::ui_font(10.5))
                                    .color(theme::TEXT_MUTED()),
                                );
                                ui.separator();
                                let mut remove_idx = None;
                                for (i, item) in self.context_items.iter().enumerate() {
                                    ui.horizontal(|ui| {
                                        let short = item
                                            .rel_path
                                            .rsplit('/')
                                            .next()
                                            .unwrap_or(&item.rel_path);
                                        ui.label(
                                            RichText::new(format!("{short} ({})", item.tokens))
                                                .font(theme::ui_font(11.0))
                                                .color(theme::TEXT_BODY()),
                                        );
                                        if ui.small_button("×").clicked() {
                                            remove_idx = Some(i);
                                        }
                                    });
                                }
                                if let Some(i) = remove_idx {
                                    self.context_items.remove(i);
                                }
                                ui.separator();
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new("Skills")
                                            .font(theme::ui_font(11.5))
                                            .strong()
                                            .color(theme::TEXT_PRIMARY()),
                                    );
                                    if ui.small_button("Refresh").clicked() {
                                        self.skills = skills::load_skills(&self.root, self.has_folder);
                                    }
                                });
                                ui.label(
                                    RichText::new("Toggle on or invoke with /skill-id in chat")
                                        .font(theme::ui_font(9.5))
                                        .color(theme::TEXT_MUTED()),
                                );
                                let mut skills_dirty = false;
                                let mut open_skill_path: Option<PathBuf> = None;
                                for sk in &self.skills {
                                    let mut on = sk.always || self.enabled_skills.contains(&sk.id);
                                    ui.horizontal(|ui| {
                                        let cb = ui.add_enabled(
                                            !sk.always,
                                            egui::Checkbox::new(&mut on, ""),
                                        );
                                        if cb.changed() && !sk.always {
                                            if on {
                                                self.enabled_skills.insert(sk.id.clone());
                                            } else {
                                                self.enabled_skills.remove(&sk.id);
                                            }
                                            skills_dirty = true;
                                        }
                                        ui.label(
                                            RichText::new(format!("/{}", sk.id))
                                                .font(theme::code_font(10.0))
                                                .color(theme::TEXT_PRIMARY()),
                                        )
                                        .on_hover_text(format!("{} ({})\n{}", sk.name, sk.source, sk.description));
                                        if let Some(ref sp) = sk.path {
                                            if ui.small_button("Open").clicked() {
                                                open_skill_path = Some(sp.clone());
                                            }
                                        }
                                    });
                                }
                                if skills_dirty {
                                    let mut list: Vec<String> = self.enabled_skills.iter().cloned().collect();
                                    list.sort();
                                    self.settings.set("chat.enabled_skills", list.join(","));
                                }
                                if let Some(sp) = open_skill_path {
                                    self.open_file(sp);
                                }
                                ui.add_space(4.0);
                                ui.horizontal(|ui| {
                                    ui.add(
                                        TextEdit::singleline(&mut self.new_skill_name)
                                            .hint_text("new-skill-name")
                                            .desired_width(120.0),
                                    );
                                    if ui.small_button("+ Skill").clicked() {
                                        match skills::create_skill_template(&self.root, self.has_folder, &self.new_skill_name) {
                                            Ok((id, path)) => {
                                                self.new_skill_name.clear();
                                                self.skills = skills::load_skills(&self.root, self.has_folder);
                                                self.enabled_skills.insert(id);
                                                let mut list: Vec<String> = self.enabled_skills.iter().cloned().collect();
                                                list.sort();
                                                self.settings.set("chat.enabled_skills", list.join(","));
                                                self.open_file(path);
                                            }
                                            Err(e) => {
                                                self.status_msg = e;
                                            }
                                        }
                                    }
                                });
                            }
                            RightTab::Checkpoints => {
                                let mut restore_cp = None;
                                for cp in &self.checkpoints {
                                    theme::pill_frame(theme::DARK_CODE_BOX()).show(ui, |ui| {
                                        ui.set_width(ui.available_width());
                                        ui.horizontal(|ui| {
                                            draw_icon(ui, Icon::History, 14.0, theme::TEXT_MUTED());
                                            ui.vertical(|ui| {
                                                ui.label(
                                                    RichText::new(&cp.label)
                                                        .font(theme::ui_font(11.5))
                                                        .strong()
                                                        .color(theme::TEXT_PRIMARY()),
                                                );
                                                ui.label(
                                                    RichText::new(&cp.timestamp)
                                                        .font(theme::ui_font(10.0))
                                                        .color(theme::TEXT_MUTED()),
                                                );
                                            });
                                            ui.with_layout(
                                                Layout::right_to_left(Align::Center),
                                                |ui| {
                                                    if ui.small_button("Restore").clicked() {
                                                        restore_cp = Some(cp.clone());
                                                    }
                                                },
                                            );
                                        });
                                    });
                                    ui.add_space(4.0);
                                }
                                if let Some(cp) = restore_cp {
                                    let (hunks, st) = self.backend.restore(&cp);
                                    self.pending_hunks = hunks;
                                    self.agent_status = st;
                                    self.status_msg = format!("Restored {}", cp.label);
                                }
                            }
                        }
                    });
                });
            let edge_x = right_resp.response.rect.left();
            let top_y = full_rect.top() + theme::TITLE_BAR_H;
            let bot_y = full_rect.bottom() - theme::STATUS_BAR_H;
            let h = (bot_y - top_y).max(40.0);
            egui::Area::new(egui::Id::new("right_panel_resize_handle"))
                .order(egui::Order::Foreground)
                .fixed_pos(egui::pos2(edge_x - 6.0, top_y))
                .show(ctx, |ui| {
                    let (r, resp) =
                        ui.allocate_exact_size(egui::vec2(12.0, h), Sense::click_and_drag());
                    if resp.hovered() || resp.dragged() {
                        ctx.set_cursor_icon(CursorIcon::ResizeHorizontal);
                        ui.painter().line_segment(
                            [
                                egui::pos2(r.center().x, r.top()),
                                egui::pos2(r.center().x, r.bottom()),
                            ],
                            Stroke::new(2.0_f32, self.theme_preset.accent_color()),
                        );
                    }
                    if resp.dragged() {
                        if let Some(pos) = ctx.input(|i| i.pointer.latest_pos()) {
                            let left_reserve = if show_left { self.left_panel_w } else { 0.0 };
                            let max_w = (full_rect.width() - theme::RAIL_W - left_reserve - MIN_CENTER_W)
                                .max(312.0);
                            self.right_panel_w = (full_rect.right() - pos.x).clamp(312.0, max_w);
                        }
                    }
                    if resp.double_clicked() {
                        self.right_panel_w = theme::RIGHT_PANEL_W;
                    }
                });
        }

        // 4-6. Center Column (VS Code-style Agent Focus Mode OR normal Editor + Terminal)
        if self.agent_focus_mode {
            egui::CentralPanel::default()
                .frame(egui::Frame::new().inner_margin(Margin::same(10)))
                .show(ctx, |ui| {
                    focus_view::render_agent_focus(self, ui);
                });
        } else {
            egui::CentralPanel::default()
                .frame(egui::Frame::new().inner_margin(Margin::symmetric(4, 0)))
                .show(ctx, |ui| {
                    let total_h = ui.available_height();
                    let show_editor = !(self.bottom_panel_open && self.terminal_max);
                    let max_bottom_h = (total_h - 200.0).max(115.0);
                    let bottom_h = if self.bottom_panel_open {
                        if self.terminal_max {
                            total_h
                        } else {
                            self.bottom_panel_h.clamp(115.0, max_bottom_h)
                        }
                    } else {
                        0.0
                    };
                    let editor_h = (total_h - bottom_h - if self.bottom_panel_open { 8.0 } else { 0.0 }).max(180.0);

                    // Editor Card
                    if show_editor {
                        theme::dark_card_frame().show(ui, |ui| {
                            ui.set_height(editor_h);
                            ui.set_width(ui.available_width());

                            // Tab bar
                            let mut close_idx = None;
                            let mut close_others_idx: Option<usize> = None;
                            let mut close_right_idx: Option<usize> = None;
                            let mut close_all = false;
                            let mut tab_reveal: Option<PathBuf> = None;
                            let mut tab_copy: Option<(String, &'static str)> = None;
                            let mut tab_split_idx: Option<usize> = None;
                            egui::Frame::new()
                                .fill(theme::DARK_TAB_INACTIVE())
                                .inner_margin(Margin::symmetric(10, 6))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        for (i, tab) in self.tabs.iter().enumerate() {
                                            let active = !(self.hub.show_models_tab && self.hub.models_tab_focused)
                                                && self.extensions.selected_id.is_none()
                                                && self.active_tab == Some(i);
                                            let short = tab.rel_path.rsplit('/').next().unwrap_or(&tab.rel_path);
                                            let tab_bg = if active {
                                                theme::GLASS_FILL_STRONG()
                                            } else {
                                                egui::Color32::TRANSPARENT
                                            };
                                            let fr = egui::Frame::new()
                                                .fill(tab_bg)
                                                .corner_radius(CornerRadius {
                                                    nw: 5,
                                                    ne: 5,
                                                    sw: 0,
                                                    se: 0,
                                                })
                                                .inner_margin(Margin::symmetric(10, 5))
                                                .show(ui, |ui| {
                                                    ui.horizontal(|ui| {
                                                        if tab.buffer.is_dirty() {
                                                            let (dr, _) = ui.allocate_exact_size(egui::vec2(7.0, 7.0), Sense::hover());
                                                            ui.painter().circle_filled(dr.center(), 3.0, theme::WARNING());
                                                        }
                                                        let lbl = ui.add(
                                                            egui::Label::new(
                                                                RichText::new(short).font(theme::ui_font(12.0)).color(if active {
                                                                    theme::TEXT_PRIMARY()
                                                                } else {
                                                                    theme::TEXT_MUTED()
                                                                }),
                                                            )
                                                            .sense(Sense::click()),
                                                        );
                                                        if lbl.clicked() {
                                                            self.active_tab = Some(i);
                                                            self.extensions.selected_id = None;
                                                            self.hub.models_tab_focused = false;
                                                        }
                                                        if lbl.middle_clicked() {
                                                            close_idx = Some(i);
                                                        }
                                                        let t_rel = tab.rel_path.clone();
                                                        let t_path = tab.path.clone();
                                                        lbl.context_menu(|ui| {
                                                            if ui.button("Close").clicked() {
                                                                close_idx = Some(i);
                                                                ui.close_menu();
                                                            }
                                                            if ui.button("Close Others").clicked() {
                                                                close_others_idx = Some(i);
                                                                ui.close_menu();
                                                            }
                                                            if ui.button("Close to the Right").clicked() {
                                                                close_right_idx = Some(i);
                                                                ui.close_menu();
                                                            }
                                                            if ui.button("Close All").clicked() {
                                                                close_all = true;
                                                                ui.close_menu();
                                                            }
                                                            ui.separator();
                                                            if ui.button("Open to the Side").clicked() {
                                                                tab_split_idx = Some(i);
                                                                ui.close_menu();
                                                            }
                                                            if ui.button("Reveal in File Explorer").clicked() {
                                                                tab_reveal = Some(t_path.clone());
                                                                ui.close_menu();
                                                            }
                                                            ui.separator();
                                                            if ui.button("Copy Path").clicked() {
                                                                tab_copy = Some((t_path.display().to_string(), "path"));
                                                                ui.close_menu();
                                                            }
                                                            if ui.button("Copy Relative Path").clicked() {
                                                                tab_copy = Some((t_rel.clone(), "relative path"));
                                                                ui.close_menu();
                                                            }
                                                        });
                                                        if active
                                                            && icon_button(
                                                                ui,
                                                                Icon::Close,
                                                                16.0,
                                                                10.0,
                                                                egui::Color32::TRANSPARENT,
                                                                theme::GLASS_FILL_ACTIVE(),
                                                                Stroke::NONE,
                                                                theme::TEXT_MUTED(),
                                                                4.0,
                                                            )
                                                            .clicked()
                                                        {
                                                            close_idx = Some(i);
                                                        }
                                                    });
                                                });
                                            // Figma Make 2px top purple indicator on active tab
                                            if active {
                                                let tr = fr.response.rect;
                                                ui.painter().rect_filled(
                                                    Rect::from_min_size(tr.min, egui::vec2(tr.width(), 2.0)),
                                                    CornerRadius::ZERO,
                                                    self.theme_preset.purple_color(),
                                                );
                                            }
                                        }
                                        // Docked Models Hub tab (mirrors Extensions details pattern)
                                        if self.hub.show_models_tab {
                                            let m_active = self.hub.models_tab_focused && self.extensions.selected_id.is_none();
                                            let fr = egui::Frame::new()
                                                .fill(if m_active {
                                                    theme::GLASS_FILL_STRONG()
                                                } else {
                                                    egui::Color32::TRANSPARENT
                                                })
                                                .corner_radius(CornerRadius {
                                                    nw: 5,
                                                    ne: 5,
                                                    sw: 0,
                                                    se: 0,
                                                })
                                                .inner_margin(Margin::symmetric(10, 5))
                                                .show(ui, |ui| {
                                                    ui.horizontal(|ui| {
                                                        ui.spacing_mut().item_spacing.x = 5.0;
                                                        draw_icon(ui, Icon::Cpu, 11.0, self.theme_preset.purple_color());
                                                        let m_lbl = ui.add(
                                                            egui::Label::new(
                                                                RichText::new("Models")
                                                                    .font(theme::ui_font(12.0))
                                                                    .color(if m_active {
                                                                        theme::TEXT_PRIMARY()
                                                                    } else {
                                                                        theme::TEXT_MUTED()
                                                                    }),
                                                            )
                                                            .sense(Sense::click()),
                                                        );
                                                        if m_lbl.clicked() {
                                                            self.hub.models_tab_focused = true;
                                                            self.extensions.selected_id = None;
                                                        }
                                                        if m_active
                                                            && icon_button(
                                                                ui,
                                                                Icon::Close,
                                                                16.0,
                                                                10.0,
                                                                egui::Color32::TRANSPARENT,
                                                                theme::GLASS_FILL_ACTIVE(),
                                                                Stroke::NONE,
                                                                theme::TEXT_MUTED(),
                                                                4.0,
                                                            )
                                                            .on_hover_text("Close Models tab")
                                                            .clicked()
                                                        {
                                                            self.hub.show_models_tab = false;
                                                            self.hub.models_tab_focused = false;
                                                        }
                                                    });
                                                });
                                            if m_active {
                                                let tr = fr.response.rect;
                                                ui.painter().rect_filled(
                                                    Rect::from_min_size(tr.min, egui::vec2(tr.width(), 2.0)),
                                                    CornerRadius::ZERO,
                                                    self.theme_preset.purple_color(),
                                                );
                                            }
                                        }
                                        // Docked VS Code Extension Details tab (updates in-place, never jumps!)
                                        if let Some(sel_id) = self.extensions.selected_id.clone() {
                                            let ext_title = self
                                                .extensions
                                                .catalog
                                                .iter()
                                                .find(|e| e.id == sel_id)
                                                .map(|e| e.name.clone())
                                                .unwrap_or_else(|| "Extension".to_string());
                                            let fr = egui::Frame::new()
                                                .fill(theme::GLASS_FILL_STRONG())
                                                .corner_radius(CornerRadius {
                                                    nw: 5,
                                                    ne: 5,
                                                    sw: 0,
                                                    se: 0,
                                                })
                                                .inner_margin(Margin::symmetric(10, 5))
                                                .show(ui, |ui| {
                                                    ui.horizontal(|ui| {
                                                        ui.spacing_mut().item_spacing.x = 5.0;
                                                        draw_icon(ui, Icon::Blocks, 11.0, self.theme_preset.purple_color());
                                                        ui.label(
                                                            RichText::new(ext_title).font(theme::ui_font(12.0)).color(theme::TEXT_PRIMARY()),
                                                        );
                                                        if icon_button(
                                                            ui,
                                                            Icon::Close,
                                                            16.0,
                                                            10.0,
                                                            egui::Color32::TRANSPARENT,
                                                            theme::GLASS_FILL_ACTIVE(),
                                                            Stroke::NONE,
                                                            theme::TEXT_MUTED(),
                                                            4.0,
                                                        )
                                                        .on_hover_text("Close extension tab")
                                                        .clicked()
                                                        {
                                                            self.extensions.selected_id = None;
                                                        }
                                                    });
                                                });
                                            let tr = fr.response.rect;
                                            ui.painter().rect_filled(
                                                Rect::from_min_size(tr.min, egui::vec2(tr.width(), 2.0)),
                                                CornerRadius::ZERO,
                                                self.theme_preset.purple_color(),
                                            );
                                        }
                                        // Right tab-bar actions: Split editor + Editor actions menu
                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            ui.spacing_mut().item_spacing.x = 4.0;
                                            ui.scope(|ui| {
                                                let v = &mut ui.style_mut().visuals;
                                                v.widgets.inactive.weak_bg_fill = egui::Color32::TRANSPARENT;
                                                v.widgets.inactive.bg_stroke = Stroke::NONE;
                                                v.widgets.hovered.weak_bg_fill = theme::GLASS_FILL_HOVER();
                                                v.widgets.open.weak_bg_fill = theme::GLASS_FILL_STRONG();
                                                ui.menu_button(
                                                    RichText::new("...").font(theme::ui_font(12.0)).color(theme::TEXT_MUTED()),
                                                    |ui| {
                                                        if ui.button("Close other tabs").clicked() {
                                                            ui.close_menu();
                                                            if let Some(ai) = self.active_tab {
                                                                let keep = self.tabs.remove(ai);
                                                                self.tabs.clear();
                                                                self.tabs.push(keep);
                                                                self.active_tab = Some(0);
                                                                self.split_tab = None;
                                                            }
                                                        }
                                                        if ui.button("Close all tabs").clicked() {
                                                            ui.close_menu();
                                                            self.tabs.clear();
                                                            self.active_tab = None;
                                                            self.split_tab = None;
                                                        }
                                                        if ui.button("Save active file").clicked() {
                                                            ui.close_menu();
                                                            self.save_active();
                                                        }
                                                    },
                                                );
                                            });
                                            if icon_button(
                                                ui,
                                                Icon::Columns,
                                                22.0,
                                                13.0,
                                                if self.split_tab.is_some() {
                                                    theme::GLASS_FILL_ACTIVE()
                                                } else {
                                                    egui::Color32::TRANSPARENT
                                                },
                                                theme::GLASS_FILL_HOVER(),
                                                Stroke::NONE,
                                                theme::TEXT_MUTED(),
                                                5.0,
                                            )
                                            .on_hover_text("Split editor")
                                            .clicked()
                                            {
                                                if self.split_tab.is_some() {
                                                    self.split_tab = None;
                                                } else if !self.tabs.is_empty() {
                                                    let next = self.active_tab.map(|i| (i + 1) % self.tabs.len()).unwrap_or(0);
                                                    self.split_tab = Some(next);
                                                }
                                            }
                                            if let Some(ai) = self.active_tab {
                                                let is_html = self.tabs[ai]
                                                    .path
                                                    .extension()
                                                    .and_then(|e| e.to_str())
                                                    .is_some_and(|e| e.eq_ignore_ascii_case("html") || e.eq_ignore_ascii_case("htm"));
                                                if is_html
                                                    && ui
                                                        .add(
                                                            egui::Button::new(
                                                                RichText::new("Live")
                                                                    .font(theme::ui_font(10.5))
                                                                    .strong()
                                                                    .color(theme::ACCENT_PILL_TEXT()),
                                                            )
                                                            .fill(self.theme_preset.accent_color())
                                                            .corner_radius(CornerRadius::same(5))
                                                            .min_size(egui::vec2(0.0, 20.0)),
                                                        )
                                                        .on_hover_text("Save & open HTML Live Preview in browser")
                                                        .clicked()
                                                {
                                                    let p = self.tabs[ai].path.clone();
                                                    if self.tabs[ai].buffer.is_dirty() {
                                                        let txt = self.tabs[ai].buffer.text().to_string();
                                                        let _ = save_utf8_file(&p, &txt);
                                                    }
                                                    #[cfg(windows)]
                                                    {
                                                        let _ = hidden(std::process::Command::new("cmd"))
                                                            .args(["/C", "start", "", &p.to_string_lossy()])
                                                            .spawn();
                                                    }
                                                    self.status_msg = format!(
                                                        "Opened Live Preview: {}",
                                                        p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()
                                                    );
                                                }
                                            }
                                        });
                                    });
                                });
                            if let Some(ci) = close_idx {
                                self.tabs.remove(ci);
                                self.active_tab = if self.tabs.is_empty() {
                                    None
                                } else {
                                    Some(ci.min(self.tabs.len() - 1))
                                };
                                if self.split_tab.is_some_and(|s| s >= self.tabs.len()) {
                                    self.split_tab = None;
                                }
                            } else if let Some(keep) = close_others_idx {
                                if keep < self.tabs.len() {
                                    let kept = self.tabs.remove(keep);
                                    self.tabs.clear();
                                    self.tabs.push(kept);
                                    self.active_tab = Some(0);
                                    self.split_tab = None;
                                }
                            } else if let Some(from) = close_right_idx {
                                self.tabs.truncate(from + 1);
                                if self.active_tab.is_some_and(|a| a >= self.tabs.len()) {
                                    self.active_tab = Some(from);
                                }
                                if self.split_tab.is_some_and(|s| s >= self.tabs.len()) {
                                    self.split_tab = None;
                                }
                            } else if close_all {
                                self.tabs.clear();
                                self.active_tab = None;
                                self.split_tab = None;
                            }
                            if let Some(si) = tab_split_idx {
                                self.active_tab = Some(si);
                                self.split_tab = Some(si);
                            }
                            if let Some(rp) = tab_reveal {
                                #[cfg(target_os = "windows")]
                                {
                                    let arg = format!("/select,{}", rp.display());
                                    let _ = Command::new("explorer").arg(arg).spawn();
                                }
                            }
                            if let Some((val, kind)) = tab_copy {
                                ctx.copy_text(val.clone());
                                self.status_msg = format!("Copied {kind}: {val}");
                            }

                            if self.hub.show_models_tab && self.hub.models_tab_focused {
                                models_ui::render_models_tab(&mut self.hub, ui, self.theme_preset, &mut self.selected_model);
                            } else if self.extensions.selected_id.is_some() {
                                let (ext_act, ext_msg, ext_cmd) =
                                    extensions::render_extension_details_panel(&mut self.extensions, ui, self.theme_preset);
                                self.apply_extension_action(ctx, ext_act, ext_msg, ext_cmd);
                            } else {
                                // Figma Make dedicated Breadcrumbs bar directly below tabs
                                if let Some(idx) = self.active_tab {
                                    egui::Frame::new()
                                        .fill(theme::DARK_CODE_BOX())
                                        .inner_margin(Margin::symmetric(12, 4))
                                        .show(ui, |ui| {
                                            ui.horizontal(|ui| {
                                                ui.spacing_mut().item_spacing.x = 5.0;
                                                draw_icon(ui, file_icon(&self.tabs[idx].rel_path), 11.0, theme::SYN_FUNCTION());
                                                ui.label(
                                                    RichText::new(self.tabs[idx].rel_path.replace('/', " › "))
                                                        .font(theme::ui_font(11.0))
                                                        .color(theme::TEXT_MUTED()),
                                                );
                                            });
                                        });
                                }

                                // In-editor Find & Replace bar (Ctrl+F)
                                if self.show_find {
                                    egui::Frame::new()
                                        .fill(theme::DARK_CODE_BOX())
                                        .stroke(Stroke::new(0.8_f32, theme::GLASS_BORDER()))
                                        .inner_margin(Margin::symmetric(10, 5))
                                        .show(ui, |ui| {
                                            ui.horizontal(|ui| {
                                                ui.spacing_mut().item_spacing.x = 6.0;
                                                draw_icon(ui, Icon::Search, 12.0, theme::TEXT_MUTED());
                                                let f_resp = ui.add(
                                                    TextEdit::singleline(&mut self.find_query)
                                                        .hint_text("Find...")
                                                        .font(theme::code_font(11.0))
                                                        .desired_width(140.0),
                                                );
                                                if f_resp.changed() {
                                                    self.find_status.clear();
                                                }
                                                ui.toggle_value(&mut self.find_regex, ".*").on_hover_text("Use regular expression");
                                                ui.add(
                                                    TextEdit::singleline(&mut self.replace_query)
                                                        .hint_text("Replace...")
                                                        .font(theme::code_font(11.0))
                                                        .desired_width(120.0),
                                                );
                                                let count_label = if let Some(idx) = self.active_tab {
                                                    if self.find_query.is_empty() {
                                                        String::new()
                                                    } else if self.find_regex {
                                                        match self.tabs[idx].buffer.find_all(&self.find_query, true) {
                                                            Ok(v) => format!("{} matches", v.len()),
                                                            Err(_) => "bad regex".to_string(),
                                                        }
                                                    } else {
                                                        let c = self.tabs[idx].text_shadow.matches(&self.find_query).count();
                                                        format!("{c} matches")
                                                    }
                                                } else {
                                                    String::new()
                                                };
                                                if ui
                                                    .add(
                                                        egui::Button::new(
                                                            RichText::new("Replace All")
                                                                .font(theme::ui_font(10.5))
                                                                .color(theme::ACCENT_PILL_TEXT()),
                                                        )
                                                        .fill(self.theme_preset.accent_color())
                                                        .stroke(Stroke::NONE)
                                                        .corner_radius(CornerRadius::same(4)),
                                                    )
                                                    .clicked()
                                                    && !self.find_query.is_empty()
                                                {
                                                    if let Some(idx) = self.active_tab {
                                                        match self.tabs[idx].buffer.replace_all(
                                                            &self.find_query,
                                                            &self.replace_query,
                                                            self.find_regex,
                                                        ) {
                                                            Ok(n) => {
                                                                self.tabs[idx].text_shadow = self.tabs[idx].buffer.text().to_string();
                                                                self.tabs[idx].cached_galley = None;
                                                                self.tabs[idx].shadow_dirty = false;
                                                                self.find_status = format!("Replaced {n}");
                                                            }
                                                            Err(e) => {
                                                                self.find_status = e.to_string();
                                                            }
                                                        }
                                                    }
                                                }
                                                if !self.find_status.is_empty() {
                                                    ui.label(
                                                        RichText::new(&self.find_status).font(theme::ui_font(10.5)).color(theme::SUCCESS()),
                                                    );
                                                } else if !count_label.is_empty() {
                                                    ui.label(
                                                        RichText::new(count_label).font(theme::ui_font(10.5)).color(theme::TEXT_MUTED()),
                                                    );
                                                }
                                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                                    if icon_button(
                                                        ui,
                                                        Icon::Close,
                                                        16.0,
                                                        9.0,
                                                        egui::Color32::TRANSPARENT,
                                                        theme::GLASS_FILL_HOVER(),
                                                        Stroke::NONE,
                                                        theme::TEXT_MUTED(),
                                                        3.0,
                                                    )
                                                    .on_hover_text("Close (Esc)")
                                                    .clicked()
                                                    {
                                                        self.show_find = false;
                                                    }
                                                });
                                            });
                                        });
                                }

                                // Inline diff + code body + minimap
                                let review_reserve = if self.pending_hunks.is_empty() { 0.0 } else { 38.0 };
                                let body_h = (ui.available_height() - review_reserve).max(80.0);
                                let diff_reserve = if self.pending_hunks.is_empty() {
                                    0.0
                                } else {
                                    (body_h * 0.42).clamp(90.0, 150.0)
                                };
                                let code_h = (body_h - diff_reserve).max(90.0);
                                let mut accepted_hunk = None;
                                let mut rejected_hunk = None;

                                ui.horizontal_top(|ui| {
                                    let minimap_reserve = if self.show_minimap && self.split_tab.is_none() { 52.0 } else { 0.0 };
                                    let split_reserve = if self.split_tab.is_some() {
                                        (ui.available_width() * 0.44).max(160.0)
                                    } else {
                                        0.0
                                    };
                                    let main_w = (ui.available_width() - minimap_reserve - split_reserve).max(160.0);
                                    let mut editor_scroll_info: Option<(egui::Id, egui::scroll_area::State, f32, f32)> = None;
                                    ui.allocate_ui_with_layout(egui::vec2(main_w, body_h), Layout::top_down(Align::Min), |ui| {
                                        ui.set_width(main_w);
                                        ui.set_max_width(main_w);
                                        ui.set_clip_rect(ui.max_rect().intersect(ui.clip_rect()));
                                        let scroll_out =
                                            ScrollArea::both().id_salt("editor_code_scroll").max_height(code_h).show(ui, |ui| {
                                                if let Some(idx) = self.active_tab {
                                                    let code_sz = self.code_font_size;
                                                    let wrap_on = self.word_wrap;
                                                    let tab = &mut self.tabs[idx];
                                                    let lang = tab.lang;
                                                    let cached = &mut tab.cached_galley;
                                                    let mut layouter = |ui: &egui::Ui, string: &str, wrap_width: f32| {
                                                        let h = fast_hash_str(string);
                                                        if let Some((ch, ref galley)) = *cached {
                                                            if ch == h {
                                                                return galley.clone();
                                                            }
                                                        }
                                                        let mut job = egui::text::LayoutJob::default();
                                                        job.wrap.max_width = if wrap_on { wrap_width } else { f32::INFINITY };
                                                        let font = theme::code_font(code_sz);
                                                        let default_fmt = egui::TextFormat::simple(font.clone(), theme::TEXT_BODY());
                                                        if string.len() > 120 * 1024 || lang == Language::Plain {
                                                            job.append(string, 0.0, default_fmt);
                                                        } else {
                                                            let spans_per_line = highlight_document(lang, string);
                                                            for (li, line) in string.split('\n').enumerate() {
                                                                if li > 0 {
                                                                    job.append("\n", 0.0, default_fmt.clone());
                                                                }
                                                                let mut cur = 0usize;
                                                                if let Some(spans) = spans_per_line.get(li) {
                                                                    for sp in spans {
                                                                        if sp.start > cur && sp.start <= line.len() {
                                                                            job.append(&line[cur..sp.start], 0.0, default_fmt.clone());
                                                                        }
                                                                        let end = sp.end.min(line.len());
                                                                        if sp.start < end {
                                                                            job.append(
                                                                                &line[sp.start..end],
                                                                                0.0,
                                                                                egui::TextFormat::simple(
                                                                                    font.clone(),
                                                                                    theme::token_color(sp.kind),
                                                                                ),
                                                                            );
                                                                        }
                                                                        cur = end;
                                                                    }
                                                                }
                                                                if cur < line.len() {
                                                                    job.append(&line[cur..], 0.0, default_fmt.clone());
                                                                }
                                                            }
                                                        }
                                                        let galley = ui.fonts(|f| f.layout_job(job));
                                                        *cached = Some((h, galley.clone()));
                                                        galley
                                                    };

                                                    let mut changed = false;
                                                    let line_count = tab.buffer.line_count();
                                                    ui.horizontal_top(|ui| {
                                                        if self.show_line_numbers && line_count <= 4000 {
                                                            if tab.cached_gutter.0 != line_count {
                                                                use std::fmt::Write;
                                                                let mut g = String::with_capacity(line_count * 5);
                                                                for n in 1..=line_count {
                                                                    if n > 1 {
                                                                        g.push('\n');
                                                                    }
                                                                    let _ = write!(g, "{n:>4}");
                                                                }
                                                                tab.cached_gutter = (line_count, g);
                                                            }
                                                            ui.add_space(6.0);
                                                            ui.label(
                                                                RichText::new(&tab.cached_gutter.1)
                                                                    .font(theme::code_font(code_sz))
                                                                    .color(theme::LINE_GUTTER_TEXT()),
                                                            );
                                                            ui.add_space(4.0);
                                                        }
                                                        let editor_id = ide_actions::editor_id(&tab.path);
                                                        let file_name = tab
                                                            .path
                                                            .file_name()
                                                            .map(|n| n.to_string_lossy().to_string())
                                                            .unwrap_or_default();
                                                        let pre_changed = {
                                                            let mut hooks = ide_actions::EditorHooks {
                                                                cmd: &mut self.pending_editor_cmd,
                                                                caret: &mut self.pending_caret,
                                                                reveal: &mut self.reveal_caret,
                                                                snippets: &self.snippets,
                                                                status: &mut self.status_msg,
                                                            };
                                                            ide_actions::editor_pre_input(ui, editor_id, &mut tab.text_shadow, lang, &file_name, &mut hooks)
                                                        };
                                                        let out = TextEdit::multiline(&mut tab.text_shadow)
                                                            .id(editor_id)
                                                            .font(theme::code_font(code_sz))
                                                            .code_editor()
                                                            .frame(false)
                                                            .desired_width(f32::INFINITY)
                                                            .layouter(&mut layouter)
                                                            .show(ui);
                                                        if self.reveal_caret {
                                                            self.reveal_caret = false;
                                                            ide_actions::reveal_caret(ui, &out);
                                                        }
                                                        if let Some(r) = out.cursor_range {
                                                            self.caret_line_col = {
                                                                let c = r.primary.ccursor.index;
                                                                let t = &tab.text_shadow;
                                                                let b = t.char_indices().nth(c).map(|(b, _)| b).unwrap_or(t.len());
                                                                let line = t[..b].matches('\n').count() + 1;
                                                                let col = t[..b].rsplit('\n').next().map(|s| s.chars().count()).unwrap_or(0) + 1;
                                                                (line, col)
                                                            };
                                                        }
                                                        changed = out.response.changed() || pre_changed;
                                                    });
                                                    if changed {
                                                        tab.shadow_dirty = true;
                                                        tab.sync_from_shadow();
                                                    }
                                                }
                                            });
                                        editor_scroll_info = Some((
                                            scroll_out.id,
                                            scroll_out.state,
                                            scroll_out.content_size.y.max(1.0),
                                            scroll_out.inner_rect.height().max(1.0),
                                        ));

                                        // Always-visible inline diff hunk drawer above review bar
                                        if !self.pending_hunks.is_empty() {
                                            ScrollArea::vertical()
                                                .id_salt("inline_diff_scroll")
                                                .max_height(diff_reserve)
                                                .show(ui, |ui| {
                                                    for h in &self.pending_hunks {
                                                        egui::Frame::new()
                                                            .fill(theme::GLASS_FILL())
                                                            .inner_margin(Margin::symmetric(10, 4))
                                                            .show(ui, |ui| {
                                                                ui.horizontal(|ui| {
                                                                    draw_icon(ui, Icon::Sparkles, 13.0, theme::WARNING());
                                                                    ui.label(
                                                                        RichText::new(format!(
                                                                            "Agent edit · {}:{}",
                                                                            h.file_rel, h.start_line
                                                                        ))
                                                                        .font(theme::ui_font(11.0))
                                                                        .color(theme::TEXT_PRIMARY()),
                                                                    );
                                                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                                                        if ui
                                                                            .add(
                                                                                egui::Button::new(
                                                                                    RichText::new("Accept")
                                                                                        .font(theme::ui_font(11.0))
                                                                                        .color(theme::ACCENT_PILL_TEXT()),
                                                                                )
                                                                                .fill(self.theme_preset.accent_color())
                                                                                .stroke(Stroke::NONE),
                                                                            )
                                                                            .clicked()
                                                                        {
                                                                            accepted_hunk = Some(h.id);
                                                                        }
                                                                        if ui
                                                                            .add(
                                                                                egui::Button::new(
                                                                                    RichText::new("Reject")
                                                                                        .font(theme::ui_font(11.0))
                                                                                        .color(theme::TEXT_PRIMARY()),
                                                                                )
                                                                                .fill(theme::GLASS_FILL_STRONG()),
                                                                            )
                                                                            .clicked()
                                                                        {
                                                                            rejected_hunk = Some(h.id);
                                                                        }
                                                                    });
                                                                });
                                                            });
                                                        for rl in &h.removed_lines {
                                                            let (rr, _) = ui.allocate_exact_size(
                                                                egui::vec2(ui.available_width(), 19.0),
                                                                Sense::hover(),
                                                            );
                                                            ui.painter().rect_filled(rr, 0.0, theme::REMOVED_LINE_BG);
                                                            ui.painter().rect_filled(
                                                                Rect::from_min_size(rr.left_top(), egui::vec2(2.0, rr.height())),
                                                                0.0,
                                                                theme::REMOVED_STRIPE,
                                                            );
                                                            ui.painter().text(
                                                                egui::pos2(rr.left() + 10.0, rr.center().y),
                                                                egui::Align2::LEFT_CENTER,
                                                                format!("- {rl}"),
                                                                theme::code_font(11.5),
                                                                theme::REMOVED(),
                                                            );
                                                        }
                                                        for al in &h.added_lines {
                                                            let (ar, _) = ui.allocate_exact_size(
                                                                egui::vec2(ui.available_width(), 19.0),
                                                                Sense::hover(),
                                                            );
                                                            ui.painter().rect_filled(ar, 0.0, theme::SUCCESS_LINE_BG);
                                                            ui.painter().rect_filled(
                                                                Rect::from_min_size(ar.left_top(), egui::vec2(2.0, ar.height())),
                                                                0.0,
                                                                theme::SUCCESS(),
                                                            );
                                                            ui.painter().text(
                                                                egui::pos2(ar.left() + 10.0, ar.center().y),
                                                                egui::Align2::LEFT_CENTER,
                                                                format!("+ {al}"),
                                                                theme::code_font(11.5),
                                                                theme::SUCCESS(),
                                                            );
                                                        }
                                                    }
                                                });
                                        }
                                    });

                                    // Real interactive Minimap synced with editor_code_scroll (hidden when split pane is open)
                                    if self.show_minimap && self.split_tab.is_none() {
                                        let (mm_rect, mm_resp) =
                                            ui.allocate_exact_size(egui::vec2(50.0, code_h.max(80.0)), Sense::click_and_drag());
                                        ui.painter().rect_filled(mm_rect, CornerRadius::same(4), theme::MINIMAP_BG());
                                        if let Some(idx) = self.active_tab {
                                            let text = &self.tabs[idx].text_shadow;
                                            let total_lines = self.tabs[idx].buffer.line_count().max(1);
                                            let usable_h = (mm_rect.height() - 8.0).max(16.0);
                                            let step = 3.0_f32;
                                            let max_slots = ((usable_h / step) as usize).max(1);
                                            let draw_count = total_lines.min(max_slots);
                                            let map_h = (draw_count as f32 * step).min(usable_h);

                                            // Draw real line indentation/length bars sampled evenly across the file.
                                            let lines_vec: Vec<&str> = text.lines().collect();
                                            for slot in 0..draw_count {
                                                let li = if total_lines <= max_slots {
                                                    slot
                                                } else {
                                                    (slot * total_lines) / draw_count
                                                };
                                                let line = lines_vec.get(li).copied().unwrap_or("");
                                                let trimmed = line.trim_start();
                                                let y = mm_rect.top() + 4.0 + (slot as f32) * step;
                                                let is_diff = self
                                                    .pending_hunks
                                                    .iter()
                                                    .any(|h| li + 1 >= h.start_line && li + 1 < h.start_line + 4);
                                                if trimmed.is_empty() && !is_diff {
                                                    continue;
                                                }
                                                let indent = ((line.len() - trimmed.len()) as f32 * 0.65).min(14.0);
                                                let raw_w = (trimmed.len() as f32 * 0.55).clamp(4.0, 38.0 - indent);
                                                let col = if is_diff {
                                                    theme::SUCCESS()
                                                } else if trimmed.starts_with("//") || trimmed.starts_with('#') {
                                                    theme::TEXT_DIM()
                                                } else {
                                                    theme::MINIMAP_BAR
                                                };
                                                ui.painter().rect_filled(
                                                    Rect::from_min_size(
                                                        egui::pos2(mm_rect.left() + 4.0 + indent, y),
                                                        egui::vec2(raw_w, 1.8),
                                                    ),
                                                    0.0,
                                                    col,
                                                );
                                            }

                                            // Real live-synced viewport box + click/drag-to-scroll.
                                            if let Some((scroll_id, mut st, content_h, view_h)) = editor_scroll_info {
                                                let max_scroll = (content_h - view_h).max(0.0);
                                                let vp_frac = (view_h / content_h).clamp(0.08, 1.0);
                                                let vp_h = (vp_frac * map_h).max(20.0).min(map_h);
                                                let scroll_frac = if max_scroll > 0.5 {
                                                    (st.offset.y / max_scroll).clamp(0.0, 1.0)
                                                } else {
                                                    0.0
                                                };
                                                let vp_top = mm_rect.top() + 4.0 + scroll_frac * (map_h - vp_h);
                                                let vp_rect = Rect::from_min_size(
                                                    egui::pos2(mm_rect.left() + 1.0, vp_top),
                                                    egui::vec2(mm_rect.width() - 2.0, vp_h),
                                                );
                                                ui.painter().rect_filled(
                                                    vp_rect,
                                                    CornerRadius::same(2),
                                                    if mm_resp.hovered() || mm_resp.dragged() {
                                                        theme::GLASS_FILL_HOVER()
                                                    } else {
                                                        theme::GLASS_FILL()
                                                    },
                                                );
                                                ui.painter().rect_stroke(
                                                    vp_rect,
                                                    2.0,
                                                    Stroke::new(0.6_f32, theme::MINIMAP_VP_BORDER),
                                                    egui::StrokeKind::Inside,
                                                );
                                                if mm_resp.hovered() {
                                                    ctx.set_cursor_icon(CursorIcon::PointingHand);
                                                }
                                                if mm_resp.dragged() {
                                                    ctx.set_cursor_icon(CursorIcon::Grabbing);
                                                }
                                                if (mm_resp.clicked() || mm_resp.dragged()) && max_scroll > 0.5 {
                                                    if let Some(pos) = ctx.input(|i| i.pointer.latest_pos()) {
                                                        let travel = (map_h - vp_h).max(1.0);
                                                        let target_frac =
                                                            ((pos.y - mm_rect.top() - 4.0 - vp_h * 0.5) / travel).clamp(0.0, 1.0);
                                                        st.offset.y = target_frac * max_scroll;
                                                        st.store(ctx, scroll_id);
                                                        ctx.request_repaint();
                                                    }
                                                }
                                            }
                                        }
                                    }

                                    // Figma Make side-by-side Split Editor read-only pane
                                    if let Some(si) = self.split_tab.and_then(|i| (i < self.tabs.len()).then_some(i)) {
                                        let sw = ui.available_width().max(140.0);
                                        ui.allocate_ui_with_layout(egui::vec2(sw, body_h), Layout::top_down(Align::Min), |ui| {
                                            ui.set_clip_rect(ui.max_rect().intersect(ui.clip_rect()));
                                            egui::Frame::new()
                                                .fill(theme::DARK_CODE_BOX())
                                                .stroke(Stroke::new(1.0_f32, theme::DIVIDER_SUBTLE()))
                                                .inner_margin(Margin::symmetric(10, 6))
                                                .show(ui, |ui| {
                                                    ui.vertical(|ui| {
                                                        ui.set_width((sw - 22.0).max(80.0));
                                                        ui.set_height((body_h - 14.0).max(60.0));
                                                        let mut close_split = false;
                                                        ui.horizontal(|ui| {
                                                            draw_icon(
                                                                ui,
                                                                file_icon(&self.tabs[si].rel_path),
                                                                11.0,
                                                                theme::file_icon_color(&self.tabs[si].rel_path),
                                                            );
                                                            ui.label(
                                                                RichText::new(&self.tabs[si].rel_path)
                                                                    .font(theme::code_font(11.0))
                                                                    .color(theme::TEXT_MUTED()),
                                                            );
                                                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                                                if icon_button(
                                                                    ui,
                                                                    Icon::Close,
                                                                    16.0,
                                                                    9.0,
                                                                    egui::Color32::TRANSPARENT,
                                                                    theme::GLASS_FILL_HOVER(),
                                                                    Stroke::NONE,
                                                                    theme::TEXT_MUTED(),
                                                                    3.0,
                                                                )
                                                                .clicked()
                                                                {
                                                                    close_split = true;
                                                                }
                                                            });
                                                        });
                                                        ui.separator();
                                                        ScrollArea::both().id_salt("split_editor_scroll").auto_shrink([false, false]).show(
                                                            ui,
                                                            |ui| {
                                                                ui.label(
                                                                    RichText::new(&self.tabs[si].text_shadow)
                                                                        .font(theme::code_font(self.code_font_size))
                                                                        .color(theme::TEXT_BODY()),
                                                                );
                                                            },
                                                        );
                                                        if close_split {
                                                            self.split_tab = None;
                                                        }
                                                    });
                                                });
                                        });
                                    }
                                });

                                if let Some(id) = accepted_hunk {
                                    self.apply_hunk_action(id, true);
                                }
                                if let Some(id) = rejected_hunk {
                                    self.apply_hunk_action(id, false);
                                }

                                // Figma Make Review Bar (`#1c1b28`, Sparkles, Agent edits +A -R, Reject, #a88aff Accept)
                                if !self.pending_hunks.is_empty() {
                                    egui::Frame::new()
                                        .fill(theme::REVIEW_BG())
                                        .stroke(Stroke::new(0.8_f32, theme::GLASS_BORDER()))
                                        .inner_margin(Margin::symmetric(14, 7))
                                        .show(ui, |ui| {
                                            ui.horizontal(|ui| {
                                                draw_icon(ui, Icon::Sparkles, 14.0, self.theme_preset.purple_color());
                                                ui.label(
                                                    RichText::new("Agent edits").font(theme::ui_font(12.0)).color(theme::TEXT_PRIMARY()),
                                                );
                                                ui.label(
                                                    RichText::new(format!("+{hunk_add}"))
                                                        .font(theme::code_font(11.5))
                                                        .strong()
                                                        .color(theme::SUCCESS()),
                                                );
                                                ui.label(
                                                    RichText::new(format!("-{hunk_rem}"))
                                                        .font(theme::code_font(11.5))
                                                        .strong()
                                                        .color(theme::REMOVED()),
                                                );
                                                ui.label(
                                                    RichText::new(format!("({} {})", hunk_files, plural_files(hunk_files)))
                                                        .font(theme::ui_font(11.0))
                                                        .color(theme::TEXT_MUTED()),
                                                );
                                                if ui
                                                    .add(
                                                        egui::Label::new(
                                                            RichText::new(format!("{} pending", self.pending_hunks.len()))
                                                                .font(theme::ui_font(11.0))
                                                                .color(self.theme_preset.purple_color()),
                                                        )
                                                        .sense(Sense::click()),
                                                    )
                                                    .on_hover_text("Open Review agent edits modal")
                                                    .clicked()
                                                {
                                                    self.show_review_modal = true;
                                                }
                                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                                    if ui
                                                        .add(
                                                            egui::Button::new(
                                                                RichText::new("Accept all")
                                                                    .font(theme::ui_font(11.5))
                                                                    .color(theme::FOCUS_ACCEPT_FG),
                                                            )
                                                            .fill(self.theme_preset.purple_color())
                                                            .stroke(Stroke::NONE)
                                                            .corner_radius(CornerRadius::same(6)),
                                                        )
                                                        .clicked()
                                                    {
                                                        self.accept_all_hunks();
                                                    }
                                                    if ui
                                                        .add(
                                                            egui::Button::new(
                                                                RichText::new("Reject all")
                                                                    .font(theme::ui_font(11.5))
                                                                    .color(theme::TEXT_PRIMARY()),
                                                            )
                                                            .fill(theme::GLASS_FILL_STRONG())
                                                            .stroke(Stroke::new(0.6_f32, theme::GLASS_BORDER()))
                                                            .corner_radius(CornerRadius::same(6)),
                                                        )
                                                        .clicked()
                                                    {
                                                        self.reject_all_hunks();
                                                    }
                                                });
                                            });
                                        });
                                }
                            }
                        });
                    }

                    // 6. Bottom Panel (Terminal / Problems / Output)
                    if self.bottom_panel_open {
                        if show_editor {
                            let (div_r, d_resp) =
                                ui.allocate_exact_size(egui::vec2(ui.available_width(), theme::GAP.min(8.0)), Sense::click_and_drag());
                            if d_resp.hovered() || d_resp.dragged() {
                                ctx.set_cursor_icon(CursorIcon::ResizeVertical);
                                ui.painter().line_segment(
                                    [div_r.left_center(), div_r.right_center()],
                                    Stroke::new(2.0_f32, self.theme_preset.accent_color()),
                                );
                            }
                            if d_resp.dragged() {
                                if let Some(pos) = ctx.input(|i| i.pointer.latest_pos()) {
                                    let bot_edge = full_rect.bottom() - theme::STATUS_BAR_H;
                                    let max_h = (total_h - 200.0).max(115.0);
                                    self.bottom_panel_h = (bot_edge - pos.y).clamp(115.0, max_h);
                                }
                            }
                            if d_resp.double_clicked() {
                                self.bottom_panel_h = 155.0;
                            }
                        }
                        theme::dark_card_frame().inner_margin(Margin::symmetric(12, 8)).show(ui, |ui| {
                            ui.set_height(bottom_h - 16.0);
                            ui.set_width(ui.available_width());
                            let mut term_toolbar: Option<TermToolbarAction> = None;
                            ui.horizontal(|ui| {
                                let hdr_w = ui.available_width();
                                let is_term = self.bottom_tab == BottomTab::Tasks;
                                let show_shell_label = is_term && hdr_w >= 580.0;
                                let compact_tabs = hdr_w < 580.0;
                                let base_right_w = if is_term {
                                    138.0 + if show_shell_label { 64.0 } else { 0.0 }
                                } else {
                                    0.0
                                };
                                let input_w = if is_term {
                                    (hdr_w - base_right_w - 80.0 - 38.0).clamp(0.0, 180.0)
                                } else {
                                    0.0
                                };
                                let show_input = is_term && input_w >= 48.0;
                                let right_reserve = if is_term {
                                    base_right_w + if show_input { input_w + 26.0 } else { 0.0 }
                                } else if self.bottom_tab == BottomTab::Terminal {
                                    (190.0 + self.terminals.sessions.len().max(1) as f32 * 118.0).min(hdr_w * 0.55)
                                } else {
                                    0.0
                                };
                                let left_w = (hdr_w - right_reserve - 8.0).max(0.0);
                                let dbg_lbl = if compact_tabs { "Debug" } else { "Debug Console" };

                                ui.allocate_ui_with_layout(egui::vec2(left_w, 22.0), Layout::left_to_right(Align::Center), |ui| {
                                    ui.set_clip_rect(ui.max_rect().intersect(ui.clip_rect()));
                                    ui.spacing_mut().item_spacing.x = if compact_tabs { 10.0 } else { 14.0 };
                                    for (lbl, bt) in [
                                        ("Terminal".to_string(), BottomTab::Terminal),
                                        (
                                            if self.active_cmd_rx.is_some() { "Tasks •".to_string() } else { "Tasks".to_string() },
                                            BottomTab::Tasks,
                                        ),
                                        (format!("Problems {}", self.problems.len()), BottomTab::Problems),
                                        ("Output".to_string(), BottomTab::Output),
                                        (dbg_lbl.to_string(), BottomTab::DebugConsole),
                                    ] {
                                        let act = self.bottom_tab == bt;
                                        let resp = ui.add(
                                            egui::Label::new(RichText::new(lbl).font(theme::ui_font(11.5)).strong().color(if act {
                                                theme::TEXT_PRIMARY()
                                            } else {
                                                theme::TEXT_DIM()
                                            }))
                                            .sense(Sense::click()),
                                        );
                                        if act {
                                            ui.painter().line_segment(
                                                [
                                                    egui::pos2(resp.rect.left(), resp.rect.bottom() + 2.0),
                                                    egui::pos2(resp.rect.right(), resp.rect.bottom() + 2.0),
                                                ],
                                                Stroke::new(1.5_f32, theme::TEXT_PRIMARY()),
                                            );
                                        }
                                        if resp.clicked() {
                                            self.bottom_tab = bt;
                                        }
                                    }
                                });
                                if is_term {
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        ui.spacing_mut().item_spacing.x = 4.0;
                                        if self.active_cmd_rx.is_some() {
                                            if ui
                                                .add(
                                                    egui::Button::new(
                                                        RichText::new("Stop").font(theme::ui_font(11.0)).color(theme::TEXT_PRIMARY()),
                                                    )
                                                    .fill(theme::CLOSE_HOVER),
                                                )
                                                .clicked()
                                            {
                                                self.stop_command();
                                            }
                                        } else if ui
                                            .add(
                                                egui::Button::new(
                                                    RichText::new("Run").font(theme::ui_font(11.0)).color(theme::TEXT_PRIMARY()),
                                                )
                                                .fill(theme::GLASS_FILL_STRONG()),
                                            )
                                            .clicked()
                                        {
                                            let c = self.run_cmd_input.clone();
                                            self.start_command(c);
                                        }
                                        if show_input {
                                            let mut submit_term_cmd = false;
                                            egui::Frame::new()
                                                .fill(theme::DARK_CODE_BOX())
                                                .stroke(Stroke::new(0.5_f32, theme::GLASS_BORDER()))
                                                .corner_radius(CornerRadius::same(6))
                                                .inner_margin(Margin::symmetric(8, 3))
                                                .show(ui, |ui| {
                                                    let term_resp = ui.add(
                                                        TextEdit::singleline(&mut self.run_cmd_input)
                                                            .frame(false)
                                                            .font(theme::code_font(11.0))
                                                            .text_color(theme::TEXT_PRIMARY())
                                                            .desired_width(input_w),
                                                    );
                                                    if term_resp.has_focus() && !self.cmd_history.is_empty() {
                                                        if ui.input(|i| i.key_pressed(Key::ArrowUp)) {
                                                            let next = match self.cmd_hist_idx {
                                                                None => self.cmd_history.len() - 1,
                                                                Some(idx) => idx.saturating_sub(1),
                                                            };
                                                            self.cmd_hist_idx = Some(next);
                                                            self.run_cmd_input = self.cmd_history[next].clone();
                                                        } else if ui.input(|i| i.key_pressed(Key::ArrowDown)) {
                                                            if let Some(idx) = self.cmd_hist_idx {
                                                                if idx + 1 < self.cmd_history.len() {
                                                                    self.cmd_hist_idx = Some(idx + 1);
                                                                    self.run_cmd_input = self.cmd_history[idx + 1].clone();
                                                                } else {
                                                                    self.cmd_hist_idx = None;
                                                                    self.run_cmd_input.clear();
                                                                }
                                                            }
                                                        }
                                                    }
                                                    if (term_resp.has_focus() || term_resp.lost_focus())
                                                        && ui.input(|i| i.key_pressed(Key::Enter))
                                                    {
                                                        submit_term_cmd = true;
                                                    }
                                                });
                                            if submit_term_cmd {
                                                let c = self.run_cmd_input.clone();
                                                self.start_command(c);
                                            }
                                        }
                                        ui.add_space(4.0);
                                        if icon_button(
                                            ui,
                                            Icon::Close,
                                            18.0,
                                            10.0,
                                            egui::Color32::TRANSPARENT,
                                            theme::GLASS_FILL_HOVER(),
                                            Stroke::NONE,
                                            theme::TEXT_MUTED(),
                                            4.0,
                                        )
                                        .on_hover_text("Close panel")
                                        .clicked()
                                        {
                                            self.bottom_panel_open = false;
                                            self.terminal_max = false;
                                        }
                                        if icon_button(
                                            ui,
                                            if self.terminal_max { Icon::ArrowsMinimize } else { Icon::Scan },
                                            18.0,
                                            10.0,
                                            egui::Color32::TRANSPARENT,
                                            theme::GLASS_FILL_HOVER(),
                                            Stroke::NONE,
                                            theme::TEXT_MUTED(),
                                            4.0,
                                        )
                                        .on_hover_text(if self.terminal_max {
                                            "Restore panel size"
                                        } else {
                                            "Maximize panel size"
                                        })
                                        .clicked()
                                        {
                                            self.terminal_max = !self.terminal_max;
                                        }
                                        if icon_button(
                                            ui,
                                            Icon::Trash,
                                            18.0,
                                            11.0,
                                            egui::Color32::TRANSPARENT,
                                            theme::GLASS_FILL_HOVER(),
                                            Stroke::NONE,
                                            theme::TEXT_MUTED(),
                                            4.0,
                                        )
                                        .on_hover_text("Clear terminal")
                                        .clicked()
                                        {
                                            self.terminal_lines.clear();
                                        }
                                        if icon_button(
                                            ui,
                                            Icon::Plus,
                                            18.0,
                                            11.0,
                                            egui::Color32::TRANSPARENT,
                                            theme::GLASS_FILL_HOVER(),
                                            Stroke::NONE,
                                            theme::TEXT_MUTED(),
                                            4.0,
                                        )
                                        .on_hover_text("New terminal")
                                        .clicked()
                                        {
                                            self.terminal_lines.clear();
                                            self.run_cmd_input.clear();
                                        }
                                        if show_shell_label {
                                            ui.label(
                                                RichText::new(if cfg!(windows) { "PowerShell" } else { "sh" })
                                                    .font(theme::code_font(10.5))
                                                    .color(theme::TEXT_MUTED()),
                                            );
                                        }
                                    });
                                } else if self.bottom_tab == BottomTab::Terminal {
                                    term_toolbar = Some(self.render_terminal_toolbar(ui));
                                }
                            });
                            ui.add_space(6.0);
                            if let Some(action) = term_toolbar.take() {
                                self.apply_terminal_action(ctx, action);
                            }
                            if self.bottom_tab == BottomTab::Terminal {
                                self.terminals.ensure_session(ctx, &self.root.clone());
                                self.terminals.show(ui);
                            } else {
                            ScrollArea::vertical()
                                .id_salt("bottom_scroll")
                                .stick_to_bottom(true)
                                .show(ui, |ui| match self.bottom_tab {
                                    BottomTab::Tasks => {
                                        for line in self.terminal_lines.lines() {
                                            if let Some(cmd_rest) = line.strip_prefix("$ ") {
                                                ui.horizontal(|ui| {
                                                    ui.spacing_mut().item_spacing.x = 0.0;
                                                    ui.label(RichText::new("-> ").font(theme::code_font(11.5)).color(theme::SUCCESS()));
                                                    ui.label(
                                                        RichText::new("wininfer ").font(theme::code_font(11.5)).strong().color(theme::BLUE()),
                                                    );
                                                    ui.label(
                                                        RichText::new("git:(")
                                                            .font(theme::code_font(11.5))
                                                            .color(self.theme_preset.purple_color()),
                                                    );
                                                    ui.label(RichText::new("main").font(theme::code_font(11.5)).color(theme::REMOVED()));
                                                    ui.label(
                                                        RichText::new(format!(") {cmd_rest}"))
                                                            .font(theme::code_font(11.5))
                                                            .color(theme::TEXT_PRIMARY()),
                                                    );
                                                });
                                                continue;
                                            }
                                            let col = if line.contains("ok") || line.contains("PASS") {
                                                theme::SUCCESS()
                                            } else if line.contains("error:")
                                                || line.contains("ERROR")
                                                || line.contains("FAILED")
                                                || line.contains("[error]")
                                            {
                                                theme::REMOVED()
                                            } else if line.contains("running") {
                                                theme::WARNING()
                                            } else {
                                                theme::TEXT_BODY()
                                            };
                                            ui.label(RichText::new(line).font(theme::code_font(11.5)).color(col));
                                        }
                                    }
                                    BottomTab::Problems => {
                                        let mut fix_msg = None;
                                        for p in &self.problems {
                                            ui.horizontal(|ui| {
                                                draw_icon(ui, Icon::AlertTriangle, 13.0, theme::WARNING());
                                                ui.label(
                                                    RichText::new(format!("{}:{}  {}", p.file_rel, p.line, p.message))
                                                        .font(theme::ui_font(11.5))
                                                        .color(theme::WARNING()),
                                                );
                                                if ui.small_button("Fix with agent").clicked() {
                                                    fix_msg = Some(format!("/fix {}:{} {}", p.file_rel, p.line, p.message));
                                                }
                                            });
                                        }
                                        if let Some(m) = fix_msg {
                                            self.chat_input = m;
                                            self.right_panel_open = true;
                                            self.right_tab = RightTab::Agent;
                                            self.agent_status = AgentStatus::Fixing;
                                        }
                                    }
                                    BottomTab::Output => {
                                        ui.label(
                                            RichText::new(&self.output_log)
                                                .font(theme::code_font(11.5))
                                                .color(theme::TEXT_MUTED()),
                                        );
                                    }
                                    BottomTab::DebugConsole => {
                                        ui.label(
                                            RichText::new("No active debug session. Use Run > Run Active File (Ctrl+F5) to run code in the terminal.")
                                                .font(theme::code_font(11.5))
                                                .color(theme::TEXT_MUTED()),
                                        );
                                    }
                                    BottomTab::Terminal => {}
                                });
                            }
                        });
                    }
                });
        }

        // Keyboard-only Command Palette (Ctrl+K)
        if self.show_palette {
            let actions = [
                "Ask agent",
                "Go to file",
                "Run tests",
                "New agent in worktree",
                "Toggle plan mode",
                "Restore checkpoint",
                "Refresh workspace",
                "Open folder...",
                "Open folder in new window...",
                "New window",
                "Save active file",
                "Find & replace",
                "Search project",
                "Extensions",
                "Go to line",
                "Toggle terminal",
                "Toggle agent panel",
                "Toggle focus mode",
                "Toggle agent focus mode",
                "Toggle word wrap",
                "Toggle minimap",
                "Toggle line numbers",
                "Save all files",
                "Reveal active file in Explorer",
                "Open external terminal",
                "Open developer tools",
                "Format active file",
                "Trim trailing whitespace",
                "Convert line endings to LF",
                "Convert line endings to CRLF",
                "Reload active file",
                "Close all tabs",
                "New folder...",
                "Zoom in",
                "Zoom out",
                "Reset zoom",
                "Preferences: Color Theme",
                "Terminal: New Terminal",
                "Terminal: Select Default Profile",
                "Terminal: Run Selected Text",
                "Terminal: Clear",
                "Tasks: Run Task",
                "Tasks: Run Build Task",
                "Tasks: Run Test Task",
                "Tasks: Configure Tasks",
                "Run: Run Active File",
                "Run: Run Project",
                "Run: Stop",
                "Snippets: Insert Snippet",
                "Go to Symbol in Editor",
                "File: New Text File",
                "File: Open File...",
                "File: Save As...",
                "File: Toggle Auto Save",
                "Editor: Toggle Line Comment",
                "Editor: Toggle Block Comment",
                "Editor: Sort Lines Ascending",
                "Editor: Transform to Uppercase",
                "Editor: Transform to Lowercase",
                "Agent: Create Steering File",
                "Models: Load Local Model",
                "Models: Unload Model",
                "Models: Manage Models",
                "Help: Keyboard Shortcuts",
                "Help: Welcome",
                "Help: About",
                "Developer: Reload Snippets and Themes",
            ];
            let q = self.palette_query.to_ascii_lowercase();
            let filtered: Vec<&str> = actions
                .iter()
                .copied()
                .filter(|a| q.is_empty() || a.to_ascii_lowercase().contains(&q))
                .collect();
            if ctx.input(|i| i.key_pressed(Key::ArrowDown)) && !filtered.is_empty() {
                self.palette_selected = (self.palette_selected + 1) % filtered.len();
            }
            if ctx.input(|i| i.key_pressed(Key::ArrowUp)) && !filtered.is_empty() {
                self.palette_selected =
                    (self.palette_selected + filtered.len() - 1) % filtered.len();
            }
            let mut chosen = None;
            if ctx.input(|i| i.key_pressed(Key::Enter)) {
                if let Some(item) = filtered.get(self.palette_selected) {
                    chosen = Some((*item).to_string());
                }
            }
            let mut chosen_file: Option<PathBuf> = None;
            let file_hits: Vec<String> = if q.is_empty() {
                Vec::new()
            } else {
                self.entries
                    .iter()
                    .filter(|e| !e.is_dir && e.rel_path.to_ascii_lowercase().contains(&q))
                    .take(8)
                    .map(|e| e.rel_path.clone())
                    .collect()
            };
            egui::Window::new("Command Palette (Ctrl+K)")
                .collapsible(false)
                .anchor(egui::Align2::CENTER_TOP, egui::vec2(0.0, 56.0))
                .fixed_size(egui::vec2(420.0, 320.0))
                .show(ctx, |ui| {
                    let te = ui.text_edit_singleline(&mut self.palette_query);
                    te.request_focus();
                    ui.separator();
                    ScrollArea::vertical().show(ui, |ui| {
                        for (i, item) in filtered.iter().enumerate() {
                            if ui
                                .selectable_label(i == self.palette_selected, *item)
                                .clicked()
                            {
                                chosen = Some((*item).to_string());
                            }
                        }
                        if !file_hits.is_empty() {
                            ui.separator();
                            ui.label(
                                RichText::new("FILES")
                                    .font(theme::ui_font(9.5))
                                    .color(theme::TEXT_MUTED()),
                            );
                            for rel in &file_hits {
                                if ui.button(rel).clicked() {
                                    chosen_file = Some(self.root.join(rel));
                                }
                            }
                        }
                    });
                });
            if let Some(p) = chosen_file {
                self.open_file(p);
                self.show_palette = false;
            }
            if let Some(act) = chosen {
                self.execute_palette_action(&act);
            }
        }

        // Quick Open modal (Ctrl+P)
        if self.show_quick_open {
            egui::Window::new("Quick Open (Ctrl+P)")
                .collapsible(false)
                .anchor(egui::Align2::CENTER_TOP, egui::vec2(0.0, 56.0))
                .fixed_size(egui::vec2(420.0, 320.0))
                .show(ctx, |ui| {
                    let te = ui.add(
                        TextEdit::singleline(&mut self.quick_open_query)
                            .hint_text("Type a file name...")
                            .desired_width(f32::INFINITY),
                    );
                    te.request_focus();
                    ui.separator();
                    let candidates: Vec<String> = self
                        .entries
                        .iter()
                        .filter(|e| !e.is_dir)
                        .map(|e| e.rel_path.clone())
                        .collect();
                    let hits = fuzzy_filter(&self.quick_open_query, &candidates);
                    let mut chosen = None;
                    ScrollArea::vertical().show(ui, |ui| {
                        for (rel, _) in hits.into_iter().take(24) {
                            if ui.selectable_label(false, rel.as_str()).clicked() {
                                chosen = Some(self.root.join(rel));
                            }
                        }
                    });
                    if let Some(p) = chosen {
                        self.open_file(p);
                        self.show_quick_open = false;
                    }
                });
        }

        // Go to Line modal (Ctrl+G)
        if self.show_goto_line {
            let mut jump = None;
            egui::Window::new("Go to Line (Ctrl+G)")
                .collapsible(false)
                .anchor(egui::Align2::CENTER_TOP, egui::vec2(0.0, 56.0))
                .fixed_size(egui::vec2(300.0, 74.0))
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        let resp = ui.add(
                            TextEdit::singleline(&mut self.goto_line_input)
                                .hint_text("Line number...")
                                .desired_width(210.0),
                        );
                        resp.request_focus();
                        let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                        if (ui.button("Go").clicked() || enter)
                            && self.goto_line_input.trim().parse::<usize>().is_ok()
                        {
                            jump = self.goto_line_input.trim().parse::<usize>().ok();
                        }
                    });
                });
            if let Some(n) = jump {
                self.jump_to_line(n);
                self.show_goto_line = false;
            }
        }

        // Settings modal
        if self.show_settings {
            let mut picked_theme = None;
            egui::Window::new("Settings")
                .collapsible(false)
                .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
                .show(ctx, |ui| {
                    ui.label(format!("Host: {}", self.host_addr));
                    ui.label(format!("Model: {}", self.selected_model));
                    ui.label(format!("Context Budget: {} tokens", self.context_budget));
                    ui.horizontal_wrapped(|ui| {
                        ui.label("Max reply tokens:");
                        for (lbl, v) in [
                            ("Unlimited", 0u32),
                            ("512", 512u32),
                            ("1024", 1_024u32),
                            ("2048", 2_048u32),
                            ("4096", 4_096u32),
                            ("8192", 8_192u32),
                            ("16384", 16_384u32),
                        ] {
                            if ui
                                .selectable_label(self.max_reply_tokens == v, lbl)
                                .clicked()
                            {
                                self.max_reply_tokens = v;
                                self.settings.set("chat.max_reply_tokens", v.to_string());
                            }
                        }
                    });
                    ui.separator();
                    ui.label("Theme");
                    ui.horizontal(|ui| {
                        for preset in [
                            theme::ThemePreset::Twilight,
                            theme::ThemePreset::Lagoon,
                            theme::ThemePreset::Rosewood,
                        ] {
                            let sel = self.theme_preset == preset;
                            if ui.selectable_label(sel, preset.label()).clicked() {
                                picked_theme = Some(preset);
                            }
                        }
                    });
                    ui.separator();
                    ui.checkbox(&mut self.show_minimap, "Show minimap");
                    if ui.checkbox(&mut self.word_wrap, "Word wrap").changed() {
                        for t in &mut self.tabs {
                            t.cached_galley = None;
                        }
                    }
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        if ui.button("Reset layout").clicked() {
                            self.focus_mode = false;
                            self.agent_focus_mode = false;
                            self.left_panel_open = true;
                            self.right_panel_open = true;
                            self.bottom_panel_open = true;
                            self.left_panel_w = theme::LEFT_PANEL_W;
                            self.right_panel_w = theme::RIGHT_PANEL_W;
                            self.bottom_panel_h = 155.0;
                            self.terminal_max = false;
                            self.split_tab = None;
                            self.left_tab = LeftTab::Files;
                            self.bottom_tab = BottomTab::Terminal;
                            self.right_tab = RightTab::Agent;
                        }
                        if ui.button("Close").clicked() {
                            self.show_settings = false;
                        }
                    });
                });
            if let Some(p) = picked_theme {
                self.theme_preset = p;
                theme::apply_theme_preset(ctx, p);
            }
        }

        // Themes chooser dialog (Figma Make `Themes` popup with 31x23 gradient swatches)
        if self.show_themes_modal {
            let mut open = self.show_themes_modal;
            let mut picked: Option<theme::ThemePreset> = None;
            egui::Window::new("Color Theme")
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
                .default_size([260.0, 160.0])
                .show(ctx, |ui| {
                    ui.spacing_mut().item_spacing.y = 8.0;
                    for preset in [
                        theme::ThemePreset::Twilight,
                        theme::ThemePreset::Lagoon,
                        theme::ThemePreset::Rosewood,
                    ] {
                        let active = self.theme_preset == preset;
                        let resp = egui::Frame::new()
                            .fill(if active {
                                theme::GLASS_FILL_ACTIVE()
                            } else {
                                theme::DARK_CODE_BOX()
                            })
                            .stroke(Stroke::new(
                                1.0_f32,
                                if active {
                                    preset.purple_color()
                                } else {
                                    preset.border_color()
                                },
                            ))
                            .corner_radius(CornerRadius::same(8))
                            .inner_margin(Margin::symmetric(10, 7))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.horizontal(|ui| {
                                    let (sw_r, _) = ui.allocate_exact_size(
                                        egui::vec2(31.0, 23.0),
                                        Sense::hover(),
                                    );
                                    theme::paint_theme_swatch(ui.painter(), sw_r, preset);
                                    ui.add_space(6.0);
                                    ui.label(
                                        RichText::new(preset.label())
                                            .font(theme::ui_font(12.5))
                                            .strong()
                                            .color(theme::TEXT_PRIMARY()),
                                    );
                                    if active {
                                        ui.with_layout(
                                            Layout::right_to_left(Align::Center),
                                            |ui| {
                                                draw_icon(
                                                    ui,
                                                    Icon::Check,
                                                    14.0,
                                                    preset.purple_color(),
                                                );
                                            },
                                        );
                                    }
                                });
                            })
                            .response
                            .interact(Sense::click());
                        if resp.hovered() {
                            ctx.set_cursor_icon(CursorIcon::PointingHand);
                        }
                        if resp.clicked() {
                            picked = Some(preset);
                        }
                    }
                });
            self.show_themes_modal = open;
            if let Some(p) = picked {
                self.theme_preset = p;
                theme::apply_theme_preset(ctx, p);
                self.show_themes_modal = false;
            }
        }

        // Floating Accept / Reject notification whenever the agent has pending file edits/creations
        if !self.pending_hunks.is_empty() && !self.show_review_modal {
            let (n_files, n_add, n_rem) = hunk_totals(&self.pending_hunks);
            let n_hunks = self.pending_hunks.len();
            let mut toast_accept = false;
            let mut toast_reject = false;
            let mut toast_review = false;
            egui::Area::new(egui::Id::new("pending_edits_toast"))
                .order(egui::Order::Foreground)
                .anchor(egui::Align2::RIGHT_TOP, egui::vec2(-16.0, theme::TITLE_BAR_H + 10.0))
                .show(ctx, |ui| {
                    egui::Frame::new()
                        .fill(theme::DARK_CODE_BOX())
                        .stroke(Stroke::new(1.0_f32, self.theme_preset.accent_color()))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(Margin::symmetric(12, 8))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 6.0;
                                draw_icon(ui, Icon::Sparkles, 13.0, theme::WARNING());
                                ui.label(
                                    RichText::new(format!(
                                        "{n_hunks} edit{} ready ({n_files} file{})",
                                        if n_hunks == 1 { "" } else { "s" },
                                        if n_files == 1 { "" } else { "s" },
                                    ))
                                    .font(theme::ui_font(12.0))
                                    .color(theme::TEXT_PRIMARY()),
                                );
                                ui.label(
                                    RichText::new(format!("+{n_add}"))
                                        .font(theme::code_font(11.0))
                                        .color(theme::SUCCESS()),
                                );
                                if n_rem > 0 {
                                    ui.label(
                                        RichText::new(format!("-{n_rem}"))
                                            .font(theme::code_font(11.0))
                                            .color(theme::REMOVED()),
                                    );
                                }
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new("Accept all")
                                                .font(theme::ui_font(11.0))
                                                .strong()
                                                .color(theme::ACCENT_PILL_TEXT()),
                                        )
                                        .fill(theme::SUCCESS())
                                        .corner_radius(CornerRadius::same(5)),
                                    )
                                    .clicked()
                                {
                                    toast_accept = true;
                                }
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new("Reject")
                                                .font(theme::ui_font(11.0))
                                                .color(theme::TEXT_PRIMARY()),
                                        )
                                        .fill(theme::GLASS_FILL())
                                        .stroke(Stroke::new(0.5_f32, theme::GLASS_BORDER()))
                                        .corner_radius(CornerRadius::same(5)),
                                    )
                                    .clicked()
                                {
                                    toast_reject = true;
                                }
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new("Review")
                                                .font(theme::ui_font(11.0))
                                                .color(theme::TEXT_PRIMARY()),
                                        )
                                        .fill(theme::GLASS_FILL())
                                        .stroke(Stroke::new(0.5_f32, theme::GLASS_BORDER()))
                                        .corner_radius(CornerRadius::same(5)),
                                    )
                                    .clicked()
                                {
                                    toast_review = true;
                                }
                            });
                        });
                });
            if toast_accept {
                self.accept_all_hunks();
            } else if toast_reject {
                self.reject_all_hunks();
            } else if toast_review {
                self.show_review_modal = true;
            }
        }

        // Review Agent Edits modal (Figma Make `Review` popup)
        if self.show_review_modal {
            let mut open = self.show_review_modal;
            let mut resolve_one: Option<(usize, bool)> = None;
            let mut accept_all = false;
            let mut reject_all = false;
            egui::Window::new("Review agent edits")
                .open(&mut open)
                .collapsible(false)
                .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
                .default_size([400.0, 220.0])
                .show(ctx, |ui| {
                    if self.pending_hunks.is_empty() {
                        ui.label(
                            RichText::new("No pending edits.")
                                .color(theme::TEXT_MUTED()),
                        );
                    } else {
                        for h in &self.pending_hunks {
                            ui.horizontal(|ui| {
                                draw_icon(ui, Icon::FileCode, 13.0, theme::file_icon_color(&h.file_rel));
                                ui.label(
                                    RichText::new(&h.file_rel)
                                        .font(theme::code_font(11.5))
                                        .color(theme::TEXT_PRIMARY()),
                                );
                                ui.label(
                                    RichText::new(format!("+{}", h.added_count()))
                                        .color(theme::SUCCESS()),
                                );
                                ui.label(
                                    RichText::new(format!("-{}", h.removed_count()))
                                        .color(theme::REMOVED()),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if ui.small_button("Accept").clicked() {
                                        resolve_one = Some((h.id, true));
                                    }
                                    if ui.small_button("Reject").clicked() {
                                        resolve_one = Some((h.id, false));
                                    }
                                });
                            });
                        }
                        ui.add_space(8.0);
                        ui.horizontal(|ui| {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new("Accept all")
                                            .color(theme::FOCUS_ACCEPT_FG),
                                    )
                                    .fill(self.theme_preset.purple_color()),
                                )
                                .clicked()
                            {
                                accept_all = true;
                            }
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new("Reject all")
                                            .color(theme::TEXT_PRIMARY()),
                                    )
                                    .fill(theme::GLASS_FILL_STRONG()),
                                )
                                .clicked()
                            {
                                reject_all = true;
                            }
                        });
                    }
                });
            self.show_review_modal = open;
            if let Some((id, accepted)) = resolve_one {
                self.apply_hunk_action(id, accepted);
            }
            if accept_all {
                self.accept_all_hunks();
                self.show_review_modal = false;
            }
            if reject_all {
                self.reject_all_hunks();
                self.show_review_modal = false;
            }
        }

        if let Some(anchor) = self.backend_badge_rect {
            models_ui::render_backend_popover(&mut self.hub, ctx, self.theme_preset, anchor);
        }

        let active_txt = self.active_tab.map(|i| self.tabs[i].text_shadow.as_str());
        self.dev_tools.show(ctx, active_txt);
        self.render_ide_windows(ctx);
    }
}

impl AppState {
    fn apply_extension_action(
        &mut self,
        ctx: &egui::Context,
        action: extensions::ExtAction,
        msg: Option<String>,
        cmd: Option<String>,
    ) {
        if let Some(m) = msg {
            self.status_msg = m;
        }
        if let Some(c) = cmd {
            self.start_command(c);
        }
        match action {
            extensions::ExtAction::None => {}
            extensions::ExtAction::OpenDevTools => self.dev_tools.open = true,
            extensions::ExtAction::ApplyTheme(preset) => {
                self.theme_preset = preset;
                theme::apply_theme_preset(ctx, preset);
            }
            extensions::ExtAction::ToggleMinimap(v) => self.show_minimap = v,
            extensions::ExtAction::ToggleWrap(v) => {
                self.word_wrap = v;
                for t in &mut self.tabs {
                    t.cached_galley = None;
                }
            }
            extensions::ExtAction::TogglePomodoro(_) => {}
            extensions::ExtAction::OpenSearch => {
                self.left_panel_open = true;
                self.left_tab = LeftTab::Search;
            }
            extensions::ExtAction::OpenGit => {
                self.left_panel_open = true;
                self.left_tab = LeftTab::Git;
            }
            extensions::ExtAction::OpenAgentFocus => {
                self.agent_focus_mode = true;
            }
            extensions::ExtAction::ApplyVsxTheme(key) => {
                self.refresh_vsx_themes();
                self.apply_vsx_theme(ctx, &key);
            }
        }
        // Installs/uninstalls can add or remove themes and snippets.
        self.refresh_vsx_themes();
        self.snippets = snippets::SnippetIndex::load(&self.extensions.local_dir.join("vsx"), &self.root);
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
            .with_title("WinInfer Agent IDE"),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };
    native_options.wgpu_options.present_mode = eframe::wgpu::PresentMode::AutoNoVsync;
    let backends = match std::env::var("WININFER_GPU_BACKEND")
        .unwrap_or_default()
        .to_ascii_lowercase()
        .as_str()
    {
        "vulkan" => eframe::wgpu::Backends::VULKAN,
        "dx12" => eframe::wgpu::Backends::DX12,
        "all" => eframe::wgpu::Backends::all(),
        _ => eframe::wgpu::Backends::GL,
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
        "WinInfer Agent IDE",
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
    use super::{format_chat_display, shell_command};

    #[test]
    fn chat_display_summarizes_bare_tool_calls() {
        let raw = r#"I'll create the page.
{"name":"create_file","arguments":{"path":"pagoda-garden.html","content":"<h1>Hello</h1>"}}"#;
        let (before, badge) = format_chat_display(raw, false);
        assert_eq!(before, "I'll create the page.");
        assert_eq!(
            badge.as_deref(),
            Some("create_file \u{2192} pagoda-garden.html")
        );
    }

    #[test]
    fn malformed_tool_marker_is_not_presented_as_a_real_tool() {
        let (body, badge) = format_chat_display(
            "I will create the file.\n<tool_call><function=write_file>",
            false,
        );
        assert_eq!(body, "I will create the file.");
        assert_eq!(badge, None);
    }

    #[test]
    fn generic_tool_placeholder_is_not_presented_as_a_tool_badge() {
        let (body, badge) = format_chat_display(
            "I'll build the scene.\n<tool_call>{\"name\":\"tool\",\"arguments\":{}}</tool_call>",
            false,
        );
        assert_eq!(body, "I'll build the scene.");
        assert_eq!(badge, None);
    }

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
