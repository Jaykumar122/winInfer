//! WinInfer IDE — Pure Rust VS Code-inspired code editor with local AI chat sidebar.
//! UI layer is strictly isolated in `crates/app` (eframe/egui on wgpu LowPower adapter).

use context::{pack_context, FileSnippet, PackInput};
use editor_core::{Pos, TextBuffer};
use eframe::egui::{self, Color32, FontId, Key, RichText, ScrollArea, TextEdit};
use llm::{ChatMessage, ChatRequest, HostBackend, LlmBackend, StreamEvent, UsageStats};
use std::collections::HashMap;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::thread;
use syntax::{highlight_document, Language, TokenKind};
use workspace::{
    fuzzy_filter, git_status, open_utf8_file, save_utf8_file, scan_workspace, search_workspace,
    FileEntry, GitFileStatus, SearchHit,
};

struct EditorTab {
    path: PathBuf,
    rel_path: String,
    lang: Language,
    buffer: TextBuffer,
    text_shadow: String,
    shadow_dirty: bool,
    cached_galley: Option<(u64, u32, std::sync::Arc<egui::Galley>)>,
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
        // Minimal changed-span diff (common prefix / common suffix) — O(1) for single keystrokes.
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

    fn sync_to_shadow(&mut self) {
        self.text_shadow = self.buffer.text().to_string();
        self.shadow_dirty = false;
        self.cached_galley = None;
    }
}

struct ChatEntry {
    role: String,
    content: String,
    stats: Option<UsageStats>,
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

struct WinInferApp {
    root: PathBuf,
    entries: Vec<FileEntry>,
    git_map: HashMap<String, GitFileStatus>,
    tabs: Vec<EditorTab>,
    active_tab: Option<usize>,

    show_find: bool,
    find_query: String,
    replace_query: String,
    find_regex: bool,
    find_status: String,

    show_quick_open: bool,
    quick_open_query: String,

    show_project_search: bool,
    project_search_query: String,
    project_search_regex: bool,
    project_search_hits: Vec<SearchHit>,
    project_search_status: String,

    show_goto_line: bool,
    goto_line_input: String,

    show_run_panel: bool,
    run_cmd_input: String,
    run_output: String,
    run_exit_code: Option<i32>,
    active_cmd_rx: Option<Receiver<BgCmdMsg>>,
    active_cmd_child: Arc<Mutex<Option<Child>>>,

    show_chat: bool,
    context_budget: usize,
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

    status_msg: String,
}

impl WinInferApp {
    fn new(root: PathBuf, host_addr: String, token: String) -> Self {
        let git_map = git_status(&root);
        let entries = scan_workspace(&root, &git_map).unwrap_or_default();
        let mut app = Self {
            root,
            entries,
            git_map,
            tabs: Vec::new(),
            active_tab: None,
            show_find: false,
            find_query: String::new(),
            replace_query: String::new(),
            find_regex: false,
            find_status: String::new(),
            show_quick_open: false,
            quick_open_query: String::new(),
            show_project_search: false,
            project_search_query: String::new(),
            project_search_regex: false,
            project_search_hits: Vec::new(),
            project_search_status: String::new(),
            show_goto_line: false,
            goto_line_input: String::new(),
            show_run_panel: false,
            run_cmd_input: "cargo test --workspace".to_string(),
            run_output: String::new(),
            run_exit_code: None,
            active_cmd_rx: None,
            active_cmd_child: Arc::new(Mutex::new(None)),
            show_chat: true,
            context_budget: 4_000,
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
            status_msg: "Ready".to_string(),
        };
        if let Some(first) = app
            .entries
            .iter()
            .find(|e| !e.is_dir)
            .map(|e| e.path.clone())
        {
            app.open_file(first);
        }
        app
    }

    fn refresh_workspace(&mut self) {
        self.git_map = git_status(&self.root);
        self.entries = scan_workspace(&self.root, &self.git_map).unwrap_or_default();
    }

    fn open_file(&mut self, path: PathBuf) {
        if let Some(idx) = self.tabs.iter().position(|t| t.path == path) {
            self.active_tab = Some(idx);
            return;
        }
        match open_utf8_file(&path) {
            Ok(content) => {
                let tab = EditorTab::from_file(&self.root, path, content);
                self.tabs.push(tab);
                self.active_tab = Some(self.tabs.len() - 1);
                self.status_msg = format!("Opened {}", self.tabs.last().unwrap().rel_path);
            }
            Err(e) => {
                self.status_msg = format!("Open failed: {e}");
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

    fn close_active(&mut self) {
        let Some(idx) = self.active_tab else { return };
        self.tabs.remove(idx);
        self.active_tab = if self.tabs.is_empty() {
            None
        } else {
            Some(idx.min(self.tabs.len() - 1))
        };
    }

    fn send_chat(&mut self) {
        let question = self.chat_input.trim().to_string();
        if question.is_empty() || self.active_stream_rx.is_some() {
            return;
        }
        self.chat_input.clear();
        let current_file = self.active_tab.map(|idx| {
            let tab = &self.tabs[idx];
            FileSnippet {
                rel_path: tab.rel_path.clone(),
                content: tab.buffer.text().to_string(),
            }
        });
        let history: Vec<ChatMessage> = self
            .chat_history
            .iter()
            .map(|c| ChatMessage {
                role: c.role.clone(),
                content: c.content.clone(),
            })
            .collect();
        let repo_map: Vec<String> = self
            .entries
            .iter()
            .filter(|e| !e.is_dir)
            .take(120)
            .map(|e| e.rel_path.clone())
            .collect();
        let packed = pack_context(&PackInput {
            system_prompt: "You are WinInfer, a concise local coding assistant.".to_string(),
            repo_map,
            pinned_files: Vec::new(),
            history,
            current_file,
            question: question.clone(),
            token_budget: self.context_budget,
        });

        self.chat_history.push(ChatEntry {
            role: "user".to_string(),
            content: question,
            stats: None,
        });
        self.chat_history.push(ChatEntry {
            role: "assistant".to_string(),
            content: String::new(),
            stats: None,
        });

        let req = ChatRequest {
            model: "wininfer-local".to_string(),
            session: "ide-main".to_string(),
            messages: packed.messages,
            max_tokens: 256,
            temperature: 0.0,
            stream: true,
        };
        let addr = self.host_addr.clone();
        let token = if self.bearer_token.is_empty() {
            None
        } else {
            Some(self.bearer_token.clone())
        };
        let (tx, rx) = mpsc::channel();
        self.active_stream_rx = Some(rx);
        self.status_msg = "Streaming from wininfer-host...".to_string();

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

    fn poll_chat(&mut self) {
        let Some(ref rx) = self.active_stream_rx else {
            return;
        };
        let mut done = false;
        while let Ok(msg) = rx.try_recv() {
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
                BgChatMsg::Event(StreamEvent::Token(t)) => {
                    if let Some(last) = self.chat_history.last_mut() {
                        last.content.push_str(&t);
                    }
                }
                BgChatMsg::Event(StreamEvent::Done { stats, .. }) => {
                    self.last_ttft_ms = stats.ttft_ms;
                    self.last_tok_s = stats.decode_tok_s;
                    if let Some(last) = self.chat_history.last_mut() {
                        last.stats = Some(stats);
                    }
                    done = true;
                }
                BgChatMsg::Event(StreamEvent::Error(e)) | BgChatMsg::Error(e) => {
                    if let Some(last) = self.chat_history.last_mut() {
                        last.content.push_str(&format!("\n[Error: {e}]"));
                    }
                    self.status_msg = format!("Chat error: {e}");
                    done = true;
                }
                BgChatMsg::Finished => {
                    done = true;
                }
            }
        }
        if done {
            self.active_stream_rx = None;
            self.active_req_id = None;
            self.status_msg = "Ready".to_string();
        }
    }

    fn run_project_search(&mut self) {
        match search_workspace(
            &self.entries,
            &self.project_search_query,
            self.project_search_regex,
            200,
        ) {
            Ok(hits) => {
                self.project_search_status = format!("{} hit(s)", hits.len());
                self.project_search_hits = hits;
            }
            Err(e) => {
                self.project_search_status = format!("Error: {e}");
                self.project_search_hits.clear();
            }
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
        }
    }

    fn start_command(&mut self, cmd_text: String) {
        if self.active_cmd_rx.is_some() || cmd_text.trim().is_empty() {
            return;
        }
        self.show_run_panel = true;
        self.run_cmd_input = cmd_text.clone();
        self.run_output.clear();
        self.run_exit_code = None;
        self.run_output.push_str(&format!("> {cmd_text}\n"));

        let (tx, rx) = mpsc::channel();
        self.active_cmd_rx = Some(rx);
        let child_slot = Arc::clone(&self.active_cmd_child);
        let cwd = self.root.clone();

        thread::spawn(move || {
            let mut cmd = if cfg!(windows) {
                let mut c = Command::new("cmd");
                c.args(["/C", &cmd_text]);
                c
            } else {
                let mut c = Command::new("sh");
                c.args(["-c", &cmd_text]);
                c
            };
            cmd.current_dir(&cwd)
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
                    for line in BufReader::new(s).lines().map_while(Result::ok) {
                        let _ = tx_out.send(BgCmdMsg::Line(format!("{line}\n")));
                    }
                })
            });
            let tx_err = tx.clone();
            let h_err = stderr.map(|s| {
                thread::spawn(move || {
                    for line in BufReader::new(s).lines().map_while(Result::ok) {
                        let _ = tx_err.send(BgCmdMsg::Line(format!("[err] {line}\n")));
                    }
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

    fn stop_command(&mut self) {
        if let Some(ref mut child) = *self.active_cmd_child.lock().unwrap() {
            let _ = child.kill();
            self.status_msg = "Stopped running command".to_string();
        }
    }

    fn poll_command(&mut self) {
        let Some(ref rx) = self.active_cmd_rx else {
            return;
        };
        let mut done = false;
        while let Ok(msg) = rx.try_recv() {
            match msg {
                BgCmdMsg::Line(l) => self.run_output.push_str(&l),
                BgCmdMsg::Done(code) => {
                    self.run_exit_code = code;
                    self.status_msg = format!(
                        "Command finished (exit={})",
                        code.map_or("killed".to_string(), |c| c.to_string())
                    );
                    done = true;
                }
                BgCmdMsg::Error(e) => {
                    self.run_output.push_str(&format!("[error] {e}\n"));
                    self.status_msg = e;
                    done = true;
                }
            }
        }
        if done {
            self.active_cmd_rx = None;
        }
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        let (ctrl, shift) =
            ctx.input(|i| (i.modifiers.ctrl || i.modifiers.command, i.modifiers.shift));
        if !ctrl {
            return;
        }
        if ctx.input(|i| i.key_pressed(Key::S)) {
            self.save_active();
        }
        if ctx.input(|i| i.key_pressed(Key::W)) {
            self.close_active();
        }
        if ctx.input(|i| i.key_pressed(Key::P)) {
            self.show_quick_open = !self.show_quick_open;
        }
        if shift && ctx.input(|i| i.key_pressed(Key::F)) {
            self.show_project_search = !self.show_project_search;
        } else if ctx.input(|i| i.key_pressed(Key::F) || i.key_pressed(Key::H)) {
            self.show_find = !self.show_find;
        }
        if ctx.input(|i| i.key_pressed(Key::G)) {
            self.show_goto_line = !self.show_goto_line;
        }
        if ctx.input(|i| i.key_pressed(Key::J)) {
            self.show_run_panel = !self.show_run_panel;
        }
    }
}

fn apply_vscode_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    let white = Color32::from_rgb(108, 88, 204); // frosted violet panel
    let border = Color32::from_rgb(142, 128, 224); // soft lavender border
    let pill = Color32::from_rgb(90, 74, 178);
    let hover = Color32::from_rgb(130, 112, 220);
    let ink = Color32::from_rgb(245, 243, 255);
    let accent = Color32::from_rgb(190, 247, 210); // mint #BEF7D2
    let sel = Color32::from_rgb(138, 120, 228);

    visuals.panel_fill = Color32::from_rgb(76, 61, 184);
    visuals.window_fill = Color32::from_rgb(56, 43, 128);
    visuals.extreme_bg_color = Color32::from_rgb(42, 31, 94);
    visuals.faint_bg_color = pill;
    visuals.override_text_color = Some(ink);

    let r = egui::CornerRadius::same(7);
    visuals.widgets.noninteractive.corner_radius = r;
    visuals.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0_f32, border);
    visuals.widgets.noninteractive.fg_stroke = egui::Stroke::new(1.0_f32, ink);

    visuals.widgets.inactive.corner_radius = r;
    visuals.widgets.inactive.weak_bg_fill = white;
    visuals.widgets.inactive.bg_fill = pill;
    visuals.widgets.inactive.bg_stroke = egui::Stroke::new(1.0_f32, border);

    visuals.widgets.hovered.corner_radius = r;
    visuals.widgets.hovered.weak_bg_fill = hover;
    visuals.widgets.hovered.bg_fill = hover;
    visuals.widgets.hovered.bg_stroke =
        egui::Stroke::new(1.0_f32, Color32::from_rgb(209, 213, 219));

    visuals.widgets.active.corner_radius = r;
    visuals.widgets.active.weak_bg_fill = sel;
    visuals.widgets.active.bg_fill = accent;
    visuals.widgets.active.bg_stroke = egui::Stroke::new(1.0_f32, accent);

    visuals.selection.bg_fill = sel;
    visuals.selection.stroke = egui::Stroke::new(1.0_f32, accent);
    visuals.window_stroke = egui::Stroke::new(1.0_f32, border);
    ctx.set_visuals(visuals);

    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = egui::vec2(7.0, 5.0);
    style.spacing.button_padding = egui::vec2(9.0, 5.0);
    style.spacing.window_margin = egui::Margin::same(12);
    ctx.set_style(style);
}

fn file_badge(path: &str) -> (&'static str, Color32, Color32) {
    let lower = path.to_ascii_lowercase();
    if lower.ends_with(".rs") {
        (
            "RS",
            Color32::from_rgb(146, 64, 14),
            Color32::from_rgb(254, 243, 199),
        )
    } else if lower.ends_with(".cpp")
        || lower.ends_with(".hpp")
        || lower.ends_with(".h")
        || lower.ends_with(".cu")
    {
        (
            "C+",
            Color32::from_rgb(29, 78, 216),
            Color32::from_rgb(219, 234, 254),
        )
    } else if lower.ends_with(".py") {
        (
            "PY",
            Color32::from_rgb(161, 98, 7),
            Color32::from_rgb(254, 249, 195),
        )
    } else if lower.ends_with(".toml") {
        (
            "TOML",
            Color32::from_rgb(75, 85, 99),
            Color32::from_rgb(243, 244, 246),
        )
    } else if lower.ends_with(".json") {
        (
            "JSON",
            Color32::from_rgb(113, 63, 18),
            Color32::from_rgb(254, 243, 199),
        )
    } else if lower.ends_with(".md") {
        (
            "MD",
            Color32::from_rgb(29, 78, 216),
            Color32::from_rgb(219, 234, 254),
        )
    } else if lower.ends_with(".gitignore") {
        (
            "GIT",
            Color32::from_rgb(75, 85, 99),
            Color32::from_rgb(243, 244, 246),
        )
    } else {
        (
            "TXT",
            Color32::from_rgb(107, 114, 128),
            Color32::from_rgb(243, 244, 246),
        )
    }
}

fn git_letter(status: Option<GitFileStatus>) -> &'static str {
    match status {
        Some(GitFileStatus::Modified) => "M",
        Some(GitFileStatus::Added) => "A",
        Some(GitFileStatus::Untracked) => "U",
        Some(GitFileStatus::Deleted) => "D",
        Some(GitFileStatus::Renamed) => "R",
        None => "",
    }
}

fn token_color(kind: TokenKind) -> Color32 {
    match kind {
        TokenKind::Keyword => Color32::from_rgb(246, 200, 95), // gold
        TokenKind::Type => Color32::from_rgb(255, 224, 150),   // soft gold
        TokenKind::String => Color32::from_rgb(163, 230, 190), // soft mint
        TokenKind::Number => Color32::from_rgb(196, 181, 253), // lavender
        TokenKind::Comment => Color32::from_rgb(156, 146, 204), // muted violet
        TokenKind::Heading => Color32::WHITE,
        TokenKind::Plain | TokenKind::Punctuation => Color32::from_rgb(242, 240, 255),
    }
}

fn git_color(status: Option<GitFileStatus>) -> Color32 {
    match status {
        Some(GitFileStatus::Modified) => Color32::from_rgb(246, 200, 95),
        Some(GitFileStatus::Added) => Color32::from_rgb(163, 230, 190),
        Some(GitFileStatus::Untracked) => Color32::from_rgb(163, 230, 190),
        Some(GitFileStatus::Deleted) => Color32::from_rgb(255, 143, 163),
        Some(GitFileStatus::Renamed) => Color32::from_rgb(216, 180, 254),
        None => Color32::from_rgb(240, 238, 255),
    }
}

fn stat_pill(ui: &mut egui::Ui, text: &str) {
    egui::Frame::new()
        .fill(Color32::from_rgba_unmultiplied(255, 255, 255, 36))
        .corner_radius(12)
        .inner_margin(egui::Margin::symmetric(9, 3))
        .show(ui, |ui| {
            ui.label(
                RichText::new(text)
                    .size(11.0)
                    .color(Color32::from_rgb(245, 243, 255)),
            );
        });
}

impl eframe::App for WinInferApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_chat();
        self.poll_command();
        self.handle_shortcuts(ctx);

        // Reactive repaint only while streaming chat or running a command (keeps idle CPU < 1%).
        if self.active_stream_rx.is_some() || self.active_cmd_rx.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(33));
        }

        let border = Color32::from_rgba_unmultiplied(255, 255, 255, 44);
        let pill_bg = Color32::from_rgba_unmultiplied(255, 255, 255, 36);
        let accent = Color32::from_rgb(190, 247, 210); // mint #BEF7D2
        let sel_bg = Color32::from_rgba_unmultiplied(255, 255, 255, 48);
        let muted = Color32::from_rgb(208, 202, 240);
        let ink = Color32::from_rgb(250, 248, 255);

        // Top clean white header bar
        egui::TopBottomPanel::top("top_bar")
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(76, 61, 184))
                    .stroke(egui::Stroke::new(1.0_f32, border))
                    .inner_margin(egui::Margin::symmetric(14, 8)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("⚡").size(15.0).color(accent));
                    ui.label(RichText::new("WinInfer").strong().size(14.0).color(ink));
                    ui.add_space(28.0);

                    // Centered rounded search pill
                    let avail = (ui.available_width() - 210.0).max(160.0);
                    let pill_btn = egui::Button::new(
                        RichText::new("✦  Ask the agent or search      Ctrl P")
                            .size(12.0)
                            .color(muted),
                    )
                    .fill(pill_bg)
                    .stroke(egui::Stroke::NONE)
                    .corner_radius(8)
                    .min_size(egui::vec2(avail.min(340.0), 28.0));
                    if ui.add(pill_btn).clicked() {
                        self.show_quick_open = !self.show_quick_open;
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let run_btn = egui::Button::new(
                            RichText::new("▷ Run")
                                .size(12.5)
                                .strong()
                                .color(Color32::from_rgb(20, 42, 32)),
                        )
                        .fill(accent)
                        .stroke(egui::Stroke::NONE)
                        .corner_radius(7)
                        .min_size(egui::vec2(72.0, 28.0));
                        if ui
                            .add(run_btn)
                            .on_hover_text("Toggle Run Panel (Ctrl+J)")
                            .clicked()
                        {
                            self.show_run_panel = !self.show_run_panel;
                        }
                        if ui
                            .add(
                                egui::Button::new(RichText::new("↻").size(14.0).color(ink))
                                    .fill(pill_bg)
                                    .stroke(egui::Stroke::new(1.0_f32, border))
                                    .corner_radius(9)
                                    .min_size(egui::vec2(34.0, 28.0)),
                            )
                            .on_hover_text("Refresh Workspace")
                            .clicked()
                        {
                            self.refresh_workspace();
                        }
                        if ui
                            .add(
                                egui::Button::new(RichText::new("💾").size(12.5).color(ink))
                                    .fill(pill_bg)
                                    .stroke(egui::Stroke::new(1.0_f32, border))
                                    .corner_radius(9)
                                    .min_size(egui::vec2(34.0, 28.0)),
                            )
                            .on_hover_text("Save Active File (Ctrl+S)")
                            .clicked()
                        {
                            self.save_active();
                        }
                    });
                });
            });

        // Minimal clean white bottom status bar
        egui::TopBottomPanel::bottom("status_bar")
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(76, 61, 184))
                    .stroke(egui::Stroke::new(1.0_f32, border))
                    .inner_margin(egui::Margin::symmetric(14, 5)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("⎇ main").size(11.5).color(muted));
                    ui.add_space(10.0);
                    ui.label(
                        RichText::new(format!("⊙ {} changed", self.git_map.len()))
                            .size(11.5)
                            .color(Color32::from_rgb(246, 200, 95)),
                    );
                    if self.status_msg != "Ready" {
                        ui.add_space(12.0);
                        ui.label(RichText::new(&self.status_msg).size(11.0).color(muted));
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(RichText::new("UTF-8").size(11.5).color(muted));
                        if let Some(idx) = self.active_tab {
                            let tab = &self.tabs[idx];
                            let pos = tab.buffer.offset_to_pos(tab.buffer.selection().head);
                            ui.add_space(10.0);
                            ui.label(
                                RichText::new(tab.lang.display_name())
                                    .size(11.5)
                                    .color(muted),
                            );
                            ui.add_space(10.0);
                            ui.label(
                                RichText::new(format!("Ln {}, Col {}", pos.line + 1, pos.col + 1))
                                    .size(11.5)
                                    .color(muted),
                            );
                        }
                    });
                });
            });

        // Far-left Activity Rail
        egui::SidePanel::left("activity_rail")
            .exact_width(48.0)
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(98, 78, 194))
                    .stroke(egui::Stroke::new(1.0_f32, border))
                    .inner_margin(egui::Margin::symmetric(6, 10)),
            )
            .show(ctx, |ui| {
                ui.vertical_centered(|ui| {
                    let rail_btn = |ui: &mut egui::Ui, icon: &str, active: bool, tip: &str| {
                        ui.add(
                            egui::Button::new(RichText::new(icon).size(14.0).color(if active {
                                Color32::from_rgb(28, 20, 62)
                            } else {
                                ink
                            }))
                            .fill(if active { accent } else { pill_bg })
                            .stroke(egui::Stroke::new(
                                1.0_f32,
                                if active {
                                    Color32::from_rgb(191, 219, 254)
                                } else {
                                    border
                                },
                            ))
                            .corner_radius(7)
                            .min_size(egui::vec2(34.0, 32.0)),
                        )
                        .on_hover_text(tip)
                    };
                    if rail_btn(ui, "📄", true, "Explorer").clicked() {
                        self.refresh_workspace();
                    }
                    ui.add_space(4.0);
                    if rail_btn(
                        ui,
                        "🔍",
                        self.show_project_search,
                        "Search Project (Ctrl+Shift+F)",
                    )
                    .clicked()
                    {
                        self.show_project_search = !self.show_project_search;
                    }
                    ui.add_space(4.0);
                    if rail_btn(ui, "⇄", self.show_find, "Find & Replace (Ctrl+F)").clicked() {
                        self.show_find = !self.show_find;
                    }
                    ui.add_space(4.0);
                    if rail_btn(ui, "✦", self.show_chat, "Toggle AI Assistant").clicked() {
                        self.show_chat = !self.show_chat;
                    }
                    ui.with_layout(egui::Layout::bottom_up(egui::Align::Center), |ui| {
                        if rail_btn(ui, "⚙", self.show_goto_line, "Go to Line (Ctrl+G)").clicked()
                        {
                            self.show_goto_line = !self.show_goto_line;
                        }
                    });
                });
            });

        // Left Explorer sidebar
        let active_path = self.active_tab.map(|i| self.tabs[i].path.clone());
        egui::SidePanel::left("explorer")
            .default_width(240.0)
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(108, 88, 204))
                    .stroke(egui::Stroke::new(1.0_f32, border))
                    .inner_margin(egui::Margin::symmetric(10, 10)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Explorer").size(12.5).color(muted));
                });
                ui.add_space(6.0);
                let mut to_open = None;
                ScrollArea::vertical().show(ui, |ui| {
                    for entry in &self.entries {
                        if entry.is_dir {
                            continue;
                        }
                        let is_active = active_path.as_ref() == Some(&entry.path);
                        let (badge, bfg, bbg) = file_badge(&entry.rel_path);
                        let gcol = git_color(entry.git_status);
                        let glet = git_letter(entry.git_status);
                        let row_fill = if is_active {
                            sel_bg
                        } else {
                            Color32::TRANSPARENT
                        };
                        egui::Frame::new()
                            .fill(row_fill)
                            .corner_radius(6)
                            .inner_margin(egui::Margin::symmetric(6, 3))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    egui::Frame::new()
                                        .fill(bbg)
                                        .corner_radius(4)
                                        .inner_margin(egui::Margin::symmetric(5, 1))
                                        .show(ui, |ui| {
                                            ui.label(
                                                RichText::new(badge).strong().size(9.5).color(bfg),
                                            );
                                        });
                                    let txt = RichText::new(&entry.rel_path)
                                        .color(if is_active { accent } else { gcol })
                                        .size(12.0);
                                    if ui
                                        .add(egui::Label::new(txt).sense(egui::Sense::click()))
                                        .clicked()
                                    {
                                        to_open = Some(entry.path.clone());
                                    }
                                    if !glet.is_empty() {
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                ui.label(
                                                    RichText::new(glet)
                                                        .strong()
                                                        .size(10.0)
                                                        .color(gcol),
                                                );
                                            },
                                        );
                                    }
                                });
                            });
                    }
                });
                if let Some(p) = to_open {
                    self.open_file(p);
                }
            });

        // Right Assistant sidebar
        if self.show_chat {
            egui::SidePanel::right("chat_sidebar")
                .default_width(340.0)
                .frame(
                    egui::Frame::new()
                        .fill(Color32::from_rgb(108, 88, 204))
                        .stroke(egui::Stroke::new(1.0_f32, border))
                        .inner_margin(egui::Margin::symmetric(12, 10)),
                )
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("✦").size(13.5).color(accent));
                        ui.label(RichText::new("Agent").strong().size(13.5).color(ink));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let busy = self.active_stream_rx.is_some();
                            let (dot_col, label) = if busy {
                                (Color32::from_rgb(246, 200, 95), "● Working")
                            } else {
                                (accent, "● Ready")
                            };
                            egui::Frame::new()
                                .fill(pill_bg)
                                .corner_radius(12)
                                .inner_margin(egui::Margin::symmetric(9, 3))
                                .show(ui, |ui| {
                                    ui.label(RichText::new(label).size(11.0).color(dot_col));
                                });
                        });
                    });
                    ui.add_space(6.0);
                    ui.horizontal_wrapped(|ui| {
                        stat_pill(ui, &format!("{:.0} tok/s", self.last_tok_s));
                        stat_pill(ui, &format!("TTFT {:.0} ms", self.last_ttft_ms));
                        stat_pill(ui, &format!("reused {}", self.last_reused));
                    });
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Context").size(11.5).color(muted));
                        ui.add(
                            egui::Slider::new(&mut self.context_budget, 1_000..=12_000)
                                .show_value(false),
                        );
                        ui.label(
                            RichText::new(format!("{}k", self.context_budget / 1000))
                                .strong()
                                .size(11.5)
                                .color(ink),
                        );
                    });
                    let est_sec = (self.context_budget as f64) / 21.0;
                    ui.label(
                        RichText::new(format!("First prefill about {est_sec:.0} s"))
                            .size(11.0)
                            .color(muted),
                    );
                    ui.add_space(6.0);
                    ui.separator();

                    let mut insert_text = None;
                    let mut quick_prompt: Option<String> = None;
                    ScrollArea::vertical()
                        .id_salt("chat_scroll")
                        .max_height((ui.available_height() - 120.0).max(120.0))
                        .show(ui, |ui| {
                            for entry in &self.chat_history {
                                let is_user = entry.role == "user";
                                if is_user {
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Min),
                                        |ui| {
                                            egui::Frame::new()
                                                .fill(Color32::from_rgba_unmultiplied(
                                                    255, 255, 255, 42,
                                                ))
                                                .corner_radius(14)
                                                .inner_margin(egui::Margin::symmetric(12, 8))
                                                .show(ui, |ui| {
                                                    ui.label(
                                                        RichText::new(&entry.content)
                                                            .size(12.5)
                                                            .color(Color32::WHITE),
                                                    );
                                                });
                                        },
                                    );
                                } else {
                                    egui::Frame::new()
                                        .fill(Color32::from_rgb(42, 31, 94))
                                        .stroke(egui::Stroke::new(1.0_f32, border))
                                        .corner_radius(10)
                                        .inner_margin(egui::Margin::same(10))
                                        .show(ui, |ui| {
                                            ui.set_width(ui.available_width());
                                            ui.label(
                                                RichText::new(&entry.content)
                                                    .size(12.5)
                                                    .color(Color32::from_rgb(31, 41, 55)),
                                            );
                                            if !entry.content.is_empty() {
                                                ui.add_space(4.0);
                                                ui.horizontal(|ui| {
                                                    if ui.small_button("Copy").clicked() {
                                                        ui.ctx().copy_text(entry.content.clone());
                                                    }
                                                    if ui.small_button("Insert").clicked() {
                                                        insert_text = Some(entry.content.clone());
                                                    }
                                                });
                                            }
                                        });
                                }
                                ui.add_space(6.0);
                            }
                            if let Some(idx) = self.active_tab {
                                let tab = &self.tabs[idx];
                                let ln =
                                    tab.buffer.offset_to_pos(tab.buffer.selection().head).line + 1;
                                let fname =
                                    tab.rel_path.rsplit('/').next().unwrap_or(&tab.rel_path);
                                ui.add_space(4.0);
                                ui.horizontal_wrapped(|ui| {
                                    stat_pill(ui, &format!("📄 {fname}:{ln}"));
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new("✦ Explain").size(11.0).color(ink),
                                            )
                                            .fill(pill_bg)
                                            .stroke(egui::Stroke::NONE)
                                            .corner_radius(12),
                                        )
                                        .clicked()
                                    {
                                        quick_prompt = Some(format!("Explain {fname} concisely."));
                                    }
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new("🐞 Find bugs").size(11.0).color(ink),
                                            )
                                            .fill(pill_bg)
                                            .stroke(egui::Stroke::NONE)
                                            .corner_radius(12),
                                        )
                                        .clicked()
                                    {
                                        quick_prompt =
                                            Some(format!("Find potential bugs in {fname}."));
                                    }
                                });
                            }
                        });
                    if let Some(qp) = quick_prompt {
                        self.chat_input = qp;
                        self.send_chat();
                    }
                    if let Some(txt) = insert_text {
                        if let Some(idx) = self.active_tab {
                            self.tabs[idx].text_shadow.push_str(&txt);
                            self.tabs[idx].shadow_dirty = true;
                            self.tabs[idx].cached_galley = None;
                            self.tabs[idx].sync_from_shadow();
                        }
                    }

                    ui.with_layout(egui::Layout::bottom_up(egui::Align::Min), |ui| {
                        egui::Frame::new()
                            .fill(Color32::from_rgb(42, 31, 94))
                            .stroke(egui::Stroke::new(1.0_f32, border))
                            .corner_radius(12)
                            .inner_margin(egui::Margin::symmetric(10, 6))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.add(
                                        TextEdit::multiline(&mut self.chat_input)
                                            .desired_rows(1)
                                            .frame(false)
                                            .desired_width((ui.available_width() - 42.0).max(80.0))
                                            .hint_text("Give the agent a task"),
                                    );
                                    if self.active_stream_rx.is_none() {
                                        let send_btn = egui::Button::new(
                                            RichText::new("↑")
                                                .strong()
                                                .color(Color32::from_rgb(42, 31, 94)),
                                        )
                                        .fill(Color32::WHITE)
                                        .stroke(egui::Stroke::NONE)
                                        .corner_radius(8)
                                        .min_size(egui::vec2(32.0, 30.0));
                                        if ui.add(send_btn).clicked() {
                                            self.send_chat();
                                        }
                                    } else {
                                        let stop_btn = egui::Button::new(
                                            RichText::new("■").color(Color32::WHITE),
                                        )
                                        .fill(Color32::from_rgb(220, 38, 38))
                                        .stroke(egui::Stroke::NONE)
                                        .corner_radius(8)
                                        .min_size(egui::vec2(32.0, 30.0));
                                        if ui.add(stop_btn).clicked() {
                                            if let Some(ref id) = self.active_req_id {
                                                let backend = HostBackend::new(
                                                    self.host_addr.clone(),
                                                    if self.bearer_token.is_empty() {
                                                        None
                                                    } else {
                                                        Some(self.bearer_token.clone())
                                                    },
                                                );
                                                let _ = backend.cancel(id);
                                            }
                                        }
                                    }
                                });
                            });
                    });
                });
        }

        // Quick Open modal
        if self.show_quick_open {
            egui::Window::new("Quick Open")
                .collapsible(false)
                .show(ctx, |ui| {
                    ui.text_edit_singleline(&mut self.quick_open_query);
                    let candidates: Vec<String> = self
                        .entries
                        .iter()
                        .filter(|e| !e.is_dir)
                        .map(|e| e.rel_path.clone())
                        .collect();
                    let hits = fuzzy_filter(&self.quick_open_query, &candidates);
                    let mut chosen = None;
                    for (rel, _) in hits.into_iter().take(12) {
                        if ui.button(rel).clicked() {
                            chosen = Some(self.root.join(rel));
                        }
                    }
                    if let Some(p) = chosen {
                        self.open_file(p);
                        self.show_quick_open = false;
                    }
                });
        }

        // Project-Wide Search modal (Ctrl+Shift+F)
        if self.show_project_search {
            let mut open_hit: Option<(PathBuf, usize)> = None;
            egui::Window::new("Search Project (Ctrl+Shift+F)")
                .default_width(520.0)
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        let resp = ui.text_edit_singleline(&mut self.project_search_query);
                        ui.checkbox(&mut self.project_search_regex, "Regex");
                        let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                        if ui.button("Search").clicked() || enter {
                            self.run_project_search();
                        }
                        if ui.button("Close").clicked() {
                            self.show_project_search = false;
                        }
                    });
                    if !self.project_search_status.is_empty() {
                        ui.label(&self.project_search_status);
                    }
                    ui.separator();
                    ScrollArea::vertical().max_height(260.0).show(ui, |ui| {
                        for hit in &self.project_search_hits {
                            let label = format!("{}:{}  {}", hit.rel_path, hit.line, hit.snippet);
                            if ui.selectable_label(false, label).clicked() {
                                open_hit = Some((hit.path.clone(), hit.line));
                            }
                        }
                    });
                });
            if let Some((p, line)) = open_hit {
                self.open_file(p);
                self.jump_to_line(line);
                self.show_project_search = false;
            }
        }

        // Go to Line modal (Ctrl+G)
        if self.show_goto_line {
            let mut jump: Option<usize> = None;
            egui::Window::new("Go to Line (Ctrl+G)")
                .collapsible(false)
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        let resp = ui.text_edit_singleline(&mut self.goto_line_input);
                        let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                        if ui.button("Go").clicked() || enter {
                            if let Ok(n) = self.goto_line_input.trim().parse::<usize>() {
                                jump = Some(n);
                            }
                        }
                        if ui.button("Cancel").clicked() {
                            self.show_goto_line = false;
                        }
                    });
                });
            if let Some(n) = jump {
                self.jump_to_line(n);
                self.show_goto_line = false;
            }
        }

        // Bottom Run-Command Panel (Ctrl+J, no PTY)
        if self.show_run_panel {
            let mut pending_cmd: Option<String> = None;
            let mut do_stop = false;
            egui::TopBottomPanel::bottom("run_panel")
                .resizable(true)
                .default_height(190.0)
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.strong("Run");
                        ui.text_edit_singleline(&mut self.run_cmd_input);
                        if self.active_cmd_rx.is_none() {
                            if ui.button("Execute").clicked() {
                                pending_cmd = Some(self.run_cmd_input.clone());
                            }
                            if ui.small_button("cargo test").clicked() {
                                pending_cmd = Some("cargo test --workspace".to_string());
                            }
                            if ui.small_button("cargo build").clicked() {
                                pending_cmd = Some("cargo build --workspace".to_string());
                            }
                            if ui.small_button("git status").clicked() {
                                pending_cmd = Some("git status -sb".to_string());
                            }
                        } else if ui.button("Stop").clicked() {
                            do_stop = true;
                        }
                        if let Some(code) = self.run_exit_code {
                            ui.label(format!("exit: {code}"));
                        }
                    });
                    ui.separator();
                    ScrollArea::vertical()
                        .id_salt("run_output_scroll")
                        .stick_to_bottom(true)
                        .show(ui, |ui| {
                            ui.add(
                                TextEdit::multiline(&mut self.run_output.as_str())
                                    .font(FontId::monospace(12.0))
                                    .desired_width(f32::INFINITY),
                            );
                        });
                });
            if let Some(cmd) = pending_cmd {
                self.start_command(cmd);
            }
            if do_stop {
                self.stop_command();
            }
        }

        // Central editor pane
        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(42, 31, 94))
                    .inner_margin(egui::Margin::same(0)),
            )
            .show(ctx, |ui| {
                // Clean tab strip with blue top border on active tab
                let mut close_idx = None;
                egui::Frame::new()
                    .fill(Color32::from_rgb(34, 25, 78))
                    .stroke(egui::Stroke::new(1.0_f32, border))
                    .inner_margin(egui::Margin::symmetric(0, 0))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 0.0;
                            for (i, tab) in self.tabs.iter().enumerate() {
                                let active = self.active_tab == Some(i);
                                let dirty = if tab.buffer.is_dirty() { "● " } else { "" };
                                let short =
                                    tab.rel_path.rsplit('/').next().unwrap_or(&tab.rel_path);
                                let resp = egui::Frame::new()
                                    .fill(if active {
                                        Color32::from_rgb(42, 31, 94)
                                    } else {
                                        Color32::from_rgb(34, 25, 78)
                                    })
                                    .inner_margin(egui::Margin::symmetric(12, 8))
                                    .show(ui, |ui| {
                                        ui.horizontal(|ui| {
                                            if ui
                                                .add(
                                                    egui::Label::new(
                                                        RichText::new(format!("{dirty}{short}"))
                                                            .size(12.5)
                                                            .color(if active {
                                                                ink
                                                            } else {
                                                                muted
                                                            }),
                                                    )
                                                    .sense(egui::Sense::click()),
                                                )
                                                .clicked()
                                            {
                                                self.active_tab = Some(i);
                                            }
                                            ui.add_space(6.0);
                                            if ui
                                                .add(
                                                    egui::Label::new(
                                                        RichText::new("×").size(12.5).color(muted),
                                                    )
                                                    .sense(egui::Sense::click()),
                                                )
                                                .clicked()
                                            {
                                                close_idx = Some(i);
                                            }
                                        });
                                    })
                                    .response;
                                if active {
                                    let top_rect = egui::Rect::from_min_max(
                                        resp.rect.left_top(),
                                        egui::pos2(resp.rect.right(), resp.rect.top() + 2.5),
                                    );
                                    ui.painter().rect_filled(top_rect, 0.0, accent);
                                }
                                let right_x = resp.rect.right();
                                ui.painter().line_segment(
                                    [
                                        egui::pos2(right_x, resp.rect.top()),
                                        egui::pos2(right_x, resp.rect.bottom()),
                                    ],
                                    egui::Stroke::new(1.0_f32, border),
                                );
                            }
                        });
                    });
                if let Some(ci) = close_idx {
                    self.tabs.remove(ci);
                    self.active_tab = if self.tabs.is_empty() {
                        None
                    } else {
                        Some(ci.min(self.tabs.len() - 1))
                    };
                }

                // Breadcrumb bar
                if let Some(idx) = self.active_tab {
                    let crumb = self.tabs[idx].rel_path.replace('/', " / ");
                    egui::Frame::new()
                        .fill(Color32::from_rgb(42, 31, 94))
                        .stroke(egui::Stroke::new(1.0_f32, border))
                        .inner_margin(egui::Margin::symmetric(14, 5))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.label(RichText::new(crumb).size(11.5).color(muted));
                        });
                }

                if self.show_find {
                    egui::Frame::new()
                        .fill(pill_bg)
                        .inner_margin(egui::Margin::symmetric(12, 6))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label("Find:");
                                ui.text_edit_singleline(&mut self.find_query);
                                ui.label("Replace:");
                                ui.text_edit_singleline(&mut self.replace_query);
                                ui.checkbox(&mut self.find_regex, "Regex");
                                if ui.button("Replace All").clicked() {
                                    if let Some(idx) = self.active_tab {
                                        let tab = &mut self.tabs[idx];
                                        tab.sync_from_shadow();
                                        match tab.buffer.replace_all(
                                            &self.find_query,
                                            &self.replace_query,
                                            self.find_regex,
                                        ) {
                                            Ok(n) => {
                                                tab.sync_to_shadow();
                                                self.find_status = format!("Replaced {n}");
                                            }
                                            Err(e) => self.find_status = e,
                                        }
                                    }
                                }
                                if !self.find_status.is_empty() {
                                    ui.label(&self.find_status);
                                }
                            });
                        });
                }

                if let Some(idx) = self.active_tab {
                    let tab = &mut self.tabs[idx];
                    let lang = tab.lang;
                    let cached = &mut tab.cached_galley;
                    let mut layouter = |ui: &egui::Ui, string: &str, wrap_width: f32| {
                        let h = fast_hash_str(string);
                        let w_key = wrap_width.to_bits();
                        if let Some((ch, cw, ref galley)) = *cached {
                            if ch == h && cw == w_key {
                                return galley.clone();
                            }
                        }
                        let mut job = egui::text::LayoutJob::default();
                        let font = FontId::monospace(13.5);
                        let default_fmt =
                            egui::TextFormat::simple(font.clone(), Color32::from_rgb(31, 41, 55));
                        if string.len() > 120 * 1024 || lang == Language::Plain {
                            job.append(string, 0.0, default_fmt);
                        } else {
                            let spans_per_line = highlight_document(lang, string);
                            for (li, line) in string.split('\n').enumerate() {
                                if li > 0 {
                                    job.append(
                                        "\n",
                                        0.0,
                                        egui::TextFormat::simple(font.clone(), Color32::WHITE),
                                    );
                                }
                                let mut cur = 0usize;
                                if let Some(spans) = spans_per_line.get(li) {
                                    for sp in spans {
                                        if sp.start > cur && sp.start <= line.len() {
                                            job.append(
                                                &line[cur..sp.start],
                                                0.0,
                                                default_fmt.clone(),
                                            );
                                        }
                                        let end = sp.end.min(line.len());
                                        if sp.start < end {
                                            job.append(
                                                &line[sp.start..end],
                                                0.0,
                                                egui::TextFormat::simple(
                                                    font.clone(),
                                                    token_color(sp.kind),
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
                        *cached = Some((h, w_key, galley.clone()));
                        galley
                    };

                    let line_count = tab.buffer.line_count();
                    let mut changed = false;
                    ScrollArea::both().show(ui, |ui| {
                        ui.add_space(6.0);
                        ui.horizontal_top(|ui| {
                            // Subtle muted line-number gutter (capped at 4000 lines for instant render)
                            if line_count <= 4000 {
                                let gutter: String = (1..=line_count)
                                    .map(|n| format!("{n:>4}"))
                                    .collect::<Vec<_>>()
                                    .join("\n");
                                ui.add_space(4.0);
                                ui.label(
                                    RichText::new(gutter)
                                        .font(FontId::monospace(13.5))
                                        .color(Color32::from_rgb(156, 146, 204)),
                                );
                                ui.add_space(6.0);
                            }
                            let resp = ui.add(
                                TextEdit::multiline(&mut tab.text_shadow)
                                    .font(FontId::monospace(13.5))
                                    .code_editor()
                                    .frame(false)
                                    .desired_width(f32::INFINITY)
                                    .layouter(&mut layouter),
                            );
                            changed = resp.changed();
                        });
                    });
                    if changed {
                        tab.shadow_dirty = true;
                        tab.sync_from_shadow();
                    }
                } else {
                    ui.centered_and_justified(|ui| {
                        ui.label(
                            RichText::new("Open a file from the Explorer or press Ctrl+P.")
                                .color(muted),
                        );
                    });
                }
            });
    }
}

fn main() -> eframe::Result<()> {
    let root = std::env::args()
        .nth(1)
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
            .with_inner_size([1360.0, 820.0])
            .with_title("WinInfer IDE"),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };
    native_options.wgpu_options.wgpu_setup = eframe::egui_wgpu::WgpuSetup::CreateNew(
        eframe::egui_wgpu::WgpuSetupCreateNew {
            instance_descriptor: eframe::wgpu::InstanceDescriptor {
                backends: eframe::wgpu::Backends::all(),
                ..Default::default()
            },
            power_preference: eframe::wgpu::PowerPreference::LowPower,
            native_adapter_selector: Some(std::sync::Arc::new(|adapters, _surface| {
                for a in adapters {
                    let info = a.get_info();
                    eprintln!(
                        "[wininfer-ide] candidate adapter: {} (vendor=0x{:04x}, type={:?}, backend={:?})",
                        info.name, info.vendor, info.device_type, info.backend
                    );
                }
                // Explicitly avoid NVIDIA (0x10de) so GTX 1650 VRAM stays reserved for WinInfer.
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
                    Some(adapter) => {
                        let info = adapter.get_info();
                        eprintln!(
                            "[wininfer-ide] selected adapter: {} (vendor=0x{:04x}, type={:?}, backend={:?})",
                            info.name, info.vendor, info.device_type, info.backend
                        );
                        Ok(adapter.clone())
                    }
                    None => Err("no compatible wgpu adapter found".to_string()),
                }
            })),
            ..Default::default()
        },
    );

    eframe::run_native(
        "WinInfer IDE",
        native_options,
        Box::new(move |cc| {
            apply_vscode_theme(&cc.egui_ctx);
            Ok(Box::new(WinInferApp::new(root, host_addr, token)))
        }),
    )
}
