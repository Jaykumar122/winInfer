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
    visuals.panel_fill = Color32::from_rgb(30, 30, 30); // #1E1E1E editor bg
    visuals.window_fill = Color32::from_rgb(37, 37, 38); // #252526 side/modals
    visuals.extreme_bg_color = Color32::from_rgb(24, 24, 24); // #181818 inputs
    visuals.faint_bg_color = Color32::from_rgb(45, 45, 48); // #2D2D30 surface
    visuals.override_text_color = Some(Color32::from_rgb(212, 212, 212));

    let r = egui::CornerRadius::same(4);
    visuals.widgets.noninteractive.corner_radius = r;
    visuals.widgets.noninteractive.bg_stroke =
        egui::Stroke::new(1.0_f32, Color32::from_rgb(60, 60, 60));
    visuals.widgets.inactive.corner_radius = r;
    visuals.widgets.inactive.weak_bg_fill = Color32::from_rgb(45, 45, 48);
    visuals.widgets.inactive.bg_fill = Color32::from_rgb(45, 45, 48);
    visuals.widgets.hovered.corner_radius = r;
    visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(62, 62, 66);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(62, 62, 66);
    visuals.widgets.active.corner_radius = r;
    visuals.widgets.active.weak_bg_fill = Color32::from_rgb(14, 99, 156); // #0E639C
    visuals.widgets.active.bg_fill = Color32::from_rgb(14, 99, 156);
    visuals.selection.bg_fill = Color32::from_rgba_unmultiplied(38, 79, 120, 210);
    visuals.selection.stroke = egui::Stroke::new(1.0_f32, Color32::from_rgb(0, 122, 204));
    ctx.set_visuals(visuals);

    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = egui::vec2(7.0, 5.0);
    style.spacing.button_padding = egui::vec2(8.0, 4.0);
    style.spacing.window_margin = egui::Margin::same(10);
    ctx.set_style(style);
}

fn file_badge(path: &str) -> (&'static str, Color32) {
    let lower = path.to_ascii_lowercase();
    if lower.ends_with(".rs") {
        ("RS", Color32::from_rgb(222, 165, 132))
    } else if lower.ends_with(".cpp")
        || lower.ends_with(".hpp")
        || lower.ends_with(".h")
        || lower.ends_with(".cu")
    {
        ("C+", Color32::from_rgb(86, 156, 214))
    } else if lower.ends_with(".py") {
        ("PY", Color32::from_rgb(220, 200, 100))
    } else if lower.ends_with(".toml") {
        ("TM", Color32::from_rgb(156, 175, 183))
    } else if lower.ends_with(".json") {
        ("{}", Color32::from_rgb(203, 203, 65))
    } else if lower.ends_with(".md") {
        ("MD", Color32::from_rgb(81, 154, 186))
    } else {
        ("··", Color32::from_rgb(140, 140, 140))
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
        TokenKind::Keyword => Color32::from_rgb(86, 156, 214),
        TokenKind::Type => Color32::from_rgb(78, 201, 176),
        TokenKind::String => Color32::from_rgb(206, 145, 120),
        TokenKind::Number => Color32::from_rgb(181, 206, 168),
        TokenKind::Comment => Color32::from_rgb(106, 153, 85),
        TokenKind::Heading => Color32::from_rgb(220, 220, 170),
        TokenKind::Plain | TokenKind::Punctuation => Color32::from_rgb(212, 212, 212),
    }
}

fn git_color(status: Option<GitFileStatus>) -> Color32 {
    match status {
        Some(GitFileStatus::Modified) => Color32::from_rgb(226, 192, 141),
        Some(GitFileStatus::Added) => Color32::from_rgb(115, 201, 145),
        Some(GitFileStatus::Untracked) => Color32::from_rgb(102, 217, 239),
        Some(GitFileStatus::Deleted) => Color32::from_rgb(241, 76, 76),
        Some(GitFileStatus::Renamed) => Color32::from_rgb(178, 148, 255),
        None => Color32::from_rgb(212, 212, 212),
    }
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

        // Top command bar
        egui::TopBottomPanel::top("top_bar")
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(24, 24, 24))
                    .inner_margin(egui::Margin::symmetric(10, 6)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("WININFER")
                            .strong()
                            .size(13.0)
                            .color(Color32::from_rgb(0, 152, 255)),
                    );
                    ui.label(
                        RichText::new("IDE")
                            .size(12.0)
                            .color(Color32::from_rgb(160, 160, 160)),
                    );
                    ui.separator();
                    if ui.button("Refresh").clicked() {
                        self.refresh_workspace();
                    }
                    if ui.button("Save").on_hover_text("Ctrl+S").clicked() {
                        self.save_active();
                    }
                    if ui.button("Quick Open").on_hover_text("Ctrl+P").clicked() {
                        self.show_quick_open = !self.show_quick_open;
                    }
                    if ui.button("Find").on_hover_text("Ctrl+F").clicked() {
                        self.show_find = !self.show_find;
                    }
                    if ui
                        .button("Search")
                        .on_hover_text("Project Search (Ctrl+Shift+F)")
                        .clicked()
                    {
                        self.show_project_search = !self.show_project_search;
                    }
                    if ui
                        .button("Line")
                        .on_hover_text("Go to Line (Ctrl+G)")
                        .clicked()
                    {
                        self.show_goto_line = !self.show_goto_line;
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let chat_btn = egui::Button::new(
                            RichText::new(if self.show_chat { "Chat ✓" } else { "Chat" })
                                .color(Color32::WHITE),
                        )
                        .fill(if self.show_chat {
                            Color32::from_rgb(14, 99, 156)
                        } else {
                            Color32::from_rgb(45, 45, 48)
                        });
                        if ui.add(chat_btn).clicked() {
                            self.show_chat = !self.show_chat;
                        }
                        if ui
                            .button(if self.show_run_panel {
                                "Run ✓"
                            } else {
                                "Run"
                            })
                            .on_hover_text("Toggle Run Panel (Ctrl+J)")
                            .clicked()
                        {
                            self.show_run_panel = !self.show_run_panel;
                        }
                    });
                });
            });

        // Iconic VS Code blue bottom status bar
        egui::TopBottomPanel::bottom("status_bar")
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(0, 122, 204))
                    .inner_margin(egui::Margin::symmetric(10, 3)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(&self.status_msg)
                            .size(11.5)
                            .color(Color32::WHITE),
                    );
                    if let Some(idx) = self.active_tab {
                        let tab = &self.tabs[idx];
                        let pos = tab.buffer.offset_to_pos(tab.buffer.selection().head);
                        ui.label(
                            RichText::new(format!(
                                "│  Ln {}, Col {}  │  UTF-8  │  {}",
                                pos.line + 1,
                                pos.col + 1,
                                tab.lang.display_name()
                            ))
                            .size(11.5)
                            .color(Color32::from_rgb(235, 245, 255)),
                        );
                        if tab.buffer.is_dirty() {
                            ui.label(
                                RichText::new("● Modified")
                                    .size(11.5)
                                    .color(Color32::from_rgb(255, 224, 130)),
                            );
                        }
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!("git: {} changed", self.git_map.len()))
                                .size(11.5)
                                .color(Color32::WHITE),
                        );
                    });
                });
            });

        // Left file explorer (#252526)
        let active_path = self.active_tab.map(|i| self.tabs[i].path.clone());
        egui::SidePanel::left("explorer")
            .default_width(245.0)
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(37, 37, 38))
                    .inner_margin(egui::Margin::symmetric(8, 8)),
            )
            .show(ctx, |ui| {
                ui.label(
                    RichText::new("EXPLORER")
                        .size(11.0)
                        .strong()
                        .color(Color32::from_rgb(187, 187, 187)),
                );
                ui.add_space(4.0);
                let mut to_open = None;
                ScrollArea::vertical().show(ui, |ui| {
                    for entry in &self.entries {
                        if entry.is_dir {
                            continue;
                        }
                        let is_active = active_path.as_ref() == Some(&entry.path);
                        let (badge, bcol) = file_badge(&entry.rel_path);
                        let gcol = git_color(entry.git_status);
                        let glet = git_letter(entry.git_status);
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(badge).monospace().size(10.5).color(bcol));
                            let txt = RichText::new(&entry.rel_path)
                                .color(if is_active { Color32::WHITE } else { gcol })
                                .size(12.0);
                            if ui.selectable_label(is_active, txt).clicked() {
                                to_open = Some(entry.path.clone());
                            }
                            if !glet.is_empty() {
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        ui.label(
                                            RichText::new(glet).strong().size(10.5).color(gcol),
                                        );
                                    },
                                );
                            }
                        });
                    }
                });
                if let Some(p) = to_open {
                    self.open_file(p);
                }
            });

        // Right AI chat sidebar (#252526)
        if self.show_chat {
            egui::SidePanel::right("chat_sidebar")
                .default_width(355.0)
                .frame(
                    egui::Frame::new()
                        .fill(Color32::from_rgb(37, 37, 38))
                        .inner_margin(egui::Margin::symmetric(10, 8)),
                )
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("WININFER AI")
                                .size(11.0)
                                .strong()
                                .color(Color32::from_rgb(0, 152, 255)),
                        );
                    });
                    egui::Frame::new()
                        .fill(Color32::from_rgb(45, 45, 48))
                        .corner_radius(4)
                        .inner_margin(egui::Margin::symmetric(8, 5))
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(format!(
                                    "reused {}  ·  prefill {}  ·  TTFT {:.1} ms  ·  {:.1} tok/s",
                                    self.last_reused,
                                    self.last_prefill,
                                    self.last_ttft_ms,
                                    self.last_tok_s
                                ))
                                .size(10.5)
                                .color(Color32::from_rgb(156, 220, 156)),
                            );
                        });
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Context").size(11.0));
                        ui.add(egui::Slider::new(&mut self.context_budget, 1_000..=12_000));
                    });
                    let est_sec = (self.context_budget as f64) / 21.0;
                    ui.label(
                        RichText::new(format!("est. first prefill ~{est_sec:.0} s @ 21 tok/s"))
                            .size(10.0)
                            .color(Color32::from_rgb(160, 160, 160)),
                    );
                    ui.separator();
                    let mut insert_text = None;
                    ScrollArea::vertical()
                        .id_salt("chat_scroll")
                        .max_height((ui.available_height() - 102.0).max(120.0))
                        .show(ui, |ui| {
                            for entry in &self.chat_history {
                                let is_user = entry.role == "user";
                                let fill = if is_user {
                                    Color32::from_rgb(38, 79, 120)
                                } else {
                                    Color32::from_rgb(45, 45, 48)
                                };
                                egui::Frame::new()
                                    .fill(fill)
                                    .corner_radius(6)
                                    .inner_margin(egui::Margin::same(8))
                                    .show(ui, |ui| {
                                        ui.set_width(ui.available_width());
                                        ui.label(
                                            RichText::new(if is_user { "YOU" } else { "WININFER" })
                                                .size(10.0)
                                                .strong()
                                                .color(Color32::from_rgb(180, 210, 240)),
                                        );
                                        ui.label(
                                            RichText::new(&entry.content)
                                                .size(12.5)
                                                .color(Color32::from_rgb(230, 230, 230)),
                                        );
                                        if !is_user && !entry.content.is_empty() {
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
                                ui.add_space(4.0);
                            }
                        });
                    if let Some(txt) = insert_text {
                        if let Some(idx) = self.active_tab {
                            self.tabs[idx].text_shadow.push_str(&txt);
                            self.tabs[idx].shadow_dirty = true;
                            self.tabs[idx].cached_galley = None;
                            self.tabs[idx].sync_from_shadow();
                        }
                    }
                    ui.separator();
                    ui.add(
                        TextEdit::multiline(&mut self.chat_input)
                            .desired_rows(2)
                            .desired_width(f32::INFINITY)
                            .hint_text("Ask WinInfer about this file..."),
                    );
                    ui.horizontal(|ui| {
                        if self.active_stream_rx.is_none() {
                            let send_btn =
                                egui::Button::new(RichText::new("Send").color(Color32::WHITE))
                                    .fill(Color32::from_rgb(14, 99, 156));
                            if ui.add(send_btn).clicked() {
                                self.send_chat();
                            }
                        } else {
                            let cancel_btn =
                                egui::Button::new(RichText::new("Cancel").color(Color32::WHITE))
                                    .fill(Color32::from_rgb(160, 50, 50));
                            if ui.add(cancel_btn).clicked() {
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
        egui::CentralPanel::default().show(ctx, |ui| {
            // Tabs
            let mut close_idx = None;
            ui.horizontal_wrapped(|ui| {
                for (i, tab) in self.tabs.iter().enumerate() {
                    let dirty = if tab.buffer.is_dirty() { "● " } else { "" };
                    let title = format!("{dirty}{}", tab.rel_path);
                    if ui
                        .selectable_label(self.active_tab == Some(i), title)
                        .clicked()
                    {
                        self.active_tab = Some(i);
                    }
                    if ui.small_button("×").clicked() {
                        close_idx = Some(i);
                    }
                }
            });
            if let Some(ci) = close_idx {
                self.tabs.remove(ci);
                self.active_tab = if self.tabs.is_empty() {
                    None
                } else {
                    Some(ci.min(self.tabs.len() - 1))
                };
            }

            if self.show_find {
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
            }

            ui.separator();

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
                        egui::TextFormat::simple(font.clone(), Color32::from_rgb(212, 212, 212));
                    // Fast path for huge files (> 120 KB): skip per-token highlighting to prevent lag.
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
                                        job.append(&line[cur..sp.start], 0.0, default_fmt.clone());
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

                let mut changed = false;
                ScrollArea::both().show(ui, |ui| {
                    let resp = ui.add(
                        TextEdit::multiline(&mut tab.text_shadow)
                            .font(FontId::monospace(13.5))
                            .code_editor()
                            .desired_width(f32::INFINITY)
                            .layouter(&mut layouter),
                    );
                    changed = resp.changed();
                });
                if changed {
                    tab.shadow_dirty = true;
                    tab.sync_from_shadow();
                }
            } else {
                ui.centered_and_justified(|ui| {
                    ui.label("Open a file from the Explorer or press Ctrl+P.");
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
