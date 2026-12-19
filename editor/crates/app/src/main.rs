//! WinInfer IDE — Pure Rust VS Code-inspired code editor with local AI chat sidebar.
//! UI layer is strictly isolated in `crates/app` (eframe/egui on wgpu LowPower adapter).

use context::{pack_context, FileSnippet, PackInput, DEFAULT_TOKEN_BUDGET};
use editor_core::TextBuffer;
use eframe::egui::{self, Color32, FontId, Key, RichText, ScrollArea, TextEdit};
use llm::{ChatMessage, ChatRequest, HostBackend, LlmBackend, StreamEvent, UsageStats};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use syntax::{highlight_document, Language, TokenKind};
use workspace::{
    fuzzy_filter, git_status, open_utf8_file, save_utf8_file, scan_workspace, FileEntry,
    GitFileStatus,
};

struct EditorTab {
    path: PathBuf,
    rel_path: String,
    lang: Language,
    buffer: TextBuffer,
    text_shadow: String,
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
        }
    }

    fn sync_from_shadow(&mut self) {
        if self.text_shadow != self.buffer.text() {
            let new_text = self.text_shadow.clone();
            let old_len = self.buffer.len_bytes();
            self.buffer.begin_undo_group();
            self.buffer.delete_range(0, old_len);
            self.buffer.insert_at(0, &new_text);
            self.buffer.end_undo_group();
        }
    }

    fn sync_to_shadow(&mut self) {
        self.text_shadow = self.buffer.text().to_string();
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

    show_chat: bool,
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
            show_chat: true,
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
            token_budget: DEFAULT_TOKEN_BUDGET,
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

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        let ctrl = ctx.input(|i| i.modifiers.ctrl || i.modifiers.command);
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
        if ctx.input(|i| i.key_pressed(Key::F) || i.key_pressed(Key::H)) {
            self.show_find = !self.show_find;
        }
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
        self.handle_shortcuts(ctx);

        if self.active_stream_rx.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(33));
        }

        // Top menu bar
        egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.strong("WinInfer IDE");
                ui.separator();
                if ui.button("Refresh").clicked() {
                    self.refresh_workspace();
                }
                if ui.button("Save (Ctrl+S)").clicked() {
                    self.save_active();
                }
                if ui.button("Quick Open (Ctrl+P)").clicked() {
                    self.show_quick_open = !self.show_quick_open;
                }
                if ui.button("Find (Ctrl+F)").clicked() {
                    self.show_find = !self.show_find;
                }
                if ui
                    .button(if self.show_chat {
                        "Hide Chat"
                    } else {
                        "Show Chat"
                    })
                    .clicked()
                {
                    self.show_chat = !self.show_chat;
                }
            });
        });

        // Bottom status bar
        egui::TopBottomPanel::bottom("status_bar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(&self.status_msg);
                ui.separator();
                if let Some(idx) = self.active_tab {
                    let tab = &self.tabs[idx];
                    let pos = tab.buffer.offset_to_pos(tab.buffer.selection().head);
                    ui.label(format!("Ln {}, Col {}", pos.line + 1, pos.col + 1));
                    ui.separator();
                    ui.label(tab.lang.display_name());
                    if tab.buffer.is_dirty() {
                        ui.separator();
                        ui.colored_label(Color32::from_rgb(226, 192, 141), "Modified");
                    }
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(format!("git: {} changed", self.git_map.len()));
                });
            });
        });

        // Left file explorer
        egui::SidePanel::left("explorer")
            .default_width(230.0)
            .show(ctx, |ui| {
                ui.heading("Explorer");
                ui.separator();
                let mut to_open = None;
                ScrollArea::vertical().show(ui, |ui| {
                    for entry in &self.entries {
                        if entry.is_dir {
                            continue;
                        }
                        let color = git_color(entry.git_status);
                        let label = RichText::new(&entry.rel_path).color(color).size(12.5);
                        if ui.selectable_label(false, label).clicked() {
                            to_open = Some(entry.path.clone());
                        }
                    }
                });
                if let Some(p) = to_open {
                    self.open_file(p);
                }
            });

        // Right AI chat sidebar
        if self.show_chat {
            egui::SidePanel::right("chat_sidebar")
                .default_width(340.0)
                .show(ctx, |ui| {
                    ui.heading("WinInfer Chat");
                    ui.label(
                        RichText::new(format!(
                            "reused: {} | prefill: {} | TTFT: {:.1} ms | {:.1} tok/s",
                            self.last_reused, self.last_prefill, self.last_ttft_ms, self.last_tok_s
                        ))
                        .size(11.0)
                        .color(Color32::from_rgb(160, 200, 160)),
                    );
                    ui.separator();
                    let mut insert_text = None;
                    ScrollArea::vertical()
                        .id_salt("chat_scroll")
                        .max_height(ui.available_height() - 90.0)
                        .show(ui, |ui| {
                            for entry in &self.chat_history {
                                ui.group(|ui| {
                                    ui.strong(&entry.role);
                                    ui.label(&entry.content);
                                    if entry.role == "assistant" && !entry.content.is_empty() {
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
                        });
                    if let Some(txt) = insert_text {
                        if let Some(idx) = self.active_tab {
                            self.tabs[idx].text_shadow.push_str(&txt);
                            self.tabs[idx].sync_from_shadow();
                        }
                    }
                    ui.separator();
                    ui.add(
                        TextEdit::multiline(&mut self.chat_input)
                            .desired_rows(2)
                            .hint_text("Ask WinInfer about this file..."),
                    );
                    ui.horizontal(|ui| {
                        if self.active_stream_rx.is_none() {
                            if ui.button("Send").clicked() {
                                self.send_chat();
                            }
                        } else if ui.button("Cancel").clicked() {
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
                let mut layouter = |ui: &egui::Ui, string: &str, _wrap_width: f32| {
                    let mut job = egui::text::LayoutJob::default();
                    let font = FontId::monospace(13.5);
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
                                        egui::TextFormat::simple(
                                            font.clone(),
                                            Color32::from_rgb(212, 212, 212),
                                        ),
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
                            job.append(
                                &line[cur..],
                                0.0,
                                egui::TextFormat::simple(
                                    font.clone(),
                                    Color32::from_rgb(212, 212, 212),
                                ),
                            );
                        }
                    }
                    ui.fonts(|f| f.layout_job(job))
                };

                ScrollArea::both().show(ui, |ui| {
                    ui.add(
                        TextEdit::multiline(&mut tab.text_shadow)
                            .font(FontId::monospace(13.5))
                            .code_editor()
                            .desired_width(f32::INFINITY)
                            .layouter(&mut layouter),
                    );
                });
                tab.sync_from_shadow();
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
            cc.egui_ctx.set_visuals(egui::Visuals::dark());
            Ok(Box::new(WinInferApp::new(root, host_addr, token)))
        }),
    )
}
