//! Antigravity-style agent conversation view.
//!
//! User prompts sit in right-aligned rounded bubbles, agent prose flows cleanly on the canvas,
//! hidden reasoning folds into a compact "Thought" row, workspace actions render as sleek step
//! cards with clickable file chips opening the contextual Code/Preview drawer, and IDE follow-up
//! messages fold silently into those cards.
use crate::agent::{split_reply, AgentToolCall, ReplyPart};
use crate::icons::{draw_icon, Icon};
use crate::{theme, truncate_chars, AppState, ChatEntry};
use eframe::egui::{
    self, text::LayoutJob, Align, Color32, CornerRadius, CursorIcon, Layout, Margin, RichText,
    ScrollArea, Sense, Stroke, TextFormat, Ui,
};

/// Separator between several tool results sent back to the model in one message.
pub(crate) const RESULT_SEP: &str = "\n\n---- next result ----\n";

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ToolResult {
    pub ok: bool,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Item {
    Text(String),
    Thought { text: String, done: bool },
    Tool { call: AgentToolCall, result: Option<ToolResult> },
    Edit { path: String, added: usize, removed: usize, result: Option<ToolResult> },
    Partial { tool: String, path: Option<String>, bytes: usize },
    Notice { text: String, ok: bool },
}

#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct AgentTurn {
    pub items: Vec<Item>,
    pub tok_s: f64,
    pub read_tokens: u64,
    pub reused_tokens: u64,
    pub ttft_ms: f64,
    pub tokens: u64,
    pub truncated: bool,
    pub cancelled: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Turn {
    User { history_idx: usize, text: String },
    Agent(AgentTurn),
}

/// Messages the IDE sends on the user's behalf (tool results, retries, continuations).
pub(crate) fn is_internal_message(content: &str) -> bool {
    let c = content.trim_start();
    c.starts_with("[IDE action result")
        || c.starts_with("Your previous reply")
        || c.starts_with("Continue from exactly where you stopped")
}

fn result_bodies(content: &str) -> Vec<String> {
    let c = content.trim_start();
    if !c.starts_with("[IDE action result") {
        return Vec::new();
    }
    let body = c.split_once('\n').map_or("", |(_, b)| b);
    let body = body
        .rsplit_once("\n\nContinue the original task")
        .map_or(body, |(b, _)| b);
    body.split(RESULT_SEP)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

/// A shorter stand-in for a history message, used only when the chat no longer fits the model's
/// context: bulky file contents and tool output go, what was done stays.
pub(crate) fn compact_for_history(role: &str, content: &str) -> Option<String> {
    const SMALL: usize = 1500;
    if role == "user" {
        // For typed messages the content lacks the attached file and skill text that were sent.
        return Some(if is_internal_message(content) {
            crate::shorten_middle(content, SMALL / 2)
        } else {
            content.to_string()
        });
    }
    if content.len() <= SMALL {
        return None;
    }
    // Hidden reasoning is the first thing to go.
    let visible = crate::agent::strip_reasoning(content);
    let visible = visible.trim();
    if visible.is_empty() {
        return Some("(No answer: the previous reply ran out of room while reasoning.)".to_string());
    }
    let done: Vec<String> = crate::agent::parse_tool_calls(content)
        .unwrap_or_default()
        .iter()
        .filter_map(|call| match call {
            AgentToolCall::CreateFile { path, content } => {
                Some(format!("wrote {path} ({} lines)", content.lines().count()))
            }
            AgentToolCall::EditFile { path, .. } => Some(format!("edited {path}")),
            AgentToolCall::RunCommand { command } => Some(format!("ran `{}`", truncate_chars(command, 120))),
            _ => None,
        })
        .collect();
    Some(if done.is_empty() {
        crate::shorten_middle(visible, SMALL)
    } else {
        format!("(Earlier reply shortened to save space: I {}. read_file shows current contents.)", done.join(", "))
    })
}

/// Whether an IDE action result reports success.
pub(crate) fn result_ok(text: &str) -> bool {
    let t = text.trim_start();
    if [
        "Tool failed",
        "Tool denied",
        "Tool unavailable",
        "Tool not run",
        "Invalid workspace path",
    ]
    .iter()
    .any(|p| t.starts_with(p))
    {
        return false;
    }
    // The file was saved but does not parse.
    if (t.starts_with("Created file") || t.starts_with("Applied edit"))
        && t.lines().any(|l| l.starts_with("Syntax check failed"))
    {
        return false;
    }
    if let Some(rest) = t.strip_prefix("Command finished with exit code ") {
        let code: String = rest.chars().take_while(char::is_ascii_digit).collect();
        return code == "0";
    }
    true
}

const NOTICE_PREFIXES: [&str; 5] = [
    "[File not created",
    "[Workspace action not completed",
    "[The IDE skipped",
    "[Error:",
    "[The IDE already handled",
];

fn push_text_with_notices(items: &mut Vec<Item>, text: &str) {
    let mut prose = String::new();
    for line in text.lines() {
        let l = line.trim();
        if NOTICE_PREFIXES.iter().any(|p| l.starts_with(p)) {
            if !prose.trim().is_empty() {
                items.push(Item::Text(prose.trim().to_string()));
            }
            prose.clear();
            let ok = l.starts_with("[The IDE skipped") || l.starts_with("[The IDE already handled");
            let clean = l
                .trim_start_matches('[')
                .trim_end_matches(']')
                .replace("The IDE ", "WinInfer ");
            items.push(Item::Notice {
                text: clean,
                ok,
            });
        } else {
            prose.push_str(line);
            prose.push('\n');
        }
    }
    if !prose.trim().is_empty() {
        items.push(Item::Text(prose.trim().to_string()));
    }
}

fn attach_results(turn: &mut AgentTurn, results: Vec<String>) {
    for r in results {
        let ok = result_ok(&r);
        let slot = turn.items.iter_mut().find_map(|it| match it {
            Item::Tool { result, .. } | Item::Edit { result, .. } if result.is_none() => Some(result),
            _ => None,
        });
        match slot {
            Some(s) => *s = Some(ToolResult { ok, text: r }),
            None => turn.items.push(Item::Notice {
                text: r.lines().next().unwrap_or("").to_string(),
                ok,
            }),
        }
    }
}

/// Groups the flat chat history into user prompts and agent turns (one turn may span several
/// model replies joined by IDE tool results).
pub(crate) fn build_turns(history: &[ChatEntry]) -> Vec<Turn> {
    let mut turns: Vec<Turn> = Vec::new();
    for (hi, e) in history.iter().enumerate() {
        if e.role == "user" {
            if is_internal_message(&e.content) {
                let results = result_bodies(&e.content);
                if let Some(Turn::Agent(t)) = turns.last_mut() {
                    attach_results(t, results);
                }
            } else {
                turns.push(Turn::User {
                    history_idx: hi,
                    text: e.content.clone(),
                });
            }
            continue;
        }
        if !matches!(turns.last(), Some(Turn::Agent(_))) {
            turns.push(Turn::Agent(AgentTurn::default()));
        }
        let Some(Turn::Agent(t)) = turns.last_mut() else {
            continue;
        };
        if let Some(st) = &e.stats {
            t.tokens += st.completion_tokens;
            t.tok_s = st.decode_tok_s;
            t.read_tokens += st.prefill_tokens;
            t.reused_tokens += st.reused_tokens;
            if t.ttft_ms <= 0.0 {
                t.ttft_ms = st.ttft_ms;
            }
            t.truncated = st.truncated_by_context;
        }
        match e.finish_reason.as_deref() {
            Some("cancelled") => t.cancelled = true,
            Some("length") => t.truncated = true,
            Some(_) => t.truncated = t.truncated && e.stats.as_ref().is_some_and(|s| s.truncated_by_context),
            None => {}
        }
        for part in split_reply(&e.content) {
            match part {
                ReplyPart::Text(s) => push_text_with_notices(&mut t.items, &s),
                ReplyPart::Thought { text, done } => t.items.push(Item::Thought { text, done }),
                ReplyPart::Action(call) => t.items.push(Item::Tool { call, result: None }),
                ReplyPart::Edit { path, added, removed } => {
                    t.items.push(Item::Edit { path, added, removed, result: None })
                }
                ReplyPart::Partial { tool, path, bytes } => t.items.push(Item::Partial { tool, path, bytes }),
            }
        }
    }
    turns
}

fn speed_line(t: &AgentTurn) -> String {
    let mut line = format!("{:.1} tok/s \u{00b7} {} tokens", t.tok_s, t.tokens);
    if t.ttft_ms > 0.0 {
        line.push_str(&format!(" \u{00b7} first token {:.1} s", t.ttft_ms / 1000.0));
    }
    if t.read_tokens + t.reused_tokens > 0 {
        line.push_str(&format!(" \u{00b7} read {}, cached {}", t.read_tokens, t.reused_tokens));
    }
    line
}

fn is_tool_item(it: &Item) -> bool {
    matches!(it, Item::Tool { .. } | Item::Edit { .. } | Item::Partial { .. })
}

/// What the agent is doing right now, for the "Working…" bar.
pub(crate) fn working_label(app: &AppState) -> Option<String> {
    if app.permission.is_some() {
        return Some("Waiting for your approval".to_string());
    }
    if let Some((done, total, tok_s, _)) = app.prefill_progress {
        return Some(format!("Reading context {done}/{total} \u{00b7} {tok_s:.0} tok/s"));
    }
    if app.active_stream_rx.is_some() {
        if let (Some(t0), n) = (app.stream_first_tok_at, app.stream_tok_count) {
            let dt = t0.elapsed().as_secs_f64();
            if dt > 0.3 && n > 0 {
                return Some(format!("Working\u{2026} {:.1} tok/s", n as f64 / dt));
            }
        }
        return Some("Working\u{2026}".to_string());
    }
    if app.active_cmd_rx.is_some() && app.agent_command_capture.is_some() {
        return Some("Running command\u{2026}".to_string());
    }
    None
}

enum UiAction {
    OpenFile(String),
    Continue,
    StartEdit { turn_idx: usize, text: String },
    CancelEdit,
    SaveEdit { history_idx: usize, text: String },
    CopyText(String),
}

fn history_signature(history: &[ChatEntry]) -> u64 {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut h = DefaultHasher::new();
    let n = history.len();
    n.hash(&mut h);
    for (i, e) in history.iter().enumerate() {
        e.role.hash(&mut h);
        let bytes = e.content.as_bytes();
        bytes.len().hash(&mut h);
        if i + 2 >= n || bytes.len() <= 128 {
            bytes.hash(&mut h);
        } else {
            bytes[..64].hash(&mut h);
            bytes[bytes.len() - 64..].hash(&mut h);
        }
        e.finish_reason.hash(&mut h);
        if let Some(st) = &e.stats {
            st.completion_tokens.hash(&mut h);
            st.decode_tok_s.to_bits().hash(&mut h);
            st.truncated_by_context.hash(&mut h);
        } else {
            0u8.hash(&mut h);
        }
    }
    h.finish()
}

/// Draws the whole conversation (no scroll area; the caller owns scrolling).
pub(crate) fn render_conversation(app: &mut AppState, ui: &mut Ui) {
    let sig = history_signature(&app.chat_history);
    if app.turns_cache_sig != Some(sig) {
        app.turns_cache = build_turns(&app.chat_history);
        app.turns_cache_sig = Some(sig);
    }
    let busy = working_label(app).is_some();
    let streaming = app.active_stream_rx.is_some();
    let waiting_approval = app.permission.is_some();
    let accent = app.theme_preset.purple_color();
    let primary_accent = app.theme_preset.accent_color();
    let editing_turn = app.ui.editing_turn;
    let mut editing_text = if editing_turn.is_some() {
        app.ui.editing_text.clone()
    } else {
        String::new()
    };
    let mut action: Option<UiAction> = None;
    let n = app.turns_cache.len();
    for (ti, turn) in app.turns_cache.iter().enumerate() {
        let is_last = ti + 1 == n;
        match turn {
            Turn::User { history_idx, text } => {
                if editing_turn == Some(ti) {
                    user_message_editor(ui, *history_idx, &mut editing_text, primary_accent, &mut action);
                } else {
                    user_message(ui, ti, text, !busy, &mut action);
                }
            }
            Turn::Agent(t) => {
                let ctx = TurnCtx {
                    id: egui::Id::new(("chat_turn", ti)),
                    is_last,
                    active: is_last && busy,
                    streaming: is_last && streaming,
                    waiting_approval: is_last && waiting_approval,
                    accent,
                };
                agent_turn(ui, &ctx, t, &mut action);
            }
        }
        ui.add_space(10.0);
    }
    if editing_turn.is_some() {
        app.ui.editing_text = editing_text;
    }
    match action {
        Some(UiAction::OpenFile(rel)) => {
            let path = app.root.join(&rel);
            if path.is_file() {
                app.open_file(path);
                app.open_code_drawer();
            }
        }
        Some(UiAction::Continue) => app.continue_reply(),
        Some(UiAction::StartEdit { turn_idx, text }) => {
            app.ui.editing_turn = Some(turn_idx);
            app.ui.editing_text = text;
        }
        Some(UiAction::CancelEdit) => {
            app.ui.editing_turn = None;
            app.ui.editing_text.clear();
        }
        Some(UiAction::SaveEdit { history_idx, text }) => {
            let trimmed = text.trim().to_string();
            app.ui.editing_turn = None;
            app.ui.editing_text.clear();
            if !trimmed.is_empty() && history_idx < app.chat_history.len() {
                app.chat_history.truncate(history_idx);
                app.pending_hunks.clear();
                app.chat_input = trimmed;
                app.send_chat();
            }
        }
        Some(UiAction::CopyText(s)) => {
            ui.ctx().copy_text(s);
        }
        None => {}
    }
}

struct TurnCtx {
    id: egui::Id,
    is_last: bool,
    active: bool,
    streaming: bool,
    waiting_approval: bool,
    accent: Color32,
}

fn user_message(ui: &mut Ui, turn_idx: usize, text: &str, can_edit: bool, action: &mut Option<UiAction>) {
    let content_w = (ui.available_width() - 16.0).max(200.0);
    let pad_x = 15.0_f32;
    let pad_y = 9.0_f32;
    let max_text_w = (content_w * 0.74 - pad_x * 2.0).max(120.0);
    let galley = ui.painter().layout(
        text.to_string(),
        theme::ui_font(13.0),
        theme::TEXT_PRIMARY(),
        max_text_w,
    );
    let bubble_w = (galley.size().x + pad_x * 2.0).clamp(44.0, content_w * 0.78);
    let bubble_h = (galley.size().y + pad_y * 2.0).max(36.0);
    let left_pad = (content_w - bubble_w).max(0.0);

    let (fill, stroke) = if theme::is_light() {
        (Color32::from_rgb(0xEC, 0xF7, 0xF2), Color32::from_rgb(0xC6, 0xE6, 0xD8))
    } else {
        (theme::GLASS_FILL_SELECTED(), theme::PURPLE().gamma_multiply(0.32))
    };

    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 3.0;
        // Exact-sized right-aligned bubble (never stretches vertically in ScrollArea!)
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            ui.add_space(left_pad);
            let (rect, _resp) = ui.allocate_exact_size(egui::vec2(bubble_w, bubble_h), Sense::hover());
            let p = ui.painter();
            p.rect_filled(
                rect.translate(egui::vec2(0.0, 1.5)),
                CornerRadius::same(14),
                theme::shadow_soft().gamma_multiply(0.45),
            );
            p.rect_filled(rect, CornerRadius::same(14), fill);
            p.rect_stroke(
                rect,
                CornerRadius::same(14),
                Stroke::new(0.85_f32, stroke),
                egui::StrokeKind::Inside,
            );
            p.line_segment(
                [
                    egui::pos2(rect.left() + 12.0, rect.top() + 0.8),
                    egui::pos2(rect.right() - 12.0, rect.top() + 0.8),
                ],
                Stroke::new(0.75_f32, theme::specular_top()),
            );
            p.galley(egui::pos2(rect.left() + pad_x, rect.top() + pad_y), galley, theme::TEXT_PRIMARY());
        });

        // Compact right-aligned Copy & Edit action strip tucked directly under the bubble
        let actions_w = if can_edit { 84.0_f32 } else { 44.0_f32 };
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            ui.add_space((content_w - actions_w).max(0.0));
            let cp = ui.add(
                egui::Button::new(RichText::new("Copy").font(theme::ui_font(10.0)).color(theme::TEXT_MUTED()))
                    .fill(Color32::TRANSPARENT)
                    .stroke(Stroke::NONE)
                    .corner_radius(CornerRadius::same(6))
                    .min_size(egui::vec2(38.0, 18.0)),
            );
            if cp.hovered() {
                ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
            }
            if cp.on_hover_text("Copy message text").clicked() {
                *action = Some(UiAction::CopyText(text.to_string()));
            }
            if can_edit {
                let ed = ui.add(
                    egui::Button::new(RichText::new("Edit").font(theme::ui_font(10.0)).color(theme::TEXT_MUTED()))
                        .fill(Color32::TRANSPARENT)
                        .stroke(Stroke::NONE)
                        .corner_radius(CornerRadius::same(6))
                        .min_size(egui::vec2(34.0, 18.0)),
                );
                if ed.hovered() {
                    ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                }
                if ed.on_hover_text("Edit this message and resend from here").clicked() {
                    *action = Some(UiAction::StartEdit {
                        turn_idx,
                        text: text.to_string(),
                    });
                }
            }
        });
    });
}

fn user_message_editor(
    ui: &mut Ui,
    history_idx: usize,
    text: &mut String,
    accent: Color32,
    action: &mut Option<UiAction>,
) {
    let content_w = (ui.available_width() - 16.0).max(200.0);
    egui::Frame::new()
        .fill(theme::GLASS_FILL())
        .stroke(Stroke::new(1.1_f32, accent.gamma_multiply(0.75)))
        .corner_radius(CornerRadius::same(14))
        .inner_margin(Margin::symmetric(14, 10))
        .show(ui, |ui| {
            ui.set_width((content_w - 28.0).max(160.0));
            ui.spacing_mut().item_spacing.y = 8.0;
            ui.add(
                egui::TextEdit::multiline(text)
                    .frame(false)
                    .desired_rows(3)
                    .font(theme::ui_font(12.5))
                    .desired_width(f32::INFINITY)
                    .text_color(theme::TEXT_PRIMARY()),
            );
            let inner_w = ui.available_width();
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                ui.add_space((inner_w - 172.0).max(0.0));
                let cancel_btn = ui.add(
                    egui::Button::new(RichText::new("Cancel").font(theme::ui_font(11.0)).color(theme::TEXT_BODY()))
                        .fill(theme::GLASS_FILL_STRONG())
                        .stroke(Stroke::new(0.7_f32, theme::GLASS_BORDER_BRIGHT()))
                        .corner_radius(CornerRadius::same(8))
                        .min_size(egui::vec2(68.0, 28.0)),
                );
                if cancel_btn.hovered() {
                    ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                }
                if cancel_btn.clicked() {
                    *action = Some(UiAction::CancelEdit);
                }
                let save_btn = ui.add(
                    egui::Button::new(RichText::new("Save & Send").font(theme::ui_font(11.0)).strong().color(theme::ACCENT_PILL_TEXT()))
                        .fill(accent)
                        .stroke(Stroke::NONE)
                        .corner_radius(CornerRadius::same(8))
                        .min_size(egui::vec2(96.0, 28.0)),
                );
                if save_btn.hovered() {
                    ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                }
                if save_btn.clicked() {
                    *action = Some(UiAction::SaveEdit {
                        history_idx,
                        text: text.clone(),
                    });
                }
            });
        });
}

fn agent_turn(ui: &mut Ui, ctx: &TurnCtx, t: &AgentTurn, action: &mut Option<UiAction>) {
    ui.spacing_mut().item_spacing.y = 6.0;
    if t.items.is_empty() {
        if ctx.active {
            ui.horizontal(|ui| {
                ui.add(egui::Spinner::new().size(12.0).color(theme::TEXT_MUTED()));
                ui.label(RichText::new("Thinking\u{2026}").font(theme::ui_font(12.0)).color(theme::TEXT_MUTED()));
            });
        }
        return;
    }
    let len = t.items.len();
    let mut i = 0usize;
    while i < len {
        let last_item = i + 1 == len;
        match &t.items[i] {
            Item::Text(s) => {
                markdown(ui, ctx.id.with(("md", i)), s);
                i += 1;
            }
            Item::Thought { text, done } => {
                let live = !*done && ctx.streaming && last_item;
                thought_row(ui, ctx.id.with(("thought", i)), text, live);
                i += 1;
            }
            Item::Notice { text, ok } => {
                ui.horizontal_wrapped(|ui| {
                    draw_icon(
                        ui,
                        if *ok { Icon::Check } else { Icon::AlertTriangle },
                        12.0,
                        if *ok { theme::SUCCESS() } else { theme::REMOVED() },
                    );
                    ui.label(RichText::new(text).font(theme::ui_font(11.5)).color(if *ok {
                        theme::TEXT_MUTED()
                    } else {
                        theme::REMOVED()
                    }));
                });
                i += 1;
            }
            _ => {
                let start = i;
                while i < len && is_tool_item(&t.items[i]) {
                    i += 1;
                }
                tool_group(ui, ctx, start, &t.items[start..i], i == len, action);
            }
        }
    }
    if !ctx.active {
        ui.horizontal(|ui| {
            if t.cancelled {
                ui.label(RichText::new("Cancelled").font(theme::ui_font(10.5)).color(theme::TEXT_DIM()));
            }
            if t.tokens > 0 {
                ui.label(
                    RichText::new(speed_line(t))
                        .font(theme::code_font(9.5))
                        .color(theme::TEXT_DIM()),
                );
            }
            if ctx.is_last && t.truncated && !t.cancelled {
                let r = ui.add(
                    egui::Button::new(RichText::new("Continue").font(theme::ui_font(10.5)))
                        .fill(theme::GLASS_FILL_STRONG())
                        .corner_radius(CornerRadius::same(5)),
                );
                if r.on_hover_text("Continue generating from where the reply stopped").clicked() {
                    *action = Some(UiAction::Continue);
                }
            }
        });
    }
}

/// Clickable "> label" row that toggles `id` open/closed. Returns whether it is open.
/// Painted as a single click target so text selection on labels cannot swallow the click.
fn toggle_row(ui: &mut Ui, id: egui::Id, default_open: bool, label: &str, spinner: bool) -> bool {
    let stored: Option<bool> = ui.ctx().data(|d| d.get_temp(id));
    let mut open = stored.unwrap_or(default_open);
    let font = theme::ui_font(11.5);
    let galley = ui.painter().layout_no_wrap(label.to_string(), font, theme::TEXT_MUTED());
    let w = 17.0 + if spinner { 17.0 } else { 0.0 } + galley.size().x + 4.0;
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(w.min(ui.available_width()), 20.0), Sense::click());
    let hovered = resp.hovered();
    if hovered {
        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
    }
    if resp.clicked() {
        open = !open;
        ui.ctx().data_mut(|d| d.insert_temp(id, open));
    }
    let color = if hovered { theme::TEXT_PRIMARY() } else { theme::TEXT_MUTED() };
    let mut x = rect.left();
    let icon_rect = egui::Rect::from_center_size(egui::pos2(x + 6.0, rect.center().y), egui::vec2(11.0, 11.0));
    crate::icons::paint_icon(
        ui.painter(),
        icon_rect,
        if open { Icon::ChevronDown } else { Icon::ChevronRight },
        color,
    );
    x += 17.0;
    if spinner {
        let sr = egui::Rect::from_center_size(egui::pos2(x + 6.0, rect.center().y), egui::vec2(11.0, 11.0));
        egui::Spinner::new().size(11.0).color(theme::TEXT_MUTED()).paint_at(ui, sr);
        x += 17.0;
    }
    ui.painter().galley(
        egui::pos2(x, rect.center().y - galley.size().y * 0.5),
        galley,
        color,
    );
    open
}
fn thought_row(ui: &mut Ui, id: egui::Id, text: &str, live: bool) {
    let label = if live { "Thinking\u{2026}" } else { "Thought complete" };
    if toggle_row(ui, id, false, label, live) && !text.is_empty() {
        egui::Frame::new()
            .inner_margin(Margin { left: 17, right: 0, top: 0, bottom: 2 })
            .show(ui, |ui| {
                ui.label(
                    RichText::new(truncate_chars(text, 6000))
                        .font(theme::ui_font(11.0))
                        .italics()
                        .color(theme::TEXT_DIM()),
                );
            });
    }
}

fn tool_group(
    ui: &mut Ui,
    ctx: &TurnCtx,
    start: usize,
    items: &[Item],
    ends_turn: bool,
    action: &mut Option<UiAction>,
) {
    let running = ctx.active
        && items.iter().any(|it| match it {
            Item::Tool { result, .. } => result.is_none(),
            Item::Partial { .. } => true,
            _ => false,
        });
    let n = items.len();
    let label = if running {
        format!("Running {n} tool{}", if n == 1 { "" } else { "s" })
    } else {
        format!("{n} tool call{}", if n == 1 { "" } else { "s" })
    };
    // The latest group stays open (like Kiro); earlier groups collapse.
    let default_open = ctx.is_last && ends_turn;
    if toggle_row(ui, ctx.id.with(("group", start)), default_open, &label, running) {
        for (k, it) in items.iter().enumerate() {
            let is_final = ends_turn && k + 1 == n;
            tool_card(ui, ctx, ctx.id.with(("card", start + k)), it, is_final, action);
        }
    }
}

fn tool_title(call: &AgentToolCall) -> (&'static str, Icon, Vec<String>) {
    match call {
        AgentToolCall::CreateFile { path, .. } => ("Write File", Icon::FileCode, vec![path.clone()]),
        AgentToolCall::ReadFile { path, .. } => ("Read File", Icon::FileText, vec![path.clone()]),
        AgentToolCall::EditFile { path, .. } => ("Edit File", Icon::FileCode, vec![path.clone()]),
        AgentToolCall::CreateDir { path } => ("Create Folder", Icon::FolderPlus, vec![path.clone()]),
        AgentToolCall::RenameFile { from, to } => ("Rename", Icon::Files, vec![from.clone(), to.clone()]),
        AgentToolCall::DeleteFile { path } => ("Delete", Icon::Trash, vec![path.clone()]),
        AgentToolCall::SearchWorkspace { query, .. } => ("Search", Icon::Search, vec![truncate_chars(query, 40)]),
        AgentToolCall::GitStatus => ("Git Status", Icon::GitBranch, Vec::new()),
        AgentToolCall::GitDiff { path } => ("Git Diff", Icon::GitBranch, path.iter().cloned().collect()),
        AgentToolCall::RunCommand { .. } => ("Run Command", Icon::Play, Vec::new()),
        AgentToolCall::GitStage { path } => ("Git Stage", Icon::GitCommit, vec![path.clone()]),
        AgentToolCall::GitCommit { .. } => ("Git Commit", Icon::GitCommit, Vec::new()),
    }
}

fn file_chip(ui: &mut Ui, text: &str, clickable: bool) -> bool {
    let galley = ui
        .painter()
        .layout_no_wrap(text.to_string(), theme::code_font(10.5), theme::TEXT_BODY());
    let size = egui::vec2(galley.size().x + 12.0, galley.size().y + 4.0);
    let sense = if clickable { Sense::click() } else { Sense::hover() };
    let (rect, resp) = ui.allocate_exact_size(size, sense);
    let hovered = clickable && resp.hovered();
    ui.painter().rect_filled(
        rect,
        CornerRadius::same(4),
        if hovered { theme::GLASS_FILL_ACTIVE() } else { theme::KEY_BADGE_BG() },
    );
    ui.painter().galley(
        egui::pos2(rect.left() + 6.0, rect.center().y - galley.size().y * 0.5),
        galley,
        theme::TEXT_BODY(),
    );
    if !clickable {
        return false;
    }
    if hovered {
        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
    }
    resp.on_hover_text("Open in editor").clicked()
}
fn code_box(ui: &mut Ui, id: egui::Id, text: &str, color: Color32, max_h: f32) {
    egui::Frame::new()
        .fill(theme::DARK_CODE_BOX())
        .stroke(Stroke::new(0.8_f32, theme::GLASS_BORDER()))
        .corner_radius(CornerRadius::same(9))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let copy_id = id.with("copied_until");
                    let copied = ui
                        .ctx()
                        .data(|d| d.get_temp::<f64>(copy_id))
                        .is_some_and(|until| ui.input(|i| i.time) < until);
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(if copied { "Copied" } else { "Copy" })
                                    .font(theme::ui_font(9.5))
                                    .color(if copied { theme::SUCCESS() } else { theme::TEXT_DIM() }),
                            )
                            .fill(Color32::TRANSPARENT)
                            .stroke(Stroke::NONE)
                            .min_size(egui::vec2(0.0, 16.0)),
                        )
                        .clicked()
                    {
                        ui.ctx().copy_text(text.to_string());
                        let now = ui.input(|i| i.time);
                        ui.ctx().data_mut(|d| d.insert_temp(copy_id, now + 1.4));
                    }
                });
            });
            ScrollArea::vertical()
                .id_salt(id)
                .max_height(max_h)
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    ui.add(
                        egui::Label::new(RichText::new(text).font(theme::code_font(11.0)).color(color))
                            .wrap(),
                    );
                });
        });
}

fn tail_lines(text: &str, max: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() <= max {
        return text.trim_end().to_string();
    }
    format!("\u{2026} ({} earlier lines)\n{}", lines.len() - max, lines[lines.len() - max..].join("\n"))
}

fn head_lines(text: &str, max: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() <= max {
        return text.trim_end().to_string();
    }
    format!("{}\n\u{2026} ({} more lines)", lines[..max].join("\n"), lines.len() - max)
}

fn tool_card(
    ui: &mut Ui,
    ctx: &TurnCtx,
    id: egui::Id,
    item: &Item,
    is_final: bool,
    action: &mut Option<UiAction>,
) {
    egui::Frame::new()
        .fill(theme::GLASS_FILL())
        .stroke(Stroke::new(1.0_f32, theme::GLASS_BORDER()))
        .corner_radius(CornerRadius::same(7))
        .inner_margin(Margin::symmetric(10, 7))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.spacing_mut().item_spacing.y = 5.0;
            match item {
                Item::Tool { call, result } => {
                    let (title, icon, chips) = tool_title(call);
                    let failed = result.as_ref().is_some_and(|r| !r.ok);
                    let pending = result.is_none();
                    let running = pending && ctx.active;
                    let file_like = matches!(
                        call,
                        AgentToolCall::CreateFile { .. }
                            | AgentToolCall::EditFile { .. }
                            | AgentToolCall::ReadFile { .. }
                            | AgentToolCall::RenameFile { .. }
                    );
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        draw_icon(ui, icon, 13.0, if failed { theme::REMOVED() } else { ctx.accent });
                        ui.label(RichText::new(title).font(theme::ui_font(12.0)).strong().color(theme::TEXT_PRIMARY()));
                        let last = chips.len().saturating_sub(1);
                        for (ci, c) in chips.iter().enumerate() {
                            // For a rename only the destination exists afterwards.
                            let clickable = file_like && !failed && !pending && ci == last;
                            if file_chip(ui, c, clickable) {
                                *action = Some(UiAction::OpenFile(c.clone()));
                            }
                        }
                        if let AgentToolCall::CreateFile { content, .. } = call {
                            ui.label(
                                RichText::new(format!("+{}", content.lines().count()))
                                    .font(theme::code_font(10.5))
                                    .color(theme::SUCCESS()),
                            );
                        }
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if running {
                                ui.add(egui::Spinner::new().size(12.0).color(theme::WARNING()));
                            } else if failed {
                                draw_icon(ui, Icon::Close, 12.0, theme::REMOVED());
                            } else if !pending {
                                draw_icon(ui, Icon::Check, 12.0, theme::SUCCESS());
                            }
                        });
                    });
                    if running && ctx.waiting_approval && is_final {
                        ui.label(
                            RichText::new("Waiting for your approval")
                                .font(theme::ui_font(11.0))
                                .color(theme::WARNING()),
                        );
                    }
                    match call {
                        AgentToolCall::RunCommand { command } => {
                            code_box(ui, id.with("cmd"), command, theme::TEXT_PRIMARY(), 80.0);
                            if let Some(r) = result {
                                let out = r
                                    .text
                                    .split_once("Output:\n")
                                    .map_or(r.text.as_str(), |(_, o)| o);
                                let out = if out.trim().is_empty() { "(no output)" } else { out };
                                code_box(
                                    ui,
                                    id.with("out"),
                                    &tail_lines(out, 60),
                                    if r.ok { theme::TEXT_MUTED() } else { theme::REMOVED() },
                                    150.0,
                                );
                            }
                        }
                        AgentToolCall::GitCommit { message } => {
                            code_box(ui, id.with("msg"), message, theme::TEXT_PRIMARY(), 60.0);
                        }
                        AgentToolCall::CreateFile { content, .. } => {
                            if let Some(r) = result.as_ref().filter(|r| !r.ok) {
                                error_line(ui, &r.text);
                            }
                            if let Some(note) = result
                                .as_ref()
                                .and_then(|r| r.text.lines().find(|l| l.starts_with("The previous version is saved in ")))
                            {
                                ui.label(RichText::new(note).font(theme::ui_font(10.5)).color(theme::TEXT_DIM()));
                            }
                            if toggle_row(ui, id.with("details"), false, "Details", false) {
                                code_box(ui, id.with("body"), &head_lines(content, 120), theme::TEXT_BODY(), 220.0);
                            }
                        }
                        _ => {
                            if let Some(r) = result {
                                if !r.ok {
                                    error_line(ui, &r.text);
                                } else if r.text.lines().count() > 1
                                    && toggle_row(ui, id.with("details"), false, "Details", false)
                                {
                                    code_box(ui, id.with("res"), &head_lines(&r.text, 80), theme::TEXT_MUTED(), 200.0);
                                }
                            }
                        }
                    }
                }
                Item::Edit { path, added, removed, result } => {
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        let failed = result.as_ref().is_some_and(|r| !r.ok);
                        draw_icon(ui, Icon::FileCode, 13.0, if failed { theme::REMOVED() } else { ctx.accent });
                        ui.label(RichText::new("Edit File").font(theme::ui_font(12.0)).strong().color(theme::TEXT_PRIMARY()));
                        if file_chip(ui, path, !ctx.streaming) {
                            *action = Some(UiAction::OpenFile(path.clone()));
                        }
                        ui.label(RichText::new(format!("+{added}")).font(theme::code_font(10.5)).color(theme::SUCCESS()));
                        ui.label(RichText::new(format!("-{removed}")).font(theme::code_font(10.5)).color(theme::REMOVED()));
                    });
                    if let Some(r) = result.as_ref().filter(|r| !r.ok) {
                        error_line(ui, &r.text);
                    }
                }
                Item::Partial { tool, path, bytes } => {
                    let live = ctx.streaming && is_final;
                    let title = match tool.as_str() {
                        "write_file" | "create_file" | "write_to_file" | "save_file" => "Write File",
                        "edit" => "Edit File",
                        "run_command" => "Run Command",
                        "read_file" => "Read File",
                        "create_dir" | "mkdir" => "Create Folder",
                        "rename_file" | "move_file" | "rename" => "Rename",
                        "delete_file" | "remove_file" => "Delete",
                        "search_workspace" => "Search",
                        _ if path.is_some() => "Write File",
                        _ => "Action",
                    };
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        draw_icon(ui, Icon::FileCode, 13.0, ctx.accent);
                        ui.label(RichText::new(title).font(theme::ui_font(12.0)).strong().color(theme::TEXT_PRIMARY()));
                        if let Some(p) = path {
                            file_chip(ui, p, false);
                        }
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if live {
                                ui.add(egui::Spinner::new().size(12.0).color(theme::WARNING()));
                                ui.label(
                                    RichText::new(format_size(*bytes))
                                        .font(theme::code_font(10.0))
                                        .color(theme::TEXT_DIM()),
                                );
                            } else {
                                ui.label(RichText::new("incomplete").font(theme::ui_font(10.5)).color(theme::TEXT_DIM()));
                            }
                        });
                    });
                }
                _ => {}
            }
        });
}

fn error_line(ui: &mut Ui, text: &str) {
    ui.add(
        egui::Label::new(
            RichText::new(truncate_chars(text.trim(), 600))
                .font(theme::ui_font(11.0))
                .color(theme::REMOVED()),
        )
        .wrap(),
    );
}

fn format_size(bytes: usize) -> String {
    if bytes >= 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

/// Minimal markdown: paragraphs, `#` headings, bullets, fenced code, `inline code`, **bold**.
fn markdown(ui: &mut Ui, id: egui::Id, text: &str) {
    let mut code: Option<String> = None;
    let mut block = 0usize;
    for line in text.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") {
            match code.take() {
                Some(c) => {
                    code_box(ui, id.with(block), c.trim_end(), theme::TEXT_BODY(), 260.0);
                    block += 1;
                }
                None => code = Some(String::new()),
            }
            continue;
        }
        if let Some(c) = code.as_mut() {
            c.push_str(line);
            c.push('\n');
            continue;
        }
        if trimmed.is_empty() {
            ui.add_space(2.0);
            continue;
        }
        let (body, size, strong, prefix) = if let Some(h) = trimmed.strip_prefix("### ") {
            (h, 12.5, true, "")
        } else if let Some(h) = trimmed.strip_prefix("## ") {
            (h, 13.5, true, "")
        } else if let Some(h) = trimmed.strip_prefix("# ") {
            (h, 14.5, true, "")
        } else if let Some(b) = trimmed.strip_prefix("- ").or_else(|| trimmed.strip_prefix("* ")) {
            (b, 12.5, false, "\u{2022}  ")
        } else {
            (line, 12.5, false, "")
        };
        let mut job = LayoutJob::default();
        job.wrap.max_width = ui.available_width();
        let plain = TextFormat {
            font_id: theme::ui_font(size),
            color: if strong { theme::TEXT_PRIMARY() } else { theme::TEXT_BODY() },
            ..Default::default()
        };
        if !prefix.is_empty() {
            job.append(prefix, 6.0, plain.clone());
        }
        append_inline(&mut job, body, &plain, strong);
        ui.label(job);
    }
    if let Some(c) = code {
        code_box(ui, id.with(block), c.trim_end(), theme::TEXT_BODY(), 260.0);
    }
}

fn append_inline(job: &mut LayoutJob, text: &str, plain: &TextFormat, strong: bool) {
    let code_fmt = TextFormat {
        font_id: theme::code_font(plain.font_id.size - 1.0),
        color: theme::SYN_STRING(),
        background: theme::KEY_BADGE_BG(),
        ..Default::default()
    };
    let bold_fmt = TextFormat {
        color: theme::TEXT_PRIMARY(),
        ..plain.clone()
    };
    let base = if strong { bold_fmt.clone() } else { plain.clone() };
    let mut rest = text;
    while !rest.is_empty() {
        let tick = rest.find('`');
        let star = rest.find("**");
        match (tick, star) {
            (Some(t), s) if s.is_none_or(|s| t < s) => {
                if let Some(end) = rest[t + 1..].find('`') {
                    job.append(&rest[..t], 0.0, base.clone());
                    job.append(&rest[t + 1..t + 1 + end], 0.0, code_fmt.clone());
                    rest = &rest[t + 2 + end..];
                } else {
                    job.append(rest, 0.0, base.clone());
                    break;
                }
            }
            (_, Some(s)) => {
                if let Some(end) = rest[s + 2..].find("**") {
                    job.append(&rest[..s], 0.0, base.clone());
                    job.append(&rest[s + 2..s + 2 + end], 0.0, bold_fmt.clone());
                    rest = &rest[s + 4 + end..];
                } else {
                    job.append(rest, 0.0, base.clone());
                    break;
                }
            }
            _ => {
                job.append(rest, 0.0, base.clone());
                break;
            }
        }
    }
}

/// Kiro's bar above the composer: "Working…" while the agent runs, "View changes (N)" for the
/// files this task touched, and "Cancel". Returns the height used (0 when hidden).
pub(crate) fn render_working_bar(app: &mut AppState, ui: &mut Ui) -> f32 {
    let label = working_label(app);
    let files = app.agent_changed_files.clone();
    if label.is_none() && files.is_empty() {
        return 0.0;
    }
    let mut open: Option<String> = None;
    let mut cancel = false;
    let resp = egui::Frame::new()
        .fill(theme::GLASS_FILL_STRONG())
        .stroke(Stroke::new(1.0_f32, theme::GLASS_BORDER()))
        .corner_radius(CornerRadius::same(7))
        .inner_margin(Margin::symmetric(10, 5))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                match &label {
                    Some(l) => {
                        ui.add(egui::Spinner::new().size(12.0).color(theme::TEXT_MUTED()));
                        ui.label(RichText::new(l).font(theme::ui_font(11.5)).color(theme::TEXT_PRIMARY()));
                    }
                    None => {
                        draw_icon(ui, Icon::Check, 12.0, theme::SUCCESS());
                        ui.label(
                            RichText::new(format!(
                                "{} file{} changed",
                                files.len(),
                                if files.len() == 1 { "" } else { "s" }
                            ))
                            .font(theme::ui_font(11.5))
                            .color(theme::TEXT_MUTED()),
                        );
                    }
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if label.is_some() {
                        let c = ui.add(
                            egui::Button::new(RichText::new("Cancel").font(theme::ui_font(11.0)).color(theme::REMOVED()))
                                .fill(Color32::TRANSPARENT)
                                .stroke(Stroke::NONE),
                        );
                        if c.on_hover_text("Stop the agent").clicked() {
                            cancel = true;
                        }
                    }
                    if !files.is_empty() {
                        ui.menu_button(
                            RichText::new(format!("View changes ({})", files.len()))
                                .font(theme::ui_font(11.0))
                                .color(theme::TEXT_PRIMARY()),
                            |ui| {
                                for f in &files {
                                    if ui.button(RichText::new(f).font(theme::code_font(11.0))).clicked() {
                                        open = Some(f.clone());
                                        ui.close_menu();
                                    }
                                }
                            },
                        );
                    }
                });
            });
        })
        .response;
    if cancel {
        app.cancel_agent();
    }
    if let Some(rel) = open {
        let path = app.root.join(&rel);
        if path.is_file() {
            app.open_file(path);
            app.open_code_drawer();
        }
    }
    resp.rect.height() + ui.spacing().item_spacing.y
}

#[allow(dead_code)]
pub(crate) fn render_session_header(app: &mut AppState, ui: &mut Ui) {
    let busy = working_label(app).is_some();
    let title = app
        .agent_task
        .lines()
        .next()
        .filter(|l| !l.trim().is_empty() && !app.chat_history.is_empty())
        .map_or_else(|| "New session".to_string(), |l| truncate_chars(l.trim(), 30));
    let (cpu, ram, gpu) = {
        let s = app.sys_stats.lock().unwrap();
        (s.cpu_pct, s.ram_pct, s.gpu_pct)
    };
    let mut new_chat = false;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        egui::Frame::new()
            .fill(theme::GLASS_FILL_STRONG())
            .stroke(Stroke::new(1.0_f32, theme::GLASS_BORDER()))
            .corner_radius(CornerRadius::same(6))
            .inner_margin(Margin::symmetric(8, 3))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    let dot = if busy {
                        theme::WARNING()
                    } else if app.chat_history.is_empty() {
                        theme::TEXT_DIM()
                    } else {
                        theme::SUCCESS()
                    };
                    let (r, _) = ui.allocate_exact_size(egui::vec2(8.0, 8.0), Sense::hover());
                    ui.painter().circle_filled(r.center(), 3.5, dot);
                    ui.label(RichText::new(title).font(theme::ui_font(11.5)).color(theme::TEXT_PRIMARY()));
                    if !busy && !app.chat_history.is_empty() {
                        let x = crate::icons::icon_button(
                            ui,
                            Icon::Close,
                            16.0,
                            9.0,
                            Color32::TRANSPARENT,
                            theme::GLASS_FILL_HOVER(),
                            Stroke::NONE,
                            theme::TEXT_MUTED(),
                            4.0,
                        );
                        if x.on_hover_text("Close session and start a new chat").clicked() {
                            new_chat = true;
                        }
                    }
                });
            });
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            app.backend_badge_rect = Some(crate::models_ui::render_backend_badge(
                &mut app.hub,
                ui,
                app.theme_preset,
            ));
            let stats = format!("CPU {cpu:.0}% \u{00b7} RAM {ram:.0}% \u{00b7} GPU {gpu:.0}%");
            let w = ui.painter().layout_no_wrap(stats.clone(), theme::code_font(9.5), theme::TEXT_DIM()).size().x;
            if ui.available_width() >= w + 8.0 {
                ui.label(RichText::new(stats).font(theme::code_font(9.5)).color(theme::TEXT_DIM()));
            }
        });
    });
    if new_chat {
        crate::antigravity_ui::start_new_chat_pub(app);
    }
    ui.add_space(6.0);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(role: &str, content: &str) -> ChatEntry {
        ChatEntry { finish_reason: Some("stop".to_string()), ..ChatEntry::new(role, content) }
    }

    #[test]
    fn compact_history_drops_bulk_but_keeps_what_happened() {
        let big = "x = 1\n".repeat(600);
        let reply = format!("<write_file path=\"big.py\">\n{big}</write_file>");
        let short = compact_for_history("assistant", &reply).unwrap();
        assert!(short.contains("big.py") && short.contains("600 lines") && short.len() < 300, "{short}");
        assert_eq!(compact_for_history("assistant", "Done."), None);

        let result = format!("[IDE action result \u{2014} info]\nFile: a.py\n{big}\n\nContinue the original task from this.");
        let short = compact_for_history("user", &result).unwrap();
        assert!(short.starts_with("[IDE action result") && short.contains("File: a.py") && short.len() < 1000);
        // A typed message is kept word for word; only the attached context goes away.
        assert_eq!(compact_for_history("user", "fix it").as_deref(), Some("fix it"));
    }

    #[test]
    fn tool_results_fold_into_cards_instead_of_user_messages() {
        let history = vec![
            entry("user", "make a todo app"),
            entry(
                "assistant",
                "I'll create it.\n<write_file path=\"index.html\">\n<html></html>\n</write_file>\n<tool_call>{\"name\":\"run_command\",\"arguments\":{\"command\":\"npm test\"}}</tool_call>",
            ),
            entry(
                "user",
                &format!(
                    "[IDE action results \u{2014} this is information, not a new request]\nCreated file immediately: index.html (14 bytes){RESULT_SEP}Command finished with exit code 1.\nOutput:\nboom\n\nContinue the original task from this."
                ),
            ),
            entry("assistant", "Done: **index.html** written."),
        ];
        let turns = build_turns(&history);
        assert_eq!(turns.len(), 2, "IDE result must not become a user turn");
        let Turn::Agent(t) = &turns[1] else { panic!("expected agent turn") };
        assert!(matches!(&t.items[0], Item::Text(s) if s == "I'll create it."));
        assert!(matches!(&t.items[1], Item::Tool { result: Some(r), .. } if r.ok));
        assert!(matches!(&t.items[2], Item::Tool { result: Some(r), .. } if !r.ok && r.text.contains("boom")));
        assert!(matches!(&t.items[3], Item::Text(s) if s.contains("index.html")));
    }

    #[test]
    fn notices_and_retries_are_not_user_messages() {
        let history = vec![
            entry("user", "make hello.py"),
            entry("assistant", "Plan only.\n\n[Workspace action not completed: no file was created.]"),
            entry("user", "Your previous reply did not perform a workspace action (x)."),
            entry("assistant", "<write_file path=\"hello.py\">\nprint(1)"),
        ];
        let turns = build_turns(&history);
        assert_eq!(turns.len(), 2);
        let Turn::Agent(t) = &turns[1] else { panic!() };
        assert!(t.items.iter().any(|i| matches!(i, Item::Notice { ok: false, .. })));
        assert!(matches!(t.items.last(), Some(Item::Partial { path: Some(p), .. }) if p == "hello.py"));
    }

    #[test]
    fn exit_codes_decide_success() {
        assert!(result_ok("Command finished with exit code 0.\nOutput:\n"));
        assert!(!result_ok("Command finished with exit code 101.\nOutput:\n"));
        assert!(!result_ok("Tool failed: nope"));
        assert!(result_ok("Created folder: src"));
    }
}
