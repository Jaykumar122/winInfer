//! WinInfer Antigravity App UI.
//!
//! Replaces all VS Code / traditional IDE chrome with a calm, spacious, conversation-first
//! desktop app shell featuring:
//! - Minimal 46px frameless header with centered studio switcher (`Chat`, `Image`, `Video`, `3D`, `Models`)
//! - Left sidebar with live **Hugging Face model finder** and saved **Chats** switcher
//! - Spacious centered main canvas with prominent **Model Load** stage and multi-modal studios
//! - Optional right contextual drawer (`Code`, `Changes`, `Files`, `Console`) closed by default

use crate::agent::{apply_permission_decision, hunk_totals, PermissionDecision, StepState};
use crate::icons::{draw_icon, icon_button, paint_icon, paint_wininfer_logo, Icon};
use crate::models_ui::{self, HfModality};
use crate::{
    chat_view, file_icon, plural_files, skills, theme, truncate_chars, win32_snap, AgentMode,
    AppState, ChatEntry,
};
use eframe::egui::{
    self, text::LayoutJob, Align, Color32, CornerRadius, CursorIcon, Key, Layout, Margin, Pos2,
    Rect, RichText, ScrollArea, Sense, Stroke, TextEdit, TextFormat, Ui, ViewportCommand,
};
use std::path::PathBuf;
use std::process::Command;
use syntax::highlight_document;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppMode {
    Chat,
    Image,
    Video,
    Model3d,
    Models,
    Skills,
    Settings,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SidebarTab {
    HuggingFace,
    Chats,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrawerTab {
    Code,
    Changes,
    Files,
    Console,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettingsTab {
    General,
    Appearance,
    Voice,
    Agent,
    Studios,
    Shortcuts,
    Notifications,
    ModelUsage,
}

#[derive(Debug, Clone)]
pub struct SavedChat {
    pub title: String,
    pub messages: Vec<ChatEntry>,
    pub changed_files: Vec<String>,
}

pub struct UiState {
    pub mode: AppMode,
    pub sidebar_open: bool,
    pub sidebar_w: f32,
    pub sidebar_tab: SidebarTab,
    pub hf_modality: HfModality,
    pub viewing_hf_repo: bool,

    pub drawer_open: bool,
    pub drawer_w: f32,
    pub drawer_tab: DrawerTab,
    pub file_filter: String,

    pub saved_chats: Vec<SavedChat>,
    pub show_quick_open: bool,
    pub quick_open_query: String,
    pub show_themes_popover: bool,
    pub show_skills_popover: bool,
    pub snap_hook_installed: bool,

    // Inline user-message editing in Chat
    pub editing_turn: Option<usize>,
    pub editing_text: String,

    // Image studio state
    pub img_prompt: String,
    pub img_neg_prompt: String,
    pub img_aspect: usize,
    pub img_style: usize,
    pub img_steps: u32,
    pub img_cfg: f32,
    pub img_seed: String,
    pub img_batch: u32,
    pub img_endpoint: String,
    pub img_notice: String,

    // Video studio state
    pub vid_prompt: String,
    pub vid_aspect: usize,
    pub vid_duration: u32,
    pub vid_fps: u32,
    pub vid_motion: usize,
    pub vid_strength: f32,
    pub vid_seed: String,
    pub vid_endpoint: String,
    pub vid_notice: String,

    // 3D studio state
    pub d3_prompt: String,
    pub d3_input_mode: usize, // 0 = Text->3D, 1 = Image->3D
    pub d3_style: usize,
    pub d3_poly: usize,
    pub d3_format: usize,
    pub d3_seed: String,
    pub d3_endpoint: String,
    pub d3_notice: String,

    // Inline code drawer prefs
    pub copied_until: Option<f64>,
    pub cmd_input: String,
    pub sys_mon_open: bool,
    pub models_browse_tab: bool,

    // Settings view state
    pub prev_mode: AppMode,
    pub settings_tab: SettingsTab,
    pub settings_search: String,
    pub settings_reset_confirm: bool,
    pub settings_toast: Option<(String, f64)>,

    // Voice preferences
    pub voice_enabled: bool,
    pub voice_auto_send: bool,
    pub voice_language: usize,
    pub voice_tts: bool,
    pub voice_rate: f32,
    pub voice_endpoint: String,
    pub voice_notice: String,

    // Notification preferences
    pub notify_enabled: bool,
    pub notify_reply: bool,
    pub notify_approval: bool,
    pub notify_errors: bool,
    pub notify_sound: bool,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            mode: AppMode::Chat,
            sidebar_open: true,
            sidebar_w: theme::LEFT_SIDEBAR_W,
            sidebar_tab: SidebarTab::HuggingFace,
            hf_modality: HfModality::All,
            viewing_hf_repo: false,

            drawer_open: false,
            drawer_w: theme::RIGHT_DRAWER_W,
            drawer_tab: DrawerTab::Code,
            file_filter: String::new(),

            saved_chats: Vec::new(),
            show_quick_open: false,
            quick_open_query: String::new(),
            show_themes_popover: false,
            show_skills_popover: false,
            snap_hook_installed: false,

            editing_turn: None,
            editing_text: String::new(),

            img_prompt: String::new(),
            img_neg_prompt: String::new(),
            img_aspect: 0,
            img_style: 0,
            img_steps: 24,
            img_cfg: 5.5,
            img_seed: "random".to_string(),
            img_batch: 1,
            img_endpoint: "http://127.0.0.1:8188".to_string(),
            img_notice: String::new(),

            vid_prompt: String::new(),
            vid_aspect: 0,
            vid_duration: 5,
            vid_fps: 24,
            vid_motion: 0,
            vid_strength: 0.65,
            vid_seed: "random".to_string(),
            vid_endpoint: "http://127.0.0.1:8188".to_string(),
            vid_notice: String::new(),

            d3_prompt: String::new(),
            d3_input_mode: 0,
            d3_style: 0,
            d3_poly: 1,
            d3_format: 0,
            d3_seed: "random".to_string(),
            d3_endpoint: "http://127.0.0.1:8080".to_string(),
            d3_notice: String::new(),

            copied_until: None,
            cmd_input: String::new(),
            sys_mon_open: true,
            models_browse_tab: true,

            prev_mode: AppMode::Chat,
            settings_tab: SettingsTab::General,
            settings_search: String::new(),
            settings_reset_confirm: false,
            settings_toast: None,

            voice_enabled: false,
            voice_auto_send: false,
            voice_language: 0,
            voice_tts: false,
            voice_rate: 1.0,
            voice_endpoint: "http://127.0.0.1:8000".to_string(),
            voice_notice: String::new(),

            notify_enabled: true,
            notify_reply: true,
            notify_approval: true,
            notify_errors: true,
            notify_sound: false,
        }
    }
}

/// Entry point rendering the complete Antigravity App shell.
pub(crate) fn render(app: &mut AppState, ctx: &egui::Context) {
    if !app.ui.snap_hook_installed {
        win32_snap::install("WinInfer");
        app.ui.snap_hook_installed = true;
    }

    let full_rect = ctx.screen_rect();
    ctx.layer_painter(egui::LayerId::background()).rect_filled(
        full_rect,
        CornerRadius::ZERO,
        theme::BG_BASE(),
    );

    // 1. Minimal frameless Antigravity header (46px)
    render_top_bar(app, ctx, full_rect);

    // 2. Left Sidebar (Hugging Face Finder + Chats)
    if app.ui.sidebar_open {
        let win_w = full_rect.width();
        let max_side = (win_w * 0.34).clamp(240.0, 360.0);
        app.ui.sidebar_w = app.ui.sidebar_w.clamp(236.0, max_side);
        let side_resp = egui::SidePanel::left("ag_left_sidebar")
            .exact_width(app.ui.sidebar_w)
            .resizable(false)
            .show_separator_line(false)
            .frame(
                egui::Frame::new()
                    .fill(theme::DARK_PANEL_FILL())
                    .inner_margin(Margin::symmetric(12, 10)),
            )
            .show(ctx, |ui| {
                render_left_sidebar(app, ui, ctx);
            });
        let sx = side_resp.response.rect.right();
        ctx.layer_painter(egui::LayerId::new(egui::Order::Middle, egui::Id::new("ag_side_div")))
            .line_segment(
                [
                    egui::pos2(sx, full_rect.top() + theme::TITLE_BAR_H),
                    egui::pos2(sx, full_rect.bottom()),
                ],
                Stroke::new(1.0_f32, theme::hairline_subtle()),
            );
        render_vertical_resizer(ctx, "ag_left_resize", sx, full_rect.top() + theme::TITLE_BAR_H, full_rect.bottom(), |pos_x| {
            app.ui.sidebar_w = (pos_x - full_rect.left()).clamp(236.0, max_side);
        });
    }

    // 3. Optional Right Contextual Drawer (Code / Changes / Files / Console) — closed by default
    if app.ui.drawer_open {
        let win_w = full_rect.width();
        let left_used = if app.ui.sidebar_open { app.ui.sidebar_w } else { 0.0 };
        let max_dw = (win_w - left_used - 360.0).clamp(320.0, 680.0);
        app.ui.drawer_w = app.ui.drawer_w.clamp(320.0, max_dw);
        let draw_resp = egui::SidePanel::right("ag_right_drawer")
            .exact_width(app.ui.drawer_w)
            .resizable(false)
            .show_separator_line(false)
            .frame(
                egui::Frame::new()
                    .fill(theme::DARK_PANEL_FILL())
                    .inner_margin(Margin::symmetric(12, 10)),
            )
            .show(ctx, |ui| {
                render_right_drawer(app, ui, ctx);
            });
        let dx = draw_resp.response.rect.left();
        ctx.layer_painter(egui::LayerId::new(egui::Order::Middle, egui::Id::new("ag_drawer_div")))
            .line_segment(
                [
                    egui::pos2(dx, full_rect.top() + theme::TITLE_BAR_H),
                    egui::pos2(dx, full_rect.bottom()),
                ],
                Stroke::new(1.0_f32, theme::hairline_subtle()),
            );
        render_vertical_resizer(ctx, "ag_right_resize", dx, full_rect.top() + theme::TITLE_BAR_H, full_rect.bottom(), |pos_x| {
            app.ui.drawer_w = (full_rect.right() - pos_x).clamp(320.0, max_dw);
        });
    }

    // 4. Center Main Canvas (with subtle atmospheric aurora depth)
    egui::CentralPanel::default()
        .frame(egui::Frame::new().fill(theme::BG_BASE()).inner_margin(Margin::ZERO))
        .show(ctx, |ui| {
            let canvas_rect = ui.max_rect();
            if !app.ui.viewing_hf_repo && app.ui.mode == AppMode::Chat && app.agent_fresh && app.chat_history.is_empty() {
                theme::paint_hero_ribbons(ui.painter(), canvas_rect, app.theme_preset.accent_color(), theme::BLUE());
            } else {
                theme::paint_ambient_aura(ui.painter(), canvas_rect, app.theme_preset.accent_color(), theme::BLUE());
            }
            if app.ui.viewing_hf_repo {
                let mut go_back = false;
                let preset = app.theme_preset;
                egui::Frame::new().inner_margin(Margin::symmetric(20, 14)).show(ui, |ui| {
                    models_ui::render_center_hf_detail(&mut app.hub, ui, preset, &mut go_back);
                });
                if go_back {
                    app.ui.viewing_hf_repo = false;
                }
                return;
            }
            match app.ui.mode {
                AppMode::Chat => render_chat_canvas(app, ui, ctx),
                AppMode::Image => render_image_studio(app, ui),
                AppMode::Video => render_video_studio(app, ui),
                AppMode::Model3d => render_3d_studio(app, ui),
                AppMode::Models => render_models_center(app, ui),
                AppMode::Skills => render_skills_view(app, ui),
                AppMode::Settings => render_settings_view(app, ui, ctx),
            }
        });

    // Floating overlays (minimal, clean)
    render_floating_overlays(app, ctx);
    if let Some(anchor) = app.backend_badge_rect {
        models_ui::render_backend_popover(&mut app.hub, ctx, app.theme_preset, anchor);
    }
}

fn render_vertical_resizer(
    ctx: &egui::Context,
    id: &'static str,
    edge_x: f32,
    top_y: f32,
    bot_y: f32,
    mut on_drag: impl FnMut(f32),
) {
    let h = (bot_y - top_y).max(40.0);
    egui::Area::new(egui::Id::new(id))
        .order(egui::Order::Foreground)
        .fixed_pos(egui::pos2(edge_x - 4.0, top_y))
        .show(ctx, |ui| {
            let (r, resp) = ui.allocate_exact_size(egui::vec2(8.0, h), Sense::click_and_drag());
            if resp.hovered() || resp.dragged() {
                ctx.set_cursor_icon(CursorIcon::ResizeHorizontal);
                ui.painter().line_segment(
                    [egui::pos2(r.center().x, r.top()), egui::pos2(r.center().x, r.bottom())],
                    Stroke::new(1.5_f32, theme::PURPLE()),
                );
            }
            if resp.dragged() {
                if let Some(pos) = ctx.input(|i| i.pointer.latest_pos()) {
                    on_drag(pos.x);
                }
            }
        });
}

// ════════════════════════════════════════════════════════════════════════════════════════════
// Minimal Top Bar (46px frameless header — zero VS Code menus/rail/Run pill)
// ════════════════════════════════════════════════════════════════════════════════════════════

fn render_top_bar(app: &mut AppState, ctx: &egui::Context, full_rect: Rect) {
    let preset = app.theme_preset;
    egui::TopBottomPanel::top("ag_top_bar")
        .exact_height(theme::TITLE_BAR_H)
        .show_separator_line(false)
        .frame(
            egui::Frame::new()
                .fill(theme::DARK_PANEL_FILL())
                .inner_margin(Margin::symmetric(12, 0)),
        )
        .show(ctx, |ui| {
            let bar_rect = ui.max_rect();
            let center_y = bar_rect.center().y;
            ui.painter().line_segment(
                [
                    egui::pos2(full_rect.left(), bar_rect.bottom()),
                    egui::pos2(full_rect.right(), bar_rect.bottom()),
                ],
                Stroke::new(1.0_f32, theme::hairline_subtle()),
            );

            // Drag region behind all interactive header controls
            let drag_resp = ui.interact(
                bar_rect,
                ui.id().with("ag_title_drag"),
                Sense::click_and_drag(),
            );
            if drag_resp.drag_started() {
                ctx.send_viewport_cmd(ViewportCommand::StartDrag);
            }
            if drag_resp.double_clicked() {
                let is_max = ctx.input(|i| i.viewport().maximized.unwrap_or(false));
                ctx.send_viewport_cmd(ViewportCommand::Maximized(!is_max));
            }

            // Zone 1: Left (Brand + Sidebar toggle)
            let mut left_ui = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(Rect::from_min_max(
                        bar_rect.min,
                        egui::pos2((bar_rect.left() + 260.0).min(bar_rect.right()), bar_rect.max.y),
                    ))
                    .layout(Layout::left_to_right(Align::Center)),
            );
            left_ui.spacing_mut().item_spacing.x = 7.0;
            let (lr, _) = left_ui.allocate_exact_size(egui::vec2(20.0, 16.0), Sense::hover());
            let logo_front = if theme::is_light() { theme::BLUE() } else { theme::PURPLE() };
            paint_wininfer_logo(left_ui.painter(), lr, logo_front, preset.accent_color());
            let brand = left_ui.label(
                RichText::new("WinInfer")
                    .font(theme::ui_font(13.5))
                    .strong()
                    .color(theme::TEXT_PRIMARY()),
            );
            left_ui.add_space(2.0);
            let sb_resp = icon_button(
                &mut left_ui,
                Icon::SidebarLeft,
                28.0,
                14.0,
                if app.ui.sidebar_open { theme::win_ctrl_active() } else { Color32::TRANSPARENT },
                theme::win_ctrl_hover(),
                Stroke::NONE,
                if app.ui.sidebar_open { theme::TEXT_PRIMARY() } else { theme::TEXT_MUTED() },
                7.0,
            )
            .on_hover_text("Toggle Sidebar (Ctrl+B)");
            if sb_resp.clicked() {
                app.ui.sidebar_open = !app.ui.sidebar_open;
            }
            let left_end_x = sb_resp.rect.right().max(brand.rect.right());

            // Zone 3: Right (Window controls | Drawer toggle | Model pill | Folder pill)
            let mut right_ui = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(Rect::from_min_max(
                        egui::pos2((left_end_x + 12.0).min(bar_rect.right()), bar_rect.min.y),
                        bar_rect.max,
                    ))
                    .layout(Layout::right_to_left(Align::Center)),
            );
            right_ui.spacing_mut().item_spacing.x = 4.0;
            let is_max = ctx.input(|i| i.viewport().maximized.unwrap_or(false));

            if icon_button(
                &mut right_ui,
                Icon::Close,
                28.0,
                12.0,
                Color32::TRANSPARENT,
                theme::CLOSE_HOVER,
                Stroke::NONE,
                theme::TEXT_PRIMARY(),
                7.0,
            )
            .on_hover_text("Close")
            .clicked()
            {
                ctx.send_viewport_cmd(ViewportCommand::Close);
            }
            let max_resp = icon_button(
                &mut right_ui,
                Icon::Copy,
                28.0,
                11.0,
                Color32::TRANSPARENT,
                theme::win_ctrl_hover(),
                Stroke::NONE,
                theme::TEXT_PRIMARY(),
                7.0,
            )
            .on_hover_text(if is_max { "Restore" } else { "Maximize" });
            win32_snap::update_max_button_rect(max_resp.rect, ctx.pixels_per_point());
            if max_resp.clicked() {
                ctx.send_viewport_cmd(ViewportCommand::Maximized(!is_max));
            }
            if icon_button(
                &mut right_ui,
                Icon::Minus,
                28.0,
                12.0,
                Color32::TRANSPARENT,
                theme::win_ctrl_hover(),
                Stroke::NONE,
                theme::TEXT_PRIMARY(),
                7.0,
            )
            .on_hover_text("Minimize")
            .clicked()
            {
                ctx.send_viewport_cmd(ViewportCommand::Minimized(true));
            }

            let (dv, _) = right_ui.allocate_exact_size(egui::vec2(8.0, 16.0), Sense::hover());
            right_ui.painter().line_segment(
                [egui::pos2(dv.center().x, dv.top()), egui::pos2(dv.center().x, dv.bottom())],
                Stroke::new(1.0_f32, theme::GLASS_BORDER()),
            );

            let pending_n = app.pending_hunks.len() + app.agent_changed_files.len();
            let ed_resp = header_chip(
                &mut right_ui,
                "ag_hdr_editor_pill",
                None,
                Some((Icon::FileCode, if app.ui.drawer_open { theme::PURPLE() } else { theme::TEXT_MUTED() })),
                "Editor",
                false,
                "Toggle Code, Changes, Files & Console drawer",
            );
            if app.ui.drawer_open {
                right_ui.painter().rect_stroke(ed_resp.rect, CornerRadius::same(8), Stroke::new(1.0_f32, theme::PURPLE().gamma_multiply(0.5)), egui::StrokeKind::Inside);
            }
            if pending_n > 0 && !app.ui.drawer_open {
                let dot_p = egui::pos2(ed_resp.rect.right() - 4.0, ed_resp.rect.top() + 4.0);
                right_ui.painter().circle_filled(dot_p, 3.5, theme::WARNING());
            }
            if ed_resp.clicked() {
                app.ui.drawer_open = !app.ui.drawer_open;
            }
            let mut right_start_x = ed_resp.rect.left();

            right_ui.add_space(2.0);

            let is_light = app.theme_mode.is_light();
            let tm_resp = icon_button(
                &mut right_ui,
                if is_light { Icon::Moon } else { Icon::Sun },
                28.0,
                14.0,
                Color32::TRANSPARENT,
                theme::win_ctrl_hover(),
                Stroke::NONE,
                if is_light { theme::TEXT_BODY() } else { theme::WARNING() },
                7.0,
            )
            .on_hover_text(if is_light { "Switch to Dark mode" } else { "Switch to Light mode" });
            if tm_resp.clicked() {
                let next = if is_light { theme::ThemeMode::Dark } else { theme::ThemeMode::Light };
                app.theme_mode = next;
                app.custom_theme_enabled = false;
                app.settings.set("theme.custom_enabled", "0");
                theme::apply_theme_custom(ctx, preset, next, None);
                app.settings.set("ui.theme_mode", if next.is_light() { "light" } else { "dark" });
            }
            right_start_x = right_start_x.min(tm_resp.rect.left());

            right_ui.add_space(2.0);

            // Live Model Status Pill
            let (ready, loading, live_tps, streaming) = {
                let st = &app.hub.status;
                let ready = st.reachable && matches!(st.state.as_str(), "ready" | "generating");
                let loading = st.reachable && matches!(st.state.as_str(), "starting" | "loading");
                let (tps, is_streaming) = match app.stream_first_tok_at {
                    Some(t0) if app.active_stream_rx.is_some() && app.stream_tok_count > 0 => {
                        (app.stream_tok_count as f64 / t0.elapsed().as_secs_f64().max(0.05), true)
                    }
                    _ => (st.tok_s_last.max(app.last_tok_s), false),
                };
                (ready, loading, tps, is_streaming)
            };
            let dot = if ready {
                theme::SUCCESS()
            } else if loading {
                theme::WARNING()
            } else {
                theme::TEXT_DIM()
            };
            let pill_txt = if ready {
                if live_tps > 0.0 {
                    format!("{}{:.1} tok/s", if streaming { "Generating · " } else { "Ready · " }, live_tps)
                } else {
                    "Ready".to_string()
                }
            } else if loading {
                "Loading…".to_string()
            } else {
                "Models".to_string()
            };
            let mp_resp = header_chip(
                &mut right_ui,
                "ag_hdr_model_pill",
                Some(dot),
                None,
                &pill_txt,
                ready,
                "Open Model Loader (Ctrl+5)",
            );
            if mp_resp.clicked() {
                app.ui.mode = AppMode::Models;
                app.ui.viewing_hf_repo = false;
            }
            right_start_x = right_start_x.min(mp_resp.rect.left());

            right_ui.add_space(2.0);

            // Workspace Folder Pill (shown when window has comfortable width)
            if bar_rect.width() >= 760.0 {
                let folder_lbl = if app.has_folder {
                    app.root
                        .file_name()
                        .map(|n| truncate_chars(&n.to_string_lossy(), 15))
                        .unwrap_or_else(|| "Folder".to_string())
                } else {
                    "Open folder".to_string()
                };
                let fp_resp = header_chip(
                    &mut right_ui,
                    "ag_hdr_folder_pill",
                    None,
                    Some((Icon::Folder, if app.has_folder { preset.purple_color() } else { theme::TEXT_MUTED() })),
                    &folder_lbl,
                    false,
                    "Open or switch workspace folder (Ctrl+O)",
                );
                if fp_resp.clicked() {
                    if let Some(dir) = win32_snap::pick_folder("Open Workspace Folder") {
                        app.open_project_folder(dir);
                    }
                }
                right_start_x = right_start_x.min(fp_resp.rect.left());
            }

            // Zone 2: Dead-Center Segmented Mode Switcher with smooth sliding active thumb
            render_mode_switcher(app, ui, ctx, bar_rect, left_end_x + 12.0, right_start_x - 12.0, center_y);
        });
}

fn header_chip(
    ui: &mut Ui,
    id: &'static str,
    dot_color: Option<Color32>,
    icon: Option<(Icon, Color32)>,
    label: &str,
    highlight_ok: bool,
    tooltip: &str,
) -> egui::Response {
    let ctx = ui.ctx().clone();
    let font = theme::ui_font(11.0);
    let text_galley = ui.painter().layout_no_wrap(label.to_string(), font.clone(), theme::TEXT_BODY());
    let lead_w = if dot_color.is_some() { 13.0 } else if icon.is_some() { 17.0 } else { 0.0 };
    let w = (lead_w + text_galley.size().x + 20.0).ceil();
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, 28.0), Sense::click());
    let hov = ctx.animate_bool_with_time(egui::Id::new((id, "hov")), resp.hovered(), 0.10);
    let fill = if hov > 0.01 {
        lerp_color(theme::BG_BASE(), theme::GLASS_FILL_HOVER(), hov)
    } else {
        theme::BG_BASE()
    };
    let border = if highlight_ok {
        theme::SUCCESS().gamma_multiply(0.45 + 0.25 * hov)
    } else if hov > 0.01 {
        lerp_color(theme::GLASS_BORDER(), theme::GLASS_BORDER_BRIGHT(), hov)
    } else {
        theme::GLASS_BORDER()
    };
    ui.painter().rect_filled(rect, CornerRadius::same(8), fill);
    ui.painter().rect_stroke(rect, CornerRadius::same(8), Stroke::new(0.8_f32, border), egui::StrokeKind::Inside);

    let mut x = rect.left() + 10.0;
    if let Some(dc) = dot_color {
        ui.painter().circle_filled(egui::pos2(x + 3.5, rect.center().y), 3.3, dc);
        x += 13.0;
    } else if let Some((ic, ic_col)) = icon {
        paint_icon(
            ui.painter(),
            Rect::from_center_size(egui::pos2(x + 6.0, rect.center().y), egui::vec2(12.0, 12.0)),
            ic,
            ic_col,
        );
        x += 17.0;
    }
    let fg = if highlight_ok || hov > 0.2 { theme::TEXT_PRIMARY() } else { theme::TEXT_BODY() };
    ui.painter().text(
        egui::pos2(x, rect.center().y),
        egui::Align2::LEFT_CENTER,
        label,
        font,
        fg,
    );
    if resp.hovered() {
        ctx.set_cursor_icon(CursorIcon::PointingHand);
    }
    resp.on_hover_text(tooltip)
}

fn render_mode_switcher(
    app: &mut AppState,
    ui: &mut Ui,
    ctx: &egui::Context,
    bar_rect: Rect,
    min_left: f32,
    max_right: f32,
    center_y: f32,
) {
    let preset = app.theme_preset;
    let avail = (max_right - min_left).max(0.0);
    if avail < 180.0 {
        return;
    }

    let modes: [(AppMode, Icon, &str, &str); 5] = [
        (AppMode::Chat, Icon::MessageSquare, "Chat", "Chat & Code  (Ctrl+1)"),
        (AppMode::Image, Icon::Image, "Image", "Image Studio  (Ctrl+2)"),
        (AppMode::Video, Icon::Video, "Video", "Video Studio  (Ctrl+3)"),
        (AppMode::Model3d, Icon::Cube, "3D", "3D Studio  (Ctrl+4)"),
        (AppMode::Models, Icon::Cpu, "Models", "Models & Loader  (Ctrl+5)"),
    ];

    let track_h = 32.0_f32;
    let pad_x = 3.0_f32;
    let pad_y = 3.0_f32;
    let gap = 2.0_f32;
    let label_font = theme::ui_font(11.5);
    let mut full_seg_w = [0.0_f32; 5];
    for (i, (_, _, lbl, _)) in modes.iter().enumerate() {
        let lw = ui.painter().layout_no_wrap((*lbl).to_string(), label_font.clone(), Color32::WHITE).size().x;
        full_seg_w[i] = (lw + 13.0 + 6.0 + 22.0).ceil().max(64.0);
    }
    let full_total = full_seg_w.iter().sum::<f32>() + gap * 4.0 + pad_x * 2.0;
    let compact = avail < full_total + 4.0;
    let seg_widths: [f32; 5] = if compact { [36.0; 5] } else { full_seg_w };
    let total_w = seg_widths.iter().sum::<f32>() + gap * 4.0 + pad_x * 2.0;

    // Dead-center on window bar, clamped safely between left & right clusters
    let half = total_w * 0.5;
    let cx = bar_rect
        .center()
        .x
        .clamp(min_left + half, (max_right - half).max(min_left + half));
    let track_rect = Rect::from_center_size(egui::pos2(cx, center_y), egui::vec2(total_w, track_h));

    let p = ui.painter();
    // Recessed architectural track
    p.rect_filled(track_rect, CornerRadius::same(10), theme::BG_BASE());
    p.rect_stroke(
        track_rect,
        CornerRadius::same(10),
        Stroke::new(0.9_f32, theme::GLASS_BORDER_BRIGHT().gamma_multiply(0.75)),
        egui::StrokeKind::Inside,
    );

    // Precompute segment rects
    let mut seg_rects = [Rect::NOTHING; 5];
    let mut cur_x = track_rect.left() + pad_x;
    for i in 0..5 {
        seg_rects[i] = Rect::from_min_size(
            egui::pos2(cur_x, track_rect.top() + pad_y),
            egui::vec2(seg_widths[i], track_h - pad_y * 2.0),
        );
        cur_x += seg_widths[i] + gap;
    }

    // Animated sliding active thumb
    let active_idx = if app.ui.viewing_hf_repo {
        None
    } else {
        modes.iter().position(|(m, _, _, _)| *m == app.ui.mode)
    };
    if let Some(ai) = active_idx {
        let target_x = seg_rects[ai].left() - track_rect.left();
        let target_w = seg_rects[ai].width();
        let anim_x = ctx.animate_value_with_time(egui::Id::new("ag_nav_thumb_x"), target_x, 0.16);
        let anim_w = ctx.animate_value_with_time(egui::Id::new("ag_nav_thumb_w"), target_w, 0.16);
        let thumb_rect = Rect::from_min_size(
            egui::pos2(track_rect.left() + anim_x, track_rect.top() + pad_y),
            egui::vec2(anim_w, track_h - pad_y * 2.0),
        );
    // Elevated thumb surface + crisp rim (pure white card pill on Light mode!)
    if theme::is_light() {
        p.rect_filled(thumb_rect.translate(egui::vec2(0.0, 1.0)), CornerRadius::same(7), theme::shadow_soft());
        p.rect_filled(thumb_rect, CornerRadius::same(7), Color32::WHITE);
        p.rect_stroke(
            thumb_rect,
            CornerRadius::same(7),
            Stroke::new(0.8_f32, theme::GLASS_BORDER_BRIGHT()),
            egui::StrokeKind::Inside,
        );
    } else {
        p.rect_filled(
            thumb_rect.expand(1.5),
            CornerRadius::same(8),
            preset.purple_color().gamma_multiply(0.11),
        );
        p.rect_filled(thumb_rect, CornerRadius::same(7), theme::GLASS_FILL_SELECTED());
        p.rect_stroke(
            thumb_rect,
            CornerRadius::same(7),
            Stroke::new(0.9_f32, preset.purple_color().gamma_multiply(0.62)),
            egui::StrokeKind::Inside,
        );
        p.line_segment(
            [
                egui::pos2(thumb_rect.left() + 8.0, thumb_rect.top() + 0.8),
                egui::pos2(thumb_rect.right() - 8.0, thumb_rect.top() + 0.8),
            ],
            Stroke::new(1.0_f32, theme::TEXT_PRIMARY().gamma_multiply(0.16)),
        );
    }
    }

    // Paint labels, icons, hover transitions & hit targets
    let font = theme::ui_font(11.5);
    for (i, (m, ic, lbl, tip)) in modes.into_iter().enumerate() {
        let r = seg_rects[i];
        let is_active = active_idx == Some(i);
        let resp = ui.interact(r, ui.id().with(("ag_nav_seg", i)), Sense::click());
        let hov = ctx.animate_bool_with_time(egui::Id::new(("ag_nav_hov", i)), resp.hovered(), 0.10);

        if !is_active && hov > 0.01 {
            ui.painter().rect_filled(
                r,
                CornerRadius::same(7),
                theme::GLASS_FILL_HOVER().gamma_multiply(hov * 0.85),
            );
        }

        let ic_col = if is_active {
            preset.purple_color()
        } else {
            lerp_color(theme::TEXT_DIM(), theme::TEXT_BODY(), hov)
        };
        let fg_col = if is_active {
            theme::TEXT_PRIMARY()
        } else {
            lerp_color(theme::TEXT_MUTED(), theme::TEXT_PRIMARY(), hov)
        };

        if compact {
            paint_icon(
                ui.painter(),
                Rect::from_center_size(r.center(), egui::vec2(14.0, 14.0)),
                ic,
                ic_col,
            );
        } else {
            let galley = ui.painter().layout_no_wrap(lbl.to_string(), font.clone(), fg_col);
            let content_w = 13.0 + 6.0 + galley.size().x;
            let start_x = r.center().x - content_w * 0.5;
            paint_icon(
                ui.painter(),
                Rect::from_center_size(egui::pos2(start_x + 6.5, r.center().y), egui::vec2(13.0, 13.0)),
                ic,
                ic_col,
            );
            ui.painter().galley(
                egui::pos2(start_x + 19.0, r.center().y - galley.size().y * 0.5),
                galley,
                fg_col,
            );
        }

        if resp.hovered() {
            ctx.set_cursor_icon(CursorIcon::PointingHand);
        }
        if resp.on_hover_text(tip).clicked() {
            app.ui.mode = m;
            app.ui.viewing_hf_repo = false;
        }
    }
}

fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let mix = |x: u8, y: u8| -> u8 { (x as f32 + (y as f32 - x as f32) * t).round() as u8 };
    Color32::from_rgba_unmultiplied(mix(a.r(), b.r()), mix(a.g(), b.g()), mix(a.b(), b.b()), mix(a.a(), b.a()))
}

// ════════════════════════════════════════════════════════════════════════════════════════════
// Left Sidebar — Hugging Face Model Finder (primary) & Chats
// ════════════════════════════════════════════════════════════════════════════════════════════

pub(crate) fn start_new_chat_pub(app: &mut AppState) {
    start_new_chat(app);
}

fn start_new_chat(app: &mut AppState) {
    if !app.chat_history.is_empty() {
        let title = app
            .chat_history
            .iter()
            .find(|e| e.role == "user" && !chat_view::is_internal_message(&e.content))
            .map(|e| truncate_chars(e.content.lines().next().unwrap_or("Conversation"), 32))
            .unwrap_or_else(|| "Conversation".to_string());
        app.ui.saved_chats.insert(
            0,
            SavedChat {
                title,
                messages: std::mem::take(&mut app.chat_history),
                changed_files: std::mem::take(&mut app.agent_changed_files),
            },
        );
        if app.ui.saved_chats.len() > 25 {
            app.ui.saved_chats.truncate(25);
        }
    }
    app.cancel_agent();
    app.agent_fresh = true;
    app.agent_task.clear();
    app.plan_steps.clear();
    app.pending_hunks.clear();
    app.agent_tool_calls = 0;
    app.agent_workspace_changed = false;
    app.ui.editing_turn = None;
    app.ui.editing_text.clear();
    app.ui.mode = AppMode::Chat;
    app.ui.viewing_hf_repo = false;
}

fn render_left_sidebar(app: &mut AppState, ui: &mut Ui, _ctx: &egui::Context) {
    let preset = app.theme_preset;
    ui.spacing_mut().item_spacing.y = 8.0;

    // Solid vibrant "+ New chat" button with Ctrl K pill badge (matches mockup!)
    let (new_rect, new_resp) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 38.0), Sense::click());
    let new_hov = ui.ctx().animate_bool_with_time(ui.id().with("ag_new_chat_hov"), new_resp.hovered(), 0.12);
    let new_fill = lerp_color(preset.accent_color(), theme::PURPLE(), new_hov * 0.25);
    ui.painter().rect_filled(new_rect.translate(egui::vec2(0.0, 1.5)), CornerRadius::same(10), preset.accent_color().gamma_multiply(0.18));
    ui.painter().rect_filled(new_rect, CornerRadius::same(10), new_fill);
    paint_icon(
        ui.painter(),
        Rect::from_center_size(egui::pos2(new_rect.left() + 18.0, new_rect.center().y), egui::vec2(13.0, 13.0)),
        Icon::Plus,
        Color32::WHITE,
    );
    ui.painter().text(
        egui::pos2(new_rect.left() + 31.0, new_rect.center().y),
        egui::Align2::LEFT_CENTER,
        "New chat",
        theme::ui_font(12.5),
        Color32::WHITE,
    );
    let badge_r = Rect::from_center_size(egui::pos2(new_rect.right() - 28.0, new_rect.center().y), egui::vec2(40.0, 20.0));
    ui.painter().rect_filled(badge_r, CornerRadius::same(6), Color32::from_rgba_unmultiplied(255, 255, 255, 42));
    ui.painter().text(badge_r.center(), egui::Align2::CENTER_CENTER, "Ctrl K", theme::code_font(9.2), Color32::WHITE);
    if new_resp.hovered() {
        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
    }
    if new_resp.clicked() {
        start_new_chat(app);
    }

    // Clean underline sidebar switcher: Hugging Face | Chats (no boxed track!)
    let (sw_r, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 32.0), Sense::hover());
    ui.painter().line_segment(
        [egui::pos2(sw_r.left(), sw_r.bottom()), egui::pos2(sw_r.right(), sw_r.bottom())],
        Stroke::new(1.0_f32, theme::hairline_subtle()),
    );
    let half = sw_r.width() * 0.5;
    for (idx, (tab, ic, lbl)) in [
        (SidebarTab::HuggingFace, Icon::Globe, "Hugging Face"),
        (SidebarTab::Chats, Icon::MessageSquare, "Chats"),
    ]
    .into_iter()
    .enumerate()
    {
        let sr = Rect::from_min_size(egui::pos2(sw_r.left() + idx as f32 * half, sw_r.top()), egui::vec2(half, sw_r.height()));
        let active = app.ui.sidebar_tab == tab;
        let resp = ui.interact(sr, ui.id().with(("ag_sb_tab", idx)), Sense::click());
        let hov = ui.ctx().animate_bool_with_time(ui.id().with(("ag_sb_tab_h", idx)), resp.hovered(), 0.10);
        let fg = if active { theme::PURPLE() } else { lerp_color(theme::TEXT_MUTED(), theme::TEXT_PRIMARY(), hov) };
        let g = ui.painter().layout_no_wrap(lbl.to_string(), theme::ui_font(11.5), fg);
        let cw = 13.0 + 5.0 + g.size().x;
        let sx = sr.center().x - cw * 0.5;
        paint_icon(ui.painter(), Rect::from_center_size(egui::pos2(sx + 6.5, sr.center().y), egui::vec2(12.5, 12.5)), ic, fg);
        ui.painter().galley(egui::pos2(sx + 18.0, sr.center().y - g.size().y * 0.5), g, fg);
        if active {
            ui.painter().line_segment(
                [egui::pos2(sr.left() + 8.0, sr.bottom() - 0.5), egui::pos2(sr.right() - 8.0, sr.bottom() - 0.5)],
                Stroke::new(2.0_f32, preset.accent_color()),
            );
        }
        if resp.hovered() {
            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
        }
        if resp.clicked() {
            app.ui.sidebar_tab = tab;
        }
    }

    // Reserve height for bottom pinned footer (collapsible System monitor + Skills/Settings/Models)
    let footer_reserve = if app.ui.sys_mon_open { 166.0 } else { 86.0 };
    let body_h = (ui.available_height() - footer_reserve).max(120.0);

    ui.allocate_ui_with_layout(
        egui::vec2(ui.available_width(), body_h),
        Layout::top_down(Align::Min),
        |ui| match app.ui.sidebar_tab {
            SidebarTab::HuggingFace => {
                let mut picked_repo: Option<String> = None;
                models_ui::render_hf_left_sidebar(
                    &mut app.hub,
                    ui,
                    preset,
                    &mut app.ui.hf_modality,
                    &mut picked_repo,
                );
                if let Some(repo_id) = picked_repo {
                    app.hub.inspect_hf_repo(&repo_id);
                    app.ui.viewing_hf_repo = true;
                }
            }
            SidebarTab::Chats => {
                render_chats_sidebar(app, ui);
            }
        },
    );

    // Bottom pinned minimal Engine & Navigation footer
    ui.with_layout(Layout::bottom_up(Align::Min), |ui| {
        // Quick nav row with icons: Skills | Settings | Models
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            let btn_w = (ui.available_width() - 8.0) / 3.0;
            for (mode, ic, lbl, tip) in [
                (AppMode::Skills, Icon::Sparkles, "Skills", "Skills & rules"),
                (AppMode::Settings, Icon::Settings, "Settings", "Settings (Ctrl+,) — General, Appearance, Voice, Shortcuts, Notifications, Model Usage"),
                (AppMode::Models, Icon::Cpu, "Models", "Models & Loader (Ctrl+5)"),
            ] {
                let active = !app.ui.viewing_hf_repo && app.ui.mode == mode;
                let (rect, resp) = ui.allocate_exact_size(egui::vec2(btn_w, 28.0), Sense::click());
                let hov = ui.ctx().animate_bool_with_time(ui.id().with(("ag_foot_nav", lbl)), resp.hovered(), 0.10);
                if active {
                    ui.painter().rect_filled(rect, CornerRadius::same(7), theme::GLASS_FILL_SELECTED());
                } else if hov > 0.01 {
                    ui.painter().rect_filled(rect, CornerRadius::same(7), theme::GLASS_FILL_HOVER().gamma_multiply(hov * 0.75));
                }

                let font = theme::ui_font(10.5);
                let fg = if active { theme::TEXT_PRIMARY() } else { lerp_color(theme::TEXT_MUTED(), theme::TEXT_PRIMARY(), hov) };
                let ic_col = if active { theme::PURPLE() } else { lerp_color(theme::TEXT_DIM(), theme::TEXT_BODY(), hov) };
                let galley = ui.painter().layout_no_wrap(lbl.to_string(), font, fg);
                let content_w = 12.0 + 4.0 + galley.size().x;
                let sx = rect.center().x - content_w * 0.5;
                paint_icon(ui.painter(), Rect::from_center_size(egui::pos2(sx + 6.0, rect.center().y), egui::vec2(12.0, 12.0)), ic, ic_col);
                ui.painter().galley(egui::pos2(sx + 16.0, rect.center().y - galley.size().y * 0.5), galley, fg);
                if resp.hovered() {
                    ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                }
                if resp.on_hover_text(tip).clicked() {
                    if mode == AppMode::Settings && active {
                        app.ui.mode = app.ui.prev_mode;
                    } else {
                        if mode == AppMode::Settings {
                            app.ui.prev_mode = app.ui.mode;
                        }
                        app.ui.mode = mode;
                    }
                    app.ui.viewing_hf_repo = false;
                }
            }
        });

        // Compact hardware meters & model card (CPU / RAM / GPU always visible)
        let (cpu_pct, ram_pct, ram_used, ram_total, gpu_pct) = {
            let s = app.sys_stats.lock().unwrap();
            (s.cpu_pct, s.ram_pct, s.ram_used_gb, s.ram_total_gb, s.gpu_pct)
        };
        let (ready, loading, model_lbl) = {
            let st = &app.hub.status;
            let ready = st.reachable && matches!(st.state.as_str(), "ready" | "generating");
            let loading = st.reachable && matches!(st.state.as_str(), "starting" | "loading");
            let lbl = if ready {
                if st.model.is_empty() {
                    "Model loaded".to_string()
                } else {
                    truncate_chars(&st.model, 17)
                }
            } else if loading {
                "Loading model…".to_string()
            } else {
                "No model loaded".to_string()
            };
            (ready, loading, lbl)
        };
        let dot = if ready {
            theme::SUCCESS()
        } else if loading {
            theme::WARNING()
        } else {
            theme::TEXT_DIM()
        };
        egui::Frame::new()
            .fill(theme::GLASS_FILL())
            .stroke(Stroke::new(0.8_f32, theme::GLASS_BORDER()))
            .corner_radius(CornerRadius::same(12))
            .inner_margin(Margin::symmetric(11, 9))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                // Header: icon + "System monitor" + "Live" pill + collapse chevron
                let hdr = ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    draw_icon(ui, Icon::Activity, 12.5, theme::TEXT_PRIMARY());
                    ui.label(RichText::new("System monitor").font(theme::ui_font(11.0)).strong().color(theme::TEXT_PRIMARY()));
                    egui::Frame::new()
                        .fill(theme::DARK_CODE_BOX())
                        .corner_radius(CornerRadius::same(4))
                        .inner_margin(Margin::symmetric(5, 1))
                        .show(ui, |ui| {
                            ui.label(RichText::new("Live").font(theme::ui_font(9.0)).color(theme::TEXT_MUTED()));
                        });
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        draw_icon(
                            ui,
                            if app.ui.sys_mon_open { Icon::ChevronDown } else { Icon::ChevronRight },
                            12.0,
                            theme::TEXT_DIM(),
                        );
                    });
                });
                let hdr_resp = hdr.response.interact(Sense::click());
                if hdr_resp.hovered() {
                    ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                }
                if hdr_resp.clicked() {
                    app.ui.sys_mon_open = !app.ui.sys_mon_open;
                }

                if app.ui.sys_mon_open {
                    ui.add_space(6.0);
                    let ram_col = if ram_pct >= 90.0 {
                        theme::REMOVED()
                    } else if ram_pct >= 75.0 {
                        theme::WARNING()
                    } else {
                        theme::BLUE()
                    };
                    let _ = (ram_used, ram_total);
                    mini_meter(ui, "GPU", gpu_pct, &format!("{gpu_pct:.0}%"), preset.accent_color());
                    ui.add_space(3.0);
                    mini_meter(ui, "RAM", ram_pct, &format!("{ram_pct:.0}%"), ram_col);
                    ui.add_space(3.0);
                    mini_meter(ui, "CPU", cpu_pct, &format!("{cpu_pct:.0}%"), theme::SUCCESS());
                    ui.add_space(6.0);
                    setting_divider(ui);
                    ui.add_space(5.0);
                } else {
                    ui.add_space(4.0);
                }

                ui.horizontal(|ui| {
                    let (dr, _) = ui.allocate_exact_size(egui::vec2(7.0, 7.0), Sense::hover());
                    ui.painter().circle_filled(dr.center(), 3.2, dot);
                    ui.label(RichText::new(&model_lbl).font(theme::ui_font(10.5)).color(theme::TEXT_MUTED()));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let action_lbl = if ready { "Unload" } else if loading { "Stop" } else { "Load" };
                        let (bg, fg, stroke) = if ready {
                            (theme::GLASS_FILL_STRONG(), theme::REMOVED(), Stroke::new(0.6_f32, theme::REMOVED().gamma_multiply(0.45)))
                        } else if loading {
                            (theme::WARNING().gamma_multiply(0.14), theme::WARNING(), Stroke::new(0.6_f32, theme::WARNING().gamma_multiply(0.45)))
                        } else {
                            (preset.accent_color().gamma_multiply(0.14), theme::PURPLE(), Stroke::new(0.6_f32, theme::PURPLE().gamma_multiply(0.40)))
                        };
                        let resp = ui.add(
                            egui::Button::new(
                                RichText::new(action_lbl)
                                    .font(theme::ui_font(10.0))
                                    .strong()
                                    .color(fg),
                            )
                            .fill(bg)
                            .stroke(stroke)
                            .corner_radius(CornerRadius::same(6))
                            .min_size(egui::vec2(48.0, 22.0)),
                        );
                        if resp.hovered() {
                            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                        }
                        if resp
                            .on_hover_text(if ready {
                                "Unload the running model from RAM/VRAM"
                            } else if loading {
                                "Cancel model loading"
                            } else {
                                "Load the selected local model"
                            })
                            .clicked()
                        {
                            if ready || loading {
                                app.hub.post_control("/control/stop", serde_json::json!({}));
                            } else {
                                load_selected_or_first(app);
                            }
                        }
                    });
                });
            });
    });
}

fn render_chats_sidebar(app: &mut AppState, ui: &mut Ui) {
    let preset = app.theme_preset;
    ui.spacing_mut().item_spacing.y = 5.0;

    // Compact studio shortcuts (handy when window is narrow)
    ui.label(RichText::new("STUDIOS").font(theme::ui_font(9.5)).strong().color(theme::TEXT_DIM()));
    for (mode, ic, lbl) in [
        (AppMode::Chat, Icon::MessageSquare, "Chat & Code"),
        (AppMode::Image, Icon::Image, "Image Generation"),
        (AppMode::Video, Icon::Video, "Video Generation"),
        (AppMode::Model3d, Icon::Cube, "3D Generation"),
    ] {
        let active = !app.ui.viewing_hf_repo && app.ui.mode == mode;
        let resp = egui::Frame::new()
            .fill(if active { theme::GLASS_FILL_ACTIVE() } else { Color32::TRANSPARENT })
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::symmetric(8, 5))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    draw_icon(ui, ic, 13.0, if active { preset.purple_color() } else { theme::TEXT_MUTED() });
                    ui.label(RichText::new(lbl).font(theme::ui_font(11.5)).color(if active { theme::TEXT_PRIMARY() } else { theme::TEXT_BODY() }));
                });
            })
            .response
            .interact(Sense::click());
        if resp.hovered() {
            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
        }
        if resp.clicked() {
            app.ui.mode = mode;
            app.ui.viewing_hf_repo = false;
        }
    }

    ui.add_space(6.0);
    ui.label(RichText::new("CONVERSATIONS").font(theme::ui_font(9.5)).strong().color(theme::TEXT_DIM()));
    ScrollArea::vertical().id_salt("ag_chats_list").show(ui, |ui| {
        ui.spacing_mut().item_spacing.y = 4.0;
        let cur_title = app
            .chat_history
            .iter()
            .find(|e| e.role == "user" && !chat_view::is_internal_message(&e.content))
            .map(|e| truncate_chars(e.content.lines().next().unwrap_or("Active chat"), 28))
            .unwrap_or_else(|| "Current conversation".to_string());
        let cur_resp = egui::Frame::new()
            .fill(theme::GLASS_FILL_STRONG())
            .stroke(Stroke::new(0.7_f32, theme::GLASS_BORDER_BRIGHT()))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::symmetric(9, 6))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(RichText::new(cur_title).font(theme::ui_font(11.5)).color(theme::TEXT_PRIMARY()));
            })
            .response
            .interact(Sense::click());
        if cur_resp.clicked() {
            app.ui.mode = AppMode::Chat;
            app.ui.viewing_hf_repo = false;
        }

        let mut load_idx: Option<usize> = None;
        let mut del_idx: Option<usize> = None;
        for (i, sc) in app.ui.saved_chats.iter().enumerate() {
            let resp = egui::Frame::new()
                .fill(theme::DARK_CODE_BOX())
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(9, 6))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(&sc.title).font(theme::ui_font(11.0)).color(theme::TEXT_BODY()));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if icon_button(
                                ui, Icon::Close, 16.0, 9.0,
                                Color32::TRANSPARENT, theme::GLASS_FILL_HOVER(), Stroke::NONE, theme::TEXT_DIM(), 4.0,
                            )
                            .clicked()
                            {
                                del_idx = Some(i);
                            }
                        });
                    });
                })
                .response
                .interact(Sense::click());
            if resp.clicked() {
                load_idx = Some(i);
            }
        }
        if let Some(i) = del_idx {
            app.ui.saved_chats.remove(i);
        } else if let Some(i) = load_idx {
            let picked = app.ui.saved_chats.remove(i);
            let old = std::mem::replace(&mut app.chat_history, picked.messages);
            let old_files = std::mem::replace(&mut app.agent_changed_files, picked.changed_files);
            if !old.is_empty() {
                let title = old
                    .iter()
                    .find(|e| e.role == "user" && !chat_view::is_internal_message(&e.content))
                    .map(|e| truncate_chars(e.content.lines().next().unwrap_or("Conversation"), 32))
                    .unwrap_or_else(|| "Conversation".to_string());
                app.ui.saved_chats.insert(0, SavedChat { title, messages: old, changed_files: old_files });
            }
            app.agent_fresh = app.chat_history.is_empty();
            app.ui.mode = AppMode::Chat;
            app.ui.viewing_hf_repo = false;
        }
    });
}

// ════════════════════════════════════════════════════════════════════════════════════════════
// Center Canvas — Chat & Code (Antigravity conversation + centered Model Load card)
// ════════════════════════════════════════════════════════════════════════════════════════════

fn render_chat_canvas(app: &mut AppState, ui: &mut Ui, ctx: &egui::Context) {
    let preset = app.theme_preset;
    let total_w = ui.available_width();
    let total_h = ui.available_height();
    let col_w = (total_w - 40.0).clamp(280.0, 860.0);
    let side_pad = ((total_w - col_w) * 0.5).max(20.0);

    egui::Frame::new()
        .inner_margin(Margin {
            left: 0,
            right: 0,
            top: 12,
            bottom: 14,
        })
        .show(ui, |ui| {
            ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            ui.add_space(side_pad);
            ui.vertical(|ui| {
            ui.set_width(col_w);
            ui.set_height((total_h - 26.0).max(200.0));

            let bar_reserve = if chat_view::working_label(app).is_some() || !app.agent_changed_files.is_empty() {
                40.0
            } else {
                0.0
            };
            let slash_reserve = if app.chat_input.starts_with('/') && !app.chat_input.contains(' ') {
                34.0
            } else {
                0.0
            };
            let ws_bar_reserve = 44.0;
            let composer_reserve = 136.0 + bar_reserve + slash_reserve + ws_bar_reserve;
            let scroll_h = (ui.available_height() - composer_reserve).max(100.0);

            ScrollArea::vertical()
                .id_salt("ag_chat_scroll")
                .stick_to_bottom(true)
                .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::VisibleWhenNeeded)
                .max_height(scroll_h)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    if app.agent_fresh && app.chat_history.is_empty() {
                        render_welcome_stage(app, ui);
                    } else {
                        ui.add_space(10.0);
                        chat_view::render_conversation(app, ui);
                        render_plan_steps(app, ui);
                        render_permission_card(app, ui, ctx);
                        render_pending_edits_inline(app, ui);
                        ui.add_space(10.0);
                    }
                });

            // Unified elevated footer dock (working bar + seamlessly attached Workspace header + composer)
            ui.add_space(4.0);
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 0.0;
                chat_view::render_working_bar(app, ui);
                render_unified_composer_dock(app, ui);
            });
            let _ = preset;
            });
            });
        });
}

fn render_unified_composer_dock(app: &mut AppState, ui: &mut Ui) {
    let preset = app.theme_preset;
    let chat_id = egui::Id::new("ag_chat_composer");
    let focused = ui.ctx().memory(|m| m.has_focus(chat_id));
    let focus_t = ui.ctx().animate_bool_with_time(egui::Id::new("ag_dock_focus_glow"), focused, 0.14);

    // Inline slash-command picker floats cleanly above the unified dock
    if app.chat_input.starts_with('/') && !app.chat_input.contains(' ') {
        render_composer_slash_picker(app, ui, chat_id);
        ui.add_space(6.0);
    }

    let dock_frame = egui::Frame::new()
        .fill(theme::GLASS_FILL())
        .stroke(Stroke::new(
            0.95_f32,
            lerp_color(theme::GLASS_BORDER_BRIGHT(), theme::PURPLE().gamma_multiply(0.70), focus_t),
        ))
        .corner_radius(CornerRadius::same(16))
        .inner_margin(Margin::ZERO)
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.spacing_mut().item_spacing.y = 0.0;

            // Top attached Workspace strip
            render_chat_workspace_bar_inner(app, ui);

            // Crisp internal hairline divider
            let (dv, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 1.0), Sense::hover());
            ui.painter().line_segment(
                [egui::pos2(dv.left(), dv.center().y), egui::pos2(dv.right(), dv.center().y)],
                Stroke::new(1.0_f32, theme::hairline_subtle()),
            );

            // Attached message composer body
            egui::Frame::new()
                .inner_margin(Margin::symmetric(16, 11))
                .show(ui, |ui| {
                    render_composer_body(app, ui, chat_id, focused);
                });
        });

    let dr = dock_frame.response.rect;
    let p = ui.painter();
    // Two-tier floating paper-lift shadow + top specular highlight + focus halo
    p.rect_stroke(
        dr.translate(egui::vec2(0.0, 3.0)),
        CornerRadius::same(16),
        Stroke::new(2.5_f32, theme::shadow_soft().gamma_multiply(0.85)),
        egui::StrokeKind::Outside,
    );
    if focus_t > 0.02 {
        p.rect_stroke(
            dr.expand(1.5),
            CornerRadius::same(18),
            Stroke::new(2.5_f32, theme::PURPLE().gamma_multiply(0.18 * focus_t)),
            egui::StrokeKind::Outside,
        );
    }
    p.line_segment(
        [egui::pos2(dr.left() + 16.0, dr.top() + 0.9), egui::pos2(dr.right() - 16.0, dr.top() + 0.9)],
        Stroke::new(0.9_f32, theme::specular_top()),
    );
    let _ = preset;
}

fn render_chat_workspace_bar_inner(app: &mut AppState, ui: &mut Ui) {
    let preset = app.theme_preset;
    let strip_fill = if app.has_folder {
        theme::DARK_CODE_BOX().gamma_multiply(if theme::is_light() { 0.65 } else { 0.55 })
    } else {
        theme::GLASS_FILL_ACTIVE()
    };
    egui::Frame::new()
        .fill(strip_fill)
        .corner_radius(CornerRadius { nw: 15, ne: 15, sw: 0, se: 0 })
        .inner_margin(Margin::symmetric(14, 7))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                draw_icon(
                    ui,
                    Icon::Folder,
                    13.5,
                    if app.has_folder { theme::PURPLE() } else { theme::WARNING() },
                );
                if app.has_folder {
                    let name = app
                        .root
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_else(|| "Workspace".to_string());
                    ui.label(RichText::new("Workspace").font(theme::ui_font(10.5)).color(theme::TEXT_MUTED()));
                    ui.add(
                        egui::Label::new(
                            RichText::new(name)
                                .font(theme::ui_font(11.0))
                                .strong()
                                .color(theme::TEXT_PRIMARY()),
                        )
                        .truncate(),
                    )
                    .on_hover_text(app.root.display().to_string());
                } else {
                    ui.label(
                        RichText::new("No folder selected — choose a folder so the AI can create & edit files.")
                            .font(theme::ui_font(10.5))
                            .color(theme::TEXT_BODY()),
                    );
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    let pick_lbl = if app.has_folder { "Change folder…" } else { "Choose folder…" };
                    let pick_btn = ui.add(
                        egui::Button::new(
                            RichText::new(pick_lbl)
                                .font(theme::ui_font(10.5))
                                .strong()
                                .color(if app.has_folder {
                                    theme::TEXT_PRIMARY()
                                } else if theme::is_light() {
                                    Color32::WHITE
                                } else {
                                    Color32::from_rgb(0x05, 0x26, 0x1A)
                                }),
                        )
                        .fill(if app.has_folder {
                            theme::GLASS_FILL_STRONG()
                        } else if theme::is_light() {
                            preset.accent_color()
                        } else {
                            theme::PURPLE()
                        })
                        .stroke(if app.has_folder { Stroke::new(0.7_f32, theme::GLASS_BORDER_BRIGHT()) } else { Stroke::NONE })
                        .corner_radius(CornerRadius::same(7))
                        .min_size(egui::vec2(0.0, 24.0)),
                    );
                    if pick_btn.hovered() {
                        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                    }
                    if pick_btn.clicked() {
                        if let Some(dir) = win32_snap::pick_folder("Choose AI Workspace Folder") {
                            app.open_project_folder(dir);
                        }
                    }
                    if app.has_folder {
                        let files_btn = ui.add(
                            egui::Button::new(RichText::new("Files").font(theme::ui_font(10.5)).color(theme::TEXT_MUTED()))
                                .fill(Color32::TRANSPARENT)
                                .stroke(Stroke::new(0.6_f32, theme::GLASS_BORDER()))
                                .corner_radius(CornerRadius::same(7))
                                .min_size(egui::vec2(0.0, 24.0)),
                        );
                        if files_btn.hovered() {
                            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                        }
                        if files_btn.on_hover_text("Open workspace files & editor").clicked() {
                            app.ui.drawer_open = true;
                            app.ui.drawer_tab = DrawerTab::Files;
                        }
                    }
                });
            });
        });
}

fn render_welcome_stage(app: &mut AppState, ui: &mut Ui) {
    let preset = app.theme_preset;
    let avail_h = ui.available_height().max(320.0);
    let top_space = ((avail_h - 380.0) * 0.35).clamp(24.0, 88.0);
    ui.add_space(top_space);

    // Original WinInfer folded "W" logo + crisp editorial greeting
    ui.vertical_centered(|ui| {
        let (badge_r, _) = ui.allocate_exact_size(egui::vec2(58.0, 48.0), Sense::hover());
        let hero_logo_front = if theme::is_light() { theme::BLUE() } else { theme::PURPLE() };
        paint_wininfer_logo(ui.painter(), badge_r, hero_logo_front, preset.accent_color());

        ui.add_space(10.0);
        ui.label(
            RichText::new("What are we building today?")
                .font(theme::ui_font(28.0))
                .strong()
                .color(theme::TEXT_PRIMARY()),
        );
        ui.add_space(10.0);

        // Exact-centered inline context & model pills (matching mockup!)
        let (ready, loading, model_name) = {
            let st = &app.hub.status;
            (
                st.reachable && matches!(st.state.as_str(), "ready" | "generating"),
                st.reachable && matches!(st.state.as_str(), "starting" | "loading"),
                st.model.clone(),
            )
        };
        let dot = if ready {
            theme::SUCCESS()
        } else if loading {
            theme::WARNING()
        } else {
            preset.purple_color()
        };
        let status_text = if ready {
            if model_name.is_empty() {
                "Local model ready".to_string()
            } else {
                truncate_chars(&model_name, 26)
            }
        } else if loading {
            "Warming up model…".to_string()
        } else {
            "Choose a model".to_string()
        };
        let folder_txt = if app.has_folder {
            app.root.file_name().map(|n| truncate_chars(&n.to_string_lossy(), 18)).unwrap_or_else(|| "Workspace".to_string())
        } else {
            "Open folder".to_string()
        };
        let mg = ui.painter().layout_no_wrap(status_text.clone(), theme::ui_font(11.0), theme::TEXT_BODY());
        let fg = ui.painter().layout_no_wrap(folder_txt.clone(), theme::ui_font(11.0), theme::TEXT_MUTED());
        let pills_w = (mg.size().x + 38.0) + 10.0 + (fg.size().x + 40.0);
        let lead_pad = ((ui.available_width() - pills_w) * 0.5).max(0.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 10.0;
            ui.add_space(lead_pad);

            let chip_resp = egui::Frame::new()
                .fill(theme::GLASS_FILL())
                .stroke(Stroke::new(0.8_f32, if ready { theme::SUCCESS().gamma_multiply(0.45) } else { theme::GLASS_BORDER_BRIGHT() }))
                .corner_radius(CornerRadius::same(99))
                .inner_margin(Margin::symmetric(12, 6))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        let (dr, _) = ui.allocate_exact_size(egui::vec2(7.0, 7.0), Sense::hover());
                        ui.painter().circle_filled(dr.center(), 3.2, dot);
                        ui.label(RichText::new(status_text).font(theme::ui_font(11.0)).color(theme::TEXT_BODY()));
                    });
                })
                .response
                .interact(Sense::click());
            if chip_resp.hovered() {
                ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
            }
            if chip_resp.on_hover_text("Open Model library (Ctrl+5)").clicked() {
                app.ui.mode = AppMode::Models;
                app.ui.viewing_hf_repo = false;
            }

            let folder_resp = egui::Frame::new()
                .fill(theme::GLASS_FILL())
                .stroke(Stroke::new(0.8_f32, theme::GLASS_BORDER()))
                .corner_radius(CornerRadius::same(99))
                .inner_margin(Margin::symmetric(12, 6))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 5.0;
                        draw_icon(ui, Icon::Folder, 12.0, preset.purple_color());
                        ui.label(RichText::new(folder_txt).font(theme::ui_font(11.0)).color(theme::TEXT_MUTED()));
                    });
                })
                .response
                .interact(Sense::click());
            if folder_resp.hovered() {
                ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
            }
            if folder_resp.on_hover_text("Choose folder where AI writes code (Ctrl+O)").clicked() {
                if let Some(dir) = win32_snap::pick_folder("Choose AI Workspace Folder") {
                    app.open_project_folder(dir);
                }
            }
        });
    });

    ui.add_space(26.0);

    // Interactive 2×2 Studio & Starter Cards
    let starters: [(Icon, Color32, &str, &str, &str); 4] = [
        (
            Icon::Cube,
            preset.purple_color(),
            "Build an interactive 3D scene",
            "Generate a self-contained Three.js voxel world with lighting & orbit camera",
            "Create garden.html with a colorful voxel Japanese garden in Three.js",
        ),
        (
            Icon::FileCode,
            theme::BLUE(),
            "Open & edit workspace code",
            "Browse files, edit with syntax highlighting, and review diffs side by side",
            "@open_code",
        ),
        (
            Icon::BugPlay,
            theme::WARNING(),
            "Inspect & fix issues",
            "Ask the agent to find bugs, run checks, and patch code directly in place",
            "/fix Find and fix bugs in the open workspace folder",
        ),
        (
            Icon::Globe,
            theme::SUCCESS(),
            "Discover Hugging Face models",
            "Search, compare quantization sizes, and download GGUF models on the left",
            "@open_hf",
        ),
    ];

    let total_w = ui.available_width();
    let gap = 12.0_f32;
    let card_w = ((total_w - gap) * 0.5).max(190.0);
    for row in starters.chunks(2) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            for &(ic, ic_col, title, desc, action_key) in row {
                let (rect, resp) = ui.allocate_exact_size(egui::vec2(card_w, 102.0), Sense::click());
                let hov = ui.ctx().animate_bool_with_time(
                    ui.id().with(("ag_welcome_card", title)),
                    resp.hovered(),
                    0.13,
                );
                // Two-tier paper-lift drop shadow + soft icon-tinted hover halo
                ui.painter().rect_filled(
                    rect.translate(egui::vec2(0.0, 3.0 + hov * 2.0)),
                    CornerRadius::same(16),
                    theme::shadow_soft().gamma_multiply(0.50 + 0.35 * hov),
                );
                if hov > 0.02 {
                    ui.painter().rect_filled(rect.expand(1.5), CornerRadius::same(16), ic_col.gamma_multiply(0.07 * hov));
                }
                let fill = lerp_color(theme::GLASS_FILL(), theme::GLASS_FILL_STRONG(), hov * 0.45);
                let stroke = lerp_color(theme::GLASS_BORDER(), ic_col.gamma_multiply(0.55), hov);
                ui.painter().rect_filled(rect, CornerRadius::same(16), fill);
                ui.painter().rect_stroke(rect, CornerRadius::same(16), Stroke::new(0.9_f32, stroke), egui::StrokeKind::Inside);
                // Delicate 1px top specular catchlight
                ui.painter().line_segment(
                    [egui::pos2(rect.left() + 14.0, rect.top() + 0.8), egui::pos2(rect.right() - 14.0, rect.top() + 0.8)],
                    Stroke::new(0.85_f32, theme::specular_top().gamma_multiply(0.75 + 0.25 * hov)),
                );

                // 3D-shaded colorful card icon tile + hover glow behind it
                let icon_box = Rect::from_min_size(rect.min + egui::vec2(14.0, 22.0), egui::vec2(48.0, 48.0));
                if hov > 0.02 {
                    ui.painter().circle_filled(icon_box.center(), 30.0, ic_col.gamma_multiply(0.10 * hov));
                }
                paint_starter_art(ui.painter(), icon_box, ic, ic_col);

                // Title + description
                let text_x = icon_box.right() + 14.0;
                let text_w = (rect.right() - text_x - 28.0).max(80.0);
                ui.painter().text(
                    egui::pos2(text_x, rect.top() + 23.0),
                    egui::Align2::LEFT_TOP,
                    title,
                    theme::ui_font(13.2),
                    theme::TEXT_PRIMARY(),
                );
                let desc_galley = ui.painter().layout(
                    desc.to_string(),
                    theme::ui_font(11.0),
                    lerp_color(theme::TEXT_MUTED(), theme::TEXT_BODY(), hov * 0.65),
                    text_w,
                );
                ui.painter().galley(egui::pos2(text_x, rect.top() + 44.0), desc_galley, theme::TEXT_MUTED());

                // Top-right diagonal arrow nudge on hover
                ui.painter().text(
                    egui::pos2(rect.right() - 14.0 + hov * 2.0, rect.top() + 14.0 - hov * 2.0),
                    egui::Align2::RIGHT_TOP,
                    "↗",
                    theme::ui_font(12.5),
                    lerp_color(theme::TEXT_DIM(), theme::PURPLE(), hov),
                );

                if resp.hovered() {
                    ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                }
                if resp.clicked() {
                    match action_key {
                        "@open_code" => {
                            if app.has_folder {
                                app.ui.drawer_open = true;
                                app.ui.drawer_tab = DrawerTab::Files;
                            } else if let Some(dir) = win32_snap::pick_folder("Open Workspace Folder") {
                                app.open_project_folder(dir);
                                app.ui.drawer_open = true;
                                app.ui.drawer_tab = DrawerTab::Files;
                            }
                        }
                        "@open_hf" => {
                            app.ui.sidebar_open = true;
                            app.ui.sidebar_tab = SidebarTab::HuggingFace;
                        }
                        prompt => {
                            app.chat_input = prompt.to_string();
                            ui.ctx().memory_mut(|m| m.request_focus(egui::Id::new("ag_chat_composer")));
                        }
                    }
                }
            }
        });
        ui.add_space(gap);
    }

    // Quick Studio Launch Chips
    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(8.0, 8.0);
        let quick: [(Icon, &str, AppMode); 3] = [
            (Icon::Image, "Image Studio", AppMode::Image),
            (Icon::Video, "Video Studio", AppMode::Video),
            (Icon::Cube, "3D Studio", AppMode::Model3d),
        ];
        ui.label(RichText::new("Jump to").font(theme::ui_font(10.5)).color(theme::TEXT_DIM()));
        for (ic, lbl, target) in quick {
            let r = egui::Frame::new()
                .fill(theme::GLASS_FILL())
                .stroke(Stroke::new(0.75_f32, theme::GLASS_BORDER()))
                .corner_radius(CornerRadius::same(99))
                .inner_margin(Margin::symmetric(12, 6))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 5.0;
                        draw_icon(ui, ic, 11.5, preset.purple_color());
                        ui.label(RichText::new(lbl).font(theme::ui_font(11.0)).color(theme::TEXT_BODY()));
                    });
                })
                .response
                .interact(Sense::click());
            if r.hovered() {
                ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                ui.painter().rect_stroke(r.rect, CornerRadius::same(8), Stroke::new(0.8_f32, preset.purple_color().gamma_multiply(0.55)), egui::StrokeKind::Inside);
            }
            if r.clicked() {
                app.ui.mode = target;
                app.ui.viewing_hf_repo = false;
            }
        }
        if !app.ui.saved_chats.is_empty() {
            let first_title = truncate_chars(&app.ui.saved_chats[0].title, 26);
            let r = egui::Frame::new()
                .fill(theme::GLASS_FILL())
                .stroke(Stroke::new(0.75_f32, theme::GLASS_BORDER()))
                .corner_radius(CornerRadius::same(99))
                .inner_margin(Margin::symmetric(12, 6))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 5.0;
                        draw_icon(ui, Icon::History, 11.5, theme::TEXT_MUTED());
                        ui.label(RichText::new(format!("Resume: {first_title}")).font(theme::ui_font(11.0)).color(theme::TEXT_MUTED()));
                    });
                })
                .response
                .interact(Sense::click());
            if r.hovered() {
                ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
            }
            if r.clicked() {
                let saved = app.ui.saved_chats.remove(0);
                app.chat_history = saved.messages;
                app.agent_changed_files = saved.changed_files;
                app.agent_fresh = false;
            }
        }
    });
}

fn render_plan_steps(app: &AppState, ui: &mut Ui) {
    if app.plan_steps.is_empty() {
        return;
    }
    ui.add_space(6.0);
    let scount = app.plan_steps.len();
    for (si, step) in app.plan_steps.iter().enumerate() {
        let last_step = si + 1 == scount;
        ui.horizontal_top(|ui| {
            let (ir, _) = ui.allocate_exact_size(egui::vec2(18.0, 22.0), Sense::hover());
            let dc = egui::pos2(ir.center().x, ir.top() + 8.0);
            if !last_step {
                ui.painter().line_segment(
                    [egui::pos2(dc.x, dc.y + 9.0), egui::pos2(dc.x, ir.bottom() + 14.0)],
                    Stroke::new(1.0_f32, theme::timeline_line()),
                );
            }
            match step.state {
                StepState::Done => {
                    ui.painter().circle_filled(dc, 7.0, theme::FOCUS_OK_DOT);
                    paint_icon(ui.painter(), Rect::from_center_size(dc, egui::vec2(9.5, 9.5)), Icon::Check, theme::SUCCESS_DARK_TEXT);
                }
                StepState::Running => {
                    ui.painter().circle_filled(dc, 7.0, theme::WARNING());
                    paint_icon(
                        ui.painter(),
                        Rect::from_center_size(dc, egui::vec2(9.5, 9.5)),
                        if app.permission.is_some() { Icon::Pause } else { Icon::Loader },
                        theme::FOCUS_ACCEPT_FG,
                    );
                }
                StepState::Pending => {
                    ui.painter().circle_stroke(dc, 6.5, Stroke::new(1.0_f32, theme::timeline_line()));
                }
            }
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 1.0;
                ui.label(RichText::new(&step.title).font(theme::ui_font(12.0)).color(if step.state == StepState::Pending { theme::TEXT_MUTED() } else { theme::TEXT_PRIMARY() }));
                ui.label(RichText::new(&step.tool_detail).font(theme::code_font(10.0)).color(if step.state == StepState::Running { theme::WARNING() } else { theme::TEXT_MUTED() }));
            });
        });
    }
}

fn render_permission_card(app: &mut AppState, ui: &mut Ui, ctx: &egui::Context) {
    let Some(perm) = app.permission.clone() else {
        return;
    };
    let preset = app.theme_preset;
    let mut decision: Option<PermissionDecision> = None;
    ui.add_space(6.0);
    egui::Frame::new()
        .fill(theme::GLASS_FILL_STRONG())
        .stroke(Stroke::new(0.9_f32, theme::WARNING().gamma_multiply(0.6)))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::same(12))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                draw_icon(ui, Icon::ShieldLock, 14.0, theme::WARNING());
                ui.label(RichText::new("Approve action").font(theme::ui_font(12.5)).strong().color(theme::TEXT_PRIMARY()));
            });
            ui.label(RichText::new(&perm.reason).font(theme::ui_font(11.0)).color(theme::TEXT_MUTED()));
            ui.add_space(6.0);
            egui::Frame::new()
                .fill(theme::DARK_CODE_BOX())
                .stroke(Stroke::new(0.6_f32, theme::GLASS_BORDER()))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(10, 7))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(&perm.command).font(theme::code_font(11.0)).color(theme::TEXT_PRIMARY()));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if icon_button(
                                ui, Icon::Copy, 18.0, 11.0,
                                Color32::TRANSPARENT, theme::GLASS_FILL_HOVER(), Stroke::NONE, theme::TEXT_MUTED(), 4.0,
                            )
                            .clicked()
                            {
                                ctx.copy_text(perm.command.clone());
                            }
                        });
                    });
                });
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                if ui
                    .add(
                        egui::Button::new(RichText::new("Allow once").font(theme::ui_font(11.5)).strong().color(theme::ACCENT_PILL_TEXT()))
                            .fill(preset.accent_color())
                            .stroke(Stroke::NONE)
                            .corner_radius(CornerRadius::same(8))
                            .min_size(egui::vec2(88.0, 28.0)),
                    )
                    .clicked()
                {
                    decision = Some(PermissionDecision::AllowOnce);
                }
                if ui
                    .add(
                        egui::Button::new(RichText::new("Deny").font(theme::ui_font(11.5)).color(theme::REMOVED()))
                            .fill(theme::GLASS_FILL())
                            .stroke(Stroke::new(0.7_f32, theme::GLASS_BORDER()))
                            .corner_radius(CornerRadius::same(8))
                            .min_size(egui::vec2(64.0, 28.0)),
                    )
                    .clicked()
                {
                    decision = Some(PermissionDecision::Deny);
                }
            });
        });
    if let Some(d) = decision {
        let (run, st) = apply_permission_decision(d);
        app.agent_status = st;
        app.permission = None;
        if run {
            app.denied_perm = None;
            if let Some(action) = app.pending_agent_tool.take() {
                app.start_agent_action(action);
            }
        } else {
            app.denied_perm = Some(perm);
        }
    }
}

fn render_pending_edits_inline(app: &mut AppState, ui: &mut Ui) {
    if app.pending_hunks.is_empty() {
        return;
    }
    let (n_files, n_add, n_rem) = hunk_totals(&app.pending_hunks);
    let mut accept = false;
    let mut reject = false;
    let mut review = false;
    ui.add_space(6.0);
    egui::Frame::new()
        .fill(theme::GLASS_FILL_ACTIVE())
        .stroke(Stroke::new(0.8_f32, app.theme_preset.purple_color().gamma_multiply(0.6)))
        .corner_radius(CornerRadius::same(11))
        .inner_margin(Margin::symmetric(12, 8))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                draw_icon(ui, Icon::Sparkles, 13.0, app.theme_preset.purple_color());
                ui.label(
                    RichText::new(format!("{} pending edit{} across {n_files} {}", app.pending_hunks.len(), if app.pending_hunks.len() == 1 { "" } else { "s" }, plural_files(n_files)))
                        .font(theme::ui_font(11.5))
                        .color(theme::TEXT_PRIMARY()),
                );
                ui.label(RichText::new(format!("+{n_add}")).font(theme::code_font(10.5)).color(theme::SUCCESS()));
                if n_rem > 0 {
                    ui.label(RichText::new(format!("-{n_rem}")).font(theme::code_font(10.5)).color(theme::REMOVED()));
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui
                        .add(
                            egui::Button::new(RichText::new("Accept all").font(theme::ui_font(10.5)).strong().color(theme::SUCCESS_DARK_TEXT))
                                .fill(theme::SUCCESS())
                                .corner_radius(CornerRadius::same(7)),
                        )
                        .clicked()
                    {
                        accept = true;
                    }
                    if ui.button(RichText::new("Review").font(theme::ui_font(10.5))).clicked() {
                        review = true;
                    }
                    if ui.button(RichText::new("Reject").font(theme::ui_font(10.5)).color(theme::REMOVED())).clicked() {
                        reject = true;
                    }
                });
            });
        });
    if accept {
        app.accept_all_hunks();
    } else if reject {
        app.reject_all_hunks();
    } else if review {
        app.ui.drawer_open = true;
        app.ui.drawer_tab = DrawerTab::Changes;
    }
}

fn render_composer_slash_picker(app: &mut AppState, ui: &mut Ui, chat_id: egui::Id) {
    let preset = app.theme_preset;
    let q = app.chat_input.trim().to_ascii_lowercase();
    let built_ins = [
        ("/fix ", "Fix bugs in the open workspace folder"),
        ("/explain ", "Summarize how the code works"),
        ("/test ", "Run checks and write missing tests"),
        ("/commit ", "Review changes and draft a commit"),
    ];
    let skill_list = app.skills.clone();
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(6.0, 4.0);
        for (cmd, hint) in built_ins {
            if cmd.starts_with(&q)
                && ui
                    .add(
                        egui::Button::new(RichText::new(cmd.trim()).font(theme::code_font(10.5)).color(theme::PURPLE()))
                            .fill(theme::GLASS_FILL())
                            .stroke(Stroke::new(0.7_f32, theme::GLASS_BORDER_BRIGHT()))
                            .corner_radius(CornerRadius::same(8)),
                    )
                    .on_hover_text(hint)
                    .clicked()
            {
                app.chat_input = cmd.to_string();
                ui.ctx().memory_mut(|m| m.request_focus(chat_id));
            }
        }
        for s in &skill_list {
            let cmd = format!("/{} ", s.id);
            if cmd.to_ascii_lowercase().starts_with(&q) || format!("/{}", s.name.to_ascii_lowercase()).starts_with(&q) {
                let on = app.enabled_skills.contains(&s.id) || s.always;
                let lbl = if on { format!("● /{}", s.id) } else { format!("/{}", s.id) };
                if ui
                    .add(
                        egui::Button::new(RichText::new(lbl).font(theme::code_font(10.5)).color(if on { theme::SUCCESS() } else { preset.purple_color() }))
                            .fill(if on { theme::GLASS_FILL_SELECTED() } else { theme::GLASS_FILL() })
                            .stroke(Stroke::new(0.7_f32, if on { theme::SUCCESS().gamma_multiply(0.45) } else { preset.purple_color().gamma_multiply(0.35) }))
                            .corner_radius(CornerRadius::same(8)),
                    )
                    .on_hover_text(format!("{} (skill)\n{}", s.name, s.description))
                    .clicked()
                {
                    app.chat_input = cmd;
                    ui.ctx().memory_mut(|m| m.request_focus(chat_id));
                }
            }
        }
    });
}

fn render_composer_body(app: &mut AppState, ui: &mut Ui, chat_id: egui::Id, focused: bool) {
    let preset = app.theme_preset;
    let mut skills_anchor: Option<Rect> = None;
    let mut skills_btn_clicked = false;
    {
        {
            ui.set_width(ui.available_width());
            let enter_send = focused
                && ui.input(|i| !i.modifiers.shift && !i.modifiers.ctrl && i.key_pressed(Key::Enter))
                && ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, Key::Enter));
            if enter_send && !app.chat_input.trim().is_empty() && app.active_stream_rx.is_none() {
                app.send_chat();
            }
            ui.add(
                TextEdit::multiline(&mut app.chat_input)
                    .id(chat_id)
                    .desired_rows(2)
                    .frame(false)
                    .font(theme::ui_font(13.0))
                    .text_color(theme::TEXT_PRIMARY())
                    .desired_width(f32::INFINITY)
                    .hint_text(
                        RichText::new("Ask anything, or describe what to build… (Enter to send)")
                            .font(theme::ui_font(13.0))
                            .color(theme::TEXT_DIM()),
                    ),
            );
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;

                // Build / Plan sleek segmented pill (white elevated thumb in Light mode!)
                egui::Frame::new()
                    .fill(theme::DARK_CODE_BOX())
                    .stroke(Stroke::new(0.6_f32, theme::GLASS_BORDER()))
                    .corner_radius(CornerRadius::same(9))
                    .inner_margin(Margin::same(2))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 2.0;
                            for (lbl, mode) in [("Build", AgentMode::Act), ("Plan", AgentMode::Plan)] {
                                let sel = app.agent_mode == mode;
                                let bg = if sel {
                                    if theme::is_light() { Color32::WHITE } else { theme::GLASS_FILL_SELECTED() }
                                } else {
                                    Color32::TRANSPARENT
                                };
                                let fg = if sel { theme::PURPLE() } else { theme::TEXT_MUTED() };
                                if ui
                                    .add(
                                        egui::Button::new(RichText::new(lbl).font(theme::ui_font(10.5)).color(fg))
                                            .fill(bg)
                                            .stroke(if sel { Stroke::new(0.6_f32, theme::GLASS_BORDER_BRIGHT()) } else { Stroke::NONE })
                                            .corner_radius(CornerRadius::same(7))
                                            .min_size(egui::vec2(44.0, 23.0)),
                                    )
                                    .clicked()
                                {
                                    app.agent_mode = mode;
                                }
                            }
                        });
                    });

                // Workspace folder selector pill right inside Chat composer (just like Antigravity!)
                let comp_folder = if app.has_folder {
                    app.root
                        .file_name()
                        .map(|n| truncate_chars(&n.to_string_lossy(), 13))
                        .unwrap_or_else(|| "Folder".to_string())
                } else {
                    "Folder".to_string()
                };
                let folder_tip = if app.has_folder {
                    format!("AI writes code in:\n{}\nClick to change folder", app.root.display())
                } else {
                    "Choose the folder where the AI writes and edits code".to_string()
                };
                let f_resp = egui::Frame::new()
                    .fill(if app.has_folder { theme::GLASS_FILL_SELECTED() } else { theme::DARK_CODE_BOX() })
                    .stroke(Stroke::new(0.6_f32, if app.has_folder { preset.accent_color().gamma_multiply(0.35) } else { theme::GLASS_BORDER() }))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::symmetric(8, 4))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            draw_icon(ui, Icon::Folder, 11.5, if app.has_folder { theme::PURPLE() } else { theme::TEXT_MUTED() });
                            ui.label(RichText::new(comp_folder).font(theme::ui_font(10.5)).color(if app.has_folder { theme::TEXT_PRIMARY() } else { theme::TEXT_MUTED() }));
                        });
                    })
                    .response
                    .interact(Sense::click());
                if f_resp.hovered() {
                    ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                }
                if f_resp.on_hover_text(folder_tip).clicked() {
                    if let Some(dir) = win32_snap::pick_folder("Choose AI Workspace Folder") {
                        app.open_project_folder(dir);
                    }
                }

                // Inline Skills picker pill right next to the folder pill
                let active_skill_count = app
                    .skills
                    .iter()
                    .filter(|s| s.always || app.enabled_skills.contains(&s.id))
                    .count();
                let sk_lbl = if active_skill_count > 0 {
                    format!("Skills · {active_skill_count}")
                } else {
                    "Skills".to_string()
                };
                let sk_open = app.ui.show_skills_popover;
                let sk_on = sk_open || active_skill_count > 0;
                let sk_resp = egui::Frame::new()
                    .fill(if sk_on { theme::GLASS_FILL_SELECTED() } else { theme::DARK_CODE_BOX() })
                    .stroke(Stroke::new(
                        0.6_f32,
                        if sk_open {
                            preset.accent_color().gamma_multiply(0.70)
                        } else if active_skill_count > 0 {
                            preset.purple_color().gamma_multiply(0.40)
                        } else {
                            theme::GLASS_BORDER()
                        },
                    ))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::symmetric(8, 4))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            draw_icon(ui, Icon::Sparkles, 11.5, if sk_on { preset.purple_color() } else { theme::TEXT_MUTED() });
                            ui.label(RichText::new(sk_lbl).font(theme::ui_font(10.5)).color(if sk_on { theme::TEXT_PRIMARY() } else { theme::TEXT_MUTED() }));
                        });
                    })
                    .response
                    .interact(Sense::click());
                skills_anchor = Some(sk_resp.rect);
                if sk_resp.hovered() {
                    ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                }
                if sk_resp.on_hover_text("Toggle agent skills or insert /<skill> commands").clicked() {
                    app.ui.show_skills_popover = !app.ui.show_skills_popover;
                    skills_btn_clicked = true;
                }

                // Quiet toggle chips: Full | Ctx | Think
                let compact_bar = ui.available_width() < 420.0;
                for (lbl, active, tip, target) in [
                    ("Full", app.full_access, "Full workspace access: execute writes, edits & commands without prompting", 0u8),
                    ("Ctx", app.attach_file_ctx, "Attach open file and workspace map", 1u8),
                    ("Think", app.think_mode, "Enable <think> reasoning preamble (off = faster direct output)", 2u8),
                ] {
                    if compact_bar && target != 0 {
                        continue;
                    }
                    if ui
                        .add(
                            egui::Button::new(RichText::new(lbl).font(theme::ui_font(10.5)).color(if active { theme::PURPLE() } else { theme::TEXT_MUTED() }))
                                .fill(if active { theme::GLASS_FILL_SELECTED() } else { Color32::TRANSPARENT })
                                .stroke(Stroke::NONE)
                                .corner_radius(CornerRadius::same(8))
                                .min_size(egui::vec2(0.0, 24.0)),
                        )
                        .on_hover_text(tip)
                        .clicked()
                    {
                        match target {
                            0 => app.full_access = !app.full_access,
                            1 => app.attach_file_ctx = !app.attach_file_ctx,
                            _ => app.think_mode = !app.think_mode,
                        }
                    }
                }

                // Quick model selector with live status dot + Load / Unload button
                let (m_ready, m_loading) = {
                    let st = &app.hub.status;
                    (
                        st.reachable && matches!(st.state.as_str(), "ready" | "generating"),
                        st.reachable && matches!(st.state.as_str(), "starting" | "loading"),
                    )
                };
                let md = if m_ready {
                    theme::SUCCESS()
                } else if m_loading {
                    theme::WARNING()
                } else {
                    theme::TEXT_DIM()
                };
                let (dr, _) = ui.allocate_exact_size(egui::vec2(7.0, 7.0), Sense::hover());
                ui.painter().circle_filled(dr.center(), 3.0, md);
                let short_model = if app.selected_model.contains("Q4_K_M") {
                    "Qwen4 Q4_K_M".to_string()
                } else {
                    truncate_chars(&app.selected_model, 14)
                };
                let combo_w = if ui.available_width() < 260.0 { 92.0 } else { 116.0 };
                egui::ComboBox::from_id_salt("ag_composer_model")
                    .selected_text(RichText::new(short_model).font(theme::ui_font(10.5)))
                    .width(combo_w)
                    .show_ui(ui, |ui| {
                        let locals = app.hub.local_models.clone();
                        for m in locals.iter().filter(|x| x.role == "model" || x.role == "shard") {
                            if m.compat == "unsupported" {
                                ui.add_enabled(false, egui::Button::new(truncate_chars(&m.id, 28)));
                                continue;
                            }
                            if ui
                                .selectable_value(&mut app.selected_model, m.id.clone(), format!("{} [{}]", truncate_chars(&m.id, 28), m.fit))
                                .clicked()
                            {
                                app.hub.load_local(m);
                            }
                        }
                        ui.separator();
                        if m_ready {
                            if ui.button("Unload current model").clicked() {
                                app.hub.post_control("/control/stop", serde_json::json!({}));
                            }
                        } else if m_loading {
                            if ui.button("Stop loading").clicked() {
                                app.hub.post_control("/control/stop", serde_json::json!({}));
                            }
                        } else if ui.button("Load selected model").clicked() {
                            load_selected_or_first(app);
                        }
                        if ui.button("Open Model Loader…").clicked() {
                            app.ui.mode = AppMode::Models;
                            app.ui.viewing_hf_repo = false;
                        }
                    });

                // Explicit Load / Unload / Stop button directly in the Chat composer
                let (lu_lbl, lu_bg, lu_fg, lu_stroke, lu_tip) = if m_ready {
                    (
                        "Unload",
                        theme::GLASS_FILL_STRONG(),
                        theme::REMOVED(),
                        Stroke::new(0.7_f32, theme::REMOVED().gamma_multiply(0.50)),
                        "Unload the running model from memory",
                    )
                } else if m_loading {
                    (
                        "Stop",
                        theme::WARNING().gamma_multiply(0.14),
                        theme::WARNING(),
                        Stroke::new(0.7_f32, theme::WARNING().gamma_multiply(0.50)),
                        "Cancel model loading",
                    )
                } else {
                    (
                        "Load",
                        preset.accent_color().gamma_multiply(if theme::is_light() { 0.14 } else { 0.22 }),
                        theme::PURPLE(),
                        Stroke::new(0.7_f32, theme::PURPLE().gamma_multiply(0.55)),
                        "Load the selected local model",
                    )
                };
                let lu_btn = ui.add(
                    egui::Button::new(
                        RichText::new(lu_lbl)
                            .font(theme::ui_font(10.5))
                            .strong()
                            .color(lu_fg),
                    )
                    .fill(lu_bg)
                    .stroke(lu_stroke)
                    .corner_radius(CornerRadius::same(8))
                    .min_size(egui::vec2(52.0, 24.0)),
                );
                if lu_btn.hovered() {
                    ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                }
                if lu_btn.on_hover_text(lu_tip).clicked() {
                    if m_ready || m_loading {
                        app.hub.post_control("/control/stop", serde_json::json!({}));
                    } else {
                        load_selected_or_first(app);
                    }
                }

                // Right: Send / Stop rounded-square vibrant button (matches mockup!)
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if app.active_stream_rx.is_some() {
                        if icon_button(
                            ui, Icon::Stop, 34.0, 13.0,
                            theme::CLOSE_HOVER, theme::REMOVED_STRIPE, Stroke::NONE, Color32::WHITE, 10.0,
                        )
                        .on_hover_text("Stop generation")
                        .clicked()
                        {
                            app.cancel_agent();
                        }
                    } else if icon_button(
                        ui, Icon::ArrowUp, 36.0, 15.5,
                        if theme::is_light() { preset.accent_color() } else { theme::PURPLE() },
                        if theme::is_light() { Color32::from_rgb(0x06, 0x5F, 0x46) } else { Color32::from_rgb(0x6E, 0xE7, 0xB7) },
                        Stroke::NONE,
                        if theme::is_light() { Color32::WHITE } else { Color32::from_rgb(0x05, 0x26, 0x1A) },
                        11.0,
                    )
                    .on_hover_text("Send (Enter)")
                    .clicked()
                    {
                        app.send_chat();
                    }
                });
            });
        }
    }

    if app.ui.show_skills_popover {
        if let Some(anchor) = skills_anchor {
            render_skills_popover(app, ui.ctx(), anchor, chat_id, skills_btn_clicked);
        }
    }
}

fn load_selected_or_first(app: &mut AppState) {
    let picked = app
        .hub
        .local_models
        .iter()
        .find(|m| (m.role == "model" || m.role == "shard") && m.compat != "unsupported" && m.id == app.selected_model)
        .or_else(|| {
            app.hub
                .local_models
                .iter()
                .find(|m| (m.role == "model" || m.role == "shard") && m.compat != "unsupported")
        })
        .cloned();
    if let Some(m) = picked {
        app.selected_model = m.id.clone();
        app.hub.load_local(&m);
    } else {
        app.hub.refresh_local_models();
        app.ui.mode = AppMode::Models;
        app.ui.models_browse_tab = false;
        app.ui.viewing_hf_repo = false;
    }
}

fn render_skills_popover(
    app: &mut AppState,
    ctx: &egui::Context,
    anchor: Rect,
    chat_id: egui::Id,
    just_opened: bool,
) {
    let preset = app.theme_preset;
    let pop_w = 328.0_f32;
    let pop_h_est = 310.0_f32;
    let screen = ctx.screen_rect();
    let x = anchor.left().clamp(12.0, (screen.right() - pop_w - 12.0).max(12.0));
    let y = (anchor.top() - pop_h_est - 10.0).max(theme::TITLE_BAR_H + 12.0);
    let area_resp = egui::Area::new(egui::Id::new("ag_skills_popover"))
        .order(egui::Order::Foreground)
        .fixed_pos(egui::pos2(x, y))
        .show(ctx, |ui| {
            egui::Frame::new()
                .fill(theme::GLASS_FILL())
                .stroke(Stroke::new(0.9_f32, theme::GLASS_BORDER_BRIGHT()))
                .corner_radius(CornerRadius::same(14))
                .inner_margin(Margin::same(12))
                .show(ui, |ui| {
                    ui.set_width(pop_w - 24.0);
                    ui.spacing_mut().item_spacing.y = 8.0;
                    ui.horizontal(|ui| {
                        draw_icon(ui, Icon::Sparkles, 14.0, preset.purple_color());
                        ui.label(RichText::new("Skills & Rules").font(theme::ui_font(12.5)).strong().color(theme::TEXT_PRIMARY()));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if icon_button(
                                ui, Icon::Close, 20.0, 10.0,
                                Color32::TRANSPARENT, theme::GLASS_FILL_HOVER(), Stroke::NONE, theme::TEXT_MUTED(), 5.0,
                            )
                            .clicked()
                            {
                                app.ui.show_skills_popover = false;
                            }
                        });
                    });
                    let all_skills = app.skills.clone();
                    let mut save_enabled = false;
                    ScrollArea::vertical()
                        .id_salt("ag_skills_pop_scroll")
                        .max_height(210.0)
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing.y = 6.0;
                            for s in &all_skills {
                                let enabled = app.enabled_skills.contains(&s.id) || s.always;
                                egui::Frame::new()
                                    .fill(if enabled { theme::GLASS_FILL_SELECTED() } else { theme::DARK_CODE_BOX() })
                                    .stroke(Stroke::new(0.7_f32, if enabled { preset.accent_color().gamma_multiply(0.45) } else { theme::GLASS_BORDER() }))
                                    .corner_radius(CornerRadius::same(10))
                                    .inner_margin(Margin::symmetric(10, 7))
                                    .show(ui, |ui| {
                                        ui.set_width(ui.available_width());
                                        ui.horizontal(|ui| {
                                            ui.label(RichText::new(&s.name).font(theme::ui_font(11.5)).strong().color(theme::TEXT_PRIMARY()));
                                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                                let mut on = enabled;
                                                if ui
                                                    .add_enabled(
                                                        !s.always,
                                                        egui::Button::new(
                                                            RichText::new(if on { "On" } else { "Off" })
                                                                .font(theme::ui_font(9.5))
                                                                .strong()
                                                                .color(if on { theme::ACCENT_PILL_TEXT() } else { theme::TEXT_MUTED() }),
                                                        )
                                                        .fill(if on { preset.accent_color() } else { theme::GLASS_FILL_STRONG() })
                                                        .stroke(Stroke::NONE)
                                                        .corner_radius(CornerRadius::same(99))
                                                        .min_size(egui::vec2(34.0, 20.0)),
                                                    )
                                                    .clicked()
                                                {
                                                    on = !on;
                                                    if on {
                                                        app.enabled_skills.insert(s.id.clone());
                                                    } else {
                                                        app.enabled_skills.remove(&s.id);
                                                    }
                                                    save_enabled = true;
                                                }
                                                if ui
                                                    .add(
                                                        egui::Button::new(RichText::new(format!("/{}", s.id)).font(theme::code_font(9.5)).color(preset.purple_color()))
                                                            .fill(Color32::TRANSPARENT)
                                                            .stroke(Stroke::new(0.6_f32, preset.purple_color().gamma_multiply(0.35)))
                                                            .corner_radius(CornerRadius::same(6)),
                                                    )
                                                    .on_hover_text("Insert slash command into message")
                                                    .clicked()
                                                {
                                                    let prefix = format!("/{} ", s.id);
                                                    if !app.chat_input.starts_with(&prefix) {
                                                        app.chat_input = format!("{prefix}{}", app.chat_input);
                                                    }
                                                    app.ui.show_skills_popover = false;
                                                    ctx.memory_mut(|m| m.request_focus(chat_id));
                                                }
                                            });
                                        });
                                        if !s.description.is_empty() {
                                            ui.label(RichText::new(truncate_chars(&s.description, 88)).font(theme::ui_font(9.8)).color(theme::TEXT_MUTED()));
                                        }
                                    });
                            }
                        });
                    if save_enabled {
                        let mut list: Vec<String> = app.enabled_skills.iter().cloned().collect();
                        list.sort();
                        app.settings.set("chat.enabled_skills", list.join(","));
                    }
                    ui.horizontal(|ui| {
                        if ui
                            .add(
                                egui::Button::new(RichText::new("Manage & Create Skills…").font(theme::ui_font(10.5)).color(theme::PURPLE()))
                                    .fill(theme::GLASS_FILL_STRONG())
                                    .stroke(Stroke::new(0.7_f32, theme::GLASS_BORDER_BRIGHT()))
                                    .corner_radius(CornerRadius::same(8))
                                    .min_size(egui::vec2(ui.available_width(), 28.0)),
                            )
                            .clicked()
                        {
                            app.ui.show_skills_popover = false;
                            app.ui.mode = AppMode::Skills;
                            app.ui.viewing_hf_repo = false;
                        }
                    });
                });
        });
    let pop_rect = area_resp.response.rect;
    ui_shadow_outline(ctx, pop_rect, 14);
    if !just_opened && ctx.input(|i| i.pointer.any_pressed()) {
        if let Some(pos) = ctx.input(|i| i.pointer.interact_pos()) {
            if !pop_rect.contains(pos) && !anchor.contains(pos) {
                app.ui.show_skills_popover = false;
            }
        }
    }
}

fn ui_shadow_outline(ctx: &egui::Context, rect: Rect, radius: u8) {
    ctx.layer_painter(egui::LayerId::new(egui::Order::Middle, egui::Id::new("ag_pop_shadow")))
        .rect_stroke(
            rect.translate(egui::vec2(0.0, 4.0)),
            CornerRadius::same(radius),
            Stroke::new(3.0_f32, theme::shadow_soft()),
            egui::StrokeKind::Outside,
        );
}

// ════════════════════════════════════════════════════════════════════════════════════════════
// Image Generation Studio
// ════════════════════════════════════════════════════════════════════════════════════════════

fn render_image_studio(app: &mut AppState, ui: &mut Ui) {
    let preset = app.theme_preset;
    let total_w = ui.available_width();
    let col_w = (total_w - 48.0).clamp(280.0, 920.0);
    let pad = ((total_w - col_w) * 0.5).max(24.0);

    ScrollArea::vertical()
        .id_salt("ag_img_studio_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
        egui::Frame::new()
            .inner_margin(Margin { left: 0, right: 0, top: 24, bottom: 40 })
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 0.0;
                ui.add_space(pad);
                ui.vertical(|ui| {
                ui.set_width(col_w);
                ui.spacing_mut().item_spacing.y = 14.0;

                // Header
                ui.horizontal(|ui| {
                    let (ib, _) = ui.allocate_exact_size(egui::vec2(36.0, 36.0), Sense::hover());
                    ui.painter().rect_filled(ib, CornerRadius::same(10), preset.accent_color().gamma_multiply(0.14));
                    paint_icon(ui.painter(), Rect::from_center_size(ib.center(), egui::vec2(19.0, 19.0)), Icon::Image, preset.accent_color());
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 1.0;
                        ui.label(RichText::new("Image Studio").font(theme::ui_font(22.0)).strong().color(theme::TEXT_PRIMARY()));
                        ui.label(RichText::new("Compose prompts, tune aspect ratio & sampling, and dispatch to a local diffusion server.").font(theme::ui_font(11.5)).color(theme::TEXT_MUTED()));
                    });
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let hf_btn = ui.add(
                            egui::Button::new(RichText::new("Browse Image Models").font(theme::ui_font(11.0)).strong().color(theme::TEXT_PRIMARY()))
                                .fill(theme::GLASS_FILL())
                                .stroke(Stroke::new(0.8_f32, theme::GLASS_BORDER_BRIGHT()))
                                .corner_radius(CornerRadius::same(9))
                                .min_size(egui::vec2(0.0, 32.0)),
                        );
                        if hf_btn.hovered() {
                            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                        }
                        if hf_btn.clicked() {
                            app.ui.sidebar_open = true;
                            app.ui.sidebar_tab = SidebarTab::HuggingFace;
                            app.ui.hf_modality = HfModality::Image;
                            app.hub.hf_query = "flux gguf".to_string();
                            app.hub.search_hf();
                        }
                    });
                });

                // Dynamic Precision Dot-Matrix Preview Canvas (morphs to chosen aspect ratio!)
                let aspects = [("1:1", 1024, 1024), ("16:9", 1280, 720), ("9:16", 720, 1280), ("4:3", 1152, 864), ("3:2", 1216, 832)];
                let (ar_lbl, pw, ph) = aspects[app.ui.img_aspect.min(aspects.len() - 1)];
                let (stage_r, _) = ui.allocate_exact_size(egui::vec2(col_w, 224.0), Sense::hover());
                let sp = ui.painter();
                sp.rect_filled(stage_r, CornerRadius::same(18), theme::DARK_CODE_BOX());
                sp.rect_stroke(stage_r, CornerRadius::same(18), Stroke::new(0.85_f32, theme::GLASS_BORDER_BRIGHT()), egui::StrokeKind::Inside);
                let step = 22.0_f32;
                let mut gx = stage_r.left() + 16.0;
                while gx < stage_r.right() - 12.0 {
                    let mut gy = stage_r.top() + 16.0;
                    while gy < stage_r.bottom() - 12.0 {
                        sp.circle_filled(egui::pos2(gx, gy), 0.9, theme::TEXT_DIM().gamma_multiply(0.22));
                        gy += step;
                    }
                    gx += step;
                }
                sp.circle_filled(stage_r.center(), 108.0, preset.accent_color().gamma_multiply(0.065));
                sp.circle_filled(stage_r.center(), 60.0, theme::BLUE().gamma_multiply(0.055));
                let ratio = (pw as f32) / (ph as f32);
                let max_h = stage_r.height() - 48.0;
                let max_w = stage_r.width() - 80.0;
                let (fw, fh) = if ratio >= max_w / max_h {
                    (max_w, max_w / ratio)
                } else {
                    (max_h * ratio, max_h)
                };
                let frame_r = Rect::from_center_size(stage_r.center(), egui::vec2(fw, fh));
                sp.rect_stroke(frame_r.translate(egui::vec2(0.0, 2.0)), CornerRadius::same(12), Stroke::new(1.6_f32, theme::shadow_soft()), egui::StrokeKind::Outside);
                sp.rect_filled(frame_r, CornerRadius::same(12), theme::GLASS_FILL().gamma_multiply(0.80));
                sp.rect_stroke(frame_r, CornerRadius::same(12), Stroke::new(1.0_f32, preset.accent_color().gamma_multiply(0.32)), egui::StrokeKind::Inside);
                sp.line_segment(
                    [egui::pos2(frame_r.left() + 12.0, frame_r.top() + 0.8), egui::pos2(frame_r.right() - 12.0, frame_r.top() + 0.8)],
                    Stroke::new(0.8_f32, theme::specular_top()),
                );
                paint_icon(sp, Rect::from_center_size(frame_r.center() - egui::vec2(0.0, 14.0), egui::vec2(28.0, 28.0)), Icon::Image, preset.accent_color().gamma_multiply(0.82));
                sp.text(frame_r.center() + egui::vec2(0.0, 12.0), egui::Align2::CENTER_CENTER, format!("{ar_lbl}  ·  {pw}×{ph}"), theme::code_font(11.0), theme::TEXT_PRIMARY());
                let preview_sub = if app.ui.img_prompt.trim().is_empty() {
                    "Preview frame · connect ComfyUI / sd.cpp below".to_string()
                } else {
                    truncate_chars(app.ui.img_prompt.trim(), 42)
                };
                sp.text(frame_r.center() + egui::vec2(0.0, 29.0), egui::Align2::CENTER_CENTER, preview_sub, theme::ui_font(10.0), theme::TEXT_MUTED());
                if !app.ui.img_notice.is_empty() {
                    ui.label(RichText::new(&app.ui.img_notice).font(theme::ui_font(11.0)).color(theme::WARNING()));
                }

                // Elevated Controls Card
                let outer = egui::Frame::new()
                    .fill(theme::GLASS_FILL())
                    .stroke(Stroke::new(0.9_f32, theme::GLASS_BORDER_BRIGHT()))
                    .corner_radius(CornerRadius::same(16))
                    .inner_margin(Margin::same(18))
                    .show(ui, |ui| {
                        ui.set_width((col_w - 36.0).max(220.0));
                        ui.spacing_mut().item_spacing.y = 12.0;

                        ui.label(RichText::new("PROMPT").font(theme::ui_font(10.0)).strong().color(theme::TEXT_DIM()));
                        egui::Frame::new()
                            .fill(theme::DARK_CODE_BOX())
                            .stroke(Stroke::new(0.8_f32, theme::GLASS_BORDER()))
                            .corner_radius(CornerRadius::same(10))
                            .inner_margin(Margin::symmetric(12, 9))
                            .show(ui, |ui| {
                                ui.add(
                                    TextEdit::multiline(&mut app.ui.img_prompt)
                                        .frame(false)
                                        .desired_rows(3)
                                        .font(theme::ui_font(12.0))
                                        .desired_width(f32::INFINITY)
                                        .hint_text("Describe subject, lighting, camera lens, palette & mood…"),
                                );
                            });

                        // Quick image prompt presets
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = egui::vec2(6.0, 5.0);
                            for (lbl, txt) in [
                                ("Product Shot", "minimalist matte black wireless headphones on travertine stone, soft studio rim lighting, 85mm lens, crisp shadows"),
                                ("Anime Sunset", "serene Japanese coastal train station at golden hour, pastel clouds, glowing lanterns, studio anime background art"),
                                ("Architecture", "modern glass and warm cedar hillside cabin overlooking misty pines, overcast diffused daylight, architectural photography"),
                                ("Voxel Island", "tiny floating isometric voxel island with waterfall, cherry blossom tree, miniature cottage, bright stylized daylight"),
                            ] {
                                let chip_btn = ui.add(
                                    egui::Button::new(RichText::new(lbl).font(theme::ui_font(10.0)).color(theme::TEXT_BODY()))
                                        .fill(theme::GLASS_FILL_STRONG())
                                        .stroke(Stroke::new(0.6_f32, theme::GLASS_BORDER()))
                                        .corner_radius(CornerRadius::same(99))
                                        .min_size(egui::vec2(0.0, 24.0)),
                                );
                                if chip_btn.hovered() {
                                    ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                                }
                                if chip_btn.clicked() {
                                    app.ui.img_prompt = txt.to_string();
                                }
                            }
                        });

                        ui.label(RichText::new("NEGATIVE PROMPT").font(theme::ui_font(10.0)).strong().color(theme::TEXT_DIM()));
                        egui::Frame::new()
                            .fill(theme::DARK_CODE_BOX())
                            .stroke(Stroke::new(0.8_f32, theme::GLASS_BORDER()))
                            .corner_radius(CornerRadius::same(10))
                            .inner_margin(Margin::symmetric(12, 7))
                            .show(ui, |ui| {
                                ui.add(
                                    TextEdit::singleline(&mut app.ui.img_neg_prompt)
                                        .frame(false)
                                        .font(theme::ui_font(11.5))
                                        .desired_width(f32::INFINITY)
                                        .hint_text("blurry, low contrast, watermark, distorted hands…"),
                                );
                            });

                        ui.painter().line_segment(
                            [ui.cursor().left_top(), ui.cursor().left_top() + egui::vec2(ui.available_width(), 0.0)],
                            Stroke::new(0.8_f32, theme::hairline_subtle()),
                        );
                        ui.add_space(2.0);

                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = egui::vec2(6.0, 6.0);
                            ui.label(RichText::new("Aspect").font(theme::ui_font(11.0)).strong().color(theme::TEXT_MUTED()));
                            for (i, (lbl, _, _)) in aspects.iter().enumerate() {
                                pill_select(ui, lbl, app.ui.img_aspect == i, preset, || app.ui.img_aspect = i);
                            }
                            ui.add_space(12.0);
                            ui.label(RichText::new("Batch").font(theme::ui_font(11.0)).strong().color(theme::TEXT_MUTED()));
                            for b in [1u32, 2, 4] {
                                let l = b.to_string();
                                pill_select(ui, &l, app.ui.img_batch == b, preset, || app.ui.img_batch = b);
                            }
                        });

                        let styles = ["Photoreal", "Anime", "Concept Art", "Voxel", "Product", "Sketch"];
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = egui::vec2(6.0, 6.0);
                            ui.label(RichText::new("Style").font(theme::ui_font(11.0)).strong().color(theme::TEXT_MUTED()));
                            for (i, lbl) in styles.iter().enumerate() {
                                pill_select(ui, lbl, app.ui.img_style == i, preset, || app.ui.img_style = i);
                            }
                        });

                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = egui::vec2(8.0, 6.0);
                            ui.label(RichText::new("Steps").font(theme::ui_font(11.0)).strong().color(theme::TEXT_MUTED()));
                            ui.add(egui::Slider::new(&mut app.ui.img_steps, 4..=60));
                            ui.add_space(8.0);
                            ui.label(RichText::new("CFG").font(theme::ui_font(11.0)).strong().color(theme::TEXT_MUTED()));
                            ui.add(egui::Slider::new(&mut app.ui.img_cfg, 1.0..=15.0).fixed_decimals(1));
                            ui.add_space(8.0);
                            ui.label(RichText::new("Seed").font(theme::ui_font(11.0)).strong().color(theme::TEXT_MUTED()));
                            ui.add(TextEdit::singleline(&mut app.ui.img_seed).font(theme::code_font(10.5)).desired_width(96.0));
                            let rand_btn = ui.add(
                                egui::Button::new(RichText::new("Random").font(theme::ui_font(10.0)).color(theme::TEXT_BODY()))
                                    .fill(theme::GLASS_FILL_STRONG())
                                    .stroke(Stroke::new(0.6_f32, theme::GLASS_BORDER()))
                                    .corner_radius(CornerRadius::same(7))
                                    .min_size(egui::vec2(0.0, 24.0)),
                            );
                            if rand_btn.hovered() {
                                ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                            }
                            if rand_btn.clicked() {
                                app.ui.img_seed = "random".to_string();
                            }
                        });

                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = egui::vec2(8.0, 8.0);
                            ui.label(RichText::new("Local endpoint").font(theme::ui_font(11.0)).strong().color(theme::TEXT_MUTED()));
                            if ui.add(TextEdit::singleline(&mut app.ui.img_endpoint).font(theme::code_font(10.5)).desired_width(240.0)).changed() {
                                app.settings.set("studio.image_endpoint", app.ui.img_endpoint.clone());
                            }
                        });

                        ui.add_space(2.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = egui::vec2(10.0, 8.0);
                            let gen_btn = studio_primary_btn(
                                ui,
                                Icon::Sparkles,
                                "Generate Image",
                                preset.accent_color(),
                                egui::vec2(178.0, 40.0),
                            );
                            if gen_btn.clicked() {
                                app.ui.img_notice = format!(
                                    "Ready to dispatch once a diffusion server (ComfyUI / sd.cpp) listens at {}.",
                                    app.ui.img_endpoint
                                );
                            }

                            let refine_btn = studio_secondary_btn(
                                ui,
                                Icon::MessageSquare,
                                "Refine in Chat",
                                egui::vec2(158.0, 40.0),
                            );
                            if refine_btn.clicked() {
                                let base = if app.ui.img_prompt.trim().is_empty() {
                                    "a futuristic workstation floating in soft daylight".to_string()
                                } else {
                                    app.ui.img_prompt.trim().to_string()
                                };
                                let st = styles[app.ui.img_style.min(styles.len() - 1)];
                                app.chat_input = format!(
                                    "Write a detailed image-generation prompt (plus negative prompt) in {st} style for aspect ratio {ar_lbl} based on: {base}"
                                );
                                app.ui.mode = AppMode::Chat;
                                app.ui.viewing_hf_repo = false;
                            }
                        });
                    });
                ui.painter().rect_stroke(
                    outer.response.rect.translate(egui::vec2(0.0, 2.0)),
                    CornerRadius::same(16),
                    Stroke::new(2.0_f32, theme::shadow_soft()),
                    egui::StrokeKind::Outside,
                );
                });
                });
            });
    });
}

// ════════════════════════════════════════════════════════════════════════════════════════════
// Video Generation Studio
// ════════════════════════════════════════════════════════════════════════════════════════════

fn render_video_studio(app: &mut AppState, ui: &mut Ui) {
    let preset = app.theme_preset;
    let total_w = ui.available_width();
    let col_w = (total_w - 48.0).clamp(280.0, 920.0);
    let pad = ((total_w - col_w) * 0.5).max(24.0);

    ScrollArea::vertical()
        .id_salt("ag_vid_studio_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
        egui::Frame::new()
            .inner_margin(Margin { left: 0, right: 0, top: 24, bottom: 40 })
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 0.0;
                ui.add_space(pad);
                ui.vertical(|ui| {
                ui.set_width(col_w);
                ui.spacing_mut().item_spacing.y = 14.0;

                ui.horizontal(|ui| {
                    draw_icon(ui, Icon::Video, 22.0, preset.purple_color());
                    ui.label(RichText::new("Video Studio").font(theme::ui_font(20.0)).strong().color(theme::TEXT_PRIMARY()));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui
                            .add(
                                egui::Button::new(RichText::new("Find video models on HF").font(theme::ui_font(11.0)).color(theme::TEXT_PRIMARY()))
                                    .fill(theme::GLASS_FILL_STRONG())
                                    .stroke(Stroke::new(0.7_f32, theme::GLASS_BORDER_BRIGHT()))
                                    .corner_radius(CornerRadius::same(8)),
                            )
                            .clicked()
                        {
                            app.ui.sidebar_open = true;
                            app.ui.sidebar_tab = SidebarTab::HuggingFace;
                            app.ui.hf_modality = HfModality::Video;
                            app.hub.hf_query = "wan gguf".to_string();
                            app.hub.search_hf();
                        }
                    });
                });

                let aspects = ["16:9", "9:16", "1:1"];
                let motions = ["Static", "Pan", "Orbit", "Zoom In", "Handheld"];
                let frames = app.ui.vid_duration * app.ui.vid_fps;

                // Cinematic Widescreen Stage + Timeline Playhead
                let (stage_r, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 220.0), Sense::hover());
                let vp = ui.painter();
                vp.rect_filled(stage_r, CornerRadius::same(18), theme::DARK_CODE_BOX());
                vp.rect_stroke(stage_r, CornerRadius::same(18), Stroke::new(0.8_f32, theme::hairline_subtle()), egui::StrokeKind::Inside);
                vp.circle_filled(stage_r.center() - egui::vec2(0.0, 12.0), 100.0, theme::BLUE().gamma_multiply(0.06));
                vp.circle_filled(stage_r.center() - egui::vec2(0.0, 12.0), 58.0, preset.accent_color().gamma_multiply(0.06));
                // Filmic corner brackets
                let ins = stage_r.shrink2(egui::vec2(24.0, 20.0));
                let blen = 16.0_f32;
                let bst = Stroke::new(1.2_f32, theme::hairline_bright());
                for (corner, sx, sy) in [
                    (ins.left_top(), 1.0_f32, 1.0_f32),
                    (ins.right_top(), -1.0, 1.0),
                    (ins.left_bottom(), 1.0, -1.0),
                    (ins.right_bottom(), -1.0, -1.0),
                ] {
                    vp.line_segment([corner, egui::pos2(corner.x + blen * sx, corner.y)], bst);
                    vp.line_segment([corner, egui::pos2(corner.x, corner.y + blen * sy)], bst);
                }
                let mid = stage_r.center() - egui::vec2(0.0, 18.0);
                vp.circle_filled(mid, 24.0, theme::GLASS_FILL_STRONG());
                vp.circle_stroke(mid, 24.0, Stroke::new(0.9_f32, theme::hairline_bright()));
                paint_icon(vp, Rect::from_center_size(mid + egui::vec2(1.5, 0.0), egui::vec2(16.0, 16.0)), Icon::Play, theme::PURPLE());
                vp.text(
                    mid + egui::vec2(0.0, 42.0),
                    egui::Align2::CENTER_CENTER,
                    format!("{}  ·  {}s @ {} fps ({frames} frames)  ·  {}", aspects[app.ui.vid_aspect.min(2)], app.ui.vid_duration, app.ui.vid_fps, motions[app.ui.vid_motion.min(4)]),
                    theme::code_font(11.0),
                    theme::TEXT_BODY(),
                );
                // Timeline bar with glowing playhead
                let tr = Rect::from_min_max(egui::pos2(stage_r.left() + 20.0, stage_r.bottom() - 36.0), egui::pos2(stage_r.right() - 20.0, stage_r.bottom() - 14.0));
                vp.rect_filled(tr, CornerRadius::same(7), theme::GLASS_FILL());
                let fill_tr = Rect::from_min_size(tr.min, egui::vec2(tr.width() * 0.28, tr.height()));
                vp.rect_filled(fill_tr, CornerRadius::same(7), preset.accent_color().gamma_multiply(0.24));
                let ticks = app.ui.vid_duration.max(1) as usize;
                for t in 1..ticks {
                    let x = tr.left() + tr.width() * (t as f32 / ticks as f32);
                    vp.line_segment([egui::pos2(x, tr.top() + 5.0), egui::pos2(x, tr.bottom() - 5.0)], Stroke::new(0.7_f32, theme::TEXT_DIM().gamma_multiply(0.5)));
                }
                let ph_x = tr.left() + tr.width() * 0.28;
                vp.line_segment([egui::pos2(ph_x, tr.top() - 2.0), egui::pos2(ph_x, tr.bottom() + 2.0)], Stroke::new(1.8_f32, theme::PURPLE()));
                if !app.ui.vid_notice.is_empty() {
                    ui.label(RichText::new(&app.ui.vid_notice).font(theme::ui_font(11.0)).color(theme::WARNING()));
                }

                // Controls Card
                egui::Frame::new()
                    .fill(theme::GLASS_FILL())
                    .stroke(Stroke::new(0.8_f32, theme::GLASS_BORDER()))
                    .corner_radius(CornerRadius::same(14))
                    .inner_margin(Margin::same(16))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.spacing_mut().item_spacing.y = 10.0;
                        ui.label(RichText::new("PROMPT").font(theme::ui_font(10.0)).strong().color(theme::TEXT_DIM()));
                        egui::Frame::new()
                            .fill(theme::DARK_CODE_BOX())
                            .stroke(Stroke::new(0.8_f32, theme::GLASS_BORDER()))
                            .corner_radius(CornerRadius::same(10))
                            .inner_margin(Margin::symmetric(12, 9))
                            .show(ui, |ui| {
                                ui.add(
                                    TextEdit::multiline(&mut app.ui.vid_prompt)
                                        .frame(false)
                                        .desired_rows(3)
                                        .font(theme::ui_font(12.0))
                                        .desired_width(f32::INFINITY)
                                        .hint_text("Describe the scene, subject motion, lighting, and camera movement…"),
                                );
                            });
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new("Aspect").font(theme::ui_font(11.0)).strong().color(theme::TEXT_MUTED()));
                            for (i, lbl) in aspects.iter().enumerate() {
                                pill_select(ui, lbl, app.ui.vid_aspect == i, preset, || app.ui.vid_aspect = i);
                            }
                            ui.add_space(10.0);
                            ui.label(RichText::new("Duration").font(theme::ui_font(11.0)).strong().color(theme::TEXT_MUTED()));
                            for d in [3u32, 5, 8] {
                                let l = format!("{d}s");
                                pill_select(ui, &l, app.ui.vid_duration == d, preset, || app.ui.vid_duration = d);
                            }
                            ui.add_space(10.0);
                            ui.label(RichText::new("FPS").font(theme::ui_font(11.0)).strong().color(theme::TEXT_MUTED()));
                            for f in [16u32, 24, 30] {
                                let l = f.to_string();
                                pill_select(ui, &l, app.ui.vid_fps == f, preset, || app.ui.vid_fps = f);
                            }
                        });
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new("Camera").font(theme::ui_font(11.0)).strong().color(theme::TEXT_MUTED()));
                            for (i, lbl) in motions.iter().enumerate() {
                                pill_select(ui, lbl, app.ui.vid_motion == i, preset, || app.ui.vid_motion = i);
                            }
                            ui.add_space(10.0);
                            ui.label(RichText::new("Motion").font(theme::ui_font(11.0)).strong().color(theme::TEXT_MUTED()));
                            ui.add(egui::Slider::new(&mut app.ui.vid_strength, 0.1..=1.0).fixed_decimals(2));
                        });
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = egui::vec2(8.0, 8.0);
                            ui.label(RichText::new("Local endpoint").font(theme::ui_font(11.0)).strong().color(theme::TEXT_MUTED()));
                            if ui.add(TextEdit::singleline(&mut app.ui.vid_endpoint).font(theme::code_font(10.5)).desired_width(240.0)).changed() {
                                app.settings.set("studio.video_endpoint", app.ui.vid_endpoint.clone());
                            }
                        });
                        ui.add_space(2.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = egui::vec2(10.0, 8.0);
                            if studio_primary_btn(
                                ui,
                                Icon::Video,
                                "Generate Video",
                                preset.accent_color(),
                                egui::vec2(174.0, 40.0),
                            )
                            .clicked()
                            {
                                app.ui.vid_notice = format!(
                                    "Ready to dispatch once a video server (ComfyUI Wan / LTX-Video) listens at {}.",
                                    app.ui.vid_endpoint
                                );
                            }
                            if studio_secondary_btn(
                                ui,
                                Icon::MessageSquare,
                                "Storyboard in Chat",
                                egui::vec2(168.0, 40.0),
                            )
                            .clicked()
                            {
                                let base = if app.ui.vid_prompt.trim().is_empty() {
                                    "a slow drone glide over sunlit misty pines".to_string()
                                } else {
                                    app.ui.vid_prompt.trim().to_string()
                                };
                                app.chat_input = format!("Write a concise shot-by-shot video prompt and camera plan for: {base}");
                                app.ui.mode = AppMode::Chat;
                                app.ui.viewing_hf_repo = false;
                            }
                        });
                    });
                });
                });
            });
    });
}

// ════════════════════════════════════════════════════════════════════════════════════════════
// 3D Studio (Simple prompt-first workflow — zero spinning preview overhead)
// ════════════════════════════════════════════════════════════════════════════════════════════

fn render_3d_studio(app: &mut AppState, ui: &mut Ui) {
    let preset = app.theme_preset;
    let total_w = ui.available_width();
    let col_w = (total_w - 48.0).clamp(280.0, 840.0);
    let pad = ((total_w - col_w) * 0.5).max(24.0);
    let styles = ["Voxel", "Low-Poly", "Stylized", "PBR Realistic", "Sculpt"];
    let polys = ["5k tris", "20k tris", "50k tris", "100k tris"];
    let fmts = ["GLB", "OBJ", "FBX", "USDZ"];

    ScrollArea::vertical()
        .id_salt("ag_3d_studio_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            egui::Frame::new()
                .inner_margin(Margin { left: 0, right: 0, top: 28, bottom: 44 })
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 0.0;
                        ui.add_space(pad);
                        ui.vertical(|ui| {
                            ui.set_width(col_w);
                            ui.spacing_mut().item_spacing.y = 14.0;

                            // Clean Header
                            ui.horizontal(|ui| {
                                let (ib, _) = ui.allocate_exact_size(egui::vec2(36.0, 36.0), Sense::hover());
                                ui.painter().rect_filled(ib, CornerRadius::same(10), preset.accent_color().gamma_multiply(0.14));
                                paint_icon(
                                    ui.painter(),
                                    Rect::from_center_size(ib.center(), egui::vec2(19.0, 19.0)),
                                    Icon::Cube,
                                    preset.accent_color(),
                                );
                                ui.vertical(|ui| {
                                    ui.spacing_mut().item_spacing.y = 1.0;
                                    ui.label(RichText::new("3D Studio").font(theme::ui_font(22.0)).strong().color(theme::TEXT_PRIMARY()));
                                    ui.label(
                                        RichText::new("Write what you want to create and generate a playable 3D scene or mesh.")
                                            .font(theme::ui_font(11.5))
                                            .color(theme::TEXT_MUTED()),
                                    );
                                });
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    let hf_btn = ui.add(
                                        egui::Button::new(RichText::new("Browse 3D Models").font(theme::ui_font(11.0)).strong().color(theme::TEXT_PRIMARY()))
                                            .fill(theme::GLASS_FILL())
                                            .stroke(Stroke::new(0.8_f32, theme::GLASS_BORDER_BRIGHT()))
                                            .corner_radius(CornerRadius::same(9))
                                            .min_size(egui::vec2(0.0, 32.0)),
                                    );
                                    if hf_btn.hovered() {
                                        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                                    }
                                    if hf_btn.clicked() {
                                        app.ui.sidebar_open = true;
                                        app.ui.sidebar_tab = SidebarTab::HuggingFace;
                                        app.ui.hf_modality = HfModality::Model3d;
                                        app.hub.hf_query = "hunyuan3d".to_string();
                                        app.hub.search_hf();
                                    }
                                });
                            });

                            // Single clean Prompt & Controls Card
                            let outer = egui::Frame::new()
                                .fill(theme::GLASS_FILL())
                                .stroke(Stroke::new(0.9_f32, theme::GLASS_BORDER_BRIGHT()))
                                .corner_radius(CornerRadius::same(16))
                                .inner_margin(Margin::same(20))
                                .show(ui, |ui| {
                                    ui.set_width((col_w - 40.0).max(220.0));
                                    ui.spacing_mut().item_spacing.y = 13.0;

                                    // Underline tabs: Text -> 3D | Image -> 3D
                                    let (tr, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 30.0), Sense::hover());
                                    ui.painter().line_segment(
                                        [egui::pos2(tr.left(), tr.bottom()), egui::pos2(tr.right(), tr.bottom())],
                                        Stroke::new(1.0_f32, theme::hairline_subtle()),
                                    );
                                    let mut tx = tr.left();
                                    for (idx, lbl) in [(0usize, "Text → 3D"), (1usize, "Image → 3D")] {
                                        let active = app.ui.d3_input_mode == idx;
                                        let fg = if active { theme::PURPLE() } else { theme::TEXT_MUTED() };
                                        let g = ui.painter().layout_no_wrap(lbl.to_string(), theme::ui_font(12.0), fg);
                                        let tw = g.size().x + 12.0;
                                        let r = Rect::from_min_size(egui::pos2(tx, tr.top()), egui::vec2(tw, tr.height()));
                                        let resp = ui.interact(r, ui.id().with(("ag_3d_mode_tab", idx)), Sense::click());
                                        ui.painter().galley(egui::pos2(r.left() + 6.0, r.center().y - g.size().y * 0.5), g, fg);
                                        if active {
                                            ui.painter().line_segment(
                                                [egui::pos2(r.left(), r.bottom() - 0.5), egui::pos2(r.right(), r.bottom() - 0.5)],
                                                Stroke::new(2.2_f32, preset.accent_color()),
                                            );
                                        }
                                        if resp.hovered() {
                                            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                                        }
                                        if resp.clicked() {
                                            app.ui.d3_input_mode = idx;
                                        }
                                        tx += tw + 16.0;
                                    }

                                    if app.ui.d3_input_mode == 1 {
                                        egui::Frame::new()
                                            .fill(theme::DARK_CODE_BOX())
                                            .stroke(Stroke::new(0.8_f32, theme::GLASS_BORDER()))
                                            .corner_radius(CornerRadius::same(10))
                                            .inner_margin(Margin::symmetric(12, 10))
                                            .show(ui, |ui| {
                                                ui.horizontal(|ui| {
                                                    draw_icon(ui, Icon::Image, 15.0, preset.purple_color());
                                                    ui.label(
                                                        RichText::new("Connect a TRELLIS / Hunyuan3D / TripoSR server below to reconstruct meshes from a reference image.")
                                                            .font(theme::ui_font(10.8))
                                                            .color(theme::TEXT_MUTED()),
                                                    );
                                                });
                                            });
                                    }

                                    ui.label(RichText::new("DESCRIBE YOUR 3D MODEL OR SCENE").font(theme::ui_font(10.0)).strong().color(theme::TEXT_DIM()));
                                    egui::Frame::new()
                                        .fill(theme::DARK_CODE_BOX())
                                        .stroke(Stroke::new(0.85_f32, theme::GLASS_BORDER()))
                                        .corner_radius(CornerRadius::same(10))
                                        .inner_margin(Margin::symmetric(12, 10))
                                        .show(ui, |ui| {
                                            ui.add(
                                                TextEdit::multiline(&mut app.ui.d3_prompt)
                                                    .frame(false)
                                                    .desired_rows(5)
                                                    .desired_width(f32::INFINITY)
                                                    .font(theme::ui_font(12.5))
                                                    .hint_text("Example: A colorful voxel-art Japanese garden with a tiered pagoda, cherry blossom trees, koi pond, arched bridge, and falling petals…"),
                                            );
                                        });

                                    // Quick example prompts
                                    ui.horizontal_wrapped(|ui| {
                                        ui.spacing_mut().item_spacing = egui::vec2(6.0, 5.0);
                                        for (lbl, prompt) in [
                                            ("Voxel Pagoda", "a colorful voxel-art Japanese garden with a tiered pagoda, cherry blossoms, koi pond, arched red bridge, and falling petals"),
                                            ("Sci-Fi Core", "a glowing sci-fi holographic reactor core with beveled alloy armor plates and rotating orbital rings"),
                                            ("Crystal Shrine", "a stylized floating stepped pyramid shrine with luminous violet crystal obelisks and drifting fireflies"),
                                            ("Orbital Planet", "a stylized low-poly planet globe with orbiting moons, aurora ring, clouds, and warm rim lighting"),
                                        ] {
                                            let b = ui.add(
                                                egui::Button::new(RichText::new(lbl).font(theme::ui_font(10.0)).color(theme::TEXT_BODY()))
                                                    .fill(theme::GLASS_FILL_STRONG())
                                                    .stroke(Stroke::new(0.6_f32, theme::GLASS_BORDER()))
                                                    .corner_radius(CornerRadius::same(99))
                                                    .min_size(egui::vec2(0.0, 24.0)),
                                            );
                                            if b.hovered() {
                                                ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                                            }
                                            if b.clicked() {
                                                app.ui.d3_prompt = prompt.to_string();
                                            }
                                        }
                                    });

                                    ui.painter().line_segment(
                                        [ui.cursor().left_top(), ui.cursor().left_top() + egui::vec2(ui.available_width(), 0.0)],
                                        Stroke::new(0.8_f32, theme::hairline_subtle()),
                                    );
                                    ui.add_space(2.0);

                                    // Options rows
                                    ui.horizontal_wrapped(|ui| {
                                        ui.spacing_mut().item_spacing = egui::vec2(6.0, 6.0);
                                        ui.label(RichText::new("Style").font(theme::ui_font(11.0)).strong().color(theme::TEXT_MUTED()));
                                        for (i, lbl) in styles.iter().enumerate() {
                                            pill_select(ui, lbl, app.ui.d3_style == i, preset, || app.ui.d3_style = i);
                                        }
                                    });
                                    ui.horizontal_wrapped(|ui| {
                                        ui.spacing_mut().item_spacing = egui::vec2(6.0, 6.0);
                                        ui.label(RichText::new("Polycount").font(theme::ui_font(11.0)).strong().color(theme::TEXT_MUTED()));
                                        for (i, lbl) in polys.iter().enumerate() {
                                            pill_select(ui, lbl, app.ui.d3_poly == i, preset, || app.ui.d3_poly = i);
                                        }
                                        ui.add_space(12.0);
                                        ui.label(RichText::new("Format").font(theme::ui_font(11.0)).strong().color(theme::TEXT_MUTED()));
                                        for (i, lbl) in fmts.iter().enumerate() {
                                            pill_select(ui, lbl, app.ui.d3_format == i, preset, || app.ui.d3_format = i);
                                        }
                                    });
                                    ui.horizontal_wrapped(|ui| {
                                        ui.spacing_mut().item_spacing = egui::vec2(8.0, 8.0);
                                        ui.label(RichText::new("Mesh server").font(theme::ui_font(11.0)).strong().color(theme::TEXT_MUTED()));
                                        if ui.add(TextEdit::singleline(&mut app.ui.d3_endpoint).font(theme::code_font(10.5)).desired_width(240.0)).changed() {
                                            app.settings.set("studio.3d_endpoint", app.ui.d3_endpoint.clone());
                                        }
                                    });

                                    ui.add_space(4.0);
                                    ui.horizontal_wrapped(|ui| {
                                        ui.spacing_mut().item_spacing = egui::vec2(10.0, 8.0);
                                        let gen_chat_btn = studio_primary_btn(
                                            ui,
                                            Icon::Cube,
                                            "Generate 3D in Chat",
                                            preset.accent_color(),
                                            egui::vec2(198.0, 40.0),
                                        );
                                        if gen_chat_btn.on_hover_text("Uses your local LLM to write a self-contained Three.js HTML 3D scene").clicked() {
                                            let desc = if app.ui.d3_prompt.trim().is_empty() {
                                                "a colorful voxel-art Japanese garden with a tiered pagoda, cherry blossoms, koi pond, arched red bridge, and falling petals".to_string()
                                            } else {
                                                app.ui.d3_prompt.trim().to_string()
                                            };
                                            let st = styles[app.ui.d3_style.min(styles.len() - 1)];
                                            app.chat_input = format!(
                                                "Create scene_3d.html using <write_file path=\"scene_3d.html\"> with a complete self-contained Three.js (CDN) {st} 3D scene of: {desc}"
                                            );
                                            app.ui.mode = AppMode::Chat;
                                            app.ui.viewing_hf_repo = false;
                                        }

                                        let mesh_btn = studio_secondary_btn(
                                            ui,
                                            Icon::ExternalLink,
                                            "Send to Mesh Server",
                                            egui::vec2(182.0, 40.0),
                                        );
                                        if mesh_btn.clicked() {
                                            app.ui.d3_notice = format!(
                                                "Ready once a mesh server (TRELLIS / Hunyuan3D / TripoSR) listens at {}. Use \"Generate 3D in Chat\" for instant playable Three.js.",
                                                app.ui.d3_endpoint
                                            );
                                        }
                                    });

                                    if !app.ui.d3_notice.is_empty() {
                                        ui.label(RichText::new(&app.ui.d3_notice).font(theme::ui_font(10.5)).color(theme::WARNING()));
                                    }
                                });
                            ui.painter().rect_stroke(
                                outer.response.rect.translate(egui::vec2(0.0, 2.0)),
                                CornerRadius::same(16),
                                Stroke::new(2.0_f32, theme::shadow_soft()),
                                egui::StrokeKind::Outside,
                            );
                        });
                    });
                });
        });
}

// ════════════════════════════════════════════════════════════════════════════════════════════
// Center Model Loader, Skills & Settings Views
// ════════════════════════════════════════════════════════════════════════════════════════════

fn render_models_center(app: &mut AppState, ui: &mut Ui) {
    let preset = app.theme_preset;
    let total_w = ui.available_width();
    let col_w = (total_w - 48.0).clamp(280.0, 960.0);
    let pad = ((total_w - col_w) * 0.5).max(24.0);
    let local_count = app.hub.local_models.iter().filter(|m| m.role == "model" || m.role == "shard").count();

    ScrollArea::vertical()
        .id_salt("ag_models_center_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
        egui::Frame::new()
            .inner_margin(Margin { left: 0, right: 0, top: 26, bottom: 44 })
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 0.0;
                    ui.add_space(pad);
                    ui.vertical(|ui| {
                        ui.set_width(col_w);
                        ui.spacing_mut().item_spacing.y = 14.0;

                        // Header matching Model library mockup
                        ui.horizontal(|ui| {
                            let (ib, _) = ui.allocate_exact_size(egui::vec2(34.0, 34.0), Sense::hover());
                            ui.painter().rect_filled(ib, CornerRadius::same(10), preset.accent_color().gamma_multiply(0.14));
                            paint_icon(ui.painter(), Rect::from_center_size(ib.center(), egui::vec2(18.0, 18.0)), Icon::Cpu, preset.accent_color());
                            ui.label(RichText::new("Model library").font(theme::ui_font(26.0)).strong().color(theme::TEXT_PRIMARY()));
                        });
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("Find models on Hugging Face and download compatible local GGUF models.")
                                    .font(theme::ui_font(12.5))
                                    .color(theme::TEXT_MUTED()),
                            );
                        });
                        egui::Frame::new()
                            .fill(theme::GLASS_FILL())
                            .stroke(Stroke::new(0.7_f32, theme::hairline_subtle()))
                            .corner_radius(CornerRadius::same(9))
                            .inner_margin(Margin::symmetric(10, 6))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.horizontal(|ui| {
                                    draw_icon(ui, Icon::Folder, 12.5, theme::PURPLE());
                                    ui.label(
                                        RichText::new("Download folder:")
                                            .font(theme::ui_font(10.5))
                                            .color(theme::TEXT_MUTED()),
                                    );
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(&app.hub.models_dir)
                                                .font(theme::code_font(10.0))
                                                .color(theme::TEXT_PRIMARY()),
                                        )
                                        .truncate(),
                                    )
                                    .on_hover_text(&app.hub.models_dir);
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        if ui
                                            .add(
                                                egui::Button::new(RichText::new("Change…").font(theme::ui_font(10.5)).color(theme::PURPLE()))
                                                    .fill(theme::GLASS_FILL_STRONG())
                                                    .stroke(Stroke::new(0.7_f32, theme::GLASS_BORDER_BRIGHT()))
                                                    .corner_radius(CornerRadius::same(7)),
                                            )
                                            .on_hover_text("Choose where downloaded models are saved")
                                            .clicked()
                                        {
                                            if let Some(dir) = win32_snap::pick_folder("Choose Model Download Folder") {
                                                let p = dir.to_string_lossy().to_string();
                                                app.settings.set("hub.models_dir", p.clone());
                                                let note = app.hub.set_models_dir(p);
                                                app.ui.settings_toast = Some((note, ui.input(|i| i.time) + 3.0));
                                            }
                                        }
                                    });
                                });
                            });

                        // Underline tabs: Browse models | Downloaded (N)
                        let (tr, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 32.0), Sense::hover());
                        ui.painter().line_segment(
                            [egui::pos2(tr.left(), tr.bottom()), egui::pos2(tr.right(), tr.bottom())],
                            Stroke::new(1.0_f32, theme::hairline_subtle()),
                        );
                        let mut x = tr.left();
                        for (is_browse, lbl) in [
                            (true, "Browse models".to_string()),
                            (false, format!("Downloaded ({local_count})")),
                        ] {
                            let active = app.ui.models_browse_tab == is_browse;
                            let fg = if active { theme::PURPLE() } else { theme::TEXT_MUTED() };
                            let g = ui.painter().layout_no_wrap(lbl, theme::ui_font(12.5), fg);
                            let tw = g.size().x + 12.0;
                            let rect = Rect::from_min_size(egui::pos2(x, tr.top()), egui::vec2(tw, tr.height()));
                            let resp = ui.interact(rect, ui.id().with(("ag_ml_tab", is_browse)), Sense::click());
                            ui.painter().galley(egui::pos2(rect.left() + 6.0, rect.center().y - g.size().y * 0.5), g, fg);
                            if active {
                                ui.painter().line_segment(
                                    [egui::pos2(rect.left(), rect.bottom() - 0.5), egui::pos2(rect.right(), rect.bottom() - 0.5)],
                                    Stroke::new(2.2_f32, preset.accent_color()),
                                );
                            }
                            if resp.hovered() {
                                ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                            }
                            if resp.clicked() {
                                app.ui.models_browse_tab = is_browse;
                            }
                            x += tw + 18.0;
                        }

                        if app.ui.models_browse_tab {
                            let mut picked_repo = None;
                            models_ui::render_center_browse_grid(
                                &mut app.hub,
                                ui,
                                preset,
                                &mut app.ui.hf_modality,
                                &mut picked_repo,
                            );
                            if let Some(repo_id) = picked_repo {
                                app.hub.inspect_hf_repo(&repo_id);
                                app.ui.viewing_hf_repo = true;
                            }
                        } else {
                            models_ui::render_center_model_loader(&mut app.hub, ui, preset, &mut app.selected_model, true);
                        }
                    });
                });
            });
    });
}

fn paint_starter_art(painter: &egui::Painter, rect: Rect, icon: Icon, col: Color32) {
    let c = rect.center();
    // Soft tinted 3D tile
    painter.circle_filled(c + egui::vec2(0.0, 5.0), 20.0, col.gamma_multiply(0.14));
    match icon {
        Icon::Cube => {
            // Glossy isometric violet 3D cube
            let top = vec![c + egui::vec2(0.0, -18.0), c + egui::vec2(17.0, -9.0), c + egui::vec2(0.0, 0.0), c + egui::vec2(-17.0, -9.0)];
            let left = vec![c + egui::vec2(-17.0, -9.0), c + egui::vec2(0.0, 0.0), c + egui::vec2(0.0, 19.0), c + egui::vec2(-17.0, 9.0)];
            let right = vec![c + egui::vec2(0.0, 0.0), c + egui::vec2(17.0, -9.0), c + egui::vec2(17.0, 9.0), c + egui::vec2(0.0, 19.0)];
            painter.add(egui::Shape::convex_polygon(top, Color32::from_rgb(0xC4, 0xB5, 0xFD), Stroke::NONE));
            painter.add(egui::Shape::convex_polygon(left, Color32::from_rgb(0x7C, 0x3A, 0xED), Stroke::NONE));
            painter.add(egui::Shape::convex_polygon(right, Color32::from_rgb(0x5B, 0x5B, 0xF6), Stroke::NONE));
            painter.line_segment([c + egui::vec2(-16.0, -9.0), c + egui::vec2(0.0, 0.0)], Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 160)));
        }
        Icon::FileCode => {
            // Crisp blue code editor window card
            let w = Rect::from_center_size(c, egui::vec2(38.0, 30.0));
            painter.rect_filled(w, CornerRadius::same(7), Color32::from_rgb(0x25, 0x63, 0xEB));
            let top = Rect::from_min_size(w.min, egui::vec2(w.width(), 9.0));
            painter.rect_filled(top, CornerRadius { nw: 7, ne: 7, sw: 0, se: 0 }, Color32::from_rgb(0x60, 0xA5, 0xFA));
            for i in 0..3 {
                painter.circle_filled(egui::pos2(w.left() + 7.0 + i as f32 * 5.0, w.top() + 4.5), 1.4, Color32::WHITE);
            }
            painter.text(egui::pos2(c.x, c.y + 4.0), egui::Align2::CENTER_CENTER, "</>", theme::code_font(12.0), Color32::WHITE);
        }
        Icon::BugPlay => {
            // Bright amber/orange badge
            let b = Rect::from_center_size(c, egui::vec2(36.0, 36.0));
            painter.rect_filled(b, CornerRadius::same(11), Color32::from_rgb(0xFB, 0x92, 0x3C).gamma_multiply(0.22));
            painter.circle_filled(c + egui::vec2(0.0, 2.0), 10.5, Color32::from_rgb(0xEA, 0x58, 0x0C));
            painter.circle_filled(c + egui::vec2(0.0, -9.0), 5.0, Color32::from_rgb(0xF9, 0x73, 0x16));
            for dy in [-3.0_f32, 3.0, 9.0] {
                painter.line_segment([c + egui::vec2(-14.0, dy), c + egui::vec2(-9.0, dy)], Stroke::new(1.5_f32, Color32::from_rgb(0xEA, 0x58, 0x0C)));
                painter.line_segment([c + egui::vec2(9.0, dy), c + egui::vec2(14.0, dy)], Stroke::new(1.5_f32, Color32::from_rgb(0xEA, 0x58, 0x0C)));
            }
            painter.line_segment([c + egui::vec2(0.0, -4.0), c + egui::vec2(0.0, 11.0)], Stroke::new(1.2_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 160)));
        }
        _ => {
            // Emerald 3-tier stacked model discs
            for (dy, shade) in [
                (10.0_f32, Color32::from_rgb(0x05, 0x96, 0x69)),
                (0.0, Color32::from_rgb(0x10, 0xB9, 0x81)),
                (-10.0, Color32::from_rgb(0x34, 0xD3, 0x99)),
            ] {
                let d = Rect::from_center_size(c + egui::vec2(0.0, dy), egui::vec2(34.0, 13.0));
                painter.rect_filled(d, CornerRadius::same(6), shade);
                painter.rect_stroke(d, CornerRadius::same(6), Stroke::new(0.8_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 120)), egui::StrokeKind::Inside);
            }
        }
    }
}

fn render_skills_view(app: &mut AppState, ui: &mut Ui) {
    let preset = app.theme_preset;
    let total_w = ui.available_width();
    let col_w = total_w.min(860.0);
    let pad = ((total_w - col_w) * 0.5).max(20.0);

    ScrollArea::vertical().id_salt("ag_skills_scroll").show(ui, |ui| {
        egui::Frame::new()
            .inner_margin(Margin::symmetric(0, 22))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 0.0;
                ui.add_space(pad);
                ui.vertical(|ui| {
                ui.set_width(col_w.max(300.0));
                ui.spacing_mut().item_spacing.y = 12.0;
                ui.horizontal(|ui| {
                    let (ib, _) = ui.allocate_exact_size(egui::vec2(34.0, 34.0), Sense::hover());
                    ui.painter().rect_filled(ib, CornerRadius::same(10), preset.accent_color().gamma_multiply(0.14));
                    paint_icon(ui.painter(), Rect::from_center_size(ib.center(), egui::vec2(18.0, 18.0)), Icon::Sparkles, preset.accent_color());
                    ui.label(RichText::new("Skills & Rules").font(theme::ui_font(22.0)).strong().color(theme::TEXT_PRIMARY()));
                });
                ui.label(RichText::new("Toggle reusable instruction packs injected into the agent prompt, or invoke any skill with /<id> in Chat.").font(theme::ui_font(12.0)).color(theme::TEXT_MUTED()));

                let all_skills = app.skills.clone();
                let mut save_enabled = false;
                for s in &all_skills {
                    let enabled = app.enabled_skills.contains(&s.id) || s.always;
                    egui::Frame::new()
                        .fill(if enabled { theme::GLASS_FILL_SELECTED() } else { theme::GLASS_FILL() })
                        .stroke(Stroke::new(0.85_f32, if enabled { preset.accent_color().gamma_multiply(0.45) } else { theme::GLASS_BORDER() }))
                        .corner_radius(CornerRadius::same(13))
                        .inner_margin(Margin::symmetric(16, 12))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(&s.name).font(theme::ui_font(13.5)).strong().color(theme::TEXT_PRIMARY()));
                                if ui
                                    .add(
                                        egui::Button::new(RichText::new(format!("/{}", s.id)).font(theme::code_font(10.0)).color(preset.purple_color()))
                                            .fill(theme::DARK_CODE_BOX())
                                            .stroke(Stroke::new(0.6_f32, preset.purple_color().gamma_multiply(0.35)))
                                            .corner_radius(CornerRadius::same(6)),
                                    )
                                    .on_hover_text("Use in Chat")
                                    .clicked()
                                {
                                    app.chat_input = format!("/{} ", s.id);
                                    app.ui.mode = AppMode::Chat;
                                    app.ui.viewing_hf_repo = false;
                                }
                                ui.label(RichText::new(s.source).font(theme::ui_font(9.5)).color(theme::TEXT_DIM()));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    let mut on = enabled;
                                    if ui
                                        .add_enabled(
                                            !s.always,
                                            egui::Button::new(
                                                RichText::new(if on { "Enabled" } else { "Off" })
                                                    .font(theme::ui_font(10.5))
                                                    .strong()
                                                    .color(if on { theme::ACCENT_PILL_TEXT() } else { theme::TEXT_MUTED() }),
                                            )
                                            .fill(if on { preset.accent_color() } else { theme::GLASS_FILL_STRONG() })
                                            .stroke(Stroke::NONE)
                                            .corner_radius(CornerRadius::same(99))
                                            .min_size(egui::vec2(64.0, 26.0)),
                                        )
                                        .clicked()
                                    {
                                        on = !on;
                                        if on {
                                            app.enabled_skills.insert(s.id.clone());
                                        } else {
                                            app.enabled_skills.remove(&s.id);
                                        }
                                        save_enabled = true;
                                    }
                                });
                            });
                            if !s.description.is_empty() {
                                ui.label(RichText::new(&s.description).font(theme::ui_font(11.0)).color(theme::TEXT_MUTED()));
                            }
                        });
                }
                if save_enabled {
                    let mut list: Vec<String> = app.enabled_skills.iter().cloned().collect();
                    list.sort();
                    app.settings.set("chat.enabled_skills", list.join(","));
                }

                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.add(
                        TextEdit::singleline(&mut app.new_skill_name)
                            .hint_text("New skill name…")
                            .desired_width(220.0),
                    );
                    if ui
                        .add(
                            egui::Button::new(RichText::new("Create Skill").font(theme::ui_font(11.5)).color(theme::ACCENT_PILL_TEXT()))
                                .fill(preset.accent_color())
                                .corner_radius(CornerRadius::same(8)),
                        )
                        .clicked()
                        && !app.new_skill_name.trim().is_empty()
                    {
                        let nm = app.new_skill_name.trim().to_string();
                        if let Ok((_id, path)) = skills::create_skill_template(&app.root, app.has_folder, &nm) {
                            app.new_skill_name.clear();
                            app.skills = skills::load_skills(&app.root, app.has_folder);
                            app.open_file(path);
                            app.open_code_drawer();
                        }
                    }
                });
                });
                });
            });
    });
}

fn render_settings_view(app: &mut AppState, ui: &mut Ui, ctx: &egui::Context) {
    let preset = app.theme_preset;
    let total_w = ui.available_width();
    let col_w = total_w.min(980.0);
    let pad = ((total_w - col_w) * 0.5).max(20.0);
    let mut picked_theme = None;
    let mut picked_mode = None;
    let mut custom_changed = false;
    let now = ui.input(|i| i.time);
    let active_toast = app
        .ui
        .settings_toast
        .as_ref()
        .filter(|(_, until)| now < *until)
        .map(|(m, _)| m.clone());

    let query = app.ui.settings_search.trim().to_ascii_lowercase();
    let searching = !query.is_empty();
    let matches_q = |keywords: &str| !searching || keywords.to_ascii_lowercase().contains(&query);

    ScrollArea::vertical().id_salt("ag_settings_scroll").show(ui, |ui| {
        egui::Frame::new()
            .inner_margin(Margin::symmetric(0, 22))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 0.0;
                    ui.add_space(pad);
                    ui.vertical(|ui| {
                        ui.set_width(col_w.max(320.0));
                        ui.spacing_mut().item_spacing.y = 14.0;

                        // Header bar + search box + toast
                        ui.horizontal(|ui| {
                            let (ib, _) = ui.allocate_exact_size(egui::vec2(34.0, 34.0), Sense::hover());
                            ui.painter().rect_filled(ib, CornerRadius::same(10), preset.purple_color().gamma_multiply(0.14));
                            ui.painter().rect_stroke(ib, CornerRadius::same(10), Stroke::new(0.8_f32, preset.purple_color().gamma_multiply(0.35)), egui::StrokeKind::Inside);
                            paint_icon(ui.painter(), Rect::from_center_size(ib.center(), egui::vec2(17.0, 17.0)), Icon::Settings, preset.purple_color());
                            ui.vertical(|ui| {
                                ui.spacing_mut().item_spacing.y = 1.0;
                                ui.label(RichText::new("Settings").font(theme::ui_font(20.0)).strong().color(theme::TEXT_PRIMARY()));
                                ui.label(RichText::new("Customize your local models, agent behavior, appearance, and studios.").font(theme::ui_font(11.5)).color(theme::TEXT_MUTED()));
                            });
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let search_box = egui::Frame::new()
                                    .fill(theme::DARK_CODE_BOX())
                                    .stroke(Stroke::new(0.8_f32, theme::GLASS_BORDER_BRIGHT()))
                                    .corner_radius(CornerRadius::same(9))
                                    .inner_margin(Margin::symmetric(9, 5));
                                search_box.show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        draw_icon(ui, Icon::Search, 12.5, theme::TEXT_DIM());
                                        ui.add(
                                            TextEdit::singleline(&mut app.ui.settings_search)
                                                .hint_text("Search settings…")
                                                .frame(false)
                                                .desired_width(170.0),
                                        );
                                        if !app.ui.settings_search.is_empty()
                                            && icon_button(ui, Icon::Close, 16.0, 9.0, Color32::TRANSPARENT, theme::GLASS_FILL_HOVER(), Stroke::NONE, theme::TEXT_DIM(), 4.0).clicked()
                                        {
                                            app.ui.settings_search.clear();
                                        }
                                    });
                                });
                                if let Some(msg) = active_toast {
                                    egui::Frame::new()
                                        .fill(theme::SUCCESS().gamma_multiply(0.14))
                                        .stroke(Stroke::new(0.7_f32, theme::SUCCESS().gamma_multiply(0.45)))
                                        .corner_radius(CornerRadius::same(8))
                                        .inner_margin(Margin::symmetric(10, 5))
                                        .show(ui, |ui| {
                                            ui.label(RichText::new(msg).font(theme::ui_font(11.0)).color(theme::SUCCESS()));
                                        });
                                }
                            });
                        });

                        // Divider
                        let (dr, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 1.0), Sense::hover());
                        ui.painter().line_segment([dr.left_center(), dr.right_center()], Stroke::new(1.0_f32, theme::DIVIDER_SUBTLE()));

                        let two_col = col_w >= 700.0;
                        let nav_items: [(SettingsTab, Icon, &str, &str); 8] = [
                            (SettingsTab::General, Icon::Settings, "General", "Engine, GPU, context"),
                            (SettingsTab::Appearance, Icon::Palette, "Appearance", "Dark/Light, custom theme"),
                            (SettingsTab::Voice, Icon::Mic, "Voice", "Mic, language, speech"),
                            (SettingsTab::Agent, Icon::ShieldLock, "Agent & Safety", "Access, tests, reasoning"),
                            (SettingsTab::Studios, Icon::Sliders, "Studios", "Image, Video, 3D defaults"),
                            (SettingsTab::Shortcuts, Icon::Keyboard, "Keyboard Shortcuts", "Keybindings"),
                            (SettingsTab::Notifications, Icon::Bell, "Notifications", "Alerts & sounds"),
                            (SettingsTab::ModelUsage, Icon::Activity, "Model Usage", "Tokens, RAM, GPU, data"),
                        ];

                        if !two_col {
                            ui.horizontal_wrapped(|ui| {
                                for (tab, _ic, lbl, _sub) in nav_items {
                                    pill_select(ui, lbl, app.ui.settings_tab == tab, preset, || {
                                        app.ui.settings_tab = tab;
                                        app.ui.settings_search.clear();
                                    });
                                }
                            });
                        }

                        ui.horizontal_top(|ui| {
                            ui.spacing_mut().item_spacing.x = 18.0;

                            if two_col {
                                ui.vertical(|ui| {
                                    ui.set_width(194.0);
                                    ui.spacing_mut().item_spacing.y = 4.0;
                                    for (tab, ic, lbl, sub) in nav_items {
                                        let active = !searching && app.ui.settings_tab == tab;
                                        let (rect, resp) = ui.allocate_exact_size(egui::vec2(194.0, 44.0), Sense::click());
                                        let hov = ctx.animate_bool_with_time(ui.id().with(("ag_set_nav", lbl)), resp.hovered(), 0.10);
                                        let bg = if active {
                                            theme::GLASS_FILL_SELECTED()
                                        } else if hov > 0.01 {
                                            theme::GLASS_FILL_HOVER().gamma_multiply(hov)
                                        } else {
                                            Color32::TRANSPARENT
                                        };
                                        ui.painter().rect_filled(rect, CornerRadius::same(10), bg);
                                        if active {
                                            ui.painter().rect_stroke(rect, CornerRadius::same(10), Stroke::new(0.8_f32, preset.purple_color().gamma_multiply(0.55)), egui::StrokeKind::Inside);
                                            let bar = Rect::from_min_size(egui::pos2(rect.left() + 3.0, rect.top() + 10.0), egui::vec2(2.5, rect.height() - 20.0));
                                            ui.painter().rect_filled(bar, CornerRadius::same(2), preset.purple_color());
                                        }
                                        paint_icon(
                                            ui.painter(),
                                            Rect::from_center_size(egui::pos2(rect.left() + 20.0, rect.center().y), egui::vec2(14.0, 14.0)),
                                            ic,
                                            if active { preset.purple_color() } else { lerp_color(theme::TEXT_DIM(), theme::TEXT_BODY(), hov) },
                                        );
                                        ui.painter().text(
                                            egui::pos2(rect.left() + 36.0, rect.top() + 8.0),
                                            egui::Align2::LEFT_TOP,
                                            lbl,
                                            theme::ui_font(12.0),
                                            if active { theme::TEXT_PRIMARY() } else { theme::TEXT_BODY() },
                                        );
                                        ui.painter().text(
                                            egui::pos2(rect.left() + 36.0, rect.top() + 24.0),
                                            egui::Align2::LEFT_TOP,
                                            sub,
                                            theme::ui_font(9.8),
                                            theme::TEXT_DIM(),
                                        );
                                        if resp.hovered() {
                                            ctx.set_cursor_icon(CursorIcon::PointingHand);
                                        }
                                        if resp.clicked() {
                                            app.ui.settings_tab = tab;
                                            app.ui.settings_search.clear();
                                        }
                                    }
                                });
                            }

                            ui.vertical(|ui| {
                                let content_w = if two_col { (col_w - 212.0).max(320.0) } else { ui.available_width() };
                                ui.set_width(content_w);
                                ui.spacing_mut().item_spacing.y = 14.0;
                                let mut any_shown = false;

                                let cur_tab = app.ui.settings_tab;
                                let show_tab = |t: SettingsTab| searching || cur_tab == t;

                                // ── 1. General & Model ──────────────────────────────────
                                if show_tab(SettingsTab::General) && matches_q("general model folder download location workspace directory code path inference gpu cuda threads speed sparsity turbo ultra exact balanced context window reply tokens host endpoint hugging face compatible") {
                                    any_shown = true;
                                    settings_card_icon(ui, Icon::Folder, "Folders & Locations", "Choose where downloaded models are stored and where the AI writes code.", preset.accent_color(), |ui| {
                                        let models_dir_lbl = app.hub.models_dir.clone();
                                        setting_row(ui, "Model download folder", &models_dir_lbl, |ui| {
                                            ui.horizontal(|ui| {
                                                if ui.small_button("Change…").clicked() {
                                                    if let Some(dir) = win32_snap::pick_folder("Choose Model Download Folder") {
                                                        let p = dir.to_string_lossy().to_string();
                                                        app.settings.set("hub.models_dir", p.clone());
                                                        let note = app.hub.set_models_dir(p);
                                                        app.ui.settings_toast = Some((note, now + 3.0));
                                                    }
                                                }
                                                if ui.small_button("Open").clicked() {
                                                    let p = PathBuf::from(&app.hub.models_dir);
                                                    let _ = std::fs::create_dir_all(&p);
                                                    #[cfg(target_os = "windows")]
                                                    {
                                                        let _ = Command::new("explorer").arg(&p).spawn();
                                                    }
                                                }
                                            });
                                        });
                                        setting_divider(ui);
                                        let ws_desc = if app.has_folder {
                                            app.root.display().to_string()
                                        } else {
                                            "No folder selected — choose a directory for AI code & edits".to_string()
                                        };
                                        setting_row(ui, "AI workspace folder", &ws_desc, |ui| {
                                            ui.horizontal(|ui| {
                                                if ui.small_button("Choose folder…").clicked() {
                                                    if let Some(dir) = win32_snap::pick_folder("Choose AI Workspace Folder") {
                                                        app.open_project_folder(dir.clone());
                                                        app.ui.settings_toast = Some((format!("Workspace set to {}", dir.display()), now + 3.0));
                                                    }
                                                }
                                                if app.has_folder && ui.small_button("Open").clicked() {
                                                    #[cfg(target_os = "windows")]
                                                    {
                                                        let _ = Command::new("explorer").arg(&app.root).spawn();
                                                    }
                                                }
                                            });
                                        });
                                    });

                                    settings_card_icon(ui, Icon::Cpu, "Local Inference Defaults", "Controls applied the next time you load a model from Models or the sidebar.", preset.purple_color(), |ui| {
                                        setting_row(ui, "CUDA GPU acceleration", "Offload active model layers onto NVIDIA GPU when available.", |ui| {
                                            if toggle_switch(ui, &mut app.hub.cfg_cuda, preset.accent_color()) {
                                                app.settings.set("hub.cfg_cuda", if app.hub.cfg_cuda { "1" } else { "0" });
                                            }
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "CPU threads", "Match physical CPU cores (6 on Ryzen 5 4600H); too many threads stalls decode.", |ui| {
                                            if ui.add(egui::Slider::new(&mut app.hub.cfg_threads, 1..=32).fixed_decimals(0)).changed() {
                                                app.settings.set("hub.cfg_threads", app.hub.cfg_threads.to_string());
                                            }
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Speed / sparsity profile", "Higher presets trade a tiny bit of accuracy for faster tokens/sec.", |ui| {
                                            ui.horizontal_wrapped(|ui| {
                                                for (i, lbl) in [(0u8, "Exact"), (1, "Balanced"), (2, "Turbo"), (3, "Ultra")] {
                                                    pill_select(ui, lbl, app.hub.cfg_speed == i, preset, || {
                                                        app.hub.cfg_speed = i;
                                                        app.settings.set("hub.cfg_speed", i.to_string());
                                                    });
                                                }
                                            });
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Model context window", "Maximum KV cache sequence length allocated on model load.", |ui| {
                                            ui.horizontal_wrapped(|ui| {
                                                for (lbl, v) in [("8k", 8192u32), ("16k", 16384), ("32k", 32768), ("64k", 65536)] {
                                                    pill_select(ui, lbl, app.hub.cfg_max_seq == v, preset, || {
                                                        app.hub.cfg_max_seq = v;
                                                        app.settings.set("hub.cfg_max_seq", v.to_string());
                                                    });
                                                }
                                            });
                                        });
                                    });

                                    settings_card_icon(ui, Icon::MessageSquare, "Conversation Limits & Hub", "Prompt budgeting, reply length, and Hugging Face discovery preferences.", theme::BLUE(), |ui| {
                                        setting_row(ui, "Context budget", "Target token budget packed into each chat turn.", |ui| {
                                            ui.horizontal_wrapped(|ui| {
                                                for (lbl, v) in [("8k", 8_000usize), ("16k", 16_000), ("32k", 32_000), ("64k", 64_000), ("128k", 128_000)] {
                                                    pill_select(ui, lbl, app.context_budget == v, preset, || {
                                                        app.context_budget = v;
                                                        app.settings.set("chat.context_budget", v.to_string());
                                                    });
                                                }
                                            });
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Max reply tokens", "Set to Unlimited to generate up to the active context window.", |ui| {
                                            ui.horizontal_wrapped(|ui| {
                                                for (lbl, v) in [("Unlimited", 0u32), ("1024", 1024), ("2048", 2048), ("4096", 4096), ("8192", 8192), ("16384", 16384)] {
                                                    pill_select(ui, lbl, app.max_reply_tokens == v, preset, || {
                                                        app.max_reply_tokens = v;
                                                        app.settings.set("chat.max_reply_tokens", v.to_string());
                                                    });
                                                }
                                            });
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Compatible HF repos only", "Hide Hugging Face models flagged unsupported by this engine.", |ui| {
                                            if toggle_switch(ui, &mut app.hub.hf_compatible_only, preset.accent_color()) {
                                                app.settings.set("hub.hf_compatible_only", if app.hub.hf_compatible_only { "1" } else { "0" });
                                            }
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Local host endpoint", "Active control-plane address managed by wininfer-host.", |ui| {
                                            ui.horizontal(|ui| {
                                                ui.label(RichText::new(&app.host_addr).font(theme::code_font(11.0)).color(theme::TEXT_MUTED()));
                                                if ui.small_button("Open Models").clicked() {
                                                    app.ui.mode = AppMode::Models;
                                                }
                                                if ui.small_button("Refresh").clicked() {
                                                    app.hub.refresh_local_models();
                                                    app.ui.settings_toast = Some(("Refreshed local models".to_string(), now + 2.0));
                                                }
                                            });
                                        });
                                    });
                                }

                                // ── 2. Agent & Safety ───────────────────────────────────
                                if show_tab(SettingsTab::Agent) && matches_q("agent safety permissions full access build plan auto run tests think reasoning attach context file skills clear chat") {
                                    any_shown = true;
                                    settings_card_icon(ui, Icon::ShieldLock, "Execution & Permissions", "Define how autonomously the agent can create, edit, and run workspace actions.", theme::WARNING(), |ui| {
                                        setting_row(ui, "Default agent mode", "Build executes edits and tools immediately; Plan drafts steps first.", |ui| {
                                            ui.horizontal(|ui| {
                                                pill_select(ui, "Build", app.agent_mode == AgentMode::Act, preset, || {
                                                    app.agent_mode = AgentMode::Act;
                                                    app.settings.set("agent.default_mode", "act");
                                                });
                                                pill_select(ui, "Plan", app.agent_mode == AgentMode::Plan, preset, || {
                                                    app.agent_mode = AgentMode::Plan;
                                                    app.settings.set("agent.default_mode", "plan");
                                                });
                                            });
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Full workspace access", "Create, edit, rename, delete files and run commands without prompting.", |ui| {
                                            if toggle_switch(ui, &mut app.full_access, preset.accent_color()) {
                                                app.settings.set("agent.full_access", if app.full_access { "1" } else { "0" });
                                            }
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Auto-run bounded checks", "Automatically run allowlisted cargo check / test / clippy commands.", |ui| {
                                            if toggle_switch(ui, &mut app.auto_run_tests, preset.accent_color()) {
                                                app.settings.set("agent.auto_run_tests", if app.auto_run_tests { "1" } else { "0" });
                                            }
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Reasoning preamble (<think>)", "Show chain-of-thought reasoning before replies (off is faster).", |ui| {
                                            if toggle_switch(ui, &mut app.think_mode, preset.accent_color()) {
                                                app.settings.set("chat.think_mode", if app.think_mode { "1" } else { "0" });
                                            }
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Auto-attach active file & map", "Include the open file and repository outline in every prompt.", |ui| {
                                            if toggle_switch(ui, &mut app.attach_file_ctx, preset.accent_color()) {
                                                app.settings.set("chat.attach_file_ctx", if app.attach_file_ctx { "1" } else { "0" });
                                            }
                                        });
                                    });

                                    settings_card_icon(ui, Icon::Sparkles, "Skills & Conversation", "Quick actions for agent skills and active chat history.", preset.purple_color(), |ui| {
                                        setting_row(ui, "Manage skills & rules", &format!("{} skill{} currently loaded ({} enabled).", app.skills.len(), if app.skills.len() == 1 { "" } else { "s" }, app.enabled_skills.len()), |ui| {
                                            if ui.button("Open Skills").clicked() {
                                                app.ui.mode = AppMode::Skills;
                                            }
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Reset current conversation", "Archive or clear messages and pending file state in the chat canvas.", |ui| {
                                            if ui.button("New chat").clicked() {
                                                start_new_chat(app);
                                                app.ui.settings_toast = Some(("Started fresh chat".to_string(), now + 2.0));
                                            }
                                        });
                                    });
                                }

                                // ── 3. Appearance ───────────────────────────────────────
                                if show_tab(SettingsTab::Appearance) && matches_q("appearance theme light bright dark mode obsidian slate dusk colors font size terminal code wrap auto save sidebar layout width") {
                                    any_shown = true;
                                    settings_card_icon(ui, Icon::Palette, "Color Mode & Theme", "Switch cleanly between bright Light mode and Dark mode, plus accent palette.", preset.purple_color(), |ui| {
                                        let mode_w = ((ui.available_width() - 10.0) * 0.5).max(140.0);
                                        ui.horizontal(|ui| {
                                            ui.spacing_mut().item_spacing.x = 10.0;
                                            for m in [theme::ThemeMode::Dark, theme::ThemeMode::Light] {
                                                if mode_card(ui, m, app.theme_mode == m, preset, mode_w, ctx) {
                                                    picked_mode = Some(m);
                                                }
                                            }
                                        });
                                        ui.add_space(4.0);
                                        let swatch_w = ((ui.available_width() - 20.0) / 3.0).max(120.0);
                                        ui.horizontal(|ui| {
                                            ui.spacing_mut().item_spacing.x = 10.0;
                                            for p in [theme::ThemePreset::Twilight, theme::ThemePreset::Lagoon, theme::ThemePreset::Rosewood] {
                                                if theme_swatch_card(ui, p, app.theme_mode, app.theme_preset == p, swatch_w, ctx) {
                                                    picked_theme = Some(p);
                                                }
                                            }
                                        });
                                    });

                                    settings_card_icon(ui, Icon::Sliders, "Custom Theme Studio", "Customize every surface, text, accent, semantic color, and corner style.", theme::PURPLE(), |ui| {
                                        setting_row(ui, "Enable custom theme", "Override the preset palette with your own colors below.", |ui| {
                                            if toggle_switch(ui, &mut app.custom_theme_enabled, preset.accent_color()) {
                                                app.settings.set("theme.custom_enabled", if app.custom_theme_enabled { "1" } else { "0" });
                                                custom_changed = true;
                                            }
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Corner style", "Control roundness of controls, panels, and popovers.", |ui| {
                                            ui.horizontal(|ui| {
                                                for (i, lbl) in [(0u8, "Sharp"), (1, "Balanced"), (2, "Rounded")] {
                                                    pill_select(ui, lbl, app.custom_theme.corner_style == i, preset, || {
                                                        app.custom_theme.corner_style = i;
                                                        app.settings.set("theme.corner_style", i.to_string());
                                                        custom_changed = true;
                                                    });
                                                }
                                            });
                                        });
                                        setting_divider(ui);
                                        ui.horizontal(|ui| {
                                            if ui.small_button("Seed from preset").clicked() {
                                                let keep_cs = app.custom_theme.corner_style;
                                                app.custom_theme = theme::CustomTheme::from_preset_mode(app.theme_preset, app.theme_mode);
                                                app.custom_theme.corner_style = keep_cs;
                                                app.custom_theme_enabled = true;
                                                app.settings.set("theme.custom_enabled", "1");
                                                persist_custom_theme(&mut app.settings, &app.custom_theme);
                                                custom_changed = true;
                                                app.ui.settings_toast = Some(("Seeded custom colors".to_string(), now + 2.0));
                                            }
                                            if ui.small_button("Copy hex JSON").clicked() {
                                                let json = serde_json::json!({
                                                    "bg_base": theme::format_hex(app.custom_theme.bg_base),
                                                    "panel": theme::format_hex(app.custom_theme.panel),
                                                    "card": theme::format_hex(app.custom_theme.card),
                                                    "border": theme::format_hex(app.custom_theme.border),
                                                    "code_box": theme::format_hex(app.custom_theme.code_box),
                                                    "accent": theme::format_hex(app.custom_theme.accent),
                                                    "purple": theme::format_hex(app.custom_theme.purple),
                                                    "text_primary": theme::format_hex(app.custom_theme.text_primary),
                                                    "text_muted": theme::format_hex(app.custom_theme.text_muted),
                                                    "success": theme::format_hex(app.custom_theme.success),
                                                    "warning": theme::format_hex(app.custom_theme.warning),
                                                    "removed": theme::format_hex(app.custom_theme.removed),
                                                    "corner_style": app.custom_theme.corner_style,
                                                });
                                                ctx.copy_text(json.to_string());
                                                app.ui.settings_toast = Some(("Copied theme JSON".to_string(), now + 2.0));
                                            }
                                            if ui.small_button("Reset custom").clicked() {
                                                app.custom_theme = theme::CustomTheme::from_preset_mode(app.theme_preset, app.theme_mode);
                                                app.custom_theme_enabled = false;
                                                app.settings.set("theme.custom_enabled", "0");
                                                app.settings.set("theme.corner_style", "1");
                                                persist_custom_theme(&mut app.settings, &app.custom_theme);
                                                custom_changed = true;
                                                app.ui.settings_toast = Some(("Custom theme reset".to_string(), now + 2.0));
                                            }
                                        });
                                        ui.add_space(4.0);
                                        let col_w3 = ((ui.available_width() - 16.0) / 3.0).max(120.0);
                                        let mut color_slots: [(&str, &str, Color32); 12] = [
                                            ("Background", "theme.custom.bg_base", app.custom_theme.bg_base),
                                            ("Sidebar & bar", "theme.custom.panel", app.custom_theme.panel),
                                            ("Cards", "theme.custom.card", app.custom_theme.card),
                                            ("Borders", "theme.custom.border", app.custom_theme.border),
                                            ("Code box", "theme.custom.code_box", app.custom_theme.code_box),
                                            ("Accent", "theme.custom.accent", app.custom_theme.accent),
                                            ("Highlight", "theme.custom.purple", app.custom_theme.purple),
                                            ("Text primary", "theme.custom.text_primary", app.custom_theme.text_primary),
                                            ("Text muted", "theme.custom.text_muted", app.custom_theme.text_muted),
                                            ("Success", "theme.custom.success", app.custom_theme.success),
                                            ("Warning", "theme.custom.warning", app.custom_theme.warning),
                                            ("Error", "theme.custom.removed", app.custom_theme.removed),
                                        ];
                                        for chunk_start in (0..color_slots.len()).step_by(3) {
                                            ui.horizontal(|ui| {
                                                ui.spacing_mut().item_spacing.x = 8.0;
                                                for idx in chunk_start..(chunk_start + 3).min(color_slots.len()) {
                                                    let (label, key, mut col) = color_slots[idx];
                                                    egui::Frame::new()
                                                        .fill(theme::DARK_CODE_BOX())
                                                        .stroke(Stroke::new(0.6_f32, theme::GLASS_BORDER()))
                                                        .corner_radius(CornerRadius::same(8))
                                                        .inner_margin(Margin::symmetric(8, 5))
                                                        .show(ui, |ui| {
                                                            ui.set_width((col_w3 - 16.0).max(90.0));
                                                            ui.horizontal(|ui| {
                                                                if ui.color_edit_button_srgba(&mut col).changed() {
                                                                    color_slots[idx].2 = col;
                                                                    app.custom_theme_enabled = true;
                                                                    app.settings.set("theme.custom_enabled", "1");
                                                                    app.settings.set(key, theme::format_hex(col));
                                                                    custom_changed = true;
                                                                }
                                                                ui.vertical(|ui| {
                                                                    ui.spacing_mut().item_spacing.y = 0.0;
                                                                    ui.label(RichText::new(label).font(theme::ui_font(10.5)).color(theme::TEXT_BODY()));
                                                                    ui.label(RichText::new(theme::format_hex(col)).font(theme::code_font(9.0)).color(theme::TEXT_DIM()));
                                                                });
                                                            });
                                                        });
                                                }
                                            });
                                        }
                                        app.custom_theme.bg_base = color_slots[0].2;
                                        app.custom_theme.panel = color_slots[1].2;
                                        app.custom_theme.card = color_slots[2].2;
                                        app.custom_theme.border = color_slots[3].2;
                                        app.custom_theme.code_box = color_slots[4].2;
                                        app.custom_theme.accent = color_slots[5].2;
                                        app.custom_theme.purple = color_slots[6].2;
                                        app.custom_theme.text_primary = color_slots[7].2;
                                        app.custom_theme.text_muted = color_slots[8].2;
                                        app.custom_theme.success = color_slots[9].2;
                                        app.custom_theme.warning = color_slots[10].2;
                                        app.custom_theme.removed = color_slots[11].2;
                                    });

                                    settings_card_icon(ui, Icon::FileCode, "Typography & Code Drawer", "Tune reading comfort across the entire app, code drawer, and console.", theme::BLUE(), |ui| {
                                        let mut ui_sc = theme::ui_scale();
                                        setting_row(ui, "Global UI text scale", "Scales all labels, buttons, sidebar items, and cards together.", |ui| {
                                            if ui.add(egui::Slider::new(&mut ui_sc, 0.90..=1.45).step_by(0.02).fixed_decimals(2).suffix("×")).changed() {
                                                theme::set_ui_scale(ui_sc);
                                                app.settings.set("ui.text_scale", format!("{ui_sc:.2}"));
                                            }
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Code font size", "Applies to code previews, diffs, and the right Code drawer.", |ui| {
                                            if ui.add(egui::Slider::new(&mut app.code_font_size, 10.0..=20.0).fixed_decimals(0).suffix(" px")).changed() {
                                                app.settings.set("editor.font_size", format!("{:.0}", app.code_font_size));
                                            }
                                        });
                                        // Live monospace preview box
                                        egui::Frame::new()
                                            .fill(theme::DARK_CODE_BOX())
                                            .stroke(Stroke::new(0.6_f32, theme::GLASS_BORDER()))
                                            .corner_radius(CornerRadius::same(8))
                                            .inner_margin(Margin::symmetric(12, 8))
                                            .show(ui, |ui| {
                                                ui.set_width(ui.available_width());
                                                let mut job = LayoutJob::default();
                                                job.append("fn ", 0.0, TextFormat::simple(theme::code_font(app.code_font_size), theme::SYN_KEYWORD()));
                                                job.append("launch", 0.0, TextFormat::simple(theme::code_font(app.code_font_size), theme::SYN_FUNCTION()));
                                                job.append("() -> ", 0.0, TextFormat::simple(theme::code_font(app.code_font_size), theme::TEXT_BODY()));
                                                job.append("&'static str", 0.0, TextFormat::simple(theme::code_font(app.code_font_size), theme::SYN_TYPE()));
                                                job.append(" { ", 0.0, TextFormat::simple(theme::code_font(app.code_font_size), theme::TEXT_BODY()));
                                                job.append("\"WinInfer ready\"", 0.0, TextFormat::simple(theme::code_font(app.code_font_size), theme::SYN_STRING()));
                                                job.append(" }", 0.0, TextFormat::simple(theme::code_font(app.code_font_size), theme::TEXT_BODY()));
                                                ui.label(job);
                                            });
                                        setting_divider(ui);
                                        setting_row(ui, "Console font size", "Font size used inside the right-drawer PTY terminal.", |ui| {
                                            if ui.add(egui::Slider::new(&mut app.terminals.font_size, 10.0..=20.0).fixed_decimals(0).suffix(" px")).changed() {
                                                app.settings.set("terminal.font_size", format!("{:.0}", app.terminals.font_size));
                                            }
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Word wrap in Code drawer", "Wrap long lines instead of scrolling horizontally.", |ui| {
                                            if toggle_switch(ui, &mut app.word_wrap, preset.accent_color()) {
                                                app.settings.set("editor.word_wrap", if app.word_wrap { "1" } else { "0" });
                                            }
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Auto-save edited files", "Automatically write dirty files 1 second after typing stops.", |ui| {
                                            if toggle_switch(ui, &mut app.auto_save, preset.accent_color()) {
                                                app.settings.set("auto_save", if app.auto_save { "1" } else { "0" });
                                            }
                                        });
                                    });

                                    settings_card_icon(ui, Icon::SidebarLeft, "Workspace Layout", "Configure startup sidebar visibility, default tab, and panel sizes.", theme::SUCCESS(), |ui| {
                                        let mut sb_default = app.settings.get_bool("ui.sidebar_open", true);
                                        setting_row(ui, "Open left sidebar at launch", "Start with the Hugging Face / Chats sidebar expanded.", |ui| {
                                            if toggle_switch(ui, &mut sb_default, preset.accent_color()) {
                                                app.settings.set("ui.sidebar_open", if sb_default { "1" } else { "0" });
                                            }
                                        });
                                        setting_divider(ui);
                                        let def_chats = app.settings.get("ui.sidebar_tab") == Some("chats");
                                        setting_row(ui, "Default sidebar view", "Choose which tab opens first when WinInfer launches.", |ui| {
                                            ui.horizontal(|ui| {
                                                pill_select(ui, "Hugging Face", !def_chats, preset, || {
                                                    app.settings.set("ui.sidebar_tab", "hf");
                                                    app.ui.sidebar_tab = SidebarTab::HuggingFace;
                                                });
                                                pill_select(ui, "Chats", def_chats, preset, || {
                                                    app.settings.set("ui.sidebar_tab", "chats");
                                                    app.ui.sidebar_tab = SidebarTab::Chats;
                                                });
                                            });
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Reset panel widths", "Restore sidebar (280px) and right drawer (440px) to defaults.", |ui| {
                                            if ui.small_button("Reset widths").clicked() {
                                                app.ui.sidebar_w = theme::LEFT_SIDEBAR_W;
                                                app.ui.drawer_w = theme::RIGHT_DRAWER_W;
                                                app.ui.settings_toast = Some(("Panel widths reset".to_string(), now + 2.0));
                                            }
                                        });
                                    });
                                }

                                // ── 3b. Voice ───────────────────────────────────────────
                                if show_tab(SettingsTab::Voice) && matches_q("voice microphone mic speech audio whisper piper tts language auto send endpoint rate") {
                                    any_shown = true;
                                    settings_card_icon(ui, Icon::Mic, "Voice Input & Speech", "Configure local speech-to-text (Whisper) and text-to-speech (Piper/Kokoro) preferences.", preset.purple_color(), |ui| {
                                        setting_row(ui, "Enable voice controls", "Prepare voice input preferences for a connected local speech server.", |ui| {
                                            if toggle_switch(ui, &mut app.ui.voice_enabled, preset.accent_color()) {
                                                app.settings.set("voice.enabled", if app.ui.voice_enabled { "1" } else { "0" });
                                            }
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Auto-send after speaking", "Send the transcribed message automatically when silence is detected.", |ui| {
                                            if toggle_switch(ui, &mut app.ui.voice_auto_send, preset.accent_color()) {
                                                app.settings.set("voice.auto_send", if app.ui.voice_auto_send { "1" } else { "0" });
                                            }
                                        });
                                        setting_divider(ui);
                                        let langs = ["Auto", "English", "Hindi", "Spanish", "Japanese"];
                                        setting_row(ui, "Recognition language", "Preferred language hint passed to the speech server.", |ui| {
                                            ui.horizontal_wrapped(|ui| {
                                                for (i, lbl) in langs.iter().enumerate() {
                                                    pill_select(ui, lbl, app.ui.voice_language == i, preset, || {
                                                        app.ui.voice_language = i;
                                                        app.settings.set("voice.language", i.to_string());
                                                    });
                                                }
                                            });
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Read replies aloud (TTS)", "Synthesize assistant replies using your configured voice server.", |ui| {
                                            if toggle_switch(ui, &mut app.ui.voice_tts, preset.accent_color()) {
                                                app.settings.set("voice.tts", if app.ui.voice_tts { "1" } else { "0" });
                                            }
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Speech speed", "Playback rate multiplier for voice replies.", |ui| {
                                            if ui.add(egui::Slider::new(&mut app.ui.voice_rate, 0.5..=2.0).fixed_decimals(2).suffix("×")).changed() {
                                                app.settings.set("voice.rate", format!("{:.2}", app.ui.voice_rate));
                                            }
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Local voice endpoint", "Whisper / Piper HTTP server base URL.", |ui| {
                                            ui.horizontal(|ui| {
                                                if ui.add(TextEdit::singleline(&mut app.ui.voice_endpoint).desired_width(190.0)).changed() {
                                                    app.settings.set("voice.endpoint", app.ui.voice_endpoint.clone());
                                                }
                                                if ui.small_button("Check").clicked() {
                                                    app.ui.voice_notice = format!("Voice preferences saved. Connect a local Whisper/Piper server at {} to activate live audio.", app.ui.voice_endpoint);
                                                }
                                            });
                                        });
                                        if !app.ui.voice_notice.is_empty() {
                                            ui.label(RichText::new(&app.ui.voice_notice).font(theme::ui_font(10.5)).color(theme::WARNING()));
                                        }
                                    });
                                }

                                // ── 4. Studios & Endpoints ──────────────────────────────
                                if show_tab(SettingsTab::Studios) && matches_q("studios endpoints image video 3d comfyui trellis hunyuan wan aspect steps cfg batch duration fps camera polycount format glb obj") {
                                    any_shown = true;
                                    let img_aspects = ["1:1", "16:9", "9:16", "4:3"];
                                    let img_styles = ["Cinematic", "Photoreal", "Anime", "3D Render", "Concept"];
                                    settings_card_icon(ui, Icon::Image, "Image Studio Defaults", "Local HTTP endpoint and generation presets for Image Studio.", preset.purple_color(), |ui| {
                                        setting_row(ui, "Local endpoint", "ComfyUI / Diffusers / A1111 base URL.", |ui| {
                                            if ui.add(TextEdit::singleline(&mut app.ui.img_endpoint).desired_width(220.0)).changed() {
                                                app.settings.set("studio.image_endpoint", app.ui.img_endpoint.clone());
                                            }
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Default aspect ratio", "Initial canvas aspect for new image prompts.", |ui| {
                                            ui.horizontal_wrapped(|ui| {
                                                for (i, lbl) in img_aspects.iter().enumerate() {
                                                    pill_select(ui, lbl, app.ui.img_aspect == i, preset, || {
                                                        app.ui.img_aspect = i;
                                                        app.settings.set("studio.img_aspect", i.to_string());
                                                    });
                                                }
                                            });
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Default style", "Style preset selected on launch.", |ui| {
                                            ui.horizontal_wrapped(|ui| {
                                                for (i, lbl) in img_styles.iter().enumerate() {
                                                    pill_select(ui, lbl, app.ui.img_style == i, preset, || {
                                                        app.ui.img_style = i;
                                                        app.settings.set("studio.img_style", i.to_string());
                                                    });
                                                }
                                            });
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Default steps & CFG", "Sampling iterations and guidance scale.", |ui| {
                                            ui.horizontal(|ui| {
                                                if ui.add(egui::Slider::new(&mut app.ui.img_steps, 4..=60).fixed_decimals(0).prefix("Steps ")).changed() {
                                                    app.settings.set("studio.img_steps", app.ui.img_steps.to_string());
                                                }
                                                if ui.add(egui::Slider::new(&mut app.ui.img_cfg, 1.0..=15.0).fixed_decimals(1).prefix("CFG ")).changed() {
                                                    app.settings.set("studio.img_cfg", format!("{:.1}", app.ui.img_cfg));
                                                }
                                            });
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Batch size", "Default number of images per run.", |ui| {
                                            ui.horizontal(|ui| {
                                                for b in [1u32, 2, 4] {
                                                    let l = format!("{b}×");
                                                    pill_select(ui, &l, app.ui.img_batch == b, preset, || {
                                                        app.ui.img_batch = b;
                                                        app.settings.set("studio.img_batch", b.to_string());
                                                    });
                                                }
                                            });
                                        });
                                    });

                                    let vid_aspects = ["16:9", "9:16", "1:1"];
                                    let vid_motions = ["Static", "Pan", "Orbit", "Zoom", "Handheld"];
                                    settings_card_icon(ui, Icon::Video, "Video Studio Defaults", "Local HTTP endpoint and timeline presets for Video Studio.", theme::BLUE(), |ui| {
                                        setting_row(ui, "Local endpoint", "ComfyUI Wan / LTX-Video server URL.", |ui| {
                                            if ui.add(TextEdit::singleline(&mut app.ui.vid_endpoint).desired_width(220.0)).changed() {
                                                app.settings.set("studio.video_endpoint", app.ui.vid_endpoint.clone());
                                            }
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Default aspect & clip length", "Aspect ratio, duration (seconds), and frame rate.", |ui| {
                                            ui.horizontal_wrapped(|ui| {
                                                for (i, lbl) in vid_aspects.iter().enumerate() {
                                                    pill_select(ui, lbl, app.ui.vid_aspect == i, preset, || {
                                                        app.ui.vid_aspect = i;
                                                        app.settings.set("studio.vid_aspect", i.to_string());
                                                    });
                                                }
                                                for d in [3u32, 5, 8] {
                                                    let l = format!("{d}s");
                                                    pill_select(ui, &l, app.ui.vid_duration == d, preset, || {
                                                        app.ui.vid_duration = d;
                                                        app.settings.set("studio.vid_duration", d.to_string());
                                                    });
                                                }
                                                for f in [16u32, 24, 30] {
                                                    let l = format!("{f} fps");
                                                    pill_select(ui, &l, app.ui.vid_fps == f, preset, || {
                                                        app.ui.vid_fps = f;
                                                        app.settings.set("studio.vid_fps", f.to_string());
                                                    });
                                                }
                                            });
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Default camera motion", "Camera rig preset applied to new video shots.", |ui| {
                                            ui.horizontal_wrapped(|ui| {
                                                for (i, lbl) in vid_motions.iter().enumerate() {
                                                    pill_select(ui, lbl, app.ui.vid_motion == i, preset, || {
                                                        app.ui.vid_motion = i;
                                                        app.settings.set("studio.vid_motion", i.to_string());
                                                    });
                                                }
                                            });
                                        });
                                    });

                                    let d3_styles = ["Voxel", "Low-Poly", "Stylized", "PBR", "Sculpt"];
                                    let d3_polys = ["5k", "20k", "50k", "100k"];
                                    let d3_fmts = ["GLB", "OBJ", "FBX", "USDZ"];
                                    settings_card_icon(ui, Icon::Cube, "3D Studio Defaults", "Local mesh server URL and export format defaults.", theme::SUCCESS(), |ui| {
                                        setting_row(ui, "Local endpoint", "TRELLIS / Hunyuan3D / TripoSR server URL.", |ui| {
                                            if ui.add(TextEdit::singleline(&mut app.ui.d3_endpoint).desired_width(220.0)).changed() {
                                                app.settings.set("studio.3d_endpoint", app.ui.d3_endpoint.clone());
                                            }
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Default mesh style", "Visual silhouette style for 3D generation.", |ui| {
                                            ui.horizontal_wrapped(|ui| {
                                                for (i, lbl) in d3_styles.iter().enumerate() {
                                                    pill_select(ui, lbl, app.ui.d3_style == i, preset, || {
                                                        app.ui.d3_style = i;
                                                        app.settings.set("studio.d3_style", i.to_string());
                                                    });
                                                }
                                            });
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Polycount & export format", "Target triangle budget and output mesh container.", |ui| {
                                            ui.horizontal_wrapped(|ui| {
                                                for (i, lbl) in d3_polys.iter().enumerate() {
                                                    pill_select(ui, lbl, app.ui.d3_poly == i, preset, || {
                                                        app.ui.d3_poly = i;
                                                        app.settings.set("studio.d3_poly", i.to_string());
                                                    });
                                                }
                                                for (i, lbl) in d3_fmts.iter().enumerate() {
                                                    pill_select(ui, lbl, app.ui.d3_format == i, preset, || {
                                                        app.ui.d3_format = i;
                                                        app.settings.set("studio.d3_format", i.to_string());
                                                    });
                                                }
                                            });
                                        });
                                    });
                                }

                                // ── 5. Keyboard Shortcuts ───────────────────────────────
                                if show_tab(SettingsTab::Shortcuts) && matches_q("shortcuts keyboard keys ctrl switch chat image video 3d models sidebar folder save console zoom escape settings") {
                                    any_shown = true;
                                    settings_card_icon(ui, Icon::Keyboard, "Keyboard Shortcuts", "Fast navigation across studios, files, settings, and the right drawer.", preset.purple_color(), |ui| {
                                        let bindings = [
                                            ("Open / toggle Settings", "Ctrl + ,"),
                                            ("Switch to Chat & Code", "Ctrl + 1"),
                                            ("Switch to Image Studio", "Ctrl + 2"),
                                            ("Switch to Video Studio", "Ctrl + 3"),
                                            ("Switch to 3D Studio", "Ctrl + 4"),
                                            ("Switch to Models & Loader", "Ctrl + 5"),
                                            ("Toggle left sidebar", "Ctrl + B"),
                                            ("Open workspace folder", "Ctrl + O"),
                                            ("Quick-open file palette", "Ctrl + P"),
                                            ("Open Console drawer", "Ctrl + J"),
                                            ("Save active file", "Ctrl + S"),
                                            ("Save all open files", "Ctrl + Shift + S"),
                                            ("Zoom code font size", "Ctrl + + / - / 0"),
                                            ("Dismiss popover or drawer", "Esc"),
                                        ];
                                        for (idx, (desc, keys)) in bindings.iter().enumerate() {
                                            if idx > 0 {
                                                setting_divider(ui);
                                            }
                                            ui.horizontal(|ui| {
                                                ui.label(RichText::new(*desc).font(theme::ui_font(12.0)).color(theme::TEXT_BODY()));
                                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                                    keycap(ui, keys);
                                                });
                                            });
                                        }
                                    });
                                }

                                // ── 5b. Notifications ───────────────────────────────────
                                if show_tab(SettingsTab::Notifications) && matches_q("notifications alerts sound chime reply approval error toast test") {
                                    any_shown = true;
                                    settings_card_icon(ui, Icon::Bell, "Notifications & Alerts", "Control when WinInfer notifies you about replies, approvals, and errors.", theme::WARNING(), |ui| {
                                        setting_row(ui, "Enable notifications", "Master switch for in-app status notices and alerts.", |ui| {
                                            if toggle_switch(ui, &mut app.ui.notify_enabled, preset.accent_color()) {
                                                app.settings.set("notify.enabled", if app.ui.notify_enabled { "1" } else { "0" });
                                            }
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Reply finished", "Notify when a long generation or task completes.", |ui| {
                                            if toggle_switch(ui, &mut app.ui.notify_reply, preset.accent_color()) {
                                                app.settings.set("notify.on_reply", if app.ui.notify_reply { "1" } else { "0" });
                                            }
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Approval required", "Highlight when an agent action waits for your permission.", |ui| {
                                            if toggle_switch(ui, &mut app.ui.notify_approval, preset.accent_color()) {
                                                app.settings.set("notify.on_approval", if app.ui.notify_approval { "1" } else { "0" });
                                            }
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Errors & warnings", "Alert if a model load, download, or command fails.", |ui| {
                                            if toggle_switch(ui, &mut app.ui.notify_errors, preset.accent_color()) {
                                                app.settings.set("notify.on_errors", if app.ui.notify_errors { "1" } else { "0" });
                                            }
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Play alert sound", "Allow chime audio when supported by the system notification bridge.", |ui| {
                                            if toggle_switch(ui, &mut app.ui.notify_sound, preset.accent_color()) {
                                                app.settings.set("notify.sound", if app.ui.notify_sound { "1" } else { "0" });
                                            }
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Preview alert", "Trigger a sample in-app confirmation badge right now.", |ui| {
                                            if ui.small_button("Send test notification").clicked() {
                                                app.ui.settings_toast = Some(("Notification preview works".to_string(), now + 2.5));
                                            }
                                        });
                                    });
                                }

                                // ── 6. Model Usage & System ─────────────────────────────
                                if show_tab(SettingsTab::ModelUsage) && matches_q("model usage tokens speed tok/s context system data telemetry cpu ram gpu disk config path reveal models folder copy diagnostics reset defaults") {
                                    any_shown = true;
                                    let last_tps = app.hub.status.tok_s_last.max(app.last_tok_s);
                                    let assistant_turns = app.chat_history.iter().filter(|m| m.role == "assistant").count();
                                    let user_turns = app.chat_history.iter().filter(|m| m.role == "user").count();
                                    settings_card_icon(ui, Icon::Activity, "Session Model Usage", "Live statistics for your current local inference session.", preset.purple_color(), |ui| {
                                        let cw = ((ui.available_width() - 16.0) / 3.0).max(110.0);
                                        ui.horizontal(|ui| {
                                            ui.spacing_mut().item_spacing.x = 8.0;
                                            for (lbl, val, col) in [
                                                ("Last speed", if last_tps > 0.0 { format!("{last_tps:.1} tok/s") } else { "—".to_string() }, theme::SUCCESS()),
                                                ("Context window", format!("{}k tok", app.hub.cfg_max_seq / 1024), theme::PURPLE()),
                                                ("Session turns", format!("{user_turns} in · {assistant_turns} out"), theme::BLUE()),
                                            ] {
                                                egui::Frame::new()
                                                    .fill(theme::DARK_CODE_BOX())
                                                    .stroke(Stroke::new(0.7_f32, theme::GLASS_BORDER()))
                                                    .corner_radius(CornerRadius::same(10))
                                                    .inner_margin(Margin::symmetric(12, 10))
                                                    .show(ui, |ui| {
                                                        ui.set_width((cw - 24.0).max(76.0));
                                                        ui.label(RichText::new(lbl).font(theme::ui_font(10.0)).color(theme::TEXT_MUTED()));
                                                        ui.label(RichText::new(val).font(theme::code_font(13.0)).strong().color(col));
                                                    });
                                            }
                                        });
                                        ui.add_space(4.0);
                                        ui.label(RichText::new(format!("Active model: {}   ·   Budget: {}k   ·   Max reply: {}", app.selected_model, app.context_budget / 1000, if app.max_reply_tokens == 0 { "Unlimited".to_string() } else { app.max_reply_tokens.to_string() })).font(theme::code_font(10.5)).color(theme::TEXT_DIM()));
                                    });
                                    let snap = app.sys_stats.lock().unwrap().clone();
                                    settings_card_icon(ui, Icon::Cpu, "Live Hardware Telemetry", "Lightweight Win32 & PDH system metrics updated in the background.", theme::SUCCESS(), |ui| {
                                        let cw = ((ui.available_width() - 10.0) * 0.5).max(140.0);
                                        ui.horizontal(|ui| {
                                            ui.spacing_mut().item_spacing.x = 10.0;
                                            hw_stat_card(ui, HwMetric { title: "CPU", value: &format!("{:.0}%", snap.cpu_pct), sub: "Utilization", color: theme::PURPLE(), hist: &snap.cpu_hist, max_val: 1.0 }, cw);
                                            hw_stat_card(ui, HwMetric { title: "RAM", value: &format!("{:.0}%", snap.ram_pct), sub: &format!("{:.1} / {:.1} GB", snap.ram_used_gb, snap.ram_total_gb), color: theme::SUCCESS(), hist: &snap.ram_hist, max_val: 1.0 }, cw);
                                        });
                                        ui.add_space(4.0);
                                        ui.horizontal(|ui| {
                                            ui.spacing_mut().item_spacing.x = 10.0;
                                            hw_stat_card(ui, HwMetric { title: "GPU", value: &format!("{:.0}%", snap.gpu_pct), sub: "3D engine", color: theme::BLUE(), hist: &snap.gpu_hist, max_val: 1.0 }, cw);
                                            hw_stat_card(ui, HwMetric { title: "Disk", value: &format!("{:.1} MB/s", snap.ssd_mb_s), sub: "Throughput", color: theme::WARNING(), hist: &snap.ssd_hist, max_val: 1.0 }, cw);
                                        });
                                    });

                                    let cfg_path = app.settings.path().to_path_buf();
                                    settings_card_icon(ui, Icon::Folder, "Configuration & Data", "Manage persisted settings, models directory, and diagnostics.", theme::BLUE(), |ui| {
                                        setting_row(ui, "Settings file", &cfg_path.display().to_string(), |ui| {
                                            ui.horizontal(|ui| {
                                                if ui.small_button("Reveal").clicked() {
                                                    #[cfg(target_os = "windows")]
                                                    {
                                                        let _ = Command::new("explorer").arg(format!("/select,{}", cfg_path.display())).spawn();
                                                    }
                                                }
                                                if ui.small_button("Models folder").clicked() {
                                                    let mdir = PathBuf::from(&app.hub.models_dir);
                                                    let _ = std::fs::create_dir_all(&mdir);
                                                    #[cfg(target_os = "windows")]
                                                    {
                                                        let _ = Command::new("explorer").arg(&mdir).spawn();
                                                    }
                                                }
                                            });
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Diagnostics snapshot", "Copy version, endpoint, model, and hardware details to clipboard.", |ui| {
                                            if ui.small_button("Copy diagnostics").clicked() {
                                                let diag = format!(
                                                    "WinInfer App (Rust eframe/egui/wgpu)\nHost: {}\nSelected model: {}\nBackend state: {} ({} reachable)\nContext: {}k | Max reply: {} | CUDA: {} | Threads: {} | Speed: {}\nHardware: CPU {:.0}% | RAM {:.1}/{:.1} GB ({:.0}%) | GPU {:.0}%",
                                                    app.host_addr,
                                                    app.selected_model,
                                                    app.hub.status.state,
                                                    app.hub.status.reachable,
                                                    app.hub.cfg_max_seq / 1024,
                                                    if app.max_reply_tokens == 0 { "unlimited".to_string() } else { app.max_reply_tokens.to_string() },
                                                    app.hub.cfg_cuda,
                                                    app.hub.cfg_threads,
                                                    app.hub.cfg_speed,
                                                    snap.cpu_pct,
                                                    snap.ram_used_gb,
                                                    snap.ram_total_gb,
                                                    snap.ram_pct,
                                                    snap.gpu_pct,
                                                );
                                                ctx.copy_text(diag);
                                                app.ui.settings_toast = Some(("Copied diagnostics".to_string(), now + 2.0));
                                            }
                                        });
                                        setting_divider(ui);
                                        setting_row(ui, "Reset all settings", "Clear saved preferences and restore built-in Obsidian defaults.", |ui| {
                                            if app.ui.settings_reset_confirm {
                                                ui.horizontal(|ui| {
                                                    if ui
                                                        .add(
                                                            egui::Button::new(RichText::new("Confirm reset").font(theme::ui_font(10.5)).color(Color32::WHITE))
                                                                .fill(theme::CLOSE_HOVER)
                                                                .corner_radius(CornerRadius::same(7)),
                                                        )
                                                        .clicked()
                                                    {
                                                        app.settings.reset_all();
                                                        app.auto_save = false;
                                                        app.code_font_size = 12.0;
                                                        app.terminals.font_size = 12.5;
                                                        app.word_wrap = false;
                                                        app.context_budget = 32_000;
                                                        app.max_reply_tokens = 0;
                                                        app.full_access = true;
                                                        app.auto_run_tests = false;
                                                        app.think_mode = false;
                                                        app.attach_file_ctx = false;
                                                        app.agent_mode = AgentMode::Act;
                                                        app.hub.cfg_threads = 6;
                                                        app.hub.cfg_cuda = true;
                                                        app.hub.cfg_speed = 2;
                                                        app.hub.cfg_max_seq = 32_768;
                                                        app.hub.hf_compatible_only = false;
                                                        app.ui.sidebar_w = theme::LEFT_SIDEBAR_W;
                                                        app.ui.drawer_w = theme::RIGHT_DRAWER_W;
                                                        app.ui.settings_reset_confirm = false;
                                                        picked_mode = Some(theme::ThemeMode::Dark);
                                                        picked_theme = Some(theme::ThemePreset::Twilight);
                                                        app.ui.settings_toast = Some(("Settings reset to defaults".to_string(), now + 2.5));
                                                    }
                                                    if ui.small_button("Cancel").clicked() {
                                                        app.ui.settings_reset_confirm = false;
                                                    }
                                                });
                                            } else if ui
                                                .add(
                                                    egui::Button::new(RichText::new("Reset defaults").font(theme::ui_font(10.5)).color(theme::REMOVED()))
                                                        .fill(theme::DARK_CODE_BOX())
                                                        .stroke(Stroke::new(0.7_f32, theme::REMOVED().gamma_multiply(0.45)))
                                                        .corner_radius(CornerRadius::same(7)),
                                                )
                                                .clicked()
                                            {
                                                app.ui.settings_reset_confirm = true;
                                            }
                                        });
                                    });
                                }

                                if !any_shown {
                                    egui::Frame::new()
                                        .fill(theme::GLASS_FILL())
                                        .stroke(Stroke::new(0.8_f32, theme::GLASS_BORDER()))
                                        .corner_radius(CornerRadius::same(12))
                                        .inner_margin(Margin::same(24))
                                        .show(ui, |ui| {
                                            ui.vertical_centered(|ui| {
                                                draw_icon(ui, Icon::Search, 20.0, theme::TEXT_DIM());
                                                ui.add_space(6.0);
                                                ui.label(RichText::new("No matching settings").font(theme::ui_font(13.0)).color(theme::TEXT_MUTED()));
                                                ui.label(RichText::new("Try searching for \"theme\", \"GPU\", \"context\", \"font\", or \"endpoint\".").font(theme::ui_font(11.0)).color(theme::TEXT_DIM()));
                                            });
                                        });
                                }
                            });
                        });
                    });
                });
            });
    });

    if picked_theme.is_some() || picked_mode.is_some() || custom_changed {
        if let Some(p) = picked_theme {
            app.theme_preset = p;
            app.custom_theme_enabled = false;
            app.settings.set("theme.custom_enabled", "0");
            app.settings.set("color_theme", format!("preset:{p:?}"));
        }
        if let Some(m) = picked_mode {
            app.theme_mode = m;
            app.custom_theme_enabled = false;
            app.settings.set("theme.custom_enabled", "0");
            app.settings.set("ui.theme_mode", if m.is_light() { "light" } else { "dark" });
        }
        theme::apply_theme_custom(
            ctx,
            app.theme_preset,
            app.theme_mode,
            app.custom_theme_enabled.then_some(&app.custom_theme),
        );
    }
}

fn mini_meter(ui: &mut Ui, label: &str, pct: f32, text: &str, color: Color32) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        ui.label(RichText::new(label).font(theme::code_font(9.2)).color(theme::TEXT_MUTED()));
        let w = (ui.available_width() - 62.0).max(40.0);
        let (bar, _) = ui.allocate_exact_size(egui::vec2(w, 5.0), Sense::hover());
        ui.painter().rect_filled(bar, CornerRadius::same(3), theme::KEY_BADGE_BG());
        let frac = (pct / 100.0).clamp(0.0, 1.0);
        if frac > 0.01 {
            let fill = Rect::from_min_size(bar.min, egui::vec2((bar.width() * frac).max(3.0), bar.height()));
            ui.painter().rect_filled(fill, CornerRadius::same(3), color);
        }
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(RichText::new(text).font(theme::code_font(9.0)).color(theme::TEXT_BODY()));
        });
    });
}

fn persist_custom_theme(s: &mut crate::settings::Settings, ct: &theme::CustomTheme) {
    s.set("theme.custom.bg_base", theme::format_hex(ct.bg_base));
    s.set("theme.custom.panel", theme::format_hex(ct.panel));
    s.set("theme.custom.card", theme::format_hex(ct.card));
    s.set("theme.custom.border", theme::format_hex(ct.border));
    s.set("theme.custom.code_box", theme::format_hex(ct.code_box));
    s.set("theme.custom.accent", theme::format_hex(ct.accent));
    s.set("theme.custom.purple", theme::format_hex(ct.purple));
    s.set("theme.custom.text_primary", theme::format_hex(ct.text_primary));
    s.set("theme.custom.text_muted", theme::format_hex(ct.text_muted));
    s.set("theme.custom.success", theme::format_hex(ct.success));
    s.set("theme.custom.warning", theme::format_hex(ct.warning));
    s.set("theme.custom.removed", theme::format_hex(ct.removed));
}

fn settings_card_icon(
    ui: &mut Ui,
    icon: Icon,
    title: &str,
    subtitle: &str,
    accent: Color32,
    body: impl FnOnce(&mut Ui),
) {
    egui::Frame::new()
        .fill(theme::GLASS_FILL())
        .stroke(Stroke::new(0.8_f32, theme::GLASS_BORDER()))
        .corner_radius(CornerRadius::same(14))
        .inner_margin(Margin::same(16))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.spacing_mut().item_spacing.y = 10.0;
            ui.horizontal(|ui| {
                let (ib, _) = ui.allocate_exact_size(egui::vec2(26.0, 26.0), Sense::hover());
                ui.painter().rect_filled(ib, CornerRadius::same(7), accent.gamma_multiply(0.14));
                paint_icon(ui.painter(), Rect::from_center_size(ib.center(), egui::vec2(13.5, 13.5)), icon, accent);
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 1.0;
                    ui.label(RichText::new(title).font(theme::ui_font(13.0)).strong().color(theme::TEXT_PRIMARY()));
                    ui.label(RichText::new(subtitle).font(theme::ui_font(10.5)).color(theme::TEXT_MUTED()));
                });
            });
            ui.add_space(2.0);
            body(ui);
        });
}

fn setting_row(ui: &mut Ui, title: &str, description: &str, control: impl FnOnce(&mut Ui)) {
    ui.horizontal(|ui| {
        let total = ui.available_width();
        let left_w = (total * 0.48).clamp(130.0, 280.0);
        ui.vertical(|ui| {
            ui.set_width(left_w);
            ui.spacing_mut().item_spacing.y = 1.5;
            ui.label(RichText::new(title).font(theme::ui_font(12.0)).color(theme::TEXT_PRIMARY()));
            ui.add(
                egui::Label::new(RichText::new(description).font(theme::ui_font(10.5)).color(theme::TEXT_DIM()))
                    .wrap(),
            );
        });
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            control(ui);
        });
    });
}

fn setting_divider(ui: &mut Ui) {
    let (r, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 1.0), Sense::hover());
    ui.painter().line_segment([r.left_center(), r.right_center()], Stroke::new(0.7_f32, theme::DIVIDER_SUBTLE()));
}

fn toggle_switch(ui: &mut Ui, on: &mut bool, accent: Color32) -> bool {
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(38.0, 21.0), Sense::click());
    let mut changed = false;
    if resp.clicked() {
        *on = !*on;
        changed = true;
    }
    let t = ui.ctx().animate_bool_with_time(resp.id, *on, 0.12);
    let track = lerp_color(theme::KEY_BADGE_BG(), accent, t);
    let border = lerp_color(theme::GLASS_BORDER_BRIGHT(), accent, t);
    ui.painter().rect_filled(rect, CornerRadius::same(11), track);
    ui.painter().rect_stroke(rect, CornerRadius::same(11), Stroke::new(0.7_f32, border), egui::StrokeKind::Inside);
    let knob_x = rect.left() + 10.5 + t * (rect.width() - 21.0);
    ui.painter().circle_filled(egui::pos2(knob_x, rect.center().y), 7.5, theme::ACCENT_PILL_TEXT());
    if resp.hovered() {
        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
    }
    changed
}

fn mode_card(
    ui: &mut Ui,
    mode: theme::ThemeMode,
    selected: bool,
    preset: theme::ThemePreset,
    width: f32,
    ctx: &egui::Context,
) -> bool {
    let (_base, accent, _bright) = preset.mode_palette(mode);
    let (ic, desc) = match mode {
        theme::ThemeMode::Dark => (Icon::Moon, "Obsidian dark canvas for low-light focus"),
        theme::ThemeMode::Light => (Icon::Sun, "Clean bright alabaster canvas for daylight"),
    };
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(width, 54.0), Sense::click());
    let hov = ctx.animate_bool_with_time(ui.id().with(("ag_mode_card", mode.label())), resp.hovered(), 0.10);
    let fill = if selected {
        theme::GLASS_FILL_SELECTED()
    } else {
        lerp_color(theme::DARK_CODE_BOX(), theme::GLASS_FILL_HOVER(), hov)
    };
    let rim = if selected {
        accent
    } else {
        lerp_color(theme::GLASS_BORDER(), theme::GLASS_BORDER_BRIGHT(), hov)
    };
    ui.painter().rect_filled(rect, CornerRadius::same(11), fill);
    ui.painter().rect_stroke(rect, CornerRadius::same(11), Stroke::new(if selected { 1.4_f32 } else { 0.8_f32 }, rim), egui::StrokeKind::Inside);
    let badge = Rect::from_min_size(rect.min + egui::vec2(10.0, 12.0), egui::vec2(30.0, 30.0));
    ui.painter().rect_filled(badge, CornerRadius::same(8), accent.gamma_multiply(0.14));
    paint_icon(ui.painter(), Rect::from_center_size(badge.center(), egui::vec2(15.0, 15.0)), ic, accent);
    ui.painter().text(egui::pos2(badge.right() + 10.0, rect.top() + 11.0), egui::Align2::LEFT_TOP, mode.label(), theme::ui_font(12.5), theme::TEXT_PRIMARY());
    ui.painter().text(egui::pos2(badge.right() + 10.0, rect.top() + 29.0), egui::Align2::LEFT_TOP, desc, theme::ui_font(9.8), theme::TEXT_MUTED());
    if selected {
        let dot = egui::pos2(rect.right() - 14.0, rect.center().y);
        ui.painter().circle_filled(dot, 7.0, accent);
        paint_icon(ui.painter(), Rect::from_center_size(dot, egui::vec2(8.5, 8.5)), Icon::Check, theme::ACCENT_PILL_TEXT());
    }
    if resp.hovered() {
        ctx.set_cursor_icon(CursorIcon::PointingHand);
    }
    resp.clicked()
}

fn theme_swatch_card(
    ui: &mut Ui,
    preset: theme::ThemePreset,
    mode: theme::ThemeMode,
    selected: bool,
    width: f32,
    ctx: &egui::Context,
) -> bool {
    let (base, accent, bright) = preset.mode_palette(mode);
    let panel = preset.mode_panel(mode);
    let border = preset.mode_border(mode);
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(width, 96.0), Sense::click());
    let hov = ctx.animate_bool_with_time(ui.id().with(("ag_swatch", preset.label())), resp.hovered(), 0.10);
    let rim = if selected {
        accent
    } else {
        lerp_color(theme::GLASS_BORDER(), theme::GLASS_BORDER_BRIGHT(), hov)
    };
    ui.painter().rect_filled(rect, CornerRadius::same(12), theme::DARK_CODE_BOX());
    ui.painter().rect_stroke(rect, CornerRadius::same(12), Stroke::new(if selected { 1.6_f32 } else { 0.8_f32 }, rim), egui::StrokeKind::Inside);

    // Mini window preview
    let prev = Rect::from_min_max(rect.min + egui::vec2(8.0, 8.0), egui::pos2(rect.right() - 8.0, rect.bottom() - 28.0));
    ui.painter().rect_filled(prev, CornerRadius::same(6), base);
    ui.painter().rect_stroke(prev, CornerRadius::same(6), Stroke::new(0.6_f32, border), egui::StrokeKind::Inside);
    let side = Rect::from_min_max(prev.min, egui::pos2(prev.left() + prev.width() * 0.28, prev.max.y));
    ui.painter().rect_filled(side, CornerRadius { nw: 6, sw: 6, ne: 0, se: 0 }, panel);
    ui.painter().line_segment([egui::pos2(side.right(), prev.top()), egui::pos2(side.right(), prev.bottom())], Stroke::new(0.6_f32, border));
    // Mini accent pill & lines
    let pill = Rect::from_min_size(egui::pos2(side.right() + 8.0, prev.top() + 10.0), egui::vec2((prev.width() * 0.42).max(20.0), 8.0));
    ui.painter().rect_filled(pill, CornerRadius::same(3), accent);
    let l1 = Rect::from_min_size(egui::pos2(side.right() + 8.0, prev.top() + 24.0), egui::vec2((prev.width() * 0.50).max(24.0), 4.0));
    ui.painter().rect_filled(l1, CornerRadius::same(2), bright.gamma_multiply(0.55));
    let l2 = Rect::from_min_size(egui::pos2(side.right() + 8.0, prev.top() + 33.0), egui::vec2((prev.width() * 0.34).max(16.0), 4.0));
    ui.painter().rect_filled(l2, CornerRadius::same(2), theme::TEXT_DIM().gamma_multiply(0.45));

    // Label + active check
    ui.painter().text(
        egui::pos2(rect.left() + 10.0, rect.bottom() - 14.0),
        egui::Align2::LEFT_CENTER,
        preset.label(),
        theme::ui_font(11.5),
        if selected { theme::TEXT_PRIMARY() } else { theme::TEXT_BODY() },
    );
    if selected {
        let dot = egui::pos2(rect.right() - 14.0, rect.bottom() - 14.0);
        ui.painter().circle_filled(dot, 7.0, accent);
        paint_icon(ui.painter(), Rect::from_center_size(dot, egui::vec2(8.5, 8.5)), Icon::Check, theme::ACCENT_PILL_TEXT());
    }
    if resp.hovered() {
        ctx.set_cursor_icon(CursorIcon::PointingHand);
    }
    resp.clicked()
}

fn keycap(ui: &mut Ui, combo: &str) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        for part in combo.split(" + ") {
            egui::Frame::new()
                .fill(theme::KEY_BADGE_BG())
                .stroke(Stroke::new(0.7_f32, theme::GLASS_BORDER_BRIGHT()))
                .corner_radius(CornerRadius::same(5))
                .inner_margin(Margin::symmetric(6, 2))
                .show(ui, |ui| {
                    ui.label(RichText::new(part).font(theme::code_font(10.0)).color(theme::TEXT_PRIMARY()));
                });
        }
    });
}

struct HwMetric<'a> {
    title: &'a str,
    value: &'a str,
    sub: &'a str,
    color: Color32,
    hist: &'a std::collections::VecDeque<f32>,
    max_val: f32,
}

fn hw_stat_card(ui: &mut Ui, m: HwMetric<'_>, width: f32) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(width, 76.0), Sense::hover());
    ui.painter().rect_filled(rect, CornerRadius::same(10), theme::DARK_CODE_BOX());
    ui.painter().rect_stroke(rect, CornerRadius::same(10), Stroke::new(0.7_f32, theme::GLASS_BORDER()), egui::StrokeKind::Inside);
    ui.painter().text(egui::pos2(rect.left() + 12.0, rect.top() + 10.0), egui::Align2::LEFT_TOP, m.title, theme::ui_font(10.5), theme::TEXT_MUTED());
    ui.painter().text(egui::pos2(rect.right() - 12.0, rect.top() + 8.0), egui::Align2::RIGHT_TOP, m.value, theme::code_font(13.0), theme::TEXT_PRIMARY());
    ui.painter().text(egui::pos2(rect.left() + 12.0, rect.top() + 26.0), egui::Align2::LEFT_TOP, m.sub, theme::ui_font(9.5), theme::TEXT_DIM());

    let chart = Rect::from_min_max(egui::pos2(rect.left() + 10.0, rect.top() + 44.0), egui::pos2(rect.right() - 10.0, rect.bottom() - 8.0));
    if m.hist.len() >= 2 {
        let n = (m.hist.len() - 1) as f32;
        let pts: Vec<Pos2> = m
            .hist
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let x = chart.left() + (i as f32 / n) * chart.width();
                let y = chart.bottom() - (v / m.max_val).clamp(0.0, 1.0) * chart.height();
                egui::pos2(x, y)
            })
            .collect();
        ui.painter().add(egui::Shape::line(pts, Stroke::new(1.5_f32, m.color)));
    }
}

// ════════════════════════════════════════════════════════════════════════════════════════════
// Optional Right Contextual Drawer: Code | Changes | Files | Console
// ════════════════════════════════════════════════════════════════════════════════════════════

fn render_right_drawer(app: &mut AppState, ui: &mut Ui, ctx: &egui::Context) {
    let preset = app.theme_preset;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let chg_n = app.pending_hunks.len() + app.agent_changed_files.len();
        let chg_lbl = if chg_n > 0 { format!("Changes ({chg_n})") } else { "Changes".to_string() };
        for (tab, lbl) in [
            (DrawerTab::Code, "Code".to_string()),
            (DrawerTab::Changes, chg_lbl),
            (DrawerTab::Files, "Files".to_string()),
            (DrawerTab::Console, "Console".to_string()),
        ] {
            let active = app.ui.drawer_tab == tab;
            if ui
                .add(
                    egui::Button::new(RichText::new(lbl).font(theme::ui_font(11.0)).color(if active { theme::TEXT_PRIMARY() } else { theme::TEXT_MUTED() }))
                        .fill(if active { theme::GLASS_FILL_ACTIVE() } else { Color32::TRANSPARENT })
                        .stroke(if active { Stroke::new(0.7_f32, preset.purple_color().gamma_multiply(0.5)) } else { Stroke::NONE })
                        .corner_radius(CornerRadius::same(7))
                        .min_size(egui::vec2(0.0, 24.0)),
                )
                .clicked()
            {
                app.ui.drawer_tab = tab;
            }
        }
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if icon_button(
                ui, Icon::Close, 22.0, 10.0,
                Color32::TRANSPARENT, theme::GLASS_FILL_HOVER(), Stroke::NONE, theme::TEXT_MUTED(), 5.0,
            )
            .on_hover_text("Close drawer")
            .clicked()
            {
                app.ui.drawer_open = false;
            }
        });
    });
    ui.add_space(6.0);

    match app.ui.drawer_tab {
        DrawerTab::Code => render_drawer_code(app, ui, ctx),
        DrawerTab::Changes => render_drawer_changes(app, ui),
        DrawerTab::Files => render_drawer_files(app, ui, ctx),
        DrawerTab::Console => render_drawer_console(app, ui, ctx),
    }
}

fn render_drawer_code(app: &mut AppState, ui: &mut Ui, ctx: &egui::Context) {
    if app.tabs.is_empty() {
        ui.add_space(28.0);
        ui.vertical_centered(|ui| {
            draw_icon(ui, Icon::FileCode, 28.0, theme::TEXT_DIM());
            ui.add_space(8.0);
            ui.label(RichText::new("No file open").font(theme::ui_font(12.5)).color(theme::TEXT_MUTED()));
            ui.label(RichText::new("Click a file chip in chat or browse Files.").font(theme::ui_font(10.5)).color(theme::TEXT_DIM()));
            ui.add_space(10.0);
            if ui.button("Open Files").clicked() {
                app.ui.drawer_tab = DrawerTab::Files;
            }
        });
        return;
    }

    // Minimal open-file pill strip
    let mut close_idx: Option<usize> = None;
    ScrollArea::horizontal().id_salt("ag_code_pills").show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            for (i, t) in app.tabs.iter().enumerate() {
                let active = app.active_tab == Some(i);
                let name = t.rel_path.rsplit('/').next().unwrap_or(&t.rel_path);
                let dirty = if t.buffer.is_dirty() { " •" } else { "" };
                egui::Frame::new()
                    .fill(if active { theme::GLASS_FILL_ACTIVE() } else { theme::DARK_CODE_BOX() })
                    .stroke(Stroke::new(0.6_f32, if active { app.theme_preset.purple_color().gamma_multiply(0.55) } else { theme::GLASS_BORDER() }))
                    .corner_radius(CornerRadius::same(7))
                    .inner_margin(Margin::symmetric(8, 3))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            let lbl = ui.add(
                                egui::Label::new(RichText::new(format!("{name}{dirty}")).font(theme::code_font(10.0)).color(if active { theme::TEXT_PRIMARY() } else { theme::TEXT_MUTED() }))
                                    .sense(Sense::click()),
                            );
                            if lbl.clicked() {
                                app.active_tab = Some(i);
                            }
                            if icon_button(ui, Icon::Close, 14.0, 8.0, Color32::TRANSPARENT, theme::GLASS_FILL_HOVER(), Stroke::NONE, theme::TEXT_DIM(), 3.0).clicked() {
                                close_idx = Some(i);
                            }
                        });
                    });
            }
        });
    });
    if let Some(ci) = close_idx {
        app.tabs.remove(ci);
        app.active_tab = if app.tabs.is_empty() { None } else { Some(ci.min(app.tabs.len() - 1)) };
        if app.tabs.is_empty() {
            return;
        }
    }

    let Some(idx) = app.active_tab else {
        return;
    };
    let is_html = app.tabs[idx].path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("html") || e.eq_ignore_ascii_case("htm"));
    let path_clone = app.tabs[idx].path.clone();

    // Compact action strip
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        if ui.small_button("Save").clicked() {
            app.save_active();
        }
        let copied = app.ui.copied_until.is_some_and(|u| ui.input(|i| i.time) < u);
        if ui.small_button(if copied { "Copied" } else { "Copy" }).clicked() {
            ctx.copy_text(app.tabs[idx].text_shadow.clone());
            app.ui.copied_until = Some(ui.input(|i| i.time) + 1.4);
        }
        if is_html && ui.small_button("Open in Browser ↗").clicked() {
            let _ = Command::new("cmd").args(["/C", "start", "", &path_clone.to_string_lossy()]).spawn();
        }
        if ui.small_button("Reveal").clicked() {
            #[cfg(target_os = "windows")]
            {
                let _ = Command::new("explorer").arg(format!("/select,{}", path_clone.display())).spawn();
            }
        }
    });

    // Editable syntax-highlighted code surface
    let code_sz = app.code_font_size;
    let wrap = app.word_wrap;
    let tab = &mut app.tabs[idx];
    let lang = tab.lang;
    let mut layouter = |ui: &Ui, text: &str, wrap_width: f32| {
        let mut job = LayoutJob::default();
        if wrap {
            job.wrap.max_width = wrap_width;
        }
        let doc = highlight_document(lang, text);
        for (line_idx, line) in text.split('\n').enumerate() {
            if line_idx > 0 {
                job.append("\n", 0.0, TextFormat::simple(theme::code_font(code_sz), theme::TEXT_BODY()));
            }
            if let Some(spans) = doc.get(line_idx) {
                for span in spans {
                    if let Some(slice) = line.get(span.start..span.end) {
                        job.append(
                            slice,
                            0.0,
                            TextFormat::simple(theme::code_font(code_sz), theme::token_color(span.kind)),
                        );
                    }
                }
            } else {
                job.append(line, 0.0, TextFormat::simple(theme::code_font(code_sz), theme::TEXT_BODY()));
            }
        }
        ui.fonts(|f| f.layout_job(job))
    };

    egui::Frame::new()
        .fill(theme::DARK_CODE_BOX())
        .stroke(Stroke::new(0.7_f32, theme::GLASS_BORDER()))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(8))
        .show(ui, |ui| {
            ScrollArea::both()
                .id_salt("ag_code_editor_scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    let resp = ui.add(
                        TextEdit::multiline(&mut tab.text_shadow)
                            .id(egui::Id::new(("ag_editor", &tab.path)))
                            .font(theme::code_font(code_sz))
                            .code_editor()
                            .frame(false)
                            .desired_width(f32::INFINITY)
                            .layouter(&mut layouter),
                    );
                    if resp.changed() {
                        tab.shadow_dirty = true;
                        tab.sync_from_shadow();
                    }
                });
        });
}

fn render_drawer_changes(app: &mut AppState, ui: &mut Ui) {
    let mut resolve_one: Option<(usize, bool)> = None;
    let mut accept_all = false;
    let mut reject_all = false;
    let mut open_rel: Option<String> = None;

    ScrollArea::vertical().id_salt("ag_changes_scroll").show(ui, |ui| {
        ui.spacing_mut().item_spacing.y = 8.0;
        if !app.pending_hunks.is_empty() {
            ui.horizontal(|ui| {
                ui.label(RichText::new("PENDING EDITS").font(theme::ui_font(10.0)).strong().color(theme::TEXT_DIM()));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.small_button(RichText::new("Accept all").color(theme::SUCCESS())).clicked() {
                        accept_all = true;
                    }
                    if ui.small_button(RichText::new("Reject all").color(theme::REMOVED())).clicked() {
                        reject_all = true;
                    }
                });
            });
            for h in &app.pending_hunks {
                egui::Frame::new()
                    .fill(theme::DARK_CODE_BOX())
                    .stroke(Stroke::new(0.7_f32, theme::GLASS_BORDER()))
                    .corner_radius(CornerRadius::same(9))
                    .inner_margin(Margin::same(8))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(&h.file_rel).font(theme::code_font(10.5)).color(theme::TEXT_PRIMARY()));
                            ui.label(RichText::new(format!("+{}", h.added_count())).font(theme::code_font(9.5)).color(theme::SUCCESS()));
                            ui.label(RichText::new(format!("-{}", h.removed_count())).font(theme::code_font(9.5)).color(theme::REMOVED()));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui.small_button("Accept").clicked() {
                                    resolve_one = Some((h.id, true));
                                }
                                if ui.small_button("Reject").clicked() {
                                    resolve_one = Some((h.id, false));
                                }
                            });
                        });
                        for rl in h.removed_lines.iter().take(6) {
                            ui.label(RichText::new(format!("- {rl}")).font(theme::code_font(9.5)).color(theme::REMOVED()));
                        }
                        for al in h.added_lines.iter().take(8) {
                            ui.label(RichText::new(format!("+ {al}")).font(theme::code_font(9.5)).color(theme::SUCCESS()));
                        }
                    });
            }
        }

        if !app.agent_changed_files.is_empty() {
            ui.label(RichText::new("SESSION FILES").font(theme::ui_font(10.0)).strong().color(theme::TEXT_DIM()));
            for rel in &app.agent_changed_files {
                if ui.selectable_label(false, RichText::new(rel).font(theme::code_font(10.5))).clicked() {
                    open_rel = Some(rel.clone());
                }
            }
        }

        if !app.git_map.is_empty() {
            ui.label(RichText::new("GIT STATUS").font(theme::ui_font(10.0)).strong().color(theme::TEXT_DIM()));
            let mut items: Vec<_> = app.git_map.iter().map(|(p, st)| (p.clone(), *st)).collect();
            items.sort_by(|a, b| a.0.cmp(&b.0));
            for (rel, st) in items.into_iter().take(40) {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(theme::git_letter(Some(st))).font(theme::code_font(10.0)).strong().color(theme::git_color(Some(st))));
                    if ui.selectable_label(false, RichText::new(&rel).font(theme::code_font(10.0))).clicked() {
                        open_rel = Some(rel);
                    }
                });
            }
        }

        if app.pending_hunks.is_empty() && app.agent_changed_files.is_empty() && app.git_map.is_empty() {
            ui.add_space(24.0);
            ui.vertical_centered(|ui| {
                ui.label(RichText::new("No changes yet").font(theme::ui_font(12.5)).color(theme::TEXT_MUTED()));
            });
        }
    });

    if let Some((id, acc)) = resolve_one {
        app.apply_hunk_action(id, acc);
    }
    if accept_all {
        app.accept_all_hunks();
    }
    if reject_all {
        app.reject_all_hunks();
    }
    if let Some(rel) = open_rel {
        let p = app.root.join(rel);
        if p.is_file() {
            app.open_file(p);
            app.ui.drawer_tab = DrawerTab::Code;
        }
    }
}

fn render_drawer_files(app: &mut AppState, ui: &mut Ui, ctx: &egui::Context) {
    ui.horizontal(|ui| {
        ui.add(
            TextEdit::singleline(&mut app.ui.file_filter)
                .hint_text("Filter files…")
                .desired_width((ui.available_width() - 80.0).max(80.0)),
        );
        if icon_button(ui, Icon::FileText, 22.0, 12.0, theme::GLASS_FILL(), theme::GLASS_FILL_HOVER(), Stroke::NONE, theme::TEXT_PRIMARY(), 5.0)
            .on_hover_text("New File")
            .clicked()
        {
            app.new_entry_kind = Some(false);
            app.new_entry_parent = None;
            app.new_entry_name.clear();
        }
        if icon_button(ui, Icon::FolderPlus, 22.0, 12.0, theme::GLASS_FILL(), theme::GLASS_FILL_HOVER(), Stroke::NONE, theme::TEXT_PRIMARY(), 5.0)
            .on_hover_text("New Folder")
            .clicked()
        {
            app.new_entry_kind = Some(true);
            app.new_entry_parent = None;
            app.new_entry_name.clear();
        }
        if icon_button(ui, Icon::Folder, 22.0, 12.0, theme::GLASS_FILL(), theme::GLASS_FILL_HOVER(), Stroke::NONE, theme::TEXT_PRIMARY(), 5.0)
            .on_hover_text("Open Folder")
            .clicked()
        {
            if let Some(dir) = win32_snap::pick_folder("Open Workspace Folder") {
                app.open_project_folder(dir);
            }
        }
    });

    if !app.has_folder {
        ui.add_space(20.0);
        ui.vertical_centered(|ui| {
            ui.label(RichText::new("No folder open").font(theme::ui_font(12.5)).color(theme::TEXT_MUTED()));
            if ui.button("Open Folder").clicked() {
                if let Some(dir) = win32_snap::pick_folder("Open Workspace Folder") {
                    app.open_project_folder(dir);
                }
            }
        });
        return;
    }

    // Inline create file/folder input
    if let Some(is_dir) = app.new_entry_kind {
        let resp = ui.add(
            TextEdit::singleline(&mut app.new_entry_name)
                .hint_text(if is_dir { "new folder name…" } else { "new file name…" })
                .desired_width(f32::INFINITY),
        );
        resp.request_focus();
        if ctx.input(|i| i.key_pressed(Key::Escape)) {
            app.new_entry_kind = None;
            app.new_entry_name.clear();
        } else if ctx.input(|i| i.key_pressed(Key::Enter)) {
            let name = app.new_entry_name.trim().to_string();
            if !name.is_empty() {
                let base = app
                    .new_entry_parent
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .map(|s| app.root.join(s))
                    .unwrap_or_else(|| app.root.clone());
                let target = base.join(name);
                if is_dir {
                    let _ = std::fs::create_dir_all(&target);
                } else {
                    if let Some(p) = target.parent() {
                        let _ = std::fs::create_dir_all(p);
                    }
                    let _ = std::fs::write(&target, "");
                    app.open_file(target);
                    app.ui.drawer_tab = DrawerTab::Code;
                }
                app.refresh_workspace();
            }
            app.new_entry_kind = None;
            app.new_entry_parent = None;
            app.new_entry_name.clear();
        }
    }

    // Inline rename input
    if let Some((r_rel, r_path, r_dir)) = app.rename_entry.clone() {
        ui.label(RichText::new(format!("Rename: {r_rel}")).font(theme::code_font(9.5)).color(theme::PURPLE()));
        let resp = ui.add(TextEdit::singleline(&mut app.rename_entry_name).desired_width(f32::INFINITY));
        resp.request_focus();
        if ctx.input(|i| i.key_pressed(Key::Escape)) {
            app.rename_entry = None;
            app.rename_entry_name.clear();
        } else if ctx.input(|i| i.key_pressed(Key::Enter)) {
            let nn = app.rename_entry_name.clone();
            app.rename_entry = None;
            app.rename_entry_name.clear();
            if let Err(e) = app.rename_workspace_entry(&r_rel, &r_path, &nn, r_dir) {
                app.status_msg = e;
            }
        }
    }

    // Inline delete confirmation
    if let Some((d_rel, d_path, d_dir)) = app.confirm_delete_entry.clone() {
        let mut do_del = false;
        let mut cancel = false;
        egui::Frame::new()
            .fill(theme::removed_line_bg())
            .stroke(Stroke::new(0.8_f32, theme::REMOVED()))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::same(8))
            .show(ui, |ui| {
                ui.label(RichText::new(format!("Delete '{d_rel}'?")).font(theme::ui_font(11.0)).color(theme::TEXT_PRIMARY()));
                ui.horizontal(|ui| {
                    if ui.add(egui::Button::new(RichText::new("Delete").color(Color32::WHITE)).fill(theme::CLOSE_HOVER)).clicked() {
                        do_del = true;
                    }
                    if ui.button("Cancel").clicked() {
                        cancel = true;
                    }
                });
            });
        if cancel {
            app.confirm_delete_entry = None;
        } else if do_del {
            app.confirm_delete_entry = None;
            if let Err(e) = app.delete_workspace_entry(&d_rel, &d_path, d_dir) {
                app.status_msg = e;
            }
        }
    }

    let q = app.ui.file_filter.trim().to_ascii_lowercase();
    let entries = app.entries.clone();
    let mut to_open: Option<PathBuf> = None;
    let mut to_dup: Option<(PathBuf, String)> = None;
    let mut to_reveal: Option<PathBuf> = None;

    ScrollArea::vertical().id_salt("ag_drawer_files").show(ui, |ui| {
        ui.spacing_mut().item_spacing.y = 2.0;
        for entry in &entries {
            if !q.is_empty() && !entry.rel_path.to_ascii_lowercase().contains(&q) {
                continue;
            }
            let depth = if q.is_empty() { entry.rel_path.matches('/').count() } else { 0 };
            let short = entry.rel_path.rsplit('/').next().unwrap_or(&entry.rel_path);
            if entry.is_dir {
                let open = !app.collapsed_dirs.contains(&entry.rel_path);
                let resp = ui.horizontal(|ui| {
                    ui.add_space(depth as f32 * 10.0);
                    draw_icon(ui, if open { Icon::ChevronDown } else { Icon::ChevronRight }, 10.0, theme::TEXT_DIM());
                    draw_icon(ui, Icon::Folder, 12.0, theme::folder_color(short));
                    ui.add(egui::Label::new(RichText::new(short).font(theme::ui_font(11.5)).color(theme::TEXT_TREE())).sense(Sense::click()))
                }).inner;
                if resp.clicked() {
                    if open {
                        app.collapsed_dirs.insert(entry.rel_path.clone());
                    } else {
                        app.collapsed_dirs.remove(&entry.rel_path);
                    }
                }
                let d_rel = entry.rel_path.clone();
                let d_path = entry.path.clone();
                let d_name = short.to_string();
                resp.context_menu(|ui| {
                    if ui.button("New File…").clicked() {
                        app.new_entry_kind = Some(false);
                        app.new_entry_parent = Some(d_rel.clone());
                        app.new_entry_name.clear();
                        ui.close_menu();
                    }
                    if ui.button("New Folder…").clicked() {
                        app.new_entry_kind = Some(true);
                        app.new_entry_parent = Some(d_rel.clone());
                        app.new_entry_name.clear();
                        ui.close_menu();
                    }
                    if ui.button("Rename…").clicked() {
                        app.rename_entry = Some((d_rel.clone(), d_path.clone(), true));
                        app.rename_entry_name = d_name.clone();
                        ui.close_menu();
                    }
                    if ui.button("Reveal in File Explorer").clicked() {
                        to_reveal = Some(d_path.clone());
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui.button(RichText::new("Delete Folder").color(theme::REMOVED())).clicked() {
                        app.confirm_delete_entry = Some((d_rel.clone(), d_path.clone(), true));
                        ui.close_menu();
                    }
                });
                continue;
            }
            if q.is_empty() && app.collapsed_dirs.iter().any(|d| entry.rel_path.starts_with(&format!("{d}/"))) {
                continue;
            }
            let resp = ui.horizontal(|ui| {
                ui.add_space(depth as f32 * 10.0 + 14.0);
                draw_icon(ui, file_icon(&entry.rel_path), 12.0, theme::file_icon_color(&entry.rel_path));
                ui.add(
                    egui::Label::new(
                        RichText::new(truncate_chars(short, 28))
                            .font(theme::ui_font(11.5))
                            .color(theme::git_color(entry.git_status)),
                    )
                    .sense(Sense::click()),
                )
            }).inner;
            if resp.clicked() {
                to_open = Some(entry.path.clone());
            }
            let f_rel = entry.rel_path.clone();
            let f_path = entry.path.clone();
            let f_name = short.to_string();
            resp.context_menu(|ui| {
                if ui.button("Open").clicked() {
                    to_open = Some(f_path.clone());
                    ui.close_menu();
                }
                if ui.button("Duplicate").clicked() {
                    to_dup = Some((f_path.clone(), f_rel.clone()));
                    ui.close_menu();
                }
                if ui.button("Rename…").clicked() {
                    app.rename_entry = Some((f_rel.clone(), f_path.clone(), false));
                    app.rename_entry_name = f_name.clone();
                    ui.close_menu();
                }
                if ui.button("Copy Path").clicked() {
                    ctx.copy_text(f_path.display().to_string());
                    ui.close_menu();
                }
                if ui.button("Reveal in File Explorer").clicked() {
                    to_reveal = Some(f_path.clone());
                    ui.close_menu();
                }
                ui.separator();
                if ui.button(RichText::new("Delete File").color(theme::REMOVED())).clicked() {
                    app.confirm_delete_entry = Some((f_rel.clone(), f_path.clone(), false));
                    ui.close_menu();
                }
            });
        }
    });

    if let Some((p, rel)) = to_dup {
        let _ = app.duplicate_workspace_file(&p, &rel);
    }
    if let Some(rp) = to_reveal {
        #[cfg(target_os = "windows")]
        {
            let _ = Command::new("explorer").arg(format!("/select,{}", rp.display())).spawn();
        }
    }
    if let Some(p) = to_open {
        app.open_file(p);
        app.ui.drawer_tab = DrawerTab::Code;
    }
}

fn render_drawer_console(app: &mut AppState, ui: &mut Ui, ctx: &egui::Context) {
    ui.horizontal(|ui| {
        let cwd = app.terminal_cwd();
        ui.label(RichText::new(truncate_chars(&cwd.display().to_string(), 32)).font(theme::code_font(9.5)).color(theme::TEXT_DIM()));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if ui.small_button("Clear").clicked() {
                app.terminal_lines.clear();
                if let Some(s) = app.terminals.active_mut() {
                    s.clear();
                }
            }
        });
    });
    let h = (ui.available_height() - 40.0).max(120.0);
    egui::Frame::new()
        .fill(theme::DARK_CODE_BOX())
        .stroke(Stroke::new(0.7_f32, theme::GLASS_BORDER()))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(6))
        .show(ui, |ui| {
            ui.set_height(h);
            app.terminals.ensure_session(ctx, &app.terminal_cwd());
            app.terminals.show(ui);
        });
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        let resp = ui.add(
            TextEdit::singleline(&mut app.ui.cmd_input)
                .hint_text("Run shell command…")
                .desired_width((ui.available_width() - 56.0).max(100.0)),
        );
        let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
        if (ui.small_button("Run").clicked() || enter) && !app.ui.cmd_input.trim().is_empty() {
            let cmd = std::mem::take(&mut app.ui.cmd_input);
            app.terminals.run_in_terminal(ctx, &app.terminal_cwd(), &cmd);
        }
    });
}

// ════════════════════════════════════════════════════════════════════════════════════════════
// Minimal Floating Overlays & Helpers
// ════════════════════════════════════════════════════════════════════════════════════════════

fn render_floating_overlays(app: &mut AppState, ctx: &egui::Context) {
    if !app.ui.show_quick_open {
        return;
    }
    let mut chosen: Option<PathBuf> = None;
    let mut open = app.ui.show_quick_open;
    egui::Window::new("Go to file")
        .open(&mut open)
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_TOP, egui::vec2(0.0, 62.0))
        .fixed_size(egui::vec2(420.0, 300.0))
        .show(ctx, |ui| {
            let te = ui.add(TextEdit::singleline(&mut app.ui.quick_open_query).hint_text("Type a file name…").desired_width(f32::INFINITY));
            te.request_focus();
            ui.separator();
            let candidates: Vec<String> = app.entries.iter().filter(|e| !e.is_dir).map(|e| e.rel_path.clone()).collect();
            let hits = workspace::fuzzy_filter(&app.ui.quick_open_query, &candidates);
            ScrollArea::vertical().show(ui, |ui| {
                for (rel, _) in hits.into_iter().take(24) {
                    if ui.selectable_label(false, rel.as_str()).clicked() {
                        chosen = Some(app.root.join(rel));
                    }
                }
            });
        });
    app.ui.show_quick_open = open;
    if let Some(p) = chosen {
        app.open_file(p);
        app.open_code_drawer();
        app.ui.show_quick_open = false;
    }
}

fn pill_select(ui: &mut Ui, label: &str, active: bool, preset: theme::ThemePreset, on_click: impl FnOnce()) {
    let accent = preset.accent_color();
    let bright = theme::PURPLE();
    let (fill, fg, stroke) = if active {
        (
            accent.gamma_multiply(if theme::is_light() { 0.14 } else { 0.24 }),
            bright,
            Stroke::new(1.0_f32, bright.gamma_multiply(if theme::is_light() { 0.65 } else { 0.80 })),
        )
    } else {
        (
            theme::GLASS_FILL_STRONG(),
            theme::TEXT_BODY(),
            Stroke::new(0.7_f32, theme::GLASS_BORDER()),
        )
    };
    let resp = ui.add(
        egui::Button::new(RichText::new(label).font(theme::ui_font(10.8)).color(fg))
            .fill(fill)
            .stroke(stroke)
            .corner_radius(CornerRadius::same(8))
            .min_size(egui::vec2(0.0, 28.0)),
    );
    if resp.hovered() {
        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
        if !active {
            ui.painter().rect_stroke(
                resp.rect,
                CornerRadius::same(8),
                Stroke::new(0.9_f32, theme::GLASS_BORDER_BRIGHT()),
                egui::StrokeKind::Inside,
            );
        }
    }
    if resp.clicked() {
        on_click();
    }
}

/// Custom elevated primary action button with icon, specular top edge, and soft glow.
fn studio_primary_btn(
    ui: &mut Ui,
    icon: Icon,
    label: &str,
    accent: Color32,
    min_size: egui::Vec2,
) -> egui::Response {
    let ctx = ui.ctx().clone();
    let (rect, resp) = ui.allocate_exact_size(min_size, Sense::click());
    let hov = ctx.animate_bool_with_time(ui.id().with(("st_pri", label)), resp.hovered(), 0.11);
    let base_fill = if theme::is_light() {
        lerp_color(accent, Color32::from_rgb(0x06, 0x5F, 0x46), hov * 0.25)
    } else {
        lerp_color(theme::PURPLE(), Color32::from_rgb(0x6E, 0xE7, 0xB7), hov * 0.30)
    };
    let fg = if theme::is_light() { Color32::WHITE } else { Color32::from_rgb(0x05, 0x26, 0x1A) };
    let p = ui.painter();
    p.rect_filled(rect.translate(egui::vec2(0.0, 2.0)), CornerRadius::same(11), base_fill.gamma_multiply(0.24 + 0.12 * hov));
    p.rect_filled(rect, CornerRadius::same(11), base_fill);
    p.line_segment(
        [egui::pos2(rect.left() + 12.0, rect.top() + 0.9), egui::pos2(rect.right() - 12.0, rect.top() + 0.9)],
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, if theme::is_light() { 95 } else { 150 })),
    );
    let g = p.layout_no_wrap(label.to_string(), theme::ui_font(12.2), fg);
    let total_w = 14.0 + 7.0 + g.size().x;
    let sx = rect.center().x - total_w * 0.5;
    paint_icon(p, Rect::from_center_size(egui::pos2(sx + 7.0, rect.center().y), egui::vec2(14.0, 14.0)), icon, fg);
    p.galley(egui::pos2(sx + 21.0, rect.center().y - g.size().y * 0.5), g, fg);
    if resp.hovered() {
        ctx.set_cursor_icon(CursorIcon::PointingHand);
    }
    resp
}

/// Custom translucent secondary button with icon and hairline hover lift.
fn studio_secondary_btn(
    ui: &mut Ui,
    icon: Icon,
    label: &str,
    min_size: egui::Vec2,
) -> egui::Response {
    let ctx = ui.ctx().clone();
    let (rect, resp) = ui.allocate_exact_size(min_size, Sense::click());
    let hov = ctx.animate_bool_with_time(ui.id().with(("st_sec", label)), resp.hovered(), 0.11);
    let fill = lerp_color(theme::GLASS_FILL_STRONG(), theme::GLASS_FILL_HOVER(), hov);
    let stroke = lerp_color(theme::GLASS_BORDER_BRIGHT(), theme::PURPLE().gamma_multiply(0.65), hov);
    let fg = lerp_color(theme::TEXT_BODY(), theme::TEXT_PRIMARY(), hov);
    let ic_col = lerp_color(theme::TEXT_MUTED(), theme::PURPLE(), hov);
    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::same(11), fill);
    p.rect_stroke(rect, CornerRadius::same(11), Stroke::new(0.85_f32, stroke), egui::StrokeKind::Inside);
    let g = p.layout_no_wrap(label.to_string(), theme::ui_font(11.5), fg);
    let total_w = 13.5 + 7.0 + g.size().x;
    let sx = rect.center().x - total_w * 0.5;
    paint_icon(p, Rect::from_center_size(egui::pos2(sx + 6.75, rect.center().y), egui::vec2(13.5, 13.5)), icon, ic_col);
    p.galley(egui::pos2(sx + 20.5, rect.center().y - g.size().y * 0.5), g, fg);
    if resp.hovered() {
        ctx.set_cursor_icon(CursorIcon::PointingHand);
    }
    resp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_ui_state_starts_clean_antigravity() {
        let ui = UiState::default();
        assert_eq!(ui.mode, AppMode::Chat);
        assert!(ui.sidebar_open);
        assert_eq!(ui.sidebar_tab, SidebarTab::HuggingFace);
        assert!(!ui.drawer_open);
    }
}
