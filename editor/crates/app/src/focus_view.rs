//! Full-width two-column Agent Focus Mode UI.
//! Uses only `theme::` design tokens and `icons::` vector icons.

use crate::agent::{
    apply_permission_decision, hunk_totals, resolve_hunk, AgentStatus, PermissionDecision,
    StepState,
};
use crate::icons::{draw_icon, icon_button, paint_icon, Icon};
use crate::{draw_compact_ring_gauge, plural_files, theme, truncate_chars, AgentMode, AppState, FocusRightTab};
use eframe::egui::{
    self, Align, Color32, CornerRadius, CursorIcon, Layout, Margin, Rect, RichText, ScrollArea,
    Sense, Stroke, TextEdit, Ui,
};
use std::collections::BTreeMap;

/// Renders the complete Agent Focus Mode layout inside the `CentralPanel` (10px outer margin).
pub(crate) fn render_agent_focus(app: &mut AppState, ui: &mut Ui) {
    let total_rect = ui.max_rect();
    let avail_w = ui.available_width();
    let avail_h = ui.available_height();
    let gap = theme::GAP;
    let is_wide = avail_w >= 1000.0;
    let show_gauge_labels = avail_w >= 860.0;

    // ── Row 2: Compact Header Card (~80px) ──────────────────────────────────
    let header_resp = render_header(app, ui, show_gauge_labels);
    if header_resp {
        app.agent_focus_mode = false;
        return;
    }

    ui.add_space(gap);

    // ── Row 3: Two-Column Body (side-by-side >= 1000px, stacked < 1000px) ──
    let body_h = (avail_h - (ui.cursor().top() - total_rect.top())).max(220.0);
    if is_wide {
        let right_w = 276.0_f32.min((avail_w * 0.34).max(220.0));
        let left_w = (avail_w - right_w - gap).max(320.0);
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            ui.allocate_ui_with_layout(
                egui::vec2(left_w, body_h),
                Layout::top_down(Align::Min),
                |ui| {
                    render_left_column(app, ui, body_h);
                },
            );
            ui.allocate_ui_with_layout(
                egui::vec2(right_w, body_h),
                Layout::top_down(Align::Min),
                |ui| {
                    render_right_panel(app, ui, right_w, body_h);
                },
            );
        });
    } else {
        let top_h = (body_h * 0.60).max(200.0);
        let bot_h = (body_h - top_h - gap).max(150.0);
        ui.allocate_ui_with_layout(
            egui::vec2(avail_w, top_h),
            Layout::top_down(Align::Min),
            |ui| {
                render_left_column(app, ui, top_h);
            },
        );
        ui.add_space(gap);
        ui.allocate_ui_with_layout(
            egui::vec2(avail_w, bot_h),
            Layout::top_down(Align::Min),
            |ui| {
                render_right_panel(app, ui, avail_w, bot_h);
            },
        );
    }
}

/// Renders the compact glass header card; returns `true` when Exit Focus is clicked.
fn render_header(app: &mut AppState, ui: &mut Ui, show_gauge_labels: bool) -> bool {
    let mut exit_clicked = false;
    let (cpu_pct, ram_pct, gpu_pct) = {
        let g = app.sys_stats.lock().unwrap();
        (g.cpu_pct, g.ram_pct, g.gpu_pct)
    };
    let done_steps = app
        .plan_steps
        .iter()
        .filter(|s| s.state == StepState::Done)
        .count();
    let total_steps = app.plan_steps.len().max(1);

    let (status_text, status_dot) = match app.agent_status {
        AgentStatus::Waiting => ("Waiting for approval", theme::WARNING),
        AgentStatus::Working => ("Working", theme::WARNING),
        AgentStatus::Done => ("Done", theme::SUCCESS),
        AgentStatus::Paused => ("Paused", theme::REMOVED),
        AgentStatus::Fixing => ("Fixing", theme::REMOVED),
    };

    egui::Frame::new()
        .fill(theme::GLASS_FILL)
        .stroke(Stroke::new(0.8_f32, theme::GLASS_BORDER_BRIGHT))
        .corner_radius(CornerRadius::same(theme::RADIUS_PANEL))
        .inner_margin(Margin::symmetric(12, 10))
        .show(ui, |ui| {
            let full_w = ui.available_width();
            let card_h = if show_gauge_labels { 62.0 } else { 48.0 };
            let (row_rect, _) = ui.allocate_exact_size(egui::vec2(full_w, card_h), Sense::hover());

            // Subtle Figma Make alpine twilight mountain ridge silhouette along banner bottom
            let bp = ui.painter();
            let b = row_rect.expand2(egui::vec2(10.0, 8.0));
            let ridge_pts = [
                egui::pos2(b.left(), b.bottom()),
                egui::pos2(b.left() + b.width() * 0.14, b.bottom() - b.height() * 0.42),
                egui::pos2(b.left() + b.width() * 0.28, b.bottom() - b.height() * 0.18),
                egui::pos2(b.left() + b.width() * 0.46, b.bottom() - b.height() * 0.52),
                egui::pos2(b.left() + b.width() * 0.62, b.bottom() - b.height() * 0.22),
                egui::pos2(b.left() + b.width() * 0.78, b.bottom() - b.height() * 0.46),
                egui::pos2(b.left() + b.width() * 0.91, b.bottom() - b.height() * 0.20),
                egui::pos2(b.right(), b.bottom() - b.height() * 0.34),
                egui::pos2(b.right(), b.bottom()),
            ];
            bp.add(egui::Shape::convex_polygon(
                ridge_pts.to_vec(),
                theme::GLASS_FILL_HOVER,
                Stroke::NONE,
            ));

            // Measure fixed right + middle sections so left flexes cleanly and never clips
            let exit_w = 132.0_f32;
            let res_w = if show_gauge_labels { 164.0_f32 } else { 148.0_f32 };
            let gap = 12.0_f32;
            let left_w = (full_w - exit_w - res_w - gap * 2.0).max(160.0);

            let left_rect = Rect::from_min_size(row_rect.min, egui::vec2(left_w, card_h));
            let res_rect = Rect::from_min_size(
                egui::pos2(left_rect.right() + gap, row_rect.top()),
                egui::vec2(res_w, card_h),
            );
            let exit_rect = Rect::from_center_size(
                egui::pos2(row_rect.right() - exit_w * 0.5, row_rect.center().y),
                egui::vec2(exit_w, 30.0),
            );

            // ── Left: title + status chip, task line, progress bar ──
            let mut left_ui = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(left_rect)
                    .layout(Layout::top_down(Align::Min)),
            );
            left_ui.spacing_mut().item_spacing.y = 4.0;
            left_ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                draw_icon(ui, Icon::Sparkles, 15.0, theme::WARNING);
                ui.label(
                    RichText::new("Agent Focus")
                        .font(theme::ui_font(15.0))
                        .strong()
                        .color(theme::TEXT_PRIMARY),
                );
                ui.add_space(2.0);
                egui::Frame::new()
                    .fill(theme::GLASS_CHIP_BG)
                    .stroke(Stroke::new(0.5_f32, theme::GLASS_BORDER))
                    .corner_radius(CornerRadius::same(99))
                    .inner_margin(Margin::symmetric(8, 2))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 5.0;
                            let (dr, _) =
                                ui.allocate_exact_size(egui::vec2(7.0, 7.0), Sense::hover());
                            ui.painter().circle_filled(dr.center(), 3.2, status_dot);
                            ui.label(
                                RichText::new(status_text)
                                    .font(theme::ui_font(11.0))
                                    .color(theme::TEXT_PRIMARY),
                            );
                        });
                    });
            });

            // Line 2: single-line task text with ellipsis
            let max_task_chars = ((left_w / 6.5) as usize).clamp(24, 120);
            let task_line = truncate_chars(&app.agent_task, max_task_chars);
            left_ui.label(
                RichText::new(task_line)
                    .font(theme::ui_font(12.0))
                    .color(theme::TEXT_MUTED_62),
            );

            // Line 3: 5-segment Figma Make progress meter + "3 of 5 steps"
            left_ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                let step_lbl = format!("{done_steps} of {} steps", app.plan_steps.len());
                let seg_count = total_steps.max(1);
                let bar_w = (left_w - 88.0).max(60.0);
                let seg_gap = 4.0_f32;
                let seg_w = ((bar_w - seg_gap * (seg_count.saturating_sub(1) as f32))
                    / seg_count as f32)
                    .max(6.0);
                let (bar_r, _) = ui.allocate_exact_size(egui::vec2(bar_w, 6.0), Sense::hover());
                for s_idx in 0..seg_count {
                    let sx = bar_r.left() + s_idx as f32 * (seg_w + seg_gap);
                    let seg_r = Rect::from_min_size(
                        egui::pos2(sx, bar_r.center().y - 2.0),
                        egui::vec2(seg_w, 4.0),
                    );
                    let col = if s_idx < done_steps {
                        theme::SUCCESS
                    } else if s_idx == done_steps && app.agent_status == AgentStatus::Waiting {
                        theme::WARNING
                    } else {
                        theme::PROGRESS_TRACK
                    };
                    ui.painter().rect_filled(seg_r, CornerRadius::same(2), col);
                }
                ui.label(
                    RichText::new(step_lbl)
                        .font(theme::ui_font(11.0))
                        .color(theme::TEXT_MUTED_62),
                );
            });

            // ── Middle: dark glass resource card with 3 circular rings ──
            let p = ui.painter();
            p.rect_filled(
                res_rect,
                CornerRadius::same(theme::RADIUS_PANEL),
                theme::DARK_RESOURCE_BG,
            );
            p.rect_stroke(
                res_rect,
                CornerRadius::same(theme::RADIUS_PANEL),
                Stroke::new(0.5_f32, theme::DARK_BORDER),
                egui::StrokeKind::Inside,
            );
            let res_inner = res_rect.shrink2(egui::vec2(10.0, if show_gauge_labels { 5.0 } else { 4.0 }));
            let mut res_ui = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(res_inner)
                    .layout(Layout::left_to_right(Align::Center)),
            );
            res_ui.spacing_mut().item_spacing.x = if show_gauge_labels { 14.0 } else { 8.0 };
            draw_compact_ring_gauge(
                &mut res_ui,
                "CPU",
                cpu_pct,
                theme::SYN_FUNCTION,
                show_gauge_labels,
            );
            draw_compact_ring_gauge(
                &mut res_ui,
                "RAM",
                ram_pct,
                theme::SUCCESS,
                show_gauge_labels,
            );
            draw_compact_ring_gauge(
                &mut res_ui,
                "GPU",
                gpu_pct,
                theme::SYN_KEYWORD,
                show_gauge_labels,
            );

            // ── Right: glass "Exit Focus" button with Esc badge ──
            let exit_resp = ui.interact(exit_rect, ui.id().with("exit_focus_btn"), Sense::click());
            let bg = if exit_resp.is_pointer_button_down_on() {
                theme::GLASS_FILL_ACTIVE
            } else if exit_resp.hovered() {
                theme::GLASS_FILL_SELECTED
            } else {
                theme::GLASS_FILL_STRONG
            };
            ui.painter()
                .rect_filled(exit_rect, CornerRadius::same(6), bg);
            let stroke = if exit_resp.has_focus() {
                Stroke::new(2.0_f32, theme::TEXT_MUTED_62)
            } else {
                Stroke::new(0.6_f32, theme::GLASS_BORDER_BRIGHT)
            };
            ui.painter().rect_stroke(
                exit_rect,
                CornerRadius::same(6),
                stroke,
                egui::StrokeKind::Inside,
            );
            paint_icon(
                ui.painter(),
                Rect::from_center_size(
                    egui::pos2(exit_rect.left() + 14.0, exit_rect.center().y),
                    egui::vec2(13.0, 13.0),
                ),
                Icon::ArrowsMinimize,
                theme::TEXT_PRIMARY,
            );
            ui.painter().text(
                egui::pos2(exit_rect.left() + 26.0, exit_rect.center().y),
                egui::Align2::LEFT_CENTER,
                "Exit Focus",
                theme::ui_font(12.0),
                theme::TEXT_PRIMARY,
            );
            let esc_rect = Rect::from_center_size(
                egui::pos2(exit_rect.right() - 21.0, exit_rect.center().y),
                egui::vec2(28.0, 18.0),
            );
            ui.painter()
                .rect_filled(esc_rect, CornerRadius::same(5), theme::KEY_BADGE_BG);
            ui.painter().text(
                esc_rect.center(),
                egui::Align2::CENTER_CENTER,
                "Esc",
                theme::ui_font(10.5),
                theme::TEXT_PRIMARY,
            );
            if exit_resp.hovered() {
                ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
            }
            if exit_resp.clicked() {
                exit_clicked = true;
            }
        });

    exit_clicked
}

fn render_left_column(app: &mut AppState, ui: &mut Ui, total_h: f32) {
    let gap = theme::GAP;
    let chips_h = 24.0_f32;
    let composer_h = 82.0_f32;
    let timeline_h = (total_h - chips_h - composer_h - gap * 2.0).max(110.0);

    // ── (a) Timeline Card ──
    let mut pending_perm_cmd: Option<String> = None;
    egui::Frame::new()
        .fill(theme::GLASS_FILL)
        .stroke(Stroke::new(0.8_f32, theme::GLASS_BORDER))
        .corner_radius(CornerRadius::same(theme::RADIUS_PANEL))
        .inner_margin(Margin::symmetric(12, 10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.set_height((timeline_h - 20.0).max(80.0));

            let scroll_out = ScrollArea::vertical()
                .id_salt("agent_focus_timeline")
                .auto_shrink([false, false])
                .stick_to_bottom(app.focus_autoscroll && app.agent_status == AgentStatus::Working)
                .show(ui, |ui| {
                    // Task Block
                    egui::Frame::new()
                        .fill(theme::GLASS_FILL)
                        .stroke(Stroke::new(0.5_f32, theme::GLASS_BORDER))
                        .corner_radius(CornerRadius::same(theme::RADIUS_PILL))
                        .inner_margin(Margin::symmetric(10, 8))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.label(
                                RichText::new("Task")
                                    .font(theme::ui_font(11.0))
                                    .color(theme::TEXT_MUTED_62),
                            );
                            ui.add_space(2.0);
                            ui.label(
                                RichText::new(&app.agent_task)
                                    .font(theme::ui_font(12.5))
                                    .color(theme::TEXT_PRIMARY),
                            );
                        });

                    ui.add_space(10.0);

                    // Plan Steps
                    for step in &app.plan_steps {
                        ui.horizontal_top(|ui| {
                            ui.spacing_mut().item_spacing.x = 8.0;
                            let (ir, _) =
                                ui.allocate_exact_size(egui::vec2(18.0, 18.0), Sense::hover());
                            match step.state {
                                StepState::Done => {
                                    ui.painter()
                                        .circle_filled(ir.center(), 8.0, theme::SUCCESS);
                                    paint_icon(
                                        ui.painter(),
                                        Rect::from_center_size(
                                            ir.center(),
                                            egui::vec2(10.5, 10.5),
                                        ),
                                        Icon::Check,
                                        theme::SUCCESS_DARK_TEXT,
                                    );
                                }
                                StepState::Running => {
                                    ui.painter()
                                        .circle_filled(ir.center(), 8.0, theme::WARNING);
                                    let icon = if app.agent_status == AgentStatus::Waiting {
                                        Icon::Pause
                                    } else {
                                        Icon::Loader
                                    };
                                    paint_icon(
                                        ui.painter(),
                                        Rect::from_center_size(
                                            ir.center(),
                                            egui::vec2(10.5, 10.5),
                                        ),
                                        icon,
                                        theme::ACCENT_PILL_TEXT,
                                    );
                                }
                                StepState::Pending => {
                                    ui.painter().circle_stroke(
                                        ir.center(),
                                        7.5,
                                        Stroke::new(1.0_f32, theme::TEXT_SUBTLE),
                                    );
                                }
                            }
                            ui.vertical(|ui| {
                                ui.spacing_mut().item_spacing.y = 1.0;
                                ui.label(
                                    RichText::new(&step.title)
                                        .font(theme::ui_font(12.5))
                                        .color(if step.state == StepState::Pending {
                                            theme::TEXT_MUTED_62
                                        } else {
                                            theme::TEXT_PRIMARY
                                        }),
                                );
                                ui.label(
                                    RichText::new(&step.tool_detail)
                                        .font(theme::code_font(11.0))
                                        .color(theme::TEXT_SUBTLE),
                                );
                            });
                        });
                        ui.add_space(7.0);
                    }

                    // Permission Card (or post-decision one-line result)
                    if let Some(perm) = app.permission.clone() {
                        ui.add_space(4.0);
                        let mut decision: Option<PermissionDecision> = None;
                        egui::Frame::new()
                            .fill(theme::PERM_BG)
                            .stroke(Stroke::new(0.8_f32, theme::PERM_BORDER))
                            .corner_radius(CornerRadius::same(theme::RADIUS_PILL))
                            .inner_margin(Margin::same(10))
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.horizontal(|ui| {
                                    draw_icon(ui, Icon::ShieldLock, 15.0, theme::WARNING);
                                    ui.label(
                                        RichText::new("Run command?")
                                            .font(theme::ui_font(12.5))
                                            .strong()
                                            .color(theme::TEXT_PRIMARY),
                                    );
                                });
                                ui.add_space(5.0);
                                egui::Frame::new()
                                    .fill(theme::DARK_CODE_BOX)
                                    .stroke(Stroke::new(0.5_f32, theme::DARK_BORDER))
                                    .corner_radius(CornerRadius::same(6))
                                    .inner_margin(Margin::symmetric(8, 5))
                                    .show(ui, |ui| {
                                        ui.set_width(ui.available_width());
                                        ui.label(
                                            RichText::new(&perm.command)
                                                .font(theme::code_font(11.5))
                                                .color(theme::TEXT_PRIMARY),
                                        );
                                    });
                                ui.add_space(3.0);
                                ui.label(
                                    RichText::new(&perm.reason)
                                        .font(theme::ui_font(11.0))
                                        .color(theme::TEXT_MUTED_62),
                                );
                                ui.add_space(7.0);
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 6.0;
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new("Allow once")
                                                    .font(theme::ui_font(11.5))
                                                    .color(theme::ACCENT_PILL_TEXT),
                                            )
                                            .fill(theme::ACCENT_PILL_BG)
                                            .corner_radius(CornerRadius::same(6))
                                            .stroke(Stroke::NONE),
                                        )
                                        .clicked()
                                    {
                                        decision = Some(PermissionDecision::AllowOnce);
                                    }
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new("Always")
                                                    .font(theme::ui_font(11.5))
                                                    .color(theme::TEXT_PRIMARY),
                                            )
                                            .fill(theme::GLASS_FILL_STRONG)
                                            .corner_radius(CornerRadius::same(6))
                                            .stroke(Stroke::new(0.6_f32, theme::GLASS_BORDER)),
                                        )
                                        .clicked()
                                    {
                                        decision = Some(PermissionDecision::Always);
                                    }
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new("Deny")
                                                    .font(theme::ui_font(11.5))
                                                    .color(theme::TEXT_PRIMARY),
                                            )
                                            .fill(theme::GLASS_FILL_STRONG)
                                            .corner_radius(CornerRadius::same(6))
                                            .stroke(Stroke::new(0.6_f32, theme::GLASS_BORDER)),
                                        )
                                        .clicked()
                                    {
                                        decision = Some(PermissionDecision::Deny);
                                    }
                                });
                            });
                        if let Some(d) = decision {
                            let (run, st) = apply_permission_decision(
                                d,
                                &perm.command,
                                &mut app.allowed_commands,
                            );
                            app.agent_status = st;
                            app.permission = None;
                            if run {
                                app.perm_decision_note =
                                    Some(("Allowed, running".to_string(), true));
                                app.focus_right_tab = FocusRightTab::Terminal;
                                pending_perm_cmd = Some(perm.command);
                            } else {
                                app.perm_decision_note =
                                    Some(("Denied, agent paused".to_string(), false));
                            }
                        }
                    } else if let Some((ref note, ok)) = app.perm_decision_note {
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            draw_icon(
                                ui,
                                if ok { Icon::Check } else { Icon::Pause },
                                13.0,
                                if ok { theme::SUCCESS } else { theme::REMOVED },
                            );
                            ui.label(
                                RichText::new(note)
                                    .font(theme::ui_font(11.5))
                                    .color(if ok { theme::SUCCESS } else { theme::REMOVED }),
                            );
                        });
                    }

                    // Chat History
                    for entry in &app.chat_history {
                        ui.add_space(6.0);
                        let is_user = entry.role == "user";
                        let card_fill = if is_user {
                            theme::GLASS_FILL_STRONG
                        } else {
                            theme::DARK_CODE_BOX
                        };
                        theme::pill_frame(card_fill).show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.label(
                                RichText::new(if is_user { "You" } else { "WinInfer" })
                                    .font(theme::ui_font(10.0))
                                    .strong()
                                    .color(if is_user {
                                        theme::WARNING
                                    } else {
                                        theme::SUCCESS
                                    }),
                            );
                            ui.label(
                                RichText::new(&entry.content)
                                    .font(theme::ui_font(12.0))
                                    .color(theme::TEXT_PRIMARY),
                            );
                        });
                    }
                });

            // Detect user scroll-up to pause auto-scroll
            let max_scroll = (scroll_out.content_size.y - scroll_out.inner_rect.height()).max(0.0);
            if max_scroll > 4.0 && scroll_out.state.offset.y < max_scroll - 16.0 {
                app.focus_autoscroll = false;
            } else if max_scroll <= 4.0 || scroll_out.state.offset.y >= max_scroll - 8.0 {
                app.focus_autoscroll = true;
            }
        });

    if let Some(cmd) = pending_perm_cmd {
        app.start_command(cmd);
    }

    ui.add_space(gap);

    // ── (b) Slash Chips Row ──
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        for chip in ["/fix", "/test", "/explain", "/commit"] {
            let resp = ui.add_sized(
                [0.0, 22.0],
                egui::Button::new(
                    RichText::new(chip)
                        .font(theme::ui_font(11.0))
                        .color(theme::TEXT_PRIMARY),
                )
                .fill(theme::GLASS_FILL)
                .stroke(Stroke::new(0.6_f32, theme::GLASS_BORDER))
                .corner_radius(CornerRadius::same(theme::RADIUS_CHIP)),
            );
            if resp.hovered() {
                ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
            }
            if resp.clicked() {
                app.chat_input.push_str(chip);
                app.chat_input.push(' ');
            }
        }
    });

    ui.add_space(gap);

    // ── (c) Composer ──
    egui::Frame::new()
        .fill(theme::DARK_PANEL_FILL)
        .stroke(Stroke::new(1.0_f32, theme::GLASS_BORDER_BRIGHT))
        .corner_radius(CornerRadius::same(theme::RADIUS_PANEL))
        .inner_margin(Margin::symmetric(12, 8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.add(
                TextEdit::multiline(&mut app.chat_input)
                    .desired_rows(2)
                    .frame(false)
                    .font(theme::ui_font(12.5))
                    .text_color(theme::TEXT_PRIMARY)
                    .desired_width(f32::INFINITY)
                    .hint_text(
                        RichText::new("Give the agent a task")
                            .font(theme::ui_font(12.5))
                            .color(theme::TEXT_MUTED_62),
                    ),
            );
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                // Act / Plan segmented control
                for (mode, lbl) in [(AgentMode::Act, "Act"), (AgentMode::Plan, "Plan")] {
                    let sel = app.agent_mode == mode;
                    let resp = ui.add(
                        egui::Button::new(
                            RichText::new(lbl)
                                .font(theme::ui_font(11.0))
                                .color(if sel {
                                    theme::ACCENT_PILL_TEXT
                                } else {
                                    theme::TEXT_BODY
                                }),
                        )
                        .fill(if sel {
                            theme::ACCENT_PILL_BG
                        } else {
                            theme::GLASS_FILL
                        })
                        .stroke(Stroke::NONE)
                        .corner_radius(CornerRadius::same(6)),
                    );
                    if resp.clicked() {
                        app.agent_mode = mode;
                    }
                }

                ui.add_space(4.0);
                // Interactive BYOK / multi-model switcher & @-file context chips (dark glass style)
                ui.scope(|ui| {
                    let v = ui.visuals_mut();
                    v.widgets.inactive.weak_bg_fill = theme::GLASS_FILL;
                    v.widgets.inactive.bg_fill = theme::GLASS_FILL;
                    v.widgets.hovered.weak_bg_fill = theme::GLASS_FILL_STRONG;
                    v.widgets.hovered.bg_fill = theme::GLASS_FILL_STRONG;
                    v.widgets.open.weak_bg_fill = theme::GLASS_FILL_ACTIVE;
                    v.widgets.open.bg_fill = theme::GLASS_FILL_ACTIVE;

                    let model_lbl = truncate_chars(&app.selected_model, 22);
                    ui.menu_button(
                        RichText::new(format!("{model_lbl} ▾"))
                            .font(theme::ui_font(11.0))
                            .color(theme::TEXT_PRIMARY),
                        |ui| {
                            for preset in [
                                "qwen4-35b-a3b-q4km",
                                "qwen4-35b-a3b-q2k",
                                "deepseek-coder-v2-lite",
                                "custom-local",
                            ] {
                                let selected = app.selected_model == preset;
                                if ui.selectable_label(selected, preset).clicked() {
                                    app.selected_model = preset.to_string();
                                    ui.close_menu();
                                }
                            }
                        },
                    );

                    // Quick @-file context attach menu
                    ui.menu_button(
                        RichText::new("@ file")
                            .font(theme::ui_font(11.0))
                            .color(theme::TEXT_BODY),
                        |ui| {
                            let mut attached: Option<String> = None;
                            if !app.tabs.is_empty() {
                                for tab in &app.tabs {
                                    if ui.button(&tab.rel_path).clicked() {
                                        attached = Some(tab.rel_path.clone());
                                    }
                                }
                            } else {
                                for entry in app.entries.iter().filter(|e| !e.is_dir).take(10) {
                                    if ui.button(&entry.rel_path).clicked() {
                                        attached = Some(entry.rel_path.clone());
                                    }
                                }
                            }
                            if let Some(rel) = attached {
                                if !app.chat_input.is_empty() && !app.chat_input.ends_with(' ') {
                                    app.chat_input.push(' ');
                                }
                                app.chat_input.push('@');
                                app.chat_input.push_str(&rel);
                                app.chat_input.push(' ');
                                ui.close_menu();
                            }
                        },
                    );
                });

                // Right-aligned 26px round white send button
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if icon_button(
                        ui,
                        Icon::ArrowUp,
                        26.0,
                        14.0,
                        theme::ACCENT_PILL_BG,
                        theme::SUCCESS,
                        Stroke::NONE,
                        theme::ACCENT_PILL_TEXT,
                        13.0,
                    )
                    .on_hover_text("Send")
                    .clicked()
                    {
                        app.send_chat();
                    }
                });
            });
        });
}

fn render_right_panel(app: &mut AppState, ui: &mut Ui, panel_w: f32, total_h: f32) {
    let (hunk_files, hunk_add, hunk_rem) = hunk_totals(&app.pending_hunks);
    let tab_bar_h = 34.0_f32;
    let footer_h = 46.0_f32;
    let content_h = (total_h - tab_bar_h - footer_h - 4.0).max(80.0);

    egui::Frame::new()
        .fill(theme::DARK_PANEL_FILL)
        .stroke(Stroke::new(1.0_f32, theme::DARK_BORDER))
        .corner_radius(CornerRadius::same(theme::RADIUS_PANEL))
        .inner_margin(Margin::same(0))
        .show(ui, |ui| {
            ui.set_width(panel_w);
            ui.set_height(total_h);

            // ── Single-line Tab Bar ──
            let (tb_rect, _) = ui.allocate_exact_size(egui::vec2(panel_w, tab_bar_h), Sense::hover());
            let files_label = format!("Files {hunk_files}");
            let tabs = [
                (FocusRightTab::LiveDiff, "Live diff"),
                (FocusRightTab::Terminal, "Terminal"),
                (FocusRightTab::Files, files_label.as_str()),
            ];
            let mut x = tb_rect.left() + 12.0;
            for (tab, label) in tabs {
                let active = app.focus_right_tab == tab;
                let text_col = if active {
                    theme::TEXT_PRIMARY
                } else {
                    theme::TEXT_DIM
                };
                let galley = ui.painter().layout_no_wrap(
                    label.to_string(),
                    theme::ui_font(12.0),
                    text_col,
                );
                let tw = galley.size().x;
                let hit_rect = Rect::from_min_size(
                    egui::pos2(x - 4.0, tb_rect.top()),
                    egui::vec2(tw + 8.0, tab_bar_h),
                );
                let resp = ui.interact(hit_rect, ui.id().with(("focus_tab", label)), Sense::click());
                if resp.hovered() {
                    ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                }
                if resp.clicked() {
                    app.focus_right_tab = tab;
                }
                let ty = tb_rect.center().y - galley.size().y * 0.5;
                ui.painter().galley(egui::pos2(x, ty), galley, text_col);
                if active {
                    ui.painter().line_segment(
                        [
                            egui::pos2(x, tb_rect.bottom() - 1.5),
                            egui::pos2(x + tw, tb_rect.bottom() - 1.5),
                        ],
                        Stroke::new(1.5_f32, theme::TEXT_PRIMARY),
                    );
                }
                x += tw + 18.0;
            }
            ui.painter().line_segment(
                [
                    egui::pos2(tb_rect.left(), tb_rect.bottom()),
                    egui::pos2(tb_rect.right(), tb_rect.bottom()),
                ],
                Stroke::new(1.0_f32, theme::DIVIDER_SUBTLE),
            );

            // ── Tab Body ──
            ScrollArea::vertical()
                .id_salt(("focus_right_body", app.focus_right_tab))
                .auto_shrink([false, false])
                .max_height(content_h)
                .show(ui, |ui| {
                    ui.add_space(6.0);
                    match app.focus_right_tab {
                        FocusRightTab::LiveDiff => render_live_diff_tab(app, ui, panel_w),
                        FocusRightTab::Terminal => render_terminal_tab(app, ui),
                        FocusRightTab::Files => render_files_tab(app, ui),
                    }
                    ui.add_space(6.0);
                });

            // ── Review Footer Bar ──
            let footer_top = ui.max_rect().bottom() - footer_h;
            let footer_rect = Rect::from_min_max(
                egui::pos2(ui.max_rect().left(), footer_top.max(ui.cursor().top())),
                egui::pos2(ui.max_rect().left() + panel_w, footer_top.max(ui.cursor().top()) + footer_h),
            );
            ui.painter().line_segment(
                [
                    egui::pos2(footer_rect.left(), footer_rect.top()),
                    egui::pos2(footer_rect.right(), footer_rect.top()),
                ],
                Stroke::new(1.0_f32, theme::DIVIDER_SUBTLE),
            );
            let mut f_ui = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(footer_rect.shrink2(egui::vec2(10.0, 6.0)))
                    .layout(Layout::left_to_right(Align::Center)),
            );
            f_ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 0.0;
                ui.label(
                    RichText::new(format!("{hunk_files} {} changed", plural_files(hunk_files)))
                        .font(theme::ui_font(10.5))
                        .color(theme::TEXT_MUTED_62),
                );
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    ui.label(
                        RichText::new(format!("+{hunk_add}"))
                            .font(theme::code_font(10.5))
                            .color(theme::SUCCESS),
                    );
                    ui.label(
                        RichText::new(format!("-{hunk_rem}"))
                            .font(theme::code_font(10.5))
                            .color(theme::REMOVED),
                    );
                });
            });
            f_ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new("Accept all")
                                .font(theme::ui_font(11.0))
                                .color(theme::SUCCESS_DARK_TEXT),
                        )
                        .fill(theme::SUCCESS)
                        .stroke(Stroke::NONE)
                        .corner_radius(CornerRadius::same(6)),
                    )
                    .clicked()
                {
                    app.pending_hunks.clear();
                    app.agent_status = AgentStatus::Done;
                }
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new("Reject all")
                                .font(theme::ui_font(11.0))
                                .color(theme::TEXT_PRIMARY),
                        )
                        .fill(theme::GLASS_FILL_STRONG)
                        .stroke(Stroke::new(0.6_f32, theme::GLASS_BORDER))
                        .corner_radius(CornerRadius::same(6)),
                    )
                    .clicked()
                {
                    app.pending_hunks.clear();
                    app.agent_status = AgentStatus::Paused;
                }
            });
        });
}

fn render_live_diff_tab(app: &mut AppState, ui: &mut Ui, panel_w: f32) {
    if app.pending_hunks.is_empty() {
        ui.add_space(16.0);
        ui.horizontal(|ui| {
            ui.add_space(12.0);
            ui.label(
                RichText::new("No pending diff hunks")
                    .font(theme::ui_font(11.5))
                    .color(theme::TEXT_MUTED_62),
            );
        });
        return;
    }

    let mut resolve_id: Option<usize> = None;
    for hunk in &app.pending_hunks {
        ui.horizontal(|ui| {
            ui.add_space(10.0);
            ui.label(
                RichText::new(truncate_chars(&hunk.file_rel, 20))
                    .font(theme::code_font(11.0))
                    .color(theme::TEXT_MUTED_62),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.add_space(8.0);
                ui.spacing_mut().item_spacing.x = 4.0;
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new("Accept")
                                .font(theme::ui_font(10.0))
                                .color(theme::SUCCESS_DARK_TEXT),
                        )
                        .fill(theme::SUCCESS)
                        .stroke(Stroke::NONE)
                        .corner_radius(CornerRadius::same(4)),
                    )
                    .clicked()
                {
                    resolve_id = Some(hunk.id);
                }
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new("Reject")
                                .font(theme::ui_font(10.0))
                                .color(theme::TEXT_PRIMARY),
                        )
                        .fill(theme::GLASS_FILL_STRONG)
                        .stroke(Stroke::new(0.5_f32, theme::GLASS_BORDER))
                        .corner_radius(CornerRadius::same(4)),
                    )
                    .clicked()
                {
                    resolve_id = Some(hunk.id);
                }
            });
        });
        ui.add_space(4.0);
        let row_w = panel_w - 2.0;
        for (line_no, rem) in (hunk.start_line..).zip(hunk.removed_lines.iter()) {
            paint_diff_row(
                ui,
                row_w,
                &format!("{line_no}"),
                "-",
                rem,
                theme::REMOVED_LINE_BG,
                theme::REMOVED_STRIPE,
                theme::REMOVED,
            );
        }
        for (add_no, add) in (hunk.start_line..).zip(hunk.added_lines.iter()) {
            paint_diff_row(
                ui,
                row_w,
                &format!("{add_no}"),
                "+",
                add,
                theme::SUCCESS_LINE_BG,
                theme::SUCCESS,
                theme::SUCCESS,
            );
        }
        ui.add_space(8.0);
    }
    if let Some(id) = resolve_id {
        let _ = resolve_hunk(&mut app.pending_hunks, id);
        if app.pending_hunks.is_empty() {
            app.agent_status = AgentStatus::Done;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_diff_row(
    ui: &mut Ui,
    row_w: f32,
    ln: &str,
    sign: &str,
    code: &str,
    bg: Color32,
    stripe: Color32,
    sign_col: Color32,
) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(row_w, 19.0), Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, 0.0, bg);
    p.rect_filled(
        Rect::from_min_size(rect.min, egui::vec2(2.0, rect.height())),
        0.0,
        stripe,
    );
    p.text(
        egui::pos2(rect.left() + 8.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        ln,
        theme::code_font(10.5),
        theme::LINE_GUTTER_TEXT,
    );
    p.text(
        egui::pos2(rect.left() + 26.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        sign,
        theme::code_font(11.0),
        sign_col,
    );
    let max_chars = ((row_w - 48.0) / 7.1).max(16.0) as usize;
    let shown = truncate_chars(code, max_chars);
    p.with_clip_rect(rect.shrink2(egui::vec2(4.0, 0.0))).text(
        egui::pos2(rect.left() + 38.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        shown,
        theme::code_font(11.0),
        theme::TEXT_BODY,
    );
}

fn render_terminal_tab(app: &AppState, ui: &mut Ui) {
    for line in app.terminal_lines.lines() {
        let lower = line.to_ascii_lowercase();
        let col = if lower.contains("error") || lower.contains("fail") || lower.contains("denied") {
            theme::REMOVED
        } else if lower.contains(" ok")
            || lower.contains("passed")
            || lower.contains("finished")
            || lower.contains("allowed")
        {
            theme::SUCCESS
        } else if lower.contains("running") || lower.contains("waiting") || lower.starts_with('$') {
            theme::WARNING
        } else {
            theme::TEXT_BODY
        };
        ui.horizontal(|ui| {
            ui.add_space(10.0);
            ui.label(RichText::new(line).font(theme::code_font(11.0)).color(col));
        });
    }
}

fn render_files_tab(app: &AppState, ui: &mut Ui) {
    let mut agg: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for h in &app.pending_hunks {
        let e = agg.entry(h.file_rel.clone()).or_insert((0, 0));
        e.0 += h.added_count();
        e.1 += h.removed_count();
    }
    if agg.is_empty() {
        ui.add_space(16.0);
        ui.horizontal(|ui| {
            ui.add_space(12.0);
            ui.label(
                RichText::new("No changed files")
                    .font(theme::ui_font(11.5))
                    .color(theme::TEXT_MUTED_62),
            );
        });
        return;
    }
    for (file, (add, rem)) in agg {
        ui.horizontal(|ui| {
            ui.add_space(10.0);
            ui.label(
                RichText::new("M")
                    .font(theme::code_font(11.0))
                    .strong()
                    .color(theme::WARNING),
            );
            ui.label(
                RichText::new(truncate_chars(&file, 26))
                    .font(theme::ui_font(11.5))
                    .color(theme::TEXT_PRIMARY),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.add_space(10.0);
                ui.label(
                    RichText::new(format!("-{rem}"))
                        .font(theme::code_font(10.5))
                        .color(theme::REMOVED),
                );
                ui.label(
                    RichText::new(format!("+{add}"))
                        .font(theme::code_font(10.5))
                        .color(theme::SUCCESS),
                );
            });
        });
        ui.add_space(4.0);
    }
}
