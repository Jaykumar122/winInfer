//! Pixel-accurate Figma Make "VS Code IDE" Agent Focus Mode (`focus.css` + `Agent.tsx` + `Inspector.tsx`).
//! Uses only `theme::` design tokens and `icons::` vector icons.

use crate::agent::{
    apply_permission_decision, hunk_totals, resolve_hunk, AgentStatus, PermissionDecision,
    StepState,
};
use crate::icons::{draw_icon, icon_button, paint_icon, Icon};
use crate::{plural_files, theme, truncate_chars, AgentMode, AppState, FocusRightTab};
use eframe::egui::{
    self, Align, Color32, CornerRadius, CursorIcon, Layout, Margin, Rect, RichText, ScrollArea,
    Sense, Stroke, TextEdit, Ui,
};
use std::collections::{BTreeMap, VecDeque};

/// Renders the complete Figma Make Agent Focus grid (`1.25fr / 1fr`, `14px` gap, `radius 16`).
pub(crate) fn render_agent_focus(app: &mut AppState, ui: &mut Ui) {
    let total_rect = ui.max_rect();
    let avail_w = ui.available_width();
    let avail_h = ui.available_height();
    let gap = theme::GAP;
    let is_wide = avail_w >= 860.0;

    // ── Row 1: Hero Banner (~124px, layered alpine twilight mountains) ──────
    if render_hero_banner(app, ui) {
        app.agent_focus_mode = false;
        return;
    }

    ui.add_space(gap);

    // ── Row 2: Two-Column Grid (`1.25fr / 1fr` on wide, stacked < 860px) ───
    let body_h = (avail_h - (ui.cursor().top() - total_rect.top())).max(220.0);
    if is_wide {
        let usable = (avail_w - gap).max(400.0);
        let left_w = (usable * 1.25 / 2.25).floor();
        let right_w = (usable - left_w).max(260.0);
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            ui.allocate_ui_with_layout(
                egui::vec2(left_w, body_h),
                Layout::top_down(Align::Min),
                |ui| {
                    render_agent_activity_card(app, ui, left_w, body_h);
                },
            );
            ui.allocate_ui_with_layout(
                egui::vec2(right_w, body_h),
                Layout::top_down(Align::Min),
                |ui| {
                    render_inspector_card(app, ui, right_w, body_h);
                },
            );
        });
    } else {
        let top_h = (body_h * 0.58).max(220.0);
        let bot_h = (body_h - top_h - gap).max(160.0);
        ui.allocate_ui_with_layout(
            egui::vec2(avail_w, top_h),
            Layout::top_down(Align::Min),
            |ui| {
                render_agent_activity_card(app, ui, avail_w, top_h);
            },
        );
        ui.add_space(gap);
        ui.allocate_ui_with_layout(
            egui::vec2(avail_w, bot_h),
            Layout::top_down(Align::Min),
            |ui| {
                render_inspector_card(app, ui, avail_w, bot_h);
            },
        );
    }
}

/// Paints a subtle 3-layer twilight alpine mountain silhouette + tiny stars inside `rect`.
#[allow(dead_code)]
pub(crate) fn paint_alpine_silhouette(p: &egui::Painter, rect: Rect) {
    // Twinkling star dots on the upper-right sky
    let stars = [
        (0.62, 0.22, 1.1),
        (0.70, 0.14, 0.9),
        (0.76, 0.28, 1.2),
        (0.84, 0.18, 1.0),
        (0.91, 0.26, 1.3),
        (0.95, 0.14, 0.8),
        (0.67, 0.34, 0.8),
        (0.81, 0.31, 0.9),
    ];
    for (nx, ny, r) in stars {
        p.circle_filled(
            egui::pos2(rect.left() + rect.width() * nx, rect.top() + rect.height() * ny),
            r,
            theme::STAR_DOT,
        );
    }
    let layer = |pts: &[(f32, f32)], col: Color32| {
        let mut poly: Vec<egui::Pos2> = pts
            .iter()
            .map(|&(nx, ny)| {
                egui::pos2(rect.left() + rect.width() * nx, rect.bottom() - rect.height() * ny)
            })
            .collect();
        poly.push(egui::pos2(rect.right(), rect.bottom()));
        poly.push(egui::pos2(rect.left() + rect.width() * pts[0].0, rect.bottom()));
        p.add(egui::Shape::convex_polygon(poly, col, Stroke::NONE));
    };
    // Far ridge
    layer(
        &[
            (0.32, 0.0),
            (0.46, 0.36),
            (0.56, 0.22),
            (0.68, 0.56),
            (0.80, 0.28),
            (0.92, 0.62),
            (1.0, 0.38),
        ],
        theme::MOUNTAIN_FAR,
    );
    // Mid ridge
    layer(
        &[
            (0.38, 0.0),
            (0.52, 0.26),
            (0.64, 0.14),
            (0.75, 0.44),
            (0.86, 0.20),
            (0.96, 0.48),
            (1.0, 0.28),
        ],
        theme::MOUNTAIN_MID,
    );
    // Near foreground ridge
    layer(
        &[
            (0.48, 0.0),
            (0.62, 0.19),
            (0.72, 0.09),
            (0.83, 0.28),
            (0.94, 0.12),
            (1.0, 0.20),
        ],
        theme::MOUNTAIN_NEAR,
    );
}

/// Renders Figma Make's 4-column `.stats` area-sparkline card (used in Right Agent Panel).
pub(crate) fn render_stats_box(app: &AppState, ui: &mut Ui) {
    let snap = app.sys_stats.lock().unwrap();
    let ssd_str = if snap.ssd_mb_s >= 1000.0 {
        format!("{:.1}G", snap.ssd_mb_s / 1024.0)
    } else {
        format!("{:.0}M", snap.ssd_mb_s)
    };
    let cpu_s = format!("{:.0}%", snap.cpu_pct);
    let ram_s = format!("{:.0}%", snap.ram_pct);
    let gpu_s = format!("{:.0}%", snap.gpu_pct);
    let cols: [(&str, &str, &VecDeque<f32>, Color32); 4] = [
        ("CPU", &cpu_s, &snap.cpu_hist, theme::SPARK_CPU),
        ("RAM", &ram_s, &snap.ram_hist, theme::SPARK_RAM),
        ("GPU", &gpu_s, &snap.gpu_hist, theme::SPARK_GPU),
        ("SSD", &ssd_str, &snap.ssd_hist, theme::SPARK_DISK),
    ];

    egui::Frame::new()
        .fill(theme::DARK_CODE_BOX)
        .stroke(Stroke::new(1.0_f32, theme::GLASS_BORDER))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(4, 8))
        .show(ui, |ui| {
            let w = ui.available_width();
            let (rect, _) = ui.allocate_exact_size(egui::vec2(w, 42.0), Sense::hover());
            let col_w = w / 4.0;
            let p = ui.painter();
            for (ci, (lbl, val, samples, col)) in cols.iter().enumerate() {
                let cr = Rect::from_min_size(
                    egui::pos2(rect.left() + ci as f32 * col_w, rect.top()),
                    egui::vec2(col_w, rect.height()),
                );
                if ci > 0 {
                    p.line_segment(
                        [egui::pos2(cr.left(), cr.top()), egui::pos2(cr.left(), cr.bottom())],
                        Stroke::new(1.0_f32, theme::DIVIDER_SUBTLE),
                    );
                }
                p.text(
                    egui::pos2(cr.left() + 8.0, cr.top() + 2.0),
                    egui::Align2::LEFT_TOP,
                    lbl,
                    theme::ui_font(10.0),
                    theme::TEXT_MUTED,
                );
                p.text(
                    egui::pos2(cr.right() - 8.0, cr.top() + 2.0),
                    egui::Align2::RIGHT_TOP,
                    val,
                    theme::code_font(10.5),
                    theme::TEXT_PRIMARY,
                );
                let sr = Rect::from_min_max(
                    egui::pos2(cr.left() + 7.0, cr.top() + 17.0),
                    egui::pos2(cr.right() - 7.0, cr.bottom() - 2.0),
                );
                if samples.len() >= 2 {
                    let mut pts: Vec<egui::Pos2> = samples
                        .iter()
                        .enumerate()
                        .map(|(i, v)| {
                            let x = sr.left() + (i as f32 / (samples.len() - 1) as f32) * sr.width();
                            let y = sr.bottom() - 1.0 - v.clamp(0.0, 1.0) * (sr.height() - 2.0);
                            egui::pos2(x, y)
                        })
                        .collect();
                    p.add(egui::Shape::line(pts.clone(), Stroke::new(1.4_f32, *col)));
                    let fill_col = Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 34);
                    pts.push(egui::pos2(sr.right(), sr.bottom()));
                    pts.push(egui::pos2(sr.left(), sr.bottom()));
                    p.add(egui::Shape::convex_polygon(pts, fill_col, Stroke::NONE));
                } else {
                    p.line_segment(
                        [egui::pos2(sr.left(), sr.bottom() - 2.0), egui::pos2(sr.right(), sr.bottom() - 2.0)],
                        Stroke::new(1.2_f32, *col),
                    );
                }
            }
        });
}

fn draw_area_sparkline(
    ui: &mut Ui,
    label: &str,
    value_text: &str,
    samples: &VecDeque<f32>,
    color: Color32,
) {
    let (row_r, _) = ui.allocate_exact_size(egui::vec2(88.0, 26.0), Sense::hover());
    let p = ui.painter();
    p.text(
        egui::pos2(row_r.left(), row_r.top() + 2.0),
        egui::Align2::LEFT_TOP,
        label,
        theme::ui_font(10.0),
        theme::TEXT_MUTED,
    );
    p.text(
        egui::pos2(row_r.left(), row_r.bottom() - 1.0),
        egui::Align2::LEFT_BOTTOM,
        value_text,
        theme::code_font(11.0),
        theme::TEXT_PRIMARY,
    );
    let r = Rect::from_min_max(
        egui::pos2(row_r.left() + 36.0, row_r.top() + 3.0),
        egui::pos2(row_r.right(), row_r.bottom() - 2.0),
    );
    if samples.len() >= 2 {
        let mut pts: Vec<egui::Pos2> = samples
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let x = r.left() + (i as f32 / (samples.len() - 1) as f32) * r.width();
                let y = r.bottom() - 1.0 - v.clamp(0.0, 1.0) * (r.height() - 2.0);
                egui::pos2(x, y)
            })
            .collect();
        p.add(egui::Shape::line(pts.clone(), Stroke::new(1.5_f32, color)));
        let fill_col = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 30);
        pts.push(egui::pos2(r.right(), r.bottom()));
        pts.push(egui::pos2(r.left(), r.bottom()));
        p.add(egui::Shape::convex_polygon(pts, fill_col, Stroke::NONE));
    } else {
        p.line_segment(
            [egui::pos2(r.left(), r.bottom() - 2.0), egui::pos2(r.right(), r.bottom() - 2.0)],
            Stroke::new(1.3_f32, color),
        );
    }
}

/// Renders Figma Make's `.focus-banner` hero header card; returns `true` when Exit Focus is clicked.
fn render_hero_banner(app: &mut AppState, ui: &mut Ui) -> bool {
    let mut exit_clicked = false;
    let done_steps = app
        .plan_steps
        .iter()
        .filter(|s| s.state == StepState::Done)
        .count();
    let total_steps = app.plan_steps.len().max(1);

    let (status_text, status_dot, badge_bg, badge_border) = match app.agent_status {
        AgentStatus::Waiting => (
            "Waiting for approval",
            theme::WARNING,
            theme::FOCUS_WAIT_BG,
            theme::FOCUS_WAIT_BORDER,
        ),
        AgentStatus::Working => (
            "Running",
            theme::WARNING,
            theme::FOCUS_WAIT_BG,
            theme::FOCUS_WAIT_BORDER,
        ),
        AgentStatus::Done => (
            "Completed",
            theme::SUCCESS,
            theme::FOCUS_BADGE_DONE_BG,
            theme::FOCUS_BADGE_DONE_BORDER,
        ),
        AgentStatus::Paused | AgentStatus::Fixing => (
            "Stopped",
            theme::REMOVED,
            theme::REMOVED_LINE_BG,
            theme::REMOVED_STRIPE,
        ),
    };

    let fr = egui::Frame::new()
        .fill(app.theme_preset.panel_color())
        .stroke(Stroke::new(1.0_f32, theme::GLASS_BORDER_BRIGHT))
        .corner_radius(CornerRadius::same(theme::RADIUS_FOCUS_CARD))
        .inner_margin(Margin::symmetric(24, 18))
        .show(ui, |ui| {
            let full_w = ui.available_width();
            let card_h = 84.0_f32;
            let (row_rect, _) = ui.allocate_exact_size(egui::vec2(full_w, card_h), Sense::hover());

            // Lush atmospheric twilight alpine hero artwork + evergreens clipped to hero card
            let card_bg = row_rect.expand2(egui::vec2(24.0, 18.0));
            theme::paint_alpine_hero(ui.ctx(), &ui.painter().with_clip_rect(card_bg), card_bg, app.theme_preset);

            // Right zone: inline sparkline stats + Exit Focus button
            let exit_w = 122.0_f32;
            let stats_w = if full_w >= 960.0 { 292.0 } else { 0.0 };
            let right_total = exit_w + stats_w + if stats_w > 0.0 { 20.0 } else { 0.0 };
            let left_w = (full_w - right_total - 20.0).max(200.0);

            let left_rect = Rect::from_min_size(row_rect.min, egui::vec2(left_w, card_h));
            let mut left_ui = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(left_rect)
                    .layout(Layout::top_down(Align::Min)),
            );
            left_ui.spacing_mut().item_spacing.y = 8.0;

            // Line 1: Sparkles + "Agent Focus" + Status pill badge
            left_ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 10.0;
                draw_icon(ui, Icon::Sparkles, 22.0, theme::PURPLE);
                ui.label(
                    RichText::new("Agent Focus")
                        .font(theme::ui_font(22.0))
                        .strong()
                        .color(theme::TEXT_PRIMARY),
                );
                egui::Frame::new()
                    .fill(badge_bg)
                    .stroke(Stroke::new(0.8_f32, badge_border))
                    .corner_radius(CornerRadius::same(99))
                    .inner_margin(Margin::symmetric(10, 3))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 6.0;
                            let (dr, _) =
                                ui.allocate_exact_size(egui::vec2(7.0, 7.0), Sense::hover());
                            ui.painter().circle_filled(dr.center(), 3.2, status_dot);
                            ui.label(
                                RichText::new(status_text)
                                    .font(theme::ui_font(11.0))
                                    .color(status_dot),
                            );
                        });
                    });
            });

            // Line 2: Task description
            left_ui.label(
                RichText::new(truncate_chars(&app.agent_task, 110))
                    .font(theme::ui_font(14.0))
                    .color(theme::TEXT_BODY),
            );

            // Line 3: 5-segment purple progress meter (`focus.css` .meter)
            left_ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 12.0;
                let bar_w = 240.0_f32.min((left_w - 92.0).max(80.0));
                let seg_gap = 5.0_f32;
                let seg_w =
                    ((bar_w - seg_gap * (total_steps.saturating_sub(1) as f32)) / total_steps as f32)
                        .max(8.0);
                let (bar_r, _) = ui.allocate_exact_size(egui::vec2(bar_w, 6.0), Sense::hover());
                for s_idx in 0..total_steps {
                    let sx = bar_r.left() + s_idx as f32 * (seg_w + seg_gap);
                    let seg_r = Rect::from_min_size(
                        egui::pos2(sx, bar_r.center().y - 2.5),
                        egui::vec2(seg_w, 5.0),
                    );
                    let col = if s_idx < done_steps {
                        theme::PURPLE
                    } else {
                        theme::PROGRESS_TRACK
                    };
                    ui.painter().rect_filled(seg_r, CornerRadius::same(3), col);
                }
                ui.label(
                    RichText::new(format!("{done_steps} of {} steps", app.plan_steps.len()))
                        .font(theme::ui_font(11.5))
                        .color(theme::TEXT_MUTED),
                );
            });

            // Inline Stats sparklines inside a crisp dark glass pill on banner right side
            if stats_w > 0.0 {
                let stats_rect = Rect::from_center_size(
                    egui::pos2(row_rect.right() - exit_w - 22.0 - stats_w * 0.5, row_rect.center().y),
                    egui::vec2(stats_w, 30.0),
                );
                let pill_rect = stats_rect.expand2(egui::vec2(10.0, 9.0));
                ui.painter().rect_filled(
                    pill_rect,
                    CornerRadius::same(10),
                    theme::DARK_RESOURCE_BG,
                );
                ui.painter().rect_stroke(
                    pill_rect,
                    CornerRadius::same(10),
                    Stroke::new(0.8_f32, theme::GLASS_BORDER_BRIGHT),
                    egui::StrokeKind::Inside,
                );
                let mut s_ui = ui.new_child(
                    egui::UiBuilder::new()
                        .max_rect(stats_rect)
                        .layout(Layout::left_to_right(Align::Center)),
                );
                s_ui.spacing_mut().item_spacing.x = 14.0;
                let snap = app.sys_stats.lock().unwrap();
                draw_area_sparkline(
                    &mut s_ui,
                    "CPU",
                    &format!("{:.0}%", snap.cpu_pct),
                    &snap.cpu_hist,
                    theme::SPARK_CPU,
                );
                draw_area_sparkline(
                    &mut s_ui,
                    "RAM",
                    &format!("{:.0}%", snap.ram_pct),
                    &snap.ram_hist,
                    theme::SPARK_RAM,
                );
                draw_area_sparkline(
                    &mut s_ui,
                    "GPU",
                    &format!("{:.0}%", snap.gpu_pct),
                    &snap.gpu_hist,
                    theme::SPARK_GPU,
                );
                drop(snap);
            }

            // Exit Focus button (`focus.css` .exit-focus)
            let exit_rect = Rect::from_center_size(
                egui::pos2(row_rect.right() - exit_w * 0.5, row_rect.center().y),
                egui::vec2(exit_w, 32.0),
            );
            let exit_resp = ui.interact(exit_rect, ui.id().with("exit_focus_btn"), Sense::click());
            let bg = if exit_resp.hovered() {
                theme::GLASS_FILL_SELECTED
            } else {
                theme::DARK_RESOURCE_BG
            };
            ui.painter()
                .rect_filled(exit_rect, CornerRadius::same(7), bg);
            ui.painter().rect_stroke(
                exit_rect,
                CornerRadius::same(7),
                Stroke::new(0.8_f32, theme::GLASS_BORDER_BRIGHT),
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
                egui::pos2(exit_rect.right() - 18.0, exit_rect.center().y),
                egui::vec2(26.0, 18.0),
            );
            ui.painter()
                .rect_filled(esc_rect, CornerRadius::same(4), theme::KEY_BADGE_BG);
            ui.painter().text(
                esc_rect.center(),
                egui::Align2::CENTER_CENTER,
                "Esc",
                theme::ui_font(10.0),
                theme::TEXT_MUTED,
            );
            if exit_resp.hovered() {
                ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
            }
            if exit_resp.clicked() {
                exit_clicked = true;
            }
        });
    let _ = fr;
    exit_clicked
}

/// Renders Figma Make's left `.agent` card (`Agent activity` heading, vertical timeline line,
/// Command approval card, colored slash pills, gradient-bordered composer).
fn render_agent_activity_card(app: &mut AppState, ui: &mut Ui, _card_w: f32, total_h: f32) {
    let head_h = 46.0_f32;
    let chips_h = 28.0_f32;
    let composer_h = 92.0_f32;
    let scroll_h = (total_h - head_h - chips_h - composer_h - 32.0).max(100.0);

    egui::Frame::new()
        .fill(theme::DARK_PANEL_SOLID)
        .stroke(Stroke::new(1.0_f32, theme::GLASS_BORDER))
        .corner_radius(CornerRadius::same(theme::RADIUS_FOCUS_CARD))
        .inner_margin(Margin::same(0))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.set_height(total_h);

            // Header (`52px` style)
            let (hr, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), head_h), Sense::hover());
            paint_icon(
                ui.painter(),
                Rect::from_center_size(egui::pos2(hr.left() + 26.0, hr.center().y), egui::vec2(17.0, 17.0)),
                Icon::Sparkles,
                theme::PURPLE,
            );
            ui.painter().text(
                egui::pos2(hr.left() + 42.0, hr.center().y),
                egui::Align2::LEFT_CENTER,
                "Agent activity",
                theme::ui_font(14.5),
                theme::TEXT_PRIMARY,
            );
            ui.painter().line_segment(
                [egui::pos2(hr.left(), hr.bottom()), egui::pos2(hr.right(), hr.bottom())],
                Stroke::new(1.0_f32, theme::DIVIDER_SUBTLE),
            );

            // Body scroll area (timeline + command approval + chat)
            let mut pending_perm_cmd: Option<String> = None;
            egui::Frame::new()
                .inner_margin(Margin::symmetric(20, 14))
                .show(ui, |ui| {
                    let scroll_out = ScrollArea::vertical()
                        .id_salt("agent_focus_timeline")
                        .auto_shrink([false, false])
                        .max_height(scroll_h)
                        .stick_to_bottom(app.focus_autoscroll && app.agent_status == AgentStatus::Working)
                        .show(ui, |ui| {
                            let step_count = app.plan_steps.len();
                            for (idx, step) in app.plan_steps.iter().enumerate() {
                                let is_last = idx + 1 == step_count;
                                let row_w = ui.available_width();
                                let row_h = 34.0_f32;
                                let (rr, _) =
                                    ui.allocate_exact_size(egui::vec2(row_w, row_h), Sense::hover());
                                let dot_c = egui::pos2(rr.left() + 11.0, rr.center().y);
                                let p = ui.painter();
                                if !is_last {
                                    p.line_segment(
                                        [
                                            egui::pos2(dot_c.x, dot_c.y + 10.0),
                                            egui::pos2(dot_c.x, rr.bottom() + 4.0),
                                        ],
                                        Stroke::new(1.2_f32, theme::TIMELINE_LINE),
                                    );
                                }
                                match step.state {
                                    StepState::Done => {
                                        p.circle_filled(dot_c, 8.5, theme::FOCUS_OK_DOT);
                                        paint_icon(
                                            p,
                                            Rect::from_center_size(dot_c, egui::vec2(10.5, 10.5)),
                                            Icon::Check,
                                            theme::SUCCESS_DARK_TEXT,
                                        );
                                    }
                                    StepState::Running => {
                                        p.circle_filled(dot_c, 8.5, theme::WARNING);
                                        let icon = if app.agent_status == AgentStatus::Waiting {
                                            Icon::Pause
                                        } else {
                                            Icon::Loader
                                        };
                                        paint_icon(
                                            p,
                                            Rect::from_center_size(dot_c, egui::vec2(10.5, 10.5)),
                                            icon,
                                            theme::FOCUS_ACCEPT_FG,
                                        );
                                    }
                                    StepState::Pending => {
                                        p.circle_stroke(
                                            dot_c,
                                            7.5,
                                            Stroke::new(1.2_f32, theme::TIMELINE_LINE),
                                        );
                                    }
                                }
                                p.text(
                                    egui::pos2(rr.left() + 30.0, rr.center().y),
                                    egui::Align2::LEFT_CENTER,
                                    &step.title,
                                    theme::ui_font(13.0),
                                    if step.state == StepState::Pending {
                                        theme::TEXT_MUTED
                                    } else {
                                        theme::TEXT_PRIMARY
                                    },
                                );
                                // Compact right-aligned monospace detail pill (fixed height 22px)
                                let dg = p.layout_no_wrap(
                                    step.tool_detail.clone(),
                                    theme::code_font(11.0),
                                    theme::TEXT_MUTED,
                                );
                                let pill_w = dg.size().x + 14.0;
                                let pill_r = Rect::from_center_size(
                                    egui::pos2(rr.right() - pill_w * 0.5, rr.center().y),
                                    egui::vec2(pill_w, 22.0),
                                );
                                p.rect_filled(
                                    pill_r,
                                    CornerRadius::same(5),
                                    theme::GLASS_FILL_HOVER,
                                );
                                p.galley(
                                    egui::pos2(
                                        pill_r.left() + 7.0,
                                        pill_r.center().y - dg.size().y * 0.5,
                                    ),
                                    dg,
                                    theme::TEXT_MUTED,
                                );
                            }

                            // Command approval card (`focus.css` .approval)
                            if let Some(perm) = app.permission.clone() {
                                ui.add_space(6.0);
                                let mut decision: Option<PermissionDecision> = None;
                                egui::Frame::new()
                                    .fill(theme::GLASS_FILL_HOVER)
                                    .stroke(Stroke::new(1.0_f32, theme::GLASS_BORDER_BRIGHT))
                                    .corner_radius(CornerRadius::same(11))
                                    .inner_margin(Margin::symmetric(16, 14))
                                    .show(ui, |ui| {
                                        ui.set_width(ui.available_width());
                                        ui.horizontal(|ui| {
                                            draw_icon(ui, Icon::ShieldLock, 15.0, theme::WARNING);
                                            ui.label(
                                                RichText::new("Run command?")
                                                    .font(theme::ui_font(13.5))
                                                    .strong()
                                                    .color(theme::TEXT_PRIMARY),
                                            );
                                        });
                                        ui.label(
                                            RichText::new(&perm.reason)
                                                .font(theme::ui_font(11.5))
                                                .color(theme::TEXT_MUTED),
                                        );
                                        ui.add_space(8.0);
                                        egui::Frame::new()
                                            .fill(theme::DARK_CODE_BOX)
                                            .stroke(Stroke::new(0.8_f32, theme::GLASS_BORDER))
                                            .corner_radius(CornerRadius::same(6))
                                            .inner_margin(Margin::symmetric(12, 8))
                                            .show(ui, |ui| {
                                                ui.set_width(ui.available_width());
                                                ui.label(
                                                    RichText::new(&perm.command)
                                                        .font(theme::code_font(12.5))
                                                        .color(theme::TEXT_PRIMARY),
                                                );
                                            });
                                        ui.add_space(10.0);
                                        ui.horizontal(|ui| {
                                            ui.spacing_mut().item_spacing.x = 8.0;
                                            if ui
                                                .add(
                                                    egui::Button::new(
                                                        RichText::new("Allow once")
                                                            .font(theme::ui_font(12.0))
                                                            .color(theme::ACCENT_PILL_TEXT),
                                                    )
                                                    .fill(theme::RUN_BG)
                                                    .stroke(Stroke::NONE)
                                                    .corner_radius(CornerRadius::same(6)),
                                                )
                                                .clicked()
                                            {
                                                decision = Some(PermissionDecision::AllowOnce);
                                            }
                                            if ui
                                                .add(
                                                    egui::Button::new(
                                                        RichText::new("Always")
                                                            .font(theme::ui_font(12.0))
                                                            .color(theme::TEXT_PRIMARY),
                                                    )
                                                    .fill(theme::GLASS_FILL_STRONG)
                                                    .stroke(Stroke::new(0.8_f32, theme::GLASS_BORDER))
                                                    .corner_radius(CornerRadius::same(6)),
                                                )
                                                .clicked()
                                            {
                                                decision = Some(PermissionDecision::Always);
                                            }
                                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                                if ui
                                                    .add(
                                                        egui::Button::new(
                                                            RichText::new("Deny")
                                                                .font(theme::ui_font(12.0))
                                                                .color(theme::REMOVED),
                                                        )
                                                        .fill(Color32::TRANSPARENT)
                                                        .stroke(Stroke::NONE),
                                                    )
                                                    .clicked()
                                                {
                                                    decision = Some(PermissionDecision::Deny);
                                                }
                                            });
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
                                        app.denied_perm = None;
                                        app.perm_decision_note =
                                            Some(("Allowed, running".to_string(), true));
                                        app.focus_right_tab = FocusRightTab::Terminal;
                                        pending_perm_cmd = Some(perm.command);
                                    } else {
                                        app.denied_perm = Some(perm);
                                        app.perm_decision_note =
                                            Some(("Denied, agent paused".to_string(), false));
                                    }
                                }
                            } else if let Some((note, ok)) = app.perm_decision_note.clone() {
                                ui.add_space(6.0);
                                ui.horizontal(|ui| {
                                    draw_icon(
                                        ui,
                                        if ok { Icon::Check } else { Icon::Pause },
                                        13.0,
                                        if ok { theme::SUCCESS } else { theme::REMOVED },
                                    );
                                    ui.label(
                                        RichText::new(note)
                                            .font(theme::ui_font(12.0))
                                            .color(if ok { theme::SUCCESS } else { theme::REMOVED }),
                                    );
                                    if !ok {
                                        if let Some(denied) = app.denied_perm.clone() {
                                            if ui
                                                .add(
                                                    egui::Button::new(
                                                        RichText::new("Review command")
                                                            .font(theme::ui_font(11.0))
                                                            .color(theme::TEXT_PRIMARY),
                                                    )
                                                    .fill(theme::GLASS_FILL_STRONG)
                                                    .corner_radius(CornerRadius::same(6)),
                                                )
                                                .clicked()
                                            {
                                                app.permission = Some(denied);
                                                app.denied_perm = None;
                                                app.perm_decision_note = None;
                                                app.agent_status = AgentStatus::Waiting;
                                            }
                                        }
                                    }
                                });
                            }

                            for entry in &app.chat_history {
                                ui.add_space(8.0);
                                let is_user = entry.role == "user";
                                let fill = if is_user {
                                    theme::GLASS_FILL_SELECTED
                                } else {
                                    theme::DARK_CODE_BOX
                                };
                                theme::pill_frame(fill).show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.label(
                                        RichText::new(if is_user { "You" } else { "WinInfer" })
                                            .font(theme::ui_font(10.0))
                                            .strong()
                                            .color(if is_user {
                                                theme::PURPLE
                                            } else {
                                                theme::SUCCESS
                                            }),
                                    );
                                    ui.label(
                                        RichText::new(&entry.content)
                                            .font(theme::ui_font(12.5))
                                            .color(theme::TEXT_PRIMARY),
                                    );
                                });
                            }
                        });

                    let max_scroll =
                        (scroll_out.content_size.y - scroll_out.inner_rect.height()).max(0.0);
                    if max_scroll > 4.0 && scroll_out.state.offset.y < max_scroll - 16.0 {
                        app.focus_autoscroll = false;
                    } else if max_scroll <= 4.0 || scroll_out.state.offset.y >= max_scroll - 8.0 {
                        app.focus_autoscroll = true;
                    }
                });

            if let Some(cmd) = pending_perm_cmd {
                app.start_command(cmd);
            }

            // Bottom pinned slash chips + composer
            ui.with_layout(Layout::bottom_up(Align::Min), |ui| {
                egui::Frame::new()
                    .inner_margin(Margin {
                        left: 20,
                        right: 20,
                        top: 4,
                        bottom: 16,
                    })
                    .show(ui, |ui| {
                        // Composer (`.focused .composer`)
                        egui::Frame::new()
                            .fill(theme::DARK_CODE_BOX)
                            .stroke(Stroke::new(1.0_f32, theme::GLASS_BORDER_BRIGHT))
                            .corner_radius(CornerRadius::same(12))
                            .inner_margin(Margin::symmetric(14, 10))
                            .show(ui, |ui| {
                                ui.with_layout(Layout::top_down(Align::Min), |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.add(
                                        TextEdit::multiline(&mut app.chat_input)
                                            .desired_rows(2)
                                            .frame(false)
                                            .font(theme::ui_font(13.0))
                                            .text_color(theme::TEXT_PRIMARY)
                                            .desired_width(f32::INFINITY)
                                            .hint_text(
                                                RichText::new("Ask WinInfer anything…")
                                                    .font(theme::ui_font(13.0))
                                                    .color(theme::TEXT_MUTED),
                                            ),
                                    );
                                    ui.add_space(4.0);
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 6.0;
                                        // Act / Plan toggle pill (`.modes`)
                                        egui::Frame::new()
                                            .fill(theme::GLASS_FILL_HOVER)
                                            .corner_radius(CornerRadius::same(7))
                                            .inner_margin(Margin::same(2))
                                            .show(ui, |ui| {
                                                ui.horizontal(|ui| {
                                                    ui.spacing_mut().item_spacing.x = 2.0;
                                                    for (mode, lbl) in [
                                                        (AgentMode::Act, "Act"),
                                                        (AgentMode::Plan, "Plan"),
                                                    ] {
                                                        let sel = app.agent_mode == mode;
                                                        if ui
                                                            .add(
                                                                egui::Button::new(
                                                                    RichText::new(lbl)
                                                                        .font(theme::ui_font(11.5))
                                                                        .color(if sel {
                                                                            theme::PURPLE
                                                                        } else {
                                                                            theme::TEXT_MUTED
                                                                        }),
                                                                )
                                                                .fill(if sel {
                                                                    theme::GLASS_FILL_ACTIVE
                                                                } else {
                                                                    Color32::TRANSPARENT
                                                                })
                                                                .stroke(Stroke::NONE)
                                                                .corner_radius(CornerRadius::same(5)),
                                                            )
                                                            .clicked()
                                                        {
                                                            app.agent_mode = mode;
                                                        }
                                                    }
                                                });
                                            });

                                        ui.scope(|ui| {
                                            let v = ui.visuals_mut();
                                            v.widgets.inactive.weak_bg_fill =
                                                theme::GLASS_FILL_STRONG;
                                            v.widgets.inactive.bg_fill = theme::GLASS_FILL_STRONG;
                                            v.widgets.hovered.weak_bg_fill =
                                                theme::GLASS_FILL_ACTIVE;
                                            let model_lbl = truncate_chars(&app.selected_model, 20);
                                            ui.menu_button(
                                                RichText::new(model_lbl)
                                                    .font(theme::ui_font(11.5))
                                                    .color(theme::TEXT_PRIMARY),
                                                |ui| {
                                                    for preset in [
                                                        "qwen4-35b-a3b-q4km",
                                                        "qwen4-35b-a3b-q2k",
                                                        "deepseek-coder-v2-lite",
                                                        "custom-local",
                                                    ] {
                                                        if ui
                                                            .selectable_label(
                                                                app.selected_model == preset,
                                                                preset,
                                                            )
                                                            .clicked()
                                                        {
                                                            app.selected_model = preset.to_string();
                                                            ui.close_menu();
                                                        }
                                                    }
                                                },
                                            );
                                            ui.menu_button(
                                                RichText::new("@ file")
                                                    .font(theme::ui_font(11.5))
                                                    .color(theme::TEXT_MUTED),
                                                |ui| {
                                                    let mut attached: Option<String> = None;
                                                    for tab in &app.tabs {
                                                        if ui.button(&tab.rel_path).clicked() {
                                                            attached = Some(tab.rel_path.clone());
                                                        }
                                                    }
                                                    if attached.is_none() {
                                                        for entry in app
                                                            .entries
                                                            .iter()
                                                            .filter(|e| !e.is_dir)
                                                            .take(10)
                                                        {
                                                            if ui.button(&entry.rel_path).clicked()
                                                            {
                                                                attached =
                                                                    Some(entry.rel_path.clone());
                                                            }
                                                        }
                                                    }
                                                    if let Some(rel) = attached {
                                                        if !app.chat_input.is_empty()
                                                            && !app.chat_input.ends_with(' ')
                                                        {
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

                                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                            if icon_button(
                                                ui,
                                                Icon::ArrowUp,
                                                30.0,
                                                15.0,
                                                theme::RUN_BG,
                                                theme::FOCUS_ACCEPT_BG,
                                                Stroke::NONE,
                                                theme::TEXT_PRIMARY,
                                                8.0,
                                            )
                                            .on_hover_text("Send")
                                            .clicked()
                                            {
                                                app.send_chat();
                                            }
                                        });
                                    });
                                });
                            });

                        ui.add_space(8.0);
                        // Colored slash shortcut pills (`focus.css` .shortcuts)
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 8.0;
                            for (chip, dot_col) in [
                                ("/fix", theme::PURPLE),
                                ("/test", theme::SUCCESS),
                                ("/explain", theme::SPARK_GPU),
                                ("/commit", theme::SPARK_DISK),
                            ] {
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new(chip)
                                                .font(theme::ui_font(11.5))
                                                .color(dot_col),
                                        )
                                        .fill(theme::GLASS_FILL_HOVER)
                                        .stroke(Stroke::new(0.8_f32, theme::GLASS_BORDER))
                                        .corner_radius(CornerRadius::same(7)),
                                    )
                                    .clicked()
                                {
                                    app.chat_input.push_str(chip);
                                    app.chat_input.push(' ');
                                }
                            }
                        });
                    });
            });
        });
}

/// Renders Figma Make's right `.inspector` card (`Live diff`, `Terminal`, `Files N`,
/// collapsible per-file diff headers with `✕`/`✓`, and `Reject all` / `Accept all` footer).
fn render_inspector_card(app: &mut AppState, ui: &mut Ui, panel_w: f32, total_h: f32) {
    let (hunk_files, hunk_add, hunk_rem) = hunk_totals(&app.pending_hunks);
    let tab_bar_h = 46.0_f32;
    let footer_h = 54.0_f32;
    let content_h = (total_h - tab_bar_h - footer_h - 4.0).max(80.0);

    egui::Frame::new()
        .fill(theme::DARK_PANEL_SOLID)
        .stroke(Stroke::new(1.0_f32, theme::GLASS_BORDER))
        .corner_radius(CornerRadius::same(theme::RADIUS_FOCUS_CARD))
        .inner_margin(Margin::same(0))
        .show(ui, |ui| {
            ui.set_width(panel_w);
            ui.set_height(total_h);

            // Inspector tab bar (`focus.css` .inspect-tabs)
            let (tb_rect, _) = ui.allocate_exact_size(egui::vec2(panel_w, tab_bar_h), Sense::hover());
            let files_label = format!("Files  {hunk_files}");
            let tabs = [
                (FocusRightTab::LiveDiff, "Live diff"),
                (FocusRightTab::Terminal, "Terminal"),
                (FocusRightTab::Files, files_label.as_str()),
            ];
            let mut x = tb_rect.left() + 20.0;
            for (tab, label) in tabs {
                let active = app.focus_right_tab == tab;
                let text_col = if active {
                    theme::PURPLE
                } else {
                    theme::TEXT_MUTED
                };
                let galley = ui.painter().layout_no_wrap(
                    label.to_string(),
                    theme::ui_font(12.5),
                    text_col,
                );
                let tw = galley.size().x;
                let hit_rect = Rect::from_min_size(
                    egui::pos2(x - 6.0, tb_rect.top()),
                    egui::vec2(tw + 12.0, tab_bar_h),
                );
                let resp = ui.interact(hit_rect, ui.id().with(("insp_tab", label)), Sense::click());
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
                        Stroke::new(2.0_f32, theme::PURPLE),
                    );
                }
                x += tw + 24.0;
            }
            ui.painter().line_segment(
                [egui::pos2(tb_rect.left(), tb_rect.bottom()), egui::pos2(tb_rect.right(), tb_rect.bottom())],
                Stroke::new(1.0_f32, theme::DIVIDER_SUBTLE),
            );

            // Body
            ScrollArea::vertical()
                .id_salt(("focus_right_body", app.focus_right_tab))
                .auto_shrink([false, false])
                .max_height(content_h)
                .show(ui, |ui| match app.focus_right_tab {
                    FocusRightTab::LiveDiff => render_live_diff_tab(app, ui, panel_w),
                    FocusRightTab::Terminal => render_terminal_tab(app, ui),
                    FocusRightTab::Files => render_files_tab(app, ui),
                });

            // Footer (`focus.css` .diff-actions)
            let footer_top = ui.max_rect().bottom() - footer_h;
            let footer_rect = Rect::from_min_max(
                egui::pos2(ui.max_rect().left(), footer_top.max(ui.cursor().top())),
                egui::pos2(ui.max_rect().left() + panel_w, footer_top.max(ui.cursor().top()) + footer_h),
            );
            ui.painter().line_segment(
                [egui::pos2(footer_rect.left(), footer_rect.top()), egui::pos2(footer_rect.right(), footer_rect.top())],
                Stroke::new(1.0_f32, theme::DIVIDER_SUBTLE),
            );
            let mut f_ui = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(footer_rect.shrink2(egui::vec2(16.0, 10.0)))
                    .layout(Layout::left_to_right(Align::Center)),
            );
            f_ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                ui.label(
                    RichText::new(format!("{hunk_files} {} changed", plural_files(hunk_files)))
                        .font(theme::ui_font(12.0))
                        .color(theme::TEXT_MUTED),
                );
                ui.label(
                    RichText::new(format!("+{hunk_add}"))
                        .font(theme::code_font(11.5))
                        .color(theme::SUCCESS),
                );
                ui.label(
                    RichText::new(format!("-{hunk_rem}"))
                        .font(theme::code_font(11.5))
                        .color(theme::REMOVED),
                );
            });
            f_ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new("Accept all")
                                .font(theme::ui_font(12.0))
                                .color(theme::FOCUS_ACCEPT_FG),
                        )
                        .fill(theme::FOCUS_ACCEPT_BG)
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
                                .font(theme::ui_font(12.0))
                                .color(theme::TEXT_PRIMARY),
                        )
                        .fill(theme::GLASS_FILL_STRONG)
                        .stroke(Stroke::new(0.8_f32, theme::GLASS_BORDER))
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
        ui.add_space(32.0);
        ui.vertical_centered(|ui| {
            draw_icon(ui, Icon::Check, 22.0, theme::SUCCESS);
            ui.add_space(6.0);
            ui.label(
                RichText::new("All changes reviewed")
                    .font(theme::ui_font(12.5))
                    .color(theme::TEXT_MUTED),
            );
        });
        return;
    }

    let mut resolve_id: Option<usize> = None;
    for hunk in &app.pending_hunks {
        // File diff header bar (`focus.css` .diff-top, height 40px)
        let (hdr, _) = ui.allocate_exact_size(egui::vec2(panel_w - 2.0, 38.0), Sense::hover());
        ui.painter()
            .rect_filled(hdr, CornerRadius::ZERO, theme::DARK_CODE_BOX);
        ui.painter().line_segment(
            [egui::pos2(hdr.left(), hdr.bottom()), egui::pos2(hdr.right(), hdr.bottom())],
            Stroke::new(1.0_f32, theme::DIVIDER_SUBTLE),
        );
        let mut h_ui = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(hdr.shrink2(egui::vec2(14.0, 4.0)))
                .layout(Layout::left_to_right(Align::Center)),
        );
        h_ui.spacing_mut().item_spacing.x = 6.0;
        let short = hunk.file_rel.rsplit('/').next().unwrap_or(&hunk.file_rel);
        draw_icon(
            &mut h_ui,
            Icon::FileCode,
            13.0,
            theme::file_icon_color(&hunk.file_rel),
        );
        h_ui.label(
            RichText::new(short)
                .font(theme::ui_font(12.5))
                .strong()
                .color(theme::TEXT_PRIMARY),
        );
        h_ui.label(
            RichText::new(format!("+{}", hunk.added_count()))
                .font(theme::code_font(11.5))
                .color(theme::SUCCESS),
        );
        h_ui.label(
            RichText::new(format!("-{}", hunk.removed_count()))
                .font(theme::code_font(11.5))
                .color(theme::REMOVED),
        );
        h_ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            if icon_button(
                ui,
                Icon::Check,
                24.0,
                12.0,
                theme::FOCUS_DIFF_PLUS_BG,
                theme::SUCCESS_LINE_BG,
                Stroke::NONE,
                theme::SUCCESS,
                5.0,
            )
            .on_hover_text("Accept hunk")
            .clicked()
            {
                resolve_id = Some(hunk.id);
            }
            if icon_button(
                ui,
                Icon::Close,
                24.0,
                11.0,
                theme::FOCUS_DIFF_MINUS_BG,
                theme::REMOVED_LINE_BG,
                Stroke::NONE,
                theme::REMOVED,
                5.0,
            )
            .on_hover_text("Reject hunk")
            .clicked()
            {
                resolve_id = Some(hunk.id);
            }
        });

        let row_w = panel_w - 2.0;
        for (line_no, rem) in (hunk.start_line..).zip(hunk.removed_lines.iter()) {
            paint_diff_row(
                ui,
                row_w,
                &format!("{line_no}"),
                "−",
                rem,
                theme::FOCUS_DIFF_MINUS_BG,
                theme::FOCUS_DIFF_MINUS_BAR,
                theme::FOCUS_DIFF_MINUS_FG,
            );
        }
        for (add_no, add) in (hunk.start_line..).zip(hunk.added_lines.iter()) {
            paint_diff_row(
                ui,
                row_w,
                &format!("{add_no}"),
                "+",
                add,
                theme::FOCUS_DIFF_PLUS_BG,
                theme::FOCUS_DIFF_PLUS_BAR,
                theme::FOCUS_DIFF_PLUS_FG,
            );
        }
        ui.add_space(6.0);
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
    fg: Color32,
) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(row_w, 22.0), Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, 0.0, bg);
    p.rect_filled(
        Rect::from_min_size(rect.min, egui::vec2(2.0, rect.height())),
        0.0,
        stripe,
    );
    p.text(
        egui::pos2(rect.left() + 14.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        ln,
        theme::code_font(11.0),
        theme::LINE_GUTTER_TEXT,
    );
    p.text(
        egui::pos2(rect.left() + 36.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        sign,
        theme::code_font(11.5),
        fg,
    );
    let max_chars = ((row_w - 58.0) / 7.2).max(16.0) as usize;
    let shown = truncate_chars(code, max_chars);
    p.with_clip_rect(rect.shrink2(egui::vec2(6.0, 0.0))).text(
        egui::pos2(rect.left() + 50.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        shown,
        theme::code_font(11.5),
        fg,
    );
}

fn render_terminal_tab(app: &AppState, ui: &mut Ui) {
    egui::Frame::new()
        .inner_margin(Margin::symmetric(14, 10))
        .show(ui, |ui| {
            for line in app.terminal_lines.lines() {
                let lower = line.to_ascii_lowercase();
                let col = if lower.contains("error")
                    || lower.contains("fail")
                    || lower.contains("denied")
                {
                    theme::REMOVED
                } else if lower.contains(" ok")
                    || lower.contains("passed")
                    || lower.contains("finished")
                    || lower.contains("allowed")
                {
                    theme::SUCCESS
                } else if lower.contains("running")
                    || lower.contains("waiting")
                    || lower.starts_with('$')
                {
                    theme::WARNING
                } else {
                    theme::TEXT_BODY
                };
                ui.label(RichText::new(line).font(theme::code_font(11.5)).color(col));
            }
        });
}

fn render_files_tab(app: &AppState, ui: &mut Ui) {
    let mut agg: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for h in &app.pending_hunks {
        let e = agg.entry(h.file_rel.clone()).or_insert((0, 0));
        e.0 += h.added_count();
        e.1 += h.removed_count();
    }
    if agg.is_empty() {
        ui.add_space(24.0);
        ui.vertical_centered(|ui| {
            ui.label(
                RichText::new("No changed files")
                    .font(theme::ui_font(12.0))
                    .color(theme::TEXT_MUTED),
            );
        });
        return;
    }
    egui::Frame::new()
        .inner_margin(Margin::symmetric(14, 10))
        .show(ui, |ui| {
            for (file, (add, rem)) in agg {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    draw_icon(ui, Icon::FileCode, 13.0, theme::file_icon_color(&file));
                    ui.label(
                        RichText::new(truncate_chars(&file, 34))
                            .font(theme::code_font(11.5))
                            .color(theme::TEXT_PRIMARY),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!("-{rem}"))
                                .font(theme::code_font(11.0))
                                .color(theme::REMOVED),
                        );
                        ui.label(
                            RichText::new(format!("+{add}"))
                                .font(theme::code_font(11.0))
                                .color(theme::SUCCESS),
                        );
                    });
                });
                ui.add_space(6.0);
            }
        });
}
