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

    // ── Row 1: Hero Banner (~120px, unobstructed alpine twilight artwork) ──
    render_hero_banner(app, ui);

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

/// Draws a smooth vertical-gradient filled area sparkline matching Image 2 / Image 3.
fn paint_gradient_sparkline(
    p: &egui::Painter,
    rect: Rect,
    samples: &VecDeque<f32>,
    color: Color32,
) {
    let n = samples.len();
    let pts: Vec<egui::Pos2> = if n >= 2 {
        samples
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let x = rect.left() + (i as f32 / (n - 1) as f32) * rect.width();
                // Keep subtle visual lift even near 0% so the glowing line & fill stay crisp.
                let y = rect.bottom() - 2.0 - v.clamp(0.0, 1.0) * (rect.height() - 4.0);
                egui::pos2(x, y)
            })
            .collect()
    } else {
        vec![
            egui::pos2(rect.left(), rect.bottom() - 3.0),
            egui::pos2(rect.right(), rect.bottom() - 3.0),
        ]
    };

    let top_col = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 100);
    let bot_col = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 0);
    let mut mesh = egui::Mesh::default();
    for w in pts.windows(2) {
        let base = mesh.vertices.len() as u32;
        mesh.colored_vertex(w[0], top_col);
        mesh.colored_vertex(w[1], top_col);
        mesh.colored_vertex(egui::pos2(w[1].x, rect.bottom()), bot_col);
        mesh.colored_vertex(egui::pos2(w[0].x, rect.bottom()), bot_col);
        mesh.add_triangle(base, base + 1, base + 2);
        mesh.add_triangle(base, base + 2, base + 3);
    }
    p.add(egui::Shape::mesh(mesh));
    p.add(egui::Shape::line(pts, Stroke::new(1.5_f32, color)));
}

/// Renders Figma Make's 4-column `.stats` area-sparkline card (Image 2, Right Agent Panel).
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
        ("Disk", &ssd_str, &snap.ssd_hist, theme::SPARK_DISK),
    ];

    egui::Frame::new()
        .fill(theme::DARK_CODE_BOX)
        .stroke(Stroke::new(1.0_f32, theme::GLASS_BORDER))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(4, 10))
        .show(ui, |ui| {
            let w = ui.available_width();
            let (rect, _) = ui.allocate_exact_size(egui::vec2(w, 46.0), Sense::hover());
            let col_w = w / 4.0;
            let p = ui.painter();
            for (ci, (lbl, val, samples, col)) in cols.iter().enumerate() {
                let cr = Rect::from_min_size(
                    egui::pos2(rect.left() + ci as f32 * col_w, rect.top()),
                    egui::vec2(col_w, rect.height()),
                );
                if ci > 0 {
                    p.line_segment(
                        [egui::pos2(cr.left(), cr.top() + 2.0), egui::pos2(cr.left(), cr.bottom() - 2.0)],
                        Stroke::new(1.0_f32, theme::DIVIDER_SUBTLE),
                    );
                }
                let pad = if col_w < 72.0 { 5.0 } else { 7.0 };
                let fs = if col_w < 72.0 { 9.5 } else { 10.5 };
                p.text(
                    egui::pos2(cr.left() + pad, cr.top() + 1.0),
                    egui::Align2::LEFT_TOP,
                    lbl,
                    theme::ui_font(fs),
                    theme::TEXT_MUTED,
                );
                p.text(
                    egui::pos2(cr.right() - pad, cr.top() + 1.0),
                    egui::Align2::RIGHT_TOP,
                    val,
                    theme::code_font(fs),
                    theme::TEXT_PRIMARY,
                );
                let sr = Rect::from_min_max(
                    egui::pos2(cr.left() + pad, cr.top() + 19.0),
                    egui::pos2(cr.right() - pad, cr.bottom() - 1.0),
                );
                paint_gradient_sparkline(p, sr, samples, *col);
            }
        });
}

/// Renders Figma Make's compact inline `CPU 8% ~~~ | RAM 57% (18G) ~~~ | GPU 3% ~~~` metrics
/// inside the Agent Focus header bar (Image 3). Ordered left-to-right even inside a right-aligned bar.
pub(crate) fn render_focus_header_stats(app: &AppState, ui: &mut Ui) {
    let snap = app.sys_stats.lock().unwrap();
    let ram_label = if snap.ram_total_gb > 0.0 {
        format!("{:.0}% ({:.1}G)", snap.ram_pct, snap.ram_used_gb)
    } else {
        format!("{:.0}%", snap.ram_pct)
    };
    let gpu_label = if snap.gpu_pct > 0.0 && snap.gpu_pct < 1.0 {
        format!("{:.1}%", snap.gpu_pct)
    } else {
        format!("{:.0}%", snap.gpu_pct)
    };
    struct HeaderStat<'a> {
        label: &'static str,
        value: String,
        width: f32,
        hist: &'a VecDeque<f32>,
        color: Color32,
        tip: String,
    }
    let items = [
        HeaderStat {
            label: "CPU",
            value: format!("{:.0}%", snap.cpu_pct),
            width: 118.0,
            hist: &snap.cpu_hist,
            color: theme::SPARK_CPU,
            tip: format!("CPU utilization: {:.1}%", snap.cpu_pct),
        },
        HeaderStat {
            label: "RAM",
            value: ram_label,
            width: 174.0,
            hist: &snap.ram_hist,
            color: theme::SPARK_RAM,
            tip: format!(
                "RAM used: {:.1} / {:.1} GB ({:.0}%)",
                snap.ram_used_gb, snap.ram_total_gb, snap.ram_pct
            ),
        },
        HeaderStat {
            label: "GPU",
            value: gpu_label,
            width: 122.0,
            hist: &snap.gpu_hist,
            color: theme::SPARK_GPU,
            tip: format!("GPU 3D utilization (all engines summed): {:.1}%", snap.gpu_pct),
        },
    ];
    let total_w: f32 = items.iter().map(|i| i.width).sum::<f32>() + 14.0 * 2.0;
    let (rect, _) = ui.allocate_exact_size(egui::vec2(total_w, 24.0), Sense::hover());
    let mut row_ui = ui.new_child(
        egui::UiBuilder::new()
            .max_rect(rect)
            .layout(Layout::left_to_right(Align::Center)),
    );
    row_ui.spacing_mut().item_spacing.x = 0.0;
    for (idx, st) in items.iter().enumerate() {
        if idx > 0 {
            let (dr, _) = row_ui.allocate_exact_size(egui::vec2(14.0, 20.0), Sense::hover());
            row_ui.painter().line_segment(
                [egui::pos2(dr.center().x, dr.top()), egui::pos2(dr.center().x, dr.bottom())],
                Stroke::new(1.0_f32, theme::DIVIDER_SUBTLE),
            );
        }
        let (sr, s_resp) = row_ui.allocate_exact_size(egui::vec2(st.width, 24.0), Sense::hover());
        let p = row_ui.painter();
        p.text(
            egui::pos2(sr.left(), sr.center().y),
            egui::Align2::LEFT_CENTER,
            st.label,
            theme::ui_font(10.5),
            theme::TEXT_MUTED,
        );
        let val_galley = p.layout_no_wrap(st.value.clone(), theme::code_font(10.5), theme::TEXT_PRIMARY);
        let val_x = sr.left() + 28.0;
        let val_w = val_galley.size().x;
        p.galley(
            egui::pos2(val_x, sr.center().y - val_galley.size().y * 0.5),
            val_galley,
            theme::TEXT_PRIMARY,
        );
        let graph_x = (val_x + val_w + 8.0).min(sr.right() - 28.0);
        let graph_r = Rect::from_min_max(
            egui::pos2(graph_x, sr.top() + 2.0),
            egui::pos2(sr.right(), sr.bottom() - 2.0),
        );
        paint_gradient_sparkline(p, graph_r, st.hist, st.color);
        s_resp.on_hover_text(&st.tip);
    }
}

/// Renders Figma Make's unobstructed `.focus-banner` hero header card (Image 3).
fn render_hero_banner(app: &AppState, ui: &mut Ui) {
    let done_steps = app
        .plan_steps
        .iter()
        .filter(|s| s.state == StepState::Done)
        .count();
    let total_steps = app.plan_steps.len().max(1);

    let (status_text, status_dot, badge_bg, badge_border) = if app.agent_fresh && app.chat_history.is_empty() {
        (
            "Ready",
            theme::SUCCESS,
            theme::FOCUS_BADGE_DONE_BG,
            theme::FOCUS_BADGE_DONE_BORDER,
        )
    } else {
        match app.agent_status {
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
        }
    };

    let fr = egui::Frame::new()
        .fill(app.theme_preset.panel_color())
        .stroke(Stroke::new(1.0_f32, theme::GLASS_BORDER_BRIGHT))
        .corner_radius(CornerRadius::same(theme::RADIUS_FOCUS_CARD))
        .inner_margin(Margin::symmetric(24, 18))
        .show(ui, |ui| {
            let full_w = ui.available_width();
            let card_h = 108.0_f32;
            let (row_rect, _) = ui.allocate_exact_size(egui::vec2(full_w, card_h), Sense::hover());

            // Unobstructed twilight alpine mountain hero banner artwork clipped to rounded card
            let card_bg = row_rect.expand2(egui::vec2(24.0, 18.0));
            theme::paint_alpine_hero(
                ui.ctx(),
                &ui.painter().with_clip_rect(card_bg),
                card_bg,
                app.theme_preset,
            );

            // Text zone on left third only (leaving the moon, peaks, and pines completely clear).
            let left_w = (full_w * 0.44).clamp(300.0, 560.0);

            let left_rect = Rect::from_min_size(row_rect.min, egui::vec2(left_w, card_h));
            let mut left_ui = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(left_rect)
                    .layout(Layout::top_down(Align::Min)),
            );
            left_ui.spacing_mut().item_spacing.y = 9.0;
            left_ui.add_space(14.0);

            // Line 1: Sparkles + "Agent Focus" + Status pill badge
            left_ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 10.0;
                draw_icon(ui, Icon::Sparkles, 22.0, app.theme_preset.purple_color());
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
            let task_line = if app.agent_task.is_empty() {
                let name = app
                    .root
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_else(|| app.root.display().to_string());
                format!("Ready to help with {name}")
            } else {
                truncate_chars(&app.agent_task, 110)
            };
            left_ui.label(
                RichText::new(task_line)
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
                        app.theme_preset.purple_color()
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
                let live_tok = if let (Some(t0), cnt) = (app.stream_first_tok_at, app.stream_tok_count) {
                    let dt = t0.elapsed().as_secs_f64();
                    if dt > 0.05 && cnt > 0 { cnt as f64 / dt } else { 0.0 }
                } else {
                    0.0
                };
                if app.active_stream_rx.is_some() && app.stream_tok_count > 0 {
                    ui.label(
                        RichText::new(format!("· {live_tok:.1} tok/s ({} tok)", app.stream_tok_count))
                            .font(theme::code_font(11.0))
                            .color(theme::WARNING),
                    );
                } else if app.active_stream_rx.is_some() {
                    let wait_s = app.stream_started_at.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
                    ui.label(
                        RichText::new(format!("· prefill {wait_s:.1}s"))
                            .font(theme::code_font(11.0))
                            .color(theme::WARNING),
                    );
                } else if app.last_tok_s > 0.0 {
                    ui.label(
                        RichText::new(format!("· {:.1} tok/s", app.last_tok_s))
                            .font(theme::code_font(11.0))
                            .color(theme::SUCCESS),
                    );
                }
            });
        });
    let _ = fr;
}

/// Renders Figma Make's left `.agent` card (`Agent activity` heading, vertical timeline line,
/// Command approval card, colored slash pills, gradient-bordered composer).
fn render_agent_activity_card(app: &mut AppState, ui: &mut Ui, _card_w: f32, total_h: f32) {
    let head_h = 46.0_f32;
    let chips_h = 28.0_f32;
    let composer_h = 92.0_f32;
    let scroll_h = (total_h - head_h - chips_h - composer_h - 32.0).max(100.0);

    egui::Frame::new()
        .fill(app.theme_preset.panel_color())
        .stroke(Stroke::new(1.0_f32, app.theme_preset.border_color()))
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
                app.theme_preset.purple_color(),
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
                            if app.agent_fresh && app.plan_steps.is_empty() && app.chat_history.is_empty() {
                                ui.add_space(48.0);
                                ui.vertical_centered(|ui| {
                                    draw_icon(ui, Icon::Sparkles, 28.0, app.theme_preset.purple_color());
                                    ui.add_space(8.0);
                                    ui.label(
                                        RichText::new("What would you like to build?")
                                            .font(theme::ui_font(15.0))
                                            .strong()
                                            .color(theme::TEXT_PRIMARY),
                                    );
                                    ui.add_space(4.0);
                                    ui.label(
                                        RichText::new("Ask about this folder, code, or pick a slash command below.")
                                            .font(theme::ui_font(12.0))
                                            .color(theme::TEXT_MUTED),
                                    );
                                    ui.add_space(14.0);
                                    let st = app.hub.status.state.as_str();
                                    let is_loading = matches!(st, "starting" | "loading") || app.hub.busy;
                                    let is_ready = app.hub.status.reachable && matches!(st, "ready" | "generating");
                                    if is_ready {
                                        ui.label(
                                            RichText::new("LLM Ready")
                                                .font(theme::ui_font(11.5))
                                                .color(theme::SUCCESS),
                                        );
                                    } else if is_loading {
                                        ui.label(
                                            RichText::new("Loading LLM...")
                                                .font(theme::ui_font(11.5))
                                                .color(theme::WARNING),
                                        );
                                    } else if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new("Load LLM")
                                                    .font(theme::ui_font(12.5))
                                                    .strong()
                                                    .color(theme::ACCENT_PILL_TEXT),
                                            )
                                            .fill(app.theme_preset.accent_color())
                                            .corner_radius(CornerRadius::same(7))
                                            .min_size(egui::vec2(132.0, 32.0)),
                                        )
                                        .clicked()
                                    {
                                        app.hub.quick_load_first(&mut app.selected_model);
                                    }
                                });
                            }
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
                                            .stroke(Stroke::new(0.8_f32, app.theme_preset.border_color()))
                                            .corner_radius(CornerRadius::same(6))
                                            .inner_margin(Margin::symmetric(12, 8))
                                            .show(ui, |ui| {
                                                ui.set_width(ui.available_width());
                                                ui.horizontal(|ui| {
                                                    ui.spacing_mut().item_spacing.x = 6.0;
                                                    draw_icon(
                                                        ui,
                                                        Icon::ChevronRight,
                                                        12.0,
                                                        app.theme_preset.purple_color(),
                                                    );
                                                    ui.label(
                                                        RichText::new(&perm.command)
                                                            .font(theme::code_font(12.5))
                                                            .color(theme::TEXT_PRIMARY),
                                                    );
                                                    ui.with_layout(
                                                        Layout::right_to_left(Align::Center),
                                                        |ui| {
                                                            let is_copied = app
                                                                .copied_cmd_until
                                                                .map(|t| {
                                                                    std::time::Instant::now() < t
                                                                })
                                                                .unwrap_or(false);
                                                            if icon_button(
                                                                ui,
                                                                if is_copied {
                                                                    Icon::Check
                                                                } else {
                                                                    Icon::Copy
                                                                },
                                                                20.0,
                                                                12.0,
                                                                Color32::TRANSPARENT,
                                                                theme::GLASS_FILL_HOVER,
                                                                Stroke::NONE,
                                                                if is_copied {
                                                                    theme::SUCCESS
                                                                } else {
                                                                    theme::TEXT_MUTED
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
                                                                ui.ctx().copy_text(
                                                                    perm.command.clone(),
                                                                );
                                                                app.copied_cmd_until = Some(
                                                                    std::time::Instant::now()
                                                                        + std::time::Duration::from_millis(1500),
                                                                );
                                                                ui.ctx().request_repaint_after(
                                                                    std::time::Duration::from_millis(1550),
                                                                );
                                                            }
                                                        },
                                                    );
                                                });
                                            });
                                        ui.add_space(10.0);
                                        ui.horizontal(|ui| {
                                            ui.spacing_mut().item_spacing.x = 8.0;
                                            let (allow_r, allow_resp) = ui.allocate_exact_size(
                                                egui::vec2(82.0, 28.0),
                                                Sense::click(),
                                            );
                                            theme::paint_glow_pill(
                                                ui.painter(),
                                                allow_r,
                                                6,
                                                app.theme_preset,
                                                allow_resp.hovered(),
                                            );
                                            ui.painter().text(
                                                allow_r.center(),
                                                egui::Align2::CENTER_CENTER,
                                                "Allow once",
                                                theme::ui_font(12.0),
                                                theme::ACCENT_PILL_TEXT,
                                            );
                                            if allow_resp.hovered() {
                                                ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                                            }
                                            if allow_resp.clicked() {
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
                                                    .stroke(Stroke::new(0.8_f32, app.theme_preset.border_color()))
                                                    .corner_radius(CornerRadius::same(6))
                                                    .min_size(egui::vec2(64.0, 28.0)),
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
                                                        .fill(theme::GLASS_FILL_STRONG)
                                                        .stroke(Stroke::new(0.8_f32, theme::FOCUS_DIFF_MINUS_BAR))
                                                        .corner_radius(CornerRadius::same(6))
                                                        .min_size(egui::vec2(58.0, 28.0)),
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

                            if let Some((done, total, tok_s, eta_s)) = app.prefill_progress {
                                ui.add_space(6.0);
                                let frac = (done as f32 / total.max(1) as f32).clamp(0.0, 1.0);
                                ui.add(egui::ProgressBar::new(frac).fill(theme::SUCCESS));
                                ui.label(
                                    RichText::new(format!(
                                        "Prefill {done}/{total} · {tok_s:.1} tok/s · ETA {eta_s:.0} s"
                                    ))
                                    .font(theme::code_font(10.5))
                                    .color(theme::TEXT_MUTED),
                                );
                            }

                            let chat_len = app.chat_history.len();
                            let is_streaming_now = app.active_stream_rx.is_some();
                            let live_tok_s = if let (Some(t0), cnt) =
                                (app.stream_first_tok_at, app.stream_tok_count)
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
                            for (ci, entry) in app.chat_history.iter().enumerate() {
                                ui.add_space(8.0);
                                let is_user = entry.role == "user";
                                let is_last_assistant =
                                    !is_user && ci + 1 == chat_len && is_streaming_now;
                                let fill = if is_user {
                                    theme::GLASS_FILL_SELECTED
                                } else {
                                    theme::DARK_CODE_BOX
                                };
                                theme::pill_frame(fill).show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            RichText::new(if is_user { "You" } else { "WinInfer" })
                                                .font(theme::ui_font(10.0))
                                                .strong()
                                                .color(if is_user {
                                                    app.theme_preset.purple_color()
                                                } else {
                                                    theme::SUCCESS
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
                                                            .font(theme::code_font(10.0))
                                                            .strong()
                                                            .color(theme::SUCCESS),
                                                        );
                                                    } else if is_last_assistant
                                                        && app.stream_tok_count > 0
                                                    {
                                                        ui.label(
                                                            RichText::new(format!(
                                                                "{live_tok_s:.1} tok/s · {} tok",
                                                                app.stream_tok_count
                                                            ))
                                                            .font(theme::code_font(10.0))
                                                            .color(theme::WARNING),
                                                        );
                                                    } else if is_last_assistant {
                                                        let wait_s = app
                                                            .stream_started_at
                                                            .map(|t| t.elapsed().as_secs_f64())
                                                            .unwrap_or(0.0);
                                                        ui.label(
                                                            RichText::new(format!(
                                                                "prefill {wait_s:.1}s"
                                                            ))
                                                            .font(theme::code_font(10.0))
                                                            .color(theme::WARNING),
                                                        );
                                                    }
                                                },
                                            );
                                        }
                                    });
                                    ui.label(
                                        RichText::new(&entry.content)
                                            .font(theme::ui_font(12.5))
                                            .color(theme::TEXT_PRIMARY),
                                    );
                                    if let Some(ref st) = entry.stats {
                                        ui.add_space(4.0);
                                        ui.label(
                                            RichText::new(format!(
                                                "{:.1} tok/s · TTFT {:.0} ms · {} tok · reused {}",
                                                st.decode_tok_s,
                                                st.ttft_ms,
                                                st.completion_tokens,
                                                st.reused_tokens
                                            ))
                                            .font(theme::code_font(9.5))
                                            .color(theme::TEXT_MUTED),
                                        );
                                    }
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
                        // Composer (`.focused .composer` with crisp theme-matched gradient accent border)
                        egui::Frame::new()
                            .fill(theme::DARK_CODE_BOX)
                            .stroke(Stroke::new(1.2_f32, app.theme_preset.purple_color()))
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
                                                                            app.theme_preset.purple_color()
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
                                            let (send_r, send_resp) = ui.allocate_exact_size(
                                                egui::vec2(32.0, 30.0),
                                                Sense::click(),
                                            );
                                            theme::paint_glow_pill(
                                                ui.painter(),
                                                send_r,
                                                8,
                                                app.theme_preset,
                                                send_resp.hovered(),
                                            );
                                            paint_icon(
                                                ui.painter(),
                                                Rect::from_center_size(
                                                    send_r.center(),
                                                    egui::vec2(15.0, 15.0),
                                                ),
                                                Icon::ArrowUp,
                                                theme::ACCENT_PILL_TEXT,
                                            );
                                            if send_resp.hovered() {
                                                ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                                            }
                                            if send_resp.on_hover_text("Send").clicked()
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
                                ("/fix", app.theme_preset.purple_color()),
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
        .fill(app.theme_preset.panel_color())
        .stroke(Stroke::new(1.0_f32, app.theme_preset.border_color()))
        .corner_radius(CornerRadius::same(theme::RADIUS_FOCUS_CARD))
        .inner_margin(Margin::same(0))
        .show(ui, |ui| {
            ui.set_width(panel_w);
            ui.set_height(total_h);

            // Inspector tab bar (`focus.css` .inspect-tabs with vector icons)
            let (tb_rect, _) = ui.allocate_exact_size(egui::vec2(panel_w, tab_bar_h), Sense::hover());
            let files_label = format!("Files  {hunk_files}");
            let tabs = [
                (FocusRightTab::LiveDiff, Icon::FileCode, "Live diff"),
                (FocusRightTab::Terminal, Icon::ChevronRight, "Terminal"),
                (FocusRightTab::Files, Icon::Files, files_label.as_str()),
            ];
            let mut x = tb_rect.left() + 20.0;
            for (tab, icon, label) in tabs {
                let active = app.focus_right_tab == tab;
                let text_col = if active {
                    app.theme_preset.purple_color()
                } else {
                    theme::TEXT_MUTED
                };
                let galley = ui.painter().layout_no_wrap(
                    label.to_string(),
                    theme::ui_font(12.5),
                    text_col,
                );
                let tw = galley.size().x;
                let icon_w = 18.0;
                let item_w = icon_w + tw;
                let hit_rect = Rect::from_min_size(
                    egui::pos2(x - 6.0, tb_rect.top()),
                    egui::vec2(item_w + 12.0, tab_bar_h),
                );
                let resp = ui.interact(hit_rect, ui.id().with(("insp_tab", label)), Sense::click());
                if resp.hovered() {
                    ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                }
                if resp.clicked() {
                    app.focus_right_tab = tab;
                }
                paint_icon(
                    ui.painter(),
                    Rect::from_center_size(
                        egui::pos2(x + 6.5, tb_rect.center().y),
                        egui::vec2(13.0, 13.0),
                    ),
                    icon,
                    text_col,
                );
                let ty = tb_rect.center().y - galley.size().y * 0.5;
                ui.painter().galley(egui::pos2(x + icon_w, ty), galley, text_col);
                if active {
                    ui.painter().line_segment(
                        [
                            egui::pos2(x, tb_rect.bottom() - 1.5),
                            egui::pos2(x + item_w, tb_rect.bottom() - 1.5),
                        ],
                        Stroke::new(2.0_f32, app.theme_preset.purple_color()),
                    );
                }
                x += item_w + 24.0;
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
                        .fill(app.theme_preset.purple_color())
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
    let mut toggle_collapse: Option<String> = None;
    for hunk in &app.pending_hunks {
        let is_collapsed = app.collapsed_diffs.contains(&hunk.file_rel);
        // File diff header bar (`focus.css` .diff-top, height 38px) — click to fold/unfold
        let (hdr, hdr_resp) = ui.allocate_exact_size(egui::vec2(panel_w - 2.0, 38.0), Sense::click());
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
            if is_collapsed {
                Icon::ChevronRight
            } else {
                Icon::ChevronDown
            },
            12.0,
            theme::TEXT_MUTED,
        );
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
        let mut action_clicked = false;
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
                action_clicked = true;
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
                action_clicked = true;
            }
        });
        if hdr_resp.hovered() {
            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
        }
        if hdr_resp.clicked() && !action_clicked {
            toggle_collapse = Some(hunk.file_rel.clone());
        }

        if is_collapsed {
            ui.add_space(4.0);
            continue;
        }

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

    if let Some(rel) = toggle_collapse {
        if !app.collapsed_diffs.remove(&rel) {
            app.collapsed_diffs.insert(rel);
        }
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

fn render_files_tab(app: &mut AppState, ui: &mut Ui) {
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
    let mut reveal_file: Option<String> = None;
    let mut open_file: Option<String> = None;
    egui::Frame::new()
        .inner_margin(Margin::symmetric(14, 10))
        .show(ui, |ui| {
            for (file, (add, rem)) in agg {
                let row_resp = ui
                    .horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        draw_icon(ui, Icon::ChevronRight, 11.0, theme::TEXT_MUTED);
                        draw_icon(ui, Icon::FileCode, 13.0, theme::file_icon_color(&file));
                        let name_resp = ui.add(
                            egui::Label::new(
                                RichText::new(truncate_chars(&file, 30))
                                    .font(theme::code_font(11.5))
                                    .color(theme::TEXT_PRIMARY),
                            )
                            .sense(Sense::click()),
                        );
                        if name_resp.hovered() {
                            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                        }
                        if name_resp.clicked() {
                            reveal_file = Some(file.clone());
                        }
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = 6.0;
                            if icon_button(
                                ui,
                                Icon::Scan,
                                20.0,
                                11.0,
                                Color32::TRANSPARENT,
                                theme::GLASS_FILL_HOVER,
                                Stroke::NONE,
                                theme::TEXT_MUTED,
                                4.0,
                            )
                            .on_hover_text("Open in editor")
                            .clicked()
                            {
                                open_file = Some(file.clone());
                            }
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
                    })
                    .response;
                if row_resp.clicked() {
                    reveal_file = Some(file.clone());
                }
                ui.add_space(6.0);
            }
        });
    if let Some(rel) = reveal_file {
        app.collapsed_diffs.remove(&rel);
        app.focus_right_tab = FocusRightTab::LiveDiff;
    }
    if let Some(rel) = open_file {
        let p = app.root.join(&rel);
        app.open_file(p);
        app.agent_focus_mode = false;
    }
}
