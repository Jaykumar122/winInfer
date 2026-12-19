//! Single source of truth for all WinInfer Agent IDE design tokens.
//! No hardcoded Color32 values are permitted outside this module.

use eframe::egui::{self, Color32, CornerRadius, FontId, Margin, Rect, Stroke, Vec2};
use syntax::TokenKind;
use workspace::GitFileStatus;

// ── Background & gradient palette ──────────────────────────────────────────
pub const BG_BASE: Color32 = Color32::from_rgb(0x4F, 0x34, 0xC2);
pub const BG_GLOW_MAGENTA: Color32 = Color32::from_rgb(0xC2, 0x3F, 0xB8);
pub const BG_GLOW_BLUE: Color32 = Color32::from_rgb(0x3E, 0x8B, 0xFF);
pub const BG_DEEP_INDIGO: Color32 = Color32::from_rgb(0x2A, 0x1A, 0x80);

// ── Surface panels ─────────────────────────────────────────────────────────
pub const GLASS_FILL: Color32 = Color32::from_rgba_premultiplied(255, 255, 255, 31); // ~12%
pub const GLASS_FILL_STRONG: Color32 = Color32::from_rgba_premultiplied(255, 255, 255, 48);
pub const GLASS_FILL_HOVER: Color32 = Color32::from_rgba_premultiplied(255, 255, 255, 62);
pub const GLASS_BORDER: Color32 = Color32::from_rgba_premultiplied(255, 255, 255, 51); // ~20%
pub const DARK_PANEL_FILL: Color32 = Color32::from_rgba_premultiplied(0x0A, 0x05, 0x1F, 145); // #120A38 @ ~55%
pub const DARK_PANEL_SOLID: Color32 = Color32::from_rgb(0x1E, 0x13, 0x52);
pub const DARK_TAB_INACTIVE: Color32 = Color32::from_rgba_premultiplied(0x12, 0x0A, 0x38, 120);
pub const DARK_BORDER: Color32 = Color32::from_rgba_premultiplied(255, 255, 255, 36); // ~14%
pub const CURRENT_LINE_BG: Color32 = Color32::from_rgba_premultiplied(255, 255, 255, 20);
pub const LINE_GUTTER_TEXT: Color32 = Color32::from_rgba_premultiplied(255, 255, 255, 110);

// ── Text & accents ─────────────────────────────────────────────────────────
pub const TEXT_PRIMARY: Color32 = Color32::WHITE;
pub const TEXT_MUTED: Color32 = Color32::from_rgba_premultiplied(255, 255, 255, 158); // ~62%
pub const ACCENT_PILL_BG: Color32 = Color32::WHITE;
pub const ACCENT_PILL_TEXT: Color32 = Color32::from_rgb(0x3A, 0x24, 0x90);
pub const SUCCESS: Color32 = Color32::from_rgb(0xA6, 0xF2, 0xCF);
pub const SUCCESS_DARK_TEXT: Color32 = Color32::from_rgb(0x12, 0x35, 0x26);
pub const SUCCESS_LINE_BG: Color32 = Color32::from_rgba_premultiplied(0x40, 0x80, 0x66, 62);
pub const REMOVED: Color32 = Color32::from_rgb(0xFF, 0x9A, 0x82);
pub const REMOVED_LINE_BG: Color32 = Color32::from_rgba_premultiplied(0x33, 0x18, 0x12, 52); // #FF7A5C @ ~20%
pub const CLOSE_HOVER: Color32 = Color32::from_rgb(0xE8, 0x3A, 0x4A);
pub const WARNING: Color32 = Color32::from_rgb(0xFF, 0xD9, 0xA0);
pub const SELECTION_BG: Color32 = Color32::from_rgba_premultiplied(0xA6, 0xF2, 0xCF, 58);

// ── Syntax palette ─────────────────────────────────────────────────────────
pub const SYN_KEYWORD: Color32 = Color32::from_rgb(0xFF, 0xB6, 0xE8);
pub const SYN_FUNCTION: Color32 = Color32::from_rgb(0xB4, 0xD6, 0xFF);
pub const SYN_TYPE: Color32 = Color32::from_rgb(0xFF, 0xD9, 0xA0);
pub const SYN_STRING: Color32 = Color32::from_rgb(0xA6, 0xF2, 0xCF);
pub const SYN_COMMENT: Color32 = Color32::from_rgba_premultiplied(255, 255, 255, 107); // ~42%
pub const SYN_NUMBER: Color32 = Color32::from_rgb(0xC9, 0xBE, 0xFF);

// ── Radii & spacing (8px grid) ─────────────────────────────────────────────
pub const RADIUS_PANEL: u8 = 12;
pub const RADIUS_PILL: u8 = 8;
pub const RADIUS_WINDOW: u8 = 16;
pub const GAP: f32 = 8.0;
pub const TITLE_BAR_H: f32 = 34.0;
pub const STATUS_BAR_H: f32 = 20.0;
pub const LEFT_PANEL_W: f32 = 176.0;
pub const RIGHT_PANEL_W: f32 = 264.0;
pub const AUTO_COLLAPSE_W: f32 = 1100.0;

pub fn ui_font(size: f32) -> FontId {
    FontId::proportional(size)
}

pub fn code_font(size: f32) -> FontId {
    FontId::monospace(size)
}

pub fn glass_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(GLASS_FILL)
        .stroke(Stroke::new(0.5_f32, GLASS_BORDER))
        .corner_radius(CornerRadius::same(RADIUS_PANEL))
        .inner_margin(Margin::same(8))
}

pub fn dark_card_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(DARK_PANEL_FILL)
        .stroke(Stroke::new(0.5_f32, DARK_BORDER))
        .corner_radius(CornerRadius::same(RADIUS_PANEL))
        .inner_margin(Margin::same(0))
}

pub fn pill_frame(fill: Color32) -> egui::Frame {
    egui::Frame::new()
        .fill(fill)
        .stroke(Stroke::new(0.5_f32, GLASS_BORDER))
        .corner_radius(CornerRadius::same(RADIUS_PILL))
        .inner_margin(Margin::symmetric(8, 3))
}

pub fn token_color(kind: TokenKind) -> Color32 {
    match kind {
        TokenKind::Keyword => SYN_KEYWORD,
        TokenKind::Type => SYN_TYPE,
        TokenKind::String => SYN_STRING,
        TokenKind::Number => SYN_NUMBER,
        TokenKind::Comment => SYN_COMMENT,
        TokenKind::Heading => SYN_FUNCTION,
        TokenKind::Plain | TokenKind::Punctuation => TEXT_PRIMARY,
    }
}

pub fn git_color(status: Option<GitFileStatus>) -> Color32 {
    match status {
        Some(GitFileStatus::Modified) => WARNING,
        Some(GitFileStatus::Added | GitFileStatus::Untracked) => SUCCESS,
        Some(GitFileStatus::Deleted) => REMOVED,
        Some(GitFileStatus::Renamed) => SYN_FUNCTION,
        None => TEXT_PRIMARY,
    }
}

pub fn git_letter(status: Option<GitFileStatus>) -> &'static str {
    match status {
        Some(GitFileStatus::Modified) => "M",
        Some(GitFileStatus::Added) => "A",
        Some(GitFileStatus::Untracked) => "U",
        Some(GitFileStatus::Deleted) => "D",
        Some(GitFileStatus::Renamed) => "R",
        None => "",
    }
}

pub fn apply_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = Color32::TRANSPARENT;
    visuals.window_fill = DARK_PANEL_SOLID;
    visuals.extreme_bg_color = DARK_PANEL_SOLID;
    visuals.faint_bg_color = GLASS_FILL;
    visuals.override_text_color = Some(TEXT_PRIMARY);
    visuals.window_corner_radius = CornerRadius::same(RADIUS_PANEL);
    visuals.window_stroke = Stroke::new(0.5_f32, GLASS_BORDER);

    let r = CornerRadius::same(RADIUS_PILL);
    visuals.widgets.noninteractive.corner_radius = r;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(0.5_f32, GLASS_BORDER);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);

    visuals.widgets.inactive.corner_radius = r;
    visuals.widgets.inactive.weak_bg_fill = GLASS_FILL;
    visuals.widgets.inactive.bg_fill = GLASS_FILL;
    visuals.widgets.inactive.bg_stroke = Stroke::new(0.5_f32, GLASS_BORDER);

    visuals.widgets.hovered.corner_radius = r;
    visuals.widgets.hovered.weak_bg_fill = GLASS_FILL_HOVER;
    visuals.widgets.hovered.bg_fill = GLASS_FILL_HOVER;
    visuals.widgets.hovered.bg_stroke = Stroke::new(0.5_f32, TEXT_MUTED);

    visuals.widgets.active.corner_radius = r;
    visuals.widgets.active.weak_bg_fill = ACCENT_PILL_BG;
    visuals.widgets.active.bg_fill = ACCENT_PILL_BG;
    visuals.widgets.active.bg_stroke = Stroke::new(0.5_f32, ACCENT_PILL_BG);

    visuals.selection.bg_fill = SELECTION_BG;
    visuals.selection.stroke = Stroke::new(1.0_f32, SUCCESS);
    ctx.set_visuals(visuals);

    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = Vec2::new(6.0, 5.0);
    style.spacing.button_padding = Vec2::new(8.0, 4.0);
    style.spacing.window_margin = Margin::same(10);
    ctx.set_style(style);
}

/// Paints the layered purple-blue gradient backdrop with soft magenta/blue/indigo glows.
pub fn paint_backdrop(painter: &egui::Painter, rect: Rect) {
    painter.rect_filled(rect, CornerRadius::same(RADIUS_WINDOW), BG_BASE);

    // Subtle multi-stop vertical indigo base mesh
    let mut mesh = egui::Mesh::default();
    let tl = BG_BASE;
    let tr = BG_GLOW_BLUE.gamma_multiply(0.55);
    let bl = BG_DEEP_INDIGO;
    let br = Color32::from_rgb(0x36, 0x22, 0x9C);
    mesh.colored_vertex(rect.left_top(), tl);
    mesh.colored_vertex(rect.right_top(), tr);
    mesh.colored_vertex(rect.right_bottom(), br);
    mesh.colored_vertex(rect.left_bottom(), bl);
    mesh.add_triangle(0, 1, 2);
    mesh.add_triangle(0, 2, 3);
    painter.add(egui::Shape::mesh(mesh));

    // Soft radial glows (concentric translucent circles — fast and zero shader deps)
    let draw_glow = |center: egui::Pos2, max_r: f32, color: Color32| {
        for i in (1..=6).rev() {
            let frac = i as f32 / 6.0;
            let alpha = ((1.0 - frac * 0.78) * 34.0) as u8;
            let c = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), alpha);
            painter.circle_filled(center, max_r * frac, c);
        }
    };
    draw_glow(
        egui::pos2(rect.left() + rect.width() * 0.12, rect.center().y * 0.9),
        rect.height() * 0.65,
        BG_GLOW_MAGENTA,
    );
    draw_glow(
        egui::pos2(rect.right() - rect.width() * 0.12, rect.top() + 40.0),
        rect.height() * 0.58,
        BG_GLOW_BLUE,
    );
    draw_glow(
        egui::pos2(rect.center().x, rect.bottom()),
        rect.width() * 0.5,
        BG_DEEP_INDIGO,
    );
}
