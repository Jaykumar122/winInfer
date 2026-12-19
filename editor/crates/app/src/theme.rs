//! Single source of truth for all WinInfer Agent IDE design tokens.
//! IMPORTANT: Use `Color32::from_rgba_unmultiplied` for translucent colors so RGB channels
//! are never larger than alpha (which previously turned glass panels solid white in egui).

use eframe::egui::{self, Color32, ColorImage, CornerRadius, FontId, Margin, Rect, Stroke, Vec2};
use std::sync::Mutex;
use syntax::TokenKind;
use workspace::GitFileStatus;

// ── Background & gradient palette ──────────────────────────────────────────
pub const BG_BASE: Color32 = Color32::from_rgb(0x4F, 0x34, 0xC2);
pub const BG_GLOW_MAGENTA: Color32 = Color32::from_rgb(0xC2, 0x3F, 0xB8);
pub const BG_GLOW_BLUE: Color32 = Color32::from_rgb(0x3E, 0x8B, 0xFF);
pub const BG_DEEP_INDIGO: Color32 = Color32::from_rgb(0x2A, 0x1A, 0x80);

/// Compile-time helper producing properly premultiplied RGBA so RGB channels never exceed alpha.
const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Color32 {
    let pr = ((r as u16 * a as u16) / 255) as u8;
    let pg = ((g as u16 * a as u16) / 255) as u8;
    let pb = ((b as u16 * a as u16) / 255) as u8;
    Color32::from_rgba_premultiplied(pr, pg, pb, a)
}

// ── Translucent glass & dark-glass surfaces ────────────────────────────────
pub const GLASS_FILL: Color32 = rgba(255, 255, 255, 31); // 12%
pub const GLASS_FILL_ACTIVE: Color32 = rgba(255, 255, 255, 56); // 22%
pub const GLASS_FILL_HOVER: Color32 = rgba(255, 255, 255, 26); // 10%
pub const GLASS_FILL_SELECTED: Color32 = rgba(255, 255, 255, 51); // 20%
pub const GLASS_FILL_STRONG: Color32 = rgba(255, 255, 255, 41); // 16%
pub const GLASS_BORDER: Color32 = rgba(255, 255, 255, 46); // 18%
pub const GLASS_BORDER_BRIGHT: Color32 = rgba(255, 255, 255, 56); // 22%
pub const WIN_CTRL_HOVER: Color32 = rgba(255, 255, 255, 46); // 18%
pub const WIN_CTRL_ACTIVE: Color32 = rgba(255, 255, 255, 66); // 26%

pub const DARK_PANEL_FILL: Color32 = rgba(0x12, 0x0A, 0x38, 140); // 55%
pub const DARK_CODE_BOX: Color32 = rgba(0x12, 0x0A, 0x38, 128); // 50%
pub const DARK_RESOURCE_BG: Color32 = rgba(0x12, 0x0A, 0x38, 115); // 45%
pub const DARK_PANEL_SOLID: Color32 = Color32::from_rgb(0x23, 0x16, 0x5C);
pub const DARK_TAB_INACTIVE: Color32 = rgba(0x12, 0x0A, 0x38, 80);
pub const DARK_BORDER: Color32 = rgba(255, 255, 255, 36); // 14%
pub const DIVIDER_SUBTLE: Color32 = rgba(255, 255, 255, 31); // 12%
pub const PROGRESS_TRACK: Color32 = rgba(255, 255, 255, 46); // 18%
pub const KEY_BADGE_BG: Color32 = rgba(255, 255, 255, 46); // 18%
pub const GLASS_CHIP_BG: Color32 = rgba(255, 255, 255, 36); // 14%
pub const TEXT_SUBTLE: Color32 = rgba(255, 255, 255, 140); // 55%
pub const TEXT_MUTED_62: Color32 = rgba(255, 255, 255, 158); // 62%
pub const MINIMAP_BG: Color32 = rgba(255, 255, 255, 15); // 6%
pub const MINIMAP_BAR: Color32 = rgba(255, 255, 255, 76); // 30%
pub const MINIMAP_VP_BORDER: Color32 = rgba(255, 255, 255, 102); // 40%
pub const SCROLL_THUMB: Color32 = rgba(255, 255, 255, 64); // 25%

// ── Text & accents ─────────────────────────────────────────────────────────
pub const TEXT_PRIMARY: Color32 = Color32::WHITE;
pub const TEXT_BODY: Color32 = rgba(255, 255, 255, 217); // 85%
pub const TEXT_TREE: Color32 = rgba(255, 255, 255, 199); // 78%
pub const TEXT_MUTED: Color32 = rgba(255, 255, 255, 179); // 70%
pub const TEXT_DIM: Color32 = rgba(255, 255, 255, 153); // 60%
pub const LINE_GUTTER_TEXT: Color32 = rgba(255, 255, 255, 82); // 32%
pub const ACCENT_PILL_BG: Color32 = Color32::WHITE;
pub const ACCENT_PILL_TEXT: Color32 = Color32::from_rgb(0x3A, 0x24, 0x90);

pub const SUCCESS: Color32 = Color32::from_rgb(0xA6, 0xF2, 0xCF);
pub const SUCCESS_DARK_TEXT: Color32 = Color32::from_rgb(0x0E, 0x4A, 0x32);
pub const SUCCESS_LINE_BG: Color32 = rgba(0xA6, 0xF2, 0xCF, 38); // 15%
pub const REMOVED: Color32 = Color32::from_rgb(0xFF, 0x9A, 0x82);
pub const REMOVED_STRIPE: Color32 = Color32::from_rgb(0xFF, 0x7A, 0x5C);
pub const REMOVED_LINE_BG: Color32 = rgba(0xFF, 0x7A, 0x5C, 51); // 20%
pub const CLOSE_HOVER: Color32 = Color32::from_rgb(0xE5, 0x48, 0x4D);
pub const WARNING: Color32 = Color32::from_rgb(0xFF, 0xD9, 0xA0);
pub const PERM_BG: Color32 = rgba(0xFF, 0xD9, 0xA0, 41); // 16%
pub const PERM_BORDER: Color32 = rgba(0xFF, 0xD9, 0xA0, 128); // 50%
pub const SELECTION_BG: Color32 = rgba(0xA6, 0xF2, 0xCF, 58);

// ── Syntax palette ─────────────────────────────────────────────────────────
pub const SYN_KEYWORD: Color32 = Color32::from_rgb(0xFF, 0xB6, 0xE8);
pub const SYN_FUNCTION: Color32 = Color32::from_rgb(0xB4, 0xD6, 0xFF);
pub const SYN_TYPE: Color32 = Color32::from_rgb(0xFF, 0xD9, 0xA0);
pub const SYN_STRING: Color32 = Color32::from_rgb(0xA6, 0xF2, 0xCF);
pub const SYN_COMMENT: Color32 = rgba(255, 255, 255, 107); // 42%
pub const SYN_NUMBER: Color32 = Color32::from_rgb(0xC9, 0xBE, 0xFF);

// ── Radii & spacing (8px grid) ─────────────────────────────────────────────
pub const RADIUS_PANEL: u8 = 12;
pub const RADIUS_PILL: u8 = 10;
pub const RADIUS_CHIP: u8 = 8;
pub const GAP: f32 = 8.0;
pub const TITLE_BAR_H: f32 = 34.0;
pub const STATUS_BAR_H: f32 = 20.0;
pub const LEFT_PANEL_W: f32 = 208.0;
pub const RIGHT_PANEL_W: f32 = 290.0;
pub const AUTO_COLLAPSE_W: f32 = 620.0;

pub fn ui_font(size: f32) -> FontId {
    FontId::proportional(size)
}

pub fn code_font(size: f32) -> FontId {
    FontId::monospace(size)
}

pub fn glass_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(GLASS_FILL)
        .stroke(Stroke::new(1.0_f32, GLASS_BORDER))
        .corner_radius(CornerRadius::same(RADIUS_PANEL))
        .inner_margin(Margin::same(8))
}

pub fn dark_card_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(DARK_PANEL_FILL)
        .stroke(Stroke::new(1.0_f32, DARK_BORDER))
        .corner_radius(CornerRadius::same(RADIUS_PANEL))
        .inner_margin(Margin::same(0))
}

pub fn pill_frame(fill: Color32) -> egui::Frame {
    egui::Frame::new()
        .fill(fill)
        .stroke(Stroke::new(0.5_f32, GLASS_BORDER))
        .corner_radius(CornerRadius::same(RADIUS_PILL))
        .inner_margin(Margin::symmetric(8, 4))
}

pub fn token_color(kind: TokenKind) -> Color32 {
    match kind {
        TokenKind::Keyword => SYN_KEYWORD,
        TokenKind::Type => SYN_TYPE,
        TokenKind::String => SYN_STRING,
        TokenKind::Number => SYN_NUMBER,
        TokenKind::Comment => SYN_COMMENT,
        TokenKind::Heading => SYN_FUNCTION,
        TokenKind::Plain | TokenKind::Punctuation => TEXT_BODY,
    }
}

pub fn git_color(status: Option<GitFileStatus>) -> Color32 {
    match status {
        Some(GitFileStatus::Modified) => WARNING,
        Some(GitFileStatus::Added | GitFileStatus::Untracked) => SUCCESS,
        Some(GitFileStatus::Deleted) => REMOVED,
        Some(GitFileStatus::Renamed) => SYN_FUNCTION,
        None => TEXT_TREE,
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
    visuals.extreme_bg_color = DARK_CODE_BOX;
    visuals.faint_bg_color = GLASS_FILL;
    visuals.override_text_color = Some(TEXT_PRIMARY);
    visuals.window_corner_radius = CornerRadius::same(RADIUS_PANEL);
    visuals.window_stroke = Stroke::new(1.0_f32, GLASS_BORDER);

    let r = CornerRadius::same(RADIUS_CHIP);
    visuals.widgets.noninteractive.corner_radius = r;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(0.5_f32, GLASS_BORDER);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);

    visuals.widgets.inactive.corner_radius = r;
    visuals.widgets.inactive.weak_bg_fill = GLASS_FILL;
    visuals.widgets.inactive.bg_fill = SCROLL_THUMB;
    visuals.widgets.inactive.bg_stroke = Stroke::new(0.5_f32, GLASS_BORDER);

    visuals.widgets.hovered.corner_radius = r;
    visuals.widgets.hovered.weak_bg_fill = GLASS_FILL_HOVER;
    visuals.widgets.hovered.bg_fill = GLASS_FILL_STRONG;
    visuals.widgets.hovered.bg_stroke = Stroke::new(0.5_f32, GLASS_BORDER_BRIGHT);

    visuals.widgets.active.corner_radius = r;
    visuals.widgets.active.weak_bg_fill = GLASS_FILL_ACTIVE;
    visuals.widgets.active.bg_fill = ACCENT_PILL_BG;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, TEXT_MUTED);

    visuals.selection.bg_fill = SELECTION_BG;
    visuals.selection.stroke = Stroke::new(1.0_f32, SUCCESS);
    ctx.set_visuals(visuals);

    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = Vec2::new(6.0, 5.0);
    style.spacing.button_padding = Vec2::new(8.0, 4.0);
    style.spacing.window_margin = Margin::same(10);
    // Thin overlay scrollbar: 6px wide, white 25% thumb, no track
    style.spacing.scroll = egui::style::ScrollStyle {
        floating: true,
        bar_width: 6.0,
        handle_min_length: 24.0,
        bar_inner_margin: 2.0,
        bar_outer_margin: 2.0,
        foreground_color: false,
        ..Default::default()
    };
    ctx.set_style(style);
}

static BACKDROP_TEX: Mutex<Option<egui::TextureHandle>> = Mutex::new(None);

fn build_backdrop_image(w: usize, h: usize) -> ColorImage {
    let mut pixels = vec![Color32::BLACK; w * h];
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    for y in 0..h {
        let ny = y as f32 / (h - 1) as f32;
        for x in 0..w {
            let nx = x as f32 / (w - 1) as f32;
            // Base vertical blend: #4F34C2 -> #2A1A80
            let mut r = lerp(BG_BASE.r() as f32, BG_DEEP_INDIGO.r() as f32, ny * 0.85);
            let mut g = lerp(BG_BASE.g() as f32, BG_DEEP_INDIGO.g() as f32, ny * 0.85);
            let mut b = lerp(BG_BASE.b() as f32, BG_DEEP_INDIGO.b() as f32, ny * 0.85);

            // Smooth Gaussian glow: magenta #C23FB8 left-middle
            let d1 = ((nx - 0.10) * (nx - 0.10) / 0.22 + (ny - 0.45) * (ny - 0.45) / 0.30).min(8.0);
            let w1 = (-d1).exp() * 0.52;
            r = lerp(r, BG_GLOW_MAGENTA.r() as f32, w1);
            g = lerp(g, BG_GLOW_MAGENTA.g() as f32, w1);
            b = lerp(b, BG_GLOW_MAGENTA.b() as f32, w1);

            // Smooth Gaussian glow: blue #3E8BFF top-right
            let d2 = ((nx - 0.88) * (nx - 0.88) / 0.26 + (ny - 0.12) * (ny - 0.12) / 0.26).min(8.0);
            let w2 = (-d2).exp() * 0.58;
            r = lerp(r, BG_GLOW_BLUE.r() as f32, w2);
            g = lerp(g, BG_GLOW_BLUE.g() as f32, w2);
            b = lerp(b, BG_GLOW_BLUE.b() as f32, w2);

            // Tiny deterministic dither to prevent 8-bit gradient banding
            let hash = ((x.wrapping_mul(374761393) ^ y.wrapping_mul(668265263)) & 0xff) as f32
                / 255.0
                - 0.5;
            pixels[y * w + x] = Color32::from_rgb(
                (r + hash * 1.2).clamp(0.0, 255.0) as u8,
                (g + hash * 1.2).clamp(0.0, 255.0) as u8,
                (b + hash * 1.2).clamp(0.0, 255.0) as u8,
            );
        }
    }
    ColorImage {
        size: [w, h],
        pixels,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThemePreset {
    PurpleGlass,
    DarkPlus,
    CleanLight,
}

impl ThemePreset {
    pub fn label(self) -> &'static str {
        match self {
            Self::PurpleGlass => "Purple Glass",
            Self::DarkPlus => "VS Code Dark+",
            Self::CleanLight => "Clean Light",
        }
    }
}

/// Paints the cached smooth radial-gradient backdrop filling the entire window (zero banding, zero edge sliver).
pub fn paint_backdrop_preset(
    ctx: &egui::Context,
    painter: &egui::Painter,
    rect: Rect,
    preset: ThemePreset,
) {
    match preset {
        ThemePreset::PurpleGlass => paint_backdrop(ctx, painter, rect),
        ThemePreset::DarkPlus => {
            painter.rect_filled(rect, 0.0, Color32::from_rgb(0x1E, 0x1E, 0x1E));
        }
        ThemePreset::CleanLight => {
            painter.rect_filled(rect, 0.0, Color32::from_rgb(0x4F, 0x46, 0xE5));
        }
    }
}

/// Paints the cached smooth radial-gradient backdrop filling the entire window (zero banding, zero edge sliver).
pub fn paint_backdrop(ctx: &egui::Context, painter: &egui::Painter, rect: Rect) {
    painter.rect_filled(rect, 0.0, BG_BASE);
    let mut guard = BACKDROP_TEX.lock().unwrap();
    if guard.is_none() {
        let img = build_backdrop_image(256, 160);
        *guard = Some(ctx.load_texture("wininfer_backdrop", img, egui::TextureOptions::LINEAR));
    }
    if let Some(ref tex) = *guard {
        painter.image(
            tex.id(),
            rect,
            Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
            Color32::WHITE,
        );
    }
}

/// WCAG 2.1 relative luminance and contrast ratio helpers (used by unit test).
#[cfg(test)]
fn rel_lum(c: Color32) -> f64 {
    let ch = |v: u8| {
        let s = v as f64 / 255.0;
        if s <= 0.03928 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    0.2126 * ch(c.r()) + 0.7152 * ch(c.g()) + 0.0722 * ch(c.b())
}

#[cfg(test)]
fn contrast_ratio(a: Color32, b: Color32) -> f64 {
    let la = rel_lum(a);
    let lb = rel_lum(b);
    (la.max(lb) + 0.05) / (la.min(lb) + 0.05)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_token_pairs_meet_wcag_aa() {
        assert!(contrast_ratio(TEXT_PRIMARY, DARK_PANEL_SOLID) >= 4.5);
        assert!(contrast_ratio(ACCENT_PILL_TEXT, ACCENT_PILL_BG) >= 4.5);
        assert!(contrast_ratio(SUCCESS_DARK_TEXT, SUCCESS) >= 4.5);
        assert!(contrast_ratio(SUCCESS, DARK_PANEL_SOLID) >= 4.5);
        assert!(contrast_ratio(WARNING, DARK_PANEL_SOLID) >= 4.5);
        assert!(contrast_ratio(REMOVED, DARK_PANEL_SOLID) >= 4.5);
        assert!(contrast_ratio(TEXT_PRIMARY, BG_BASE) >= 4.5);
    }
}
