//! Single source of truth for WinInfer Agent IDE design tokens.
//! Ported directly from the Figma Make "VS Code IDE" project (`src/index.css`, `src/focus.css`,
//! `src/Editor.tsx`): Twilight (default), Lagoon, and Rosewood atmospheric dark themes.

use eframe::egui::{self, Color32, ColorImage, CornerRadius, FontId, Margin, Rect, Stroke, Vec2};
use std::sync::Mutex;
use syntax::TokenKind;
use workspace::GitFileStatus;

/// Compile-time helper producing properly premultiplied RGBA so RGB channels never exceed alpha.
const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Color32 {
    let pr = ((r as u16 * a as u16) / 255) as u8;
    let pg = ((g as u16 * a as u16) / 255) as u8;
    let pb = ((b as u16 * a as u16) / 255) as u8;
    Color32::from_rgba_premultiplied(pr, pg, pb, a)
}

// ── Figma Make Twilight (Default) Palette ──────────────────────────────────
#[allow(dead_code)]
pub const BG_BASE: Color32 = Color32::from_rgb(0x10, 0x12, 0x21); // --base
pub const PURPLE: Color32 = Color32::from_rgb(0xB3, 0x9A, 0xFF); // --purple

// ── Panel & card surfaces (crisp dark Figma Make cards + subtle wash) ──────
pub const GLASS_FILL: Color32 = rgba(0x17, 0x19, 0x2B, 238); // --panel
pub const GLASS_FILL_ACTIVE: Color32 = rgba(0x81, 0x61, 0xF4, 52); // --wash active
pub const GLASS_FILL_HOVER: Color32 = rgba(0x81, 0x61, 0xF4, 28); // --wash hover
pub const GLASS_FILL_SELECTED: Color32 = rgba(0x81, 0x61, 0xF4, 42); // --wash selected
pub const GLASS_FILL_STRONG: Color32 = rgba(0x21, 0x24, 0x3D, 240);
pub const GLASS_BORDER: Color32 = Color32::from_rgb(0x2B, 0x30, 0x48); // --border
pub const GLASS_BORDER_BRIGHT: Color32 = Color32::from_rgb(0x3D, 0x41, 0x69); // --outline
pub const WIN_CTRL_HOVER: Color32 = rgba(0xFF, 0xFF, 0xFF, 22);
pub const WIN_CTRL_ACTIVE: Color32 = rgba(0x81, 0x61, 0xF4, 58);

pub const DARK_PANEL_FILL: Color32 = Color32::from_rgb(0x14, 0x16, 0x27);
pub const DARK_CODE_BOX: Color32 = Color32::from_rgb(0x10, 0x12, 0x21);
pub const DARK_RESOURCE_BG: Color32 = rgba(0x10, 0x12, 0x21, 215);
pub const DARK_PANEL_SOLID: Color32 = Color32::from_rgb(0x17, 0x19, 0x2B);
pub const DARK_TAB_INACTIVE: Color32 = Color32::from_rgb(0x12, 0x14, 0x24);
pub const DARK_BORDER: Color32 = Color32::from_rgb(0x2B, 0x30, 0x48);
pub const DIVIDER_SUBTLE: Color32 = Color32::from_rgb(0x2B, 0x30, 0x48);
pub const PROGRESS_TRACK: Color32 = rgba(0xFF, 0xFF, 0xFF, 32);
pub const KEY_BADGE_BG: Color32 = Color32::from_rgb(0x23, 0x26, 0x3E);
pub const MINIMAP_BG: Color32 = rgba(0x10, 0x12, 0x21, 180);
pub const MINIMAP_BAR: Color32 = rgba(0x95, 0xA3, 0xBE, 110);
pub const MINIMAP_VP_BORDER: Color32 = rgba(0xB3, 0x9A, 0xFF, 96);
pub const SCROLL_THUMB: Color32 = Color32::from_rgb(0x39, 0x3A, 0x46);

// ── Text & semantic accents ────────────────────────────────────────────────
pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(0xEE, 0xEE, 0xF6); // strong text
pub const TEXT_BODY: Color32 = Color32::from_rgb(0xDC, 0xE3, 0xFC); // editor content
pub const TEXT_TREE: Color32 = Color32::from_rgb(0xCE, 0xD0, 0xDC); // base text
pub const TEXT_MUTED: Color32 = Color32::from_rgb(0x9C, 0xA4, 0xC2); // --mute
pub const TEXT_DIM: Color32 = Color32::from_rgb(0x76, 0x82, 0xA4);
pub const LINE_GUTTER_TEXT: Color32 = Color32::from_rgb(0x76, 0x82, 0xA4);
pub const ACCENT_PILL_BG: Color32 = Color32::from_rgb(0x69, 0x48, 0xE5); // WCAG AA >5.2:1 with white
pub const ACCENT_PILL_TEXT: Color32 = Color32::from_rgb(0xFF, 0xFF, 0xFF);

pub const SUCCESS: Color32 = Color32::from_rgb(0x67, 0xDE, 0xB2); // --green
pub const SUCCESS_DARK_TEXT: Color32 = Color32::from_rgb(0x0B, 0x2B, 0x1F);
pub const SUCCESS_LINE_BG: Color32 = Color32::from_rgb(0x15, 0x31, 0x2B); // .inserted bg
pub const REMOVED: Color32 = Color32::from_rgb(0xFF, 0x85, 0x8F); // --red
pub const REMOVED_STRIPE: Color32 = Color32::from_rgb(0xED, 0x68, 0x78); // .deleted border
pub const REMOVED_LINE_BG: Color32 = Color32::from_rgb(0x39, 0x1F, 0x29); // .deleted bg
pub const CLOSE_HOVER: Color32 = Color32::from_rgb(0xE5, 0x48, 0x4D);
pub const WARNING: Color32 = Color32::from_rgb(0xF0, 0xBC, 0x69); // .amber
pub const SELECTION_BG: Color32 = rgba(0x81, 0x61, 0xF4, 72);

// ── Syntax palette (Editor.tsx CodeMirror HighlightStyle) ──────────────────
pub const SYN_KEYWORD: Color32 = Color32::from_rgb(0xC8, 0x9A, 0xFF);
pub const SYN_FUNCTION: Color32 = Color32::from_rgb(0x80, 0xBA, 0xFF);
pub const SYN_TYPE: Color32 = Color32::from_rgb(0x6E, 0xDA, 0xCA);
pub const SYN_STRING: Color32 = Color32::from_rgb(0xEA, 0xC1, 0x84);
pub const SYN_COMMENT: Color32 = Color32::from_rgb(0x79, 0x85, 0x94);
pub const SYN_NUMBER: Color32 = Color32::from_rgb(0xF2, 0x96, 0x89);

// ── Sparkline colors (Figma Make Agent.tsx) ────────────────────────────────
pub const SPARK_CPU: Color32 = Color32::from_rgb(0xAE, 0x91, 0xFF);
pub const SPARK_RAM: Color32 = Color32::from_rgb(0x54, 0xD9, 0xBD);
pub const SPARK_GPU: Color32 = Color32::from_rgb(0x68, 0xAF, 0xFF);
pub const SPARK_DISK: Color32 = Color32::from_rgb(0xF4, 0xB6, 0x6F);

// ── Inspector Diff colors (Figma Make focus.css) ───────────────────────────
pub const FOCUS_DIFF_PLUS_BG: Color32 = rgba(0x12, 0x4F, 0x42, 0x70);
pub const FOCUS_DIFF_PLUS_FG: Color32 = Color32::from_rgb(0x97, 0xE8, 0xC4);
pub const FOCUS_DIFF_PLUS_BAR: Color32 = Color32::from_rgb(0x51, 0xC4, 0x98);
pub const FOCUS_DIFF_MINUS_BG: Color32 = rgba(0x79, 0x2C, 0x40, 0x65);
pub const FOCUS_DIFF_MINUS_FG: Color32 = Color32::from_rgb(0xFF, 0x9D, 0xA8);
pub const FOCUS_DIFF_MINUS_BAR: Color32 = Color32::from_rgb(0xF9, 0x75, 0x86);
pub const TIMELINE_LINE: Color32 = Color32::from_rgb(0x36, 0x39, 0x52);
pub const RAIL_BG: Color32 = Color32::from_rgb(0x14, 0x16, 0x27);
pub const RUN_BG: Color32 = Color32::from_rgb(0x74, 0x53, 0xE6); // WCAG AA > 4.5:1 with white
pub const FOCUS_ACCEPT_BG: Color32 = Color32::from_rgb(0xA8, 0x8A, 0xFF);
pub const FOCUS_ACCEPT_FG: Color32 = Color32::from_rgb(0x17, 0x12, 0x25);
pub const FOCUS_WAIT_BG: Color32 = rgba(0x37, 0x2C, 0x2C, 221);
pub const FOCUS_WAIT_BORDER: Color32 = rgba(0xEE, 0xB3, 0x5A, 72);
pub const FOCUS_OK_DOT: Color32 = Color32::from_rgb(0x64, 0xDD, 0xB5);
pub const FOCUS_BADGE_DONE_BG: Color32 = Color32::from_rgb(0x16, 0x37, 0x34);
pub const FOCUS_BADGE_DONE_BORDER: Color32 = Color32::from_rgb(0x32, 0x59, 0x58);
pub const MOUNTAIN_FAR: Color32 = rgba(0x4E, 0x5A, 0xA8, 66);
pub const MOUNTAIN_MID: Color32 = rgba(0x2F, 0x35, 0x6F, 128);
pub const MOUNTAIN_NEAR: Color32 = rgba(0x1B, 0x1E, 0x42, 196);
pub const STAR_DOT: Color32 = rgba(0xEE, 0xEC, 0xFF, 150);
pub const REVIEW_BG: Color32 = Color32::from_rgb(0x1C, 0x1B, 0x28);
pub const BUBBLE_BG: Color32 = rgba(0x81, 0x61, 0xF4, 52);
pub const BUBBLE_BORDER: Color32 = Color32::from_rgb(0x46, 0x40, 0x5F);
pub const FOCUS_BTN_GLASS: Color32 = rgba(0x0B, 0x0D, 0x27, 178);
pub const BLUE: Color32 = Color32::from_rgb(0x7C, 0xBC, 0xFB);

// ── Radii & spacing ────────────────────────────────────────────────────────
pub const RADIUS_PANEL: u8 = 10;
pub const RADIUS_FOCUS_CARD: u8 = 16;
pub const RADIUS_PILL: u8 = 8;
pub const RADIUS_CHIP: u8 = 6;
pub const GAP: f32 = 14.0;
pub const TITLE_BAR_H: f32 = 44.0;
pub const STATUS_BAR_H: f32 = 26.0;
pub const RAIL_W: f32 = 50.0;
pub const LEFT_PANEL_W: f32 = 224.0;
pub const RIGHT_PANEL_W: f32 = 328.0;
pub const AUTO_COLLAPSE_W: f32 = 680.0;

pub fn folder_color(name: &str) -> Color32 {
    match name {
        "crates" | "runtime" => PURPLE,
        "src" | "context" => Color32::from_rgb(0x6C, 0xE2, 0xC3),
        "docs" | "app" => Color32::from_rgb(0xEF, 0xB7, 0x76),
        "scripts" => Color32::from_rgb(0xEE, 0x8C, 0xBB),
        _ => Color32::from_rgb(0x7D, 0xAC, 0xFF),
    }
}

pub fn file_icon_color(path: &str) -> Color32 {
    let lower = path.to_ascii_lowercase();
    if lower.ends_with(".rs") {
        Color32::from_rgb(0xFF, 0x98, 0x6F)
    } else if lower.ends_with(".toml") {
        Color32::from_rgb(0xED, 0x98, 0x6E)
    } else if lower.ends_with(".md") {
        Color32::from_rgb(0x6B, 0xAE, 0xFF)
    } else if lower.ends_with(".lock") {
        Color32::from_rgb(0xD7, 0xAE, 0x70)
    } else if lower.ends_with("ignore") {
        Color32::from_rgb(0xED, 0x80, 0x5E)
    } else {
        TEXT_MUTED
    }
}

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
        .stroke(Stroke::new(0.8_f32, GLASS_BORDER))
        .corner_radius(CornerRadius::same(RADIUS_PILL))
        .inner_margin(Margin::symmetric(8, 5))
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
    visuals.window_stroke = Stroke::new(1.0_f32, GLASS_BORDER_BRIGHT);

    let r = CornerRadius::same(RADIUS_CHIP);
    visuals.widgets.noninteractive.corner_radius = r;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(0.8_f32, GLASS_BORDER);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);

    visuals.widgets.inactive.corner_radius = r;
    visuals.widgets.inactive.weak_bg_fill = GLASS_FILL_STRONG;
    visuals.widgets.inactive.bg_fill = SCROLL_THUMB;
    visuals.widgets.inactive.bg_stroke = Stroke::new(0.8_f32, GLASS_BORDER);

    visuals.widgets.hovered.corner_radius = r;
    visuals.widgets.hovered.weak_bg_fill = GLASS_FILL_HOVER;
    visuals.widgets.hovered.bg_fill = GLASS_FILL_SELECTED;
    visuals.widgets.hovered.bg_stroke = Stroke::new(0.8_f32, GLASS_BORDER_BRIGHT);

    visuals.widgets.active.corner_radius = r;
    visuals.widgets.active.weak_bg_fill = GLASS_FILL_ACTIVE;
    visuals.widgets.active.bg_fill = ACCENT_PILL_BG;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, PURPLE);

    visuals.widgets.open.corner_radius = r;
    visuals.widgets.open.weak_bg_fill = GLASS_FILL_STRONG;
    visuals.widgets.open.bg_fill = GLASS_FILL_STRONG;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0_f32, PURPLE);

    visuals.selection.bg_fill = SELECTION_BG;
    visuals.selection.stroke = Stroke::new(1.0_f32, PURPLE);

    // Pin Dark theme regardless of OS Light/Dark mode so egui never falls back to light #E6E6E6 widgets.
    ctx.set_theme(egui::Theme::Dark);
    ctx.set_visuals_of(egui::Theme::Dark, visuals.clone());
    ctx.set_visuals_of(egui::Theme::Light, visuals);

    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = Vec2::new(6.0, 5.0);
    style.spacing.button_padding = Vec2::new(8.0, 4.0);
    style.spacing.window_margin = Margin::same(10);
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

static BACKDROP_TEX: Mutex<Option<(ThemePreset, egui::TextureHandle)>> = Mutex::new(None);

fn build_backdrop_image(w: usize, h: usize, base: Color32, glow1: Color32, glow2: Color32) -> ColorImage {
    let mut pixels = vec![base; w * h];
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    for y in 0..h {
        let ny = y as f32 / (h - 1) as f32;
        for x in 0..w {
            let nx = x as f32 / (w - 1) as f32;
            let mut r = base.r() as f32;
            let mut g = base.g() as f32;
            let mut b = base.b() as f32;

            // Subtle atmospheric glow top-left (Figma Make Twilight/Lagoon/Rosewood)
            let d1 = ((nx - 0.14) * (nx - 0.14) / 0.28 + (ny - 0.08) * (ny - 0.08) / 0.26).min(8.0);
            let w1 = (-d1).exp() * 0.20;
            r = lerp(r, glow1.r() as f32, w1);
            g = lerp(g, glow1.g() as f32, w1);
            b = lerp(b, glow1.b() as f32, w1);

            // Subtle cool glow top-right
            let d2 = ((nx - 0.88) * (nx - 0.88) / 0.30 + (ny - 0.10) * (ny - 0.10) / 0.24).min(8.0);
            let w2 = (-d2).exp() * 0.16;
            r = lerp(r, glow2.r() as f32, w2);
            g = lerp(g, glow2.g() as f32, w2);
            b = lerp(b, glow2.b() as f32, w2);

            pixels[y * w + x] = Color32::from_rgb(
                r.clamp(0.0, 255.0) as u8,
                g.clamp(0.0, 255.0) as u8,
                b.clamp(0.0, 255.0) as u8,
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
    Twilight,
    Lagoon,
    Rosewood,
}

impl ThemePreset {
    pub fn label(self) -> &'static str {
        match self {
            Self::Twilight => "Twilight",
            Self::Lagoon => "Lagoon",
            Self::Rosewood => "Rosewood",
        }
    }

    pub fn palette(self) -> (Color32, Color32, Color32) {
        match self {
            Self::Twilight => (
                Color32::from_rgb(0x10, 0x12, 0x21),
                Color32::from_rgb(0x81, 0x61, 0xF4),
                Color32::from_rgb(0x62, 0x9C, 0xFE),
            ),
            Self::Lagoon => (
                Color32::from_rgb(0x0B, 0x19, 0x21),
                Color32::from_rgb(0x02, 0x8E, 0x94),
                Color32::from_rgb(0x56, 0xA2, 0xF7),
            ),
            Self::Rosewood => (
                Color32::from_rgb(0x1C, 0x12, 0x1C),
                Color32::from_rgb(0xC9, 0x4A, 0x82),
                Color32::from_rgb(0xFA, 0x93, 0x60),
            ),
        }
    }

    pub fn panel_color(self) -> Color32 {
        match self {
            Self::Twilight => Color32::from_rgb(0x17, 0x19, 0x2B),
            Self::Lagoon => Color32::from_rgb(0x11, 0x23, 0x2F),
            Self::Rosewood => Color32::from_rgb(0x27, 0x1A, 0x27),
        }
    }

    pub fn border_color(self) -> Color32 {
        match self {
            Self::Twilight => Color32::from_rgb(0x2B, 0x30, 0x48),
            Self::Lagoon => Color32::from_rgb(0x20, 0x39, 0x45),
            Self::Rosewood => Color32::from_rgb(0x40, 0x2B, 0x3A),
        }
    }

    pub fn accent_color(self) -> Color32 {
        match self {
            Self::Twilight => Color32::from_rgb(0x69, 0x48, 0xE5),
            Self::Lagoon => Color32::from_rgb(0x02, 0x7A, 0x80),
            Self::Rosewood => Color32::from_rgb(0xB4, 0x3B, 0x71),
        }
    }

    pub fn purple_color(self) -> Color32 {
        match self {
            Self::Twilight => Color32::from_rgb(0xB3, 0x9A, 0xFF),
            Self::Lagoon => Color32::from_rgb(0x55, 0xE3, 0xD8),
            Self::Rosewood => Color32::from_rgb(0xFF, 0xA6, 0xCE),
        }
    }

    pub fn end_color(self) -> Color32 {
        self.palette().2
    }
}

/// Re-applies egui's theme visuals with the selected Figma Make preset tokens.
pub fn apply_theme_preset(ctx: &egui::Context, preset: ThemePreset) {
    let (base, accent, _end) = preset.palette();
    let panel = preset.panel_color();
    let border = preset.border_color();
    let purple = preset.purple_color();
    let wash_hover = rgba(accent.r(), accent.g(), accent.b(), 32);
    let wash_active = rgba(accent.r(), accent.g(), accent.b(), 56);
    let wash_sel = rgba(accent.r(), accent.g(), accent.b(), 72);

    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = Color32::TRANSPARENT;
    visuals.window_fill = panel;
    visuals.extreme_bg_color = base;
    visuals.faint_bg_color = rgba(panel.r(), panel.g(), panel.b(), 238);
    visuals.override_text_color = Some(TEXT_PRIMARY);
    visuals.window_corner_radius = CornerRadius::same(RADIUS_PANEL);
    visuals.window_stroke = Stroke::new(1.0_f32, GLASS_BORDER_BRIGHT);

    let r = CornerRadius::same(RADIUS_CHIP);
    visuals.widgets.noninteractive.corner_radius = r;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(0.8_f32, border);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);

    visuals.widgets.inactive.corner_radius = r;
    visuals.widgets.inactive.weak_bg_fill = rgba(panel.r().saturating_add(10), panel.g().saturating_add(10), panel.b().saturating_add(16), 240);
    visuals.widgets.inactive.bg_fill = SCROLL_THUMB;
    visuals.widgets.inactive.bg_stroke = Stroke::new(0.8_f32, border);

    visuals.widgets.hovered.corner_radius = r;
    visuals.widgets.hovered.weak_bg_fill = wash_hover;
    visuals.widgets.hovered.bg_fill = wash_active;
    visuals.widgets.hovered.bg_stroke = Stroke::new(0.8_f32, purple);

    visuals.widgets.active.corner_radius = r;
    visuals.widgets.active.weak_bg_fill = wash_active;
    visuals.widgets.active.bg_fill = preset.accent_color();
    visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, purple);

    visuals.widgets.open.corner_radius = r;
    visuals.widgets.open.weak_bg_fill = GLASS_FILL_STRONG;
    visuals.widgets.open.bg_fill = panel;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0_f32, purple);

    visuals.selection.bg_fill = wash_sel;
    visuals.selection.stroke = Stroke::new(1.0_f32, purple);

    ctx.set_theme(egui::Theme::Dark);
    ctx.set_visuals_of(egui::Theme::Dark, visuals.clone());
    ctx.set_visuals_of(egui::Theme::Light, visuals);
}

/// Loads crisp native Windows fonts (Segoe UI + Cascadia Mono) with egui defaults as fallbacks.
/// Zero downloads, zero writes, read-only load from `C:\Windows\Fonts`.
pub fn install_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    if let Ok(bytes) = std::fs::read(r"C:\Windows\Fonts\segoeui.ttf") {
        fonts
            .font_data
            .insert("win_ui".to_owned(), egui::FontData::from_owned(bytes).into());
        fonts
            .families
            .entry(egui::FontFamily::Proportional)
            .or_default()
            .insert(0, "win_ui".to_owned());
    }
    let mono_path = if std::path::Path::new(r"C:\Windows\Fonts\CascadiaMono.ttf").exists() {
        r"C:\Windows\Fonts\CascadiaMono.ttf"
    } else {
        r"C:\Windows\Fonts\consola.ttf"
    };
    if let Ok(bytes) = std::fs::read(mono_path) {
        fonts
            .font_data
            .insert("win_mono".to_owned(), egui::FontData::from_owned(bytes).into());
        fonts
            .families
            .entry(egui::FontFamily::Monospace)
            .or_default()
            .insert(0, "win_mono".to_owned());
    }
    ctx.set_fonts(fonts);
}

/// Paints Figma Make's diagonal `--glow` gradient pill (e.g. `Run`, `Send`, primary CTAs).
pub fn paint_glow_pill(
    painter: &egui::Painter,
    rect: Rect,
    radius: u8,
    preset: ThemePreset,
    hovered: bool,
) {
    let (_, accent, _) = preset.palette();
    let end = preset.end_color();
    let lift = |c: Color32, d: u8| {
        if hovered {
            Color32::from_rgb(
                c.r().saturating_add(d),
                c.g().saturating_add(d),
                c.b().saturating_add(d),
            )
        } else {
            c
        }
    };
    let c0 = lift(accent, 18);
    let c1 = lift(
        Color32::from_rgb(
            ((accent.r() as u16 * 32 + end.r() as u16 * 68) / 100) as u8,
            ((accent.g() as u16 * 32 + end.g() as u16 * 68) / 100) as u8,
            ((accent.b() as u16 * 32 + end.b() as u16 * 68) / 100) as u8,
        ),
        18,
    );
    let r = radius as f32;
    // Draw horizontal gradient rounded capsule via vertical slice strip (zero texture cost).
    let steps = 16usize;
    let mut mesh = egui::Mesh::default();
    let lerp_c = |a: Color32, b: Color32, t: f32| {
        Color32::from_rgb(
            (a.r() as f32 + (b.r() as f32 - a.r() as f32) * t) as u8,
            (a.g() as f32 + (b.g() as f32 - a.g() as f32) * t) as u8,
            (a.b() as f32 + (b.b() as f32 - a.b() as f32) * t) as u8,
        )
    };
    for i in 0..steps {
        let t0 = i as f32 / steps as f32;
        let t1 = (i + 1) as f32 / steps as f32;
        let x0 = rect.left() + t0 * rect.width();
        let x1 = rect.left() + t1 * rect.width();
        let inset_y = |x: f32| {
            let dl = x - rect.left();
            let dr = rect.right() - x;
            let d = dl.min(dr);
            if d < r {
                r - (r * r - (r - d) * (r - d)).max(0.0).sqrt()
            } else {
                0.0
            }
        };
        let iy0 = inset_y(x0);
        let iy1 = inset_y(x1);
        let col0 = lerp_c(c0, c1, t0);
        let col1 = lerp_c(c0, c1, t1);
        let base = mesh.vertices.len() as u32;
        mesh.colored_vertex(egui::pos2(x0, rect.top() + iy0), col0);
        mesh.colored_vertex(egui::pos2(x1, rect.top() + iy1), col1);
        mesh.colored_vertex(egui::pos2(x1, rect.bottom() - iy1), col1);
        mesh.colored_vertex(egui::pos2(x0, rect.bottom() - iy0), col0);
        mesh.add_triangle(base, base + 1, base + 2);
        mesh.add_triangle(base, base + 2, base + 3);
    }
    painter.add(egui::Shape::mesh(mesh));
}

/// Paints Figma Make's subtle diagonal `--wash` over `--panel` for the header/status bar.
pub fn paint_bar_wash(painter: &egui::Painter, rect: Rect, preset: ThemePreset) {
    let (_, accent, end) = preset.palette();
    let panel = preset.panel_color();
    let blend = |a: Color32, b: Color32, t: f32| {
        Color32::from_rgb(
            (a.r() as f32 + (b.r() as f32 - a.r() as f32) * t) as u8,
            (a.g() as f32 + (b.g() as f32 - a.g() as f32) * t) as u8,
            (a.b() as f32 + (b.b() as f32 - a.b() as f32) * t) as u8,
        )
    };
    let left_col = blend(panel, accent, 0.20);
    let mid_col = panel;
    let right_col = blend(panel, end, 0.14);
    let xm = rect.left() + rect.width() * 0.45;
    let mut mesh = egui::Mesh::default();
    mesh.colored_vertex(rect.left_top(), left_col);
    mesh.colored_vertex(egui::pos2(xm, rect.top()), mid_col);
    mesh.colored_vertex(egui::pos2(xm, rect.bottom()), mid_col);
    mesh.colored_vertex(rect.left_bottom(), left_col);
    mesh.add_triangle(0, 1, 2);
    mesh.add_triangle(0, 2, 3);
    mesh.colored_vertex(egui::pos2(xm, rect.top()), mid_col);
    mesh.colored_vertex(rect.right_top(), right_col);
    mesh.colored_vertex(rect.right_bottom(), right_col);
    mesh.colored_vertex(egui::pos2(xm, rect.bottom()), mid_col);
    mesh.add_triangle(4, 5, 6);
    mesh.add_triangle(4, 6, 7);
    painter.add(egui::Shape::mesh(mesh));
}

static ALPINE_HERO_TEX: Mutex<Option<(ThemePreset, egui::TextureHandle)>> = Mutex::new(None);

fn build_alpine_hero(w: usize, h: usize, preset: ThemePreset) -> ColorImage {
    let mut pixels = vec![Color32::BLACK; w * h];
    let (base, accent, end) = preset.palette();
    let panel = preset.panel_color();
    let purple = preset.purple_color();
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let smooth = |e0: f32, e1: f32, x: f32| {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let hash = |n: usize| -> f32 {
        let x = ((n as f32 * 127.1 + 311.7).sin() * 43_758.547).fract();
        x.abs()
    };

    // Ridge height helpers (normalized 0 = top, 1 = bottom)
    let ridge_far = |nx: f32| -> f32 {
        let peaks = [
            (0.62, 0.30, 0.14),
            (0.76, 0.18, 0.12),
            (0.89, 0.28, 0.13),
            (1.01, 0.22, 0.16),
        ];
        let mut hgt = 0.88_f32;
        for (px, ph, pw) in peaks {
            let d = (nx - px).abs();
            let ridge = ph + (d / pw) * 0.72 + ((nx * 29.0 + px * 7.0).sin() * 0.025);
            hgt = hgt.min(ridge);
        }
        hgt.clamp(0.16, 0.94)
    };
    let ridge_mid = |nx: f32| -> f32 {
        let peaks = [(0.54, 0.44, 0.15), (0.70, 0.34, 0.13), (0.85, 0.40, 0.15), (0.98, 0.32, 0.14)];
        let mut hgt = 0.96_f32;
        for (px, ph, pw) in peaks {
            let d = (nx - px).abs();
            let ridge = ph + (d / pw) * 0.65 + ((nx * 41.0 + px * 5.0).cos() * 0.02);
            hgt = hgt.min(ridge);
        }
        hgt.clamp(0.30, 0.98)
    };
    let ridge_near = |nx: f32| -> f32 {
        0.78 + 0.10 * (nx * 4.5 + 1.2).sin() + 0.03 * (nx * 19.0).cos()
    };

    // Sky dusk palette driven by ThemePreset
    let sky_top = (
        lerp(panel.r() as f32, 24.0, 0.45),
        lerp(panel.g() as f32, 22.0, 0.45),
        lerp(panel.b() as f32, 68.0, 0.55),
    );
    let sky_mid = (
        lerp(accent.r() as f32, 128.0, 0.35),
        lerp(accent.g() as f32, 92.0, 0.30),
        lerp(accent.b() as f32, 210.0, 0.45),
    );
    let sky_hor = match preset {
        ThemePreset::Twilight => (228.0, 154.0, 202.0), // pink-lavender horizon
        ThemePreset::Lagoon => (126.0, 220.0, 224.0),   // glacial cyan horizon
        ThemePreset::Rosewood => (246.0, 166.0, 148.0), // warm rose-peach horizon
    };
    let moon_x = 0.61_f32;
    let moon_y = 0.28_f32;
    let aspect = w as f32 / h as f32;

    for y in 0..h {
        let ny = y as f32 / (h - 1) as f32;
        for x in 0..w {
            let nx = x as f32 / (w - 1) as f32;
            // Sky gradient
            let mut r;
            let mut g;
            let mut b;
            if ny < 0.48 {
                let t = ny / 0.48;
                r = lerp(sky_top.0, sky_mid.0, t);
                g = lerp(sky_top.1, sky_mid.1, t);
                b = lerp(sky_top.2, sky_mid.2, t);
            } else {
                let t = ((ny - 0.48) / 0.42).min(1.0);
                r = lerp(sky_mid.0, sky_hor.0, t);
                g = lerp(sky_mid.1, sky_hor.1, t);
                b = lerp(sky_mid.2, sky_hor.2, t);
            }

            // Soft aurora clouds & luminous moon glow
            let dx = (nx - moon_x) * aspect;
            let dy = ny - moon_y;
            let md = (dx * dx + dy * dy).sqrt();
            let halo = (-md * md * 2.2).exp() * 0.62;
            r = lerp(r, 255.0, halo);
            g = lerp(g, 232.0, halo);
            b = lerp(b, 250.0, halo);

            // Crisp glowing moon disc
            if md < 0.145 {
                let edge = 1.0 - smooth(0.115, 0.145, md);
                r = lerp(r, 255.0, edge * 0.96);
                g = lerp(g, 246.0, edge * 0.96);
                b = lerp(b, 255.0, edge * 0.96);
            }

            // Layered alpine peaks (far snow-lit -> mid shadow -> foreground misty ridge)
            let yf = ridge_far(nx);
            if ny >= yf {
                let d_edge = ny - yf;
                let snow = (1.0 - smooth(0.0, 0.16, d_edge)) * 0.65;
                let shade = smooth(0.0, 0.55, d_edge);
                let mr = lerp(purple.r() as f32 * 0.55, 42.0, shade);
                let mg = lerp(purple.g() as f32 * 0.55, 38.0, shade);
                let mb = lerp(end.b() as f32 * 0.72, 92.0, shade);
                // Highlight right-facing crest facing moon
                let slope = ridge_far(nx + 0.004) - ridge_far(nx - 0.004);
                let lit = (if slope < 0.0 { (-slope * 28.0).min(1.0) } else { 0.0 }) * snow;
                r = lerp(mr, 236.0, lit);
                g = lerp(mg, 214.0, lit);
                b = lerp(mb, 255.0, lit);
            }

            let ym = ridge_mid(nx);
            if ny >= ym {
                let d_edge = ny - ym;
                let mist = (-((ny - 0.78) * 5.0).powi(2)).exp() * 0.25;
                let mr = lerp(46.0, base.r() as f32, smooth(0.0, 0.45, d_edge));
                let mg = lerp(40.0, base.g() as f32, smooth(0.0, 0.45, d_edge));
                let mb = lerp(88.0, base.b() as f32, smooth(0.0, 0.45, d_edge));
                let slope = ridge_mid(nx + 0.004) - ridge_mid(nx - 0.004);
                let rim = if d_edge < 0.028 && slope < 0.0 { 0.35 } else { 0.0 };
                r = lerp(mr, purple.r() as f32, rim + mist * 0.45);
                g = lerp(mg, purple.g() as f32, rim + mist * 0.38);
                b = lerp(mb, end.b() as f32, rim + mist * 0.55);
            }

            let yn = ridge_near(nx);
            if ny >= yn {
                r = lerp(22.0, base.r() as f32, 0.55);
                g = lerp(22.0, base.g() as f32, 0.55);
                b = lerp(48.0, base.b() as f32, 0.55);
            }

            // Smooth horizontal fade into left solid dark panel (`#16172f`)
            let fade = smooth(0.18, 0.72, nx);
            let fr = lerp(panel.r() as f32, r, fade);
            let fg = lerp(panel.g() as f32, g, fade);
            let fb = lerp(panel.b() as f32, b, fade);
            pixels[y * w + x] = Color32::from_rgb(
                fr.clamp(0.0, 255.0) as u8,
                fg.clamp(0.0, 255.0) as u8,
                fb.clamp(0.0, 255.0) as u8,
            );
        }
    }

    // Add tiny twinkling stars on upper sky
    for i in 0..46 {
        let sx = 0.40 + hash(i * 3) * 0.59;
        let sy = hash(i * 7 + 1) * 0.46;
        if sy < ridge_far(sx) - 0.04 {
            let px = (sx * (w - 1) as f32) as usize;
            let py = (sy * (h - 1) as f32) as usize;
            if px < w && py < h {
                pixels[py * w + px] = Color32::from_rgb(245, 240, 255);
            }
        }
    }

    ColorImage {
        size: [w, h],
        pixels,
    }
}

/// Paints Figma Make's lush twilight alpine hero banner artwork + evergreen pines.
pub fn paint_alpine_hero(
    ctx: &egui::Context,
    painter: &egui::Painter,
    rect: Rect,
    preset: ThemePreset,
) {
    let p = painter.with_clip_rect(rect);
    let mut guard = ALPINE_HERO_TEX.lock().unwrap();
    if guard.as_ref().map(|(pr, _)| *pr) != Some(preset) {
        let img = build_alpine_hero(512, 128, preset);
        let tex = ctx.load_texture("wininfer_alpine_hero", img, egui::TextureOptions::LINEAR);
        *guard = Some((preset, tex));
    }
    if let Some((_, ref tex)) = *guard {
        p.image(
            tex.id(),
            rect,
            Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
            Color32::WHITE,
        );
    }
    // Crisp foreground evergreen pine trees on the right slope
    let pine_col = Color32::from_rgb(0x10, 0x12, 0x26);
    for i in 0..22 {
        let nx = 0.56 + (i as f32 / 21.0) * 0.44;
        let base_y = rect.top()
            + rect.height() * (0.80 + 0.10 * (nx * 4.5 + 1.2).sin() + 0.02 * (nx * 19.0).cos());
        let h = rect.height() * (0.20 + ((i * 29) % 11) as f32 * 0.022);
        let cx = rect.left() + nx * rect.width();
        let hw = (rect.height() * 0.055).max(5.0);
        // Three stacked evergreen tiers for authentic pine silhouette
        for tier in 0..3 {
            let tf = tier as f32 / 3.0;
            let ty = base_y - h * (0.35 + tf * 0.42);
            let th = h * (0.48 - tf * 0.08);
            let tw = hw * (1.15 - tf * 0.28);
            p.add(egui::Shape::convex_polygon(
                vec![
                    egui::pos2(cx, ty - th),
                    egui::pos2(cx + tw, ty + 2.0),
                    egui::pos2(cx - tw, ty + 2.0),
                ],
                pine_col,
                Stroke::NONE,
            ));
        }
    }
}

/// Paints Figma Make's 31x23 gradient theme swatch (`--glow`) with rounded corners.
pub fn paint_theme_swatch(painter: &egui::Painter, rect: Rect, preset: ThemePreset) {
    let (_, accent, _) = preset.palette();
    let end = preset.end_color();
    let mid = Color32::from_rgb(
        ((accent.r() as u16 * 32 + end.r() as u16 * 68) / 100) as u8,
        ((accent.g() as u16 * 32 + end.g() as u16 * 68) / 100) as u8,
        ((accent.b() as u16 * 32 + end.b() as u16 * 68) / 100) as u8,
    );
    let mut mesh = egui::Mesh::default();
    mesh.colored_vertex(rect.left_top(), accent);
    mesh.colored_vertex(rect.right_top(), mid);
    mesh.colored_vertex(rect.right_bottom(), end);
    mesh.colored_vertex(rect.left_bottom(), accent);
    mesh.add_triangle(0, 1, 2);
    mesh.add_triangle(0, 2, 3);
    painter.add(egui::Shape::mesh(mesh));
    painter.rect_stroke(
        rect,
        CornerRadius::same(6),
        Stroke::new(0.8_f32, rgba(255, 255, 255, 65)),
        egui::StrokeKind::Inside,
    );
}

static LANDSCAPE_TEX: Mutex<Option<egui::TextureHandle>> = Mutex::new(None);

fn build_landscape_sky(w: usize, h: usize) -> ColorImage {
    let mut pixels = vec![Color32::BLACK; w * h];
    let c0 = (0x21 as f32, 0x1C as f32, 0x51 as f32); // #211c51
    let c1 = (0x76 as f32, 0x59 as f32, 0xD8 as f32); // #7659d8
    let c2 = (0xFF as f32, 0x9E as f32, 0xBF as f32); // #ff9ebf
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    for y in 0..h {
        let ny = y as f32 / (h - 1) as f32;
        let (sr, sg, sb) = if ny < 0.55 {
            let t = ny / 0.55;
            (lerp(c0.0, c1.0, t), lerp(c0.1, c1.1, t), lerp(c0.2, c1.2, t))
        } else {
            let t = ((ny - 0.55) / 0.35).min(1.0);
            (lerp(c1.0, c2.0, t), lerp(c1.1, c2.1, t), lerp(c1.2, c2.2, t))
        };
        for x in 0..w {
            let nx = x as f32 / (w - 1) as f32;
            let dx = nx - 0.77;
            let dy = (ny - 0.38) * (h as f32 / w as f32) * 2.0;
            let dist = (dx * dx + dy * dy).sqrt();
            let halo = (-dist * dist * 18.0).exp() * 0.55;
            let r = lerp(sr, 255.0, halo);
            let g = lerp(sg, 224.0, halo);
            let b = lerp(sb, 242.0, halo);
            pixels[y * w + x] = Color32::from_rgb(
                r.clamp(0.0, 255.0) as u8,
                g.clamp(0.0, 255.0) as u8,
                b.clamp(0.0, 255.0) as u8,
            );
        }
    }
    ColorImage {
        size: [w, h],
        pixels,
    }
}

/// Paints Figma Make's exact `<Landscape />` sunset-twilight mountain card backdrop.
pub fn paint_landscape_card(ctx: &egui::Context, painter: &egui::Painter, rect: Rect) {
    let p = painter.with_clip_rect(rect);
    let mut guard = LANDSCAPE_TEX.lock().unwrap();
    if guard.is_none() {
        let img = build_landscape_sky(128, 60);
        *guard = Some(ctx.load_texture("wininfer_landscape", img, egui::TextureOptions::LINEAR));
    }
    if let Some(ref tex) = *guard {
        p.image(
            tex.id(),
            rect,
            Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
            Color32::WHITE,
        );
    }
    // Crisp moon (`#fff2e7`) + stars
    p.circle_filled(
        egui::pos2(rect.left() + rect.width() * 0.77, rect.top() + rect.height() * 0.38),
        (rect.height() * 0.12).max(7.0),
        Color32::from_rgb(0xFF, 0xF2, 0xE7),
    );
    for i in 0..24 {
        let sx = ((i * 47) % 240) as f32 / 240.0;
        let sy = ((i * i * 13) % 61) as f32 / 112.0;
        p.circle_filled(
            egui::pos2(rect.left() + sx * rect.width(), rect.top() + sy * rect.height()),
            if i % 3 == 0 { 1.0 } else { 0.6 },
            rgba(255, 255, 255, 185),
        );
    }
    // Draw exact concave mountain silhouettes as vertical quads down to rect.bottom().
    let layer = |pts: &[(f32, f32)], col: Color32| {
        let mut mesh = egui::Mesh::default();
        for w in pts.windows(2) {
            let x0 = rect.left() + w[0].0 * rect.width();
            let y0 = rect.top() + (w[0].1 / 112.0) * rect.height();
            let x1 = rect.left() + w[1].0 * rect.width();
            let y1 = rect.top() + (w[1].1 / 112.0) * rect.height();
            let base = mesh.vertices.len() as u32;
            mesh.colored_vertex(egui::pos2(x0, y0), col);
            mesh.colored_vertex(egui::pos2(x1, y1), col);
            mesh.colored_vertex(egui::pos2(x1, rect.bottom()), col);
            mesh.colored_vertex(egui::pos2(x0, rect.bottom()), col);
            mesh.add_triangle(base, base + 1, base + 2);
            mesh.add_triangle(base, base + 2, base + 3);
        }
        p.add(egui::Shape::mesh(mesh));
    };
    layer(
        &[(0.0, 79.0), (0.19, 56.0), (0.32, 70.0), (0.55, 39.0), (0.78, 71.0), (1.0, 38.0)],
        Color32::from_rgb(0x99, 0x85, 0xEE),
    );
    layer(
        &[(0.0, 76.0), (0.26, 45.0), (0.44, 76.0), (0.55, 62.0), (0.71, 79.0), (0.84, 58.0), (1.0, 43.0)],
        Color32::from_rgb(0x58, 0x46, 0xAE),
    );
    layer(
        &[(0.0, 45.0), (0.20, 70.0), (0.53, 95.0), (0.77, 73.0), (1.0, 55.0)],
        Color32::from_rgb(0x34, 0x2D, 0x83),
    );
    layer(
        &[(0.0, 63.0), (0.13, 77.0), (0.42, 94.0), (0.79, 88.0), (1.0, 68.0)],
        Color32::from_rgb(0x19, 0x19, 0x4B),
    );
    // Crisp foreground pine-tree silhouette (`#111337`) matching Figma Make `<Landscape />`.
    let pine_col = Color32::from_rgb(0x11, 0x13, 0x37);
    let ridge_y = |nx: f32| -> f32 {
        let segs: &[(f32, f32)] = &[(0.0, 63.0), (0.13, 77.0), (0.42, 94.0), (0.79, 88.0), (1.0, 68.0)];
        for w in segs.windows(2) {
            if nx >= w[0].0 && nx <= w[1].0 {
                let t = (nx - w[0].0) / (w[1].0 - w[0].0).max(0.0001);
                return w[0].1 + (w[1].1 - w[0].1) * t;
            }
        }
        88.0
    };
    for i in 0..38 {
        let nx = (i as f32 + 0.5) / 38.0;
        let base_y = rect.top() + (ridge_y(nx) / 112.0) * rect.height();
        let h = rect.height() * (0.09 + ((i * 37) % 10) as f32 * 0.012);
        let hw = (rect.width() / 90.0).max(2.0);
        let cx = rect.left() + nx * rect.width();
        p.add(egui::Shape::convex_polygon(
            vec![
                egui::pos2(cx, base_y - h),
                egui::pos2(cx + hw, base_y + 2.0),
                egui::pos2(cx - hw, base_y + 2.0),
            ],
            pine_col,
            Stroke::NONE,
        ));
    }
}

/// Paints the cached 128x80 atmospheric backdrop matching the selected Figma Make theme.
pub fn paint_backdrop_preset(
    ctx: &egui::Context,
    painter: &egui::Painter,
    rect: Rect,
    preset: ThemePreset,
) {
    let (base, g1, g2) = preset.palette();
    painter.rect_filled(rect, 0.0, base);
    let mut guard = BACKDROP_TEX.lock().unwrap();
    let needs_rebuild = guard.as_ref().is_none_or(|(p, _)| *p != preset);
    if needs_rebuild {
        let img = build_backdrop_image(128, 80, base, g1, g2);
        let tex = ctx.load_texture("wininfer_backdrop", img, egui::TextureOptions::LINEAR);
        *guard = Some((preset, tex));
    }
    if let Some((_, ref tex)) = *guard {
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
