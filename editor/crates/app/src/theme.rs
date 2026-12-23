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

const fn pack(c: Color32) -> u32 {
    let [r, g, b, a] = c.to_array();
    u32::from_le_bytes([r, g, b, a])
}

const fn unpack(v: u32) -> Color32 {
    let [r, g, b, a] = v.to_le_bytes();
    Color32::from_rgba_premultiplied(r, g, b, a)
}

/// Declares runtime-overridable palette slots. Each slot is read through a zero-argument
/// accessor (e.g. `TEXT_PRIMARY()`), so installed VS Code color themes can recolor the UI live.
macro_rules! palette {
    ($($name:ident = $default:expr;)*) => {
        #[allow(non_camel_case_types, clippy::upper_case_acronyms)]
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum Slot { $($name,)* }

        const SLOT_DEFAULTS: &[Color32] = &[$($default,)*];

        static SLOT_VALUES: [std::sync::atomic::AtomicU32; SLOT_DEFAULTS.len()] =
            [$(std::sync::atomic::AtomicU32::new(pack($default)),)*];

        $(
            #[allow(non_snake_case, dead_code)]
            #[inline]
            pub fn $name() -> Color32 {
                unpack(SLOT_VALUES[Slot::$name as usize].load(std::sync::atomic::Ordering::Relaxed))
            }
        )*
    };
}

/// Overrides one palette slot at runtime.
pub fn set_slot(slot: Slot, color: Color32) {
    SLOT_VALUES[slot as usize].store(pack(color), std::sync::atomic::Ordering::Relaxed);
}

/// Restores every palette slot to the built-in Twilight defaults.
pub fn reset_palette() {
    for (i, c) in SLOT_DEFAULTS.iter().enumerate() {
        SLOT_VALUES[i].store(pack(*c), std::sync::atomic::Ordering::Relaxed);
    }
}

// ── Figma Make Twilight (Default) Palette ──────────────────────────────────

// ── Panel & card surfaces (crisp dark Figma Make cards + subtle wash) ──────
pub const WIN_CTRL_HOVER: Color32 = rgba(0xFF, 0xFF, 0xFF, 22);
pub const WIN_CTRL_ACTIVE: Color32 = rgba(0x81, 0x61, 0xF4, 58);

pub const PROGRESS_TRACK: Color32 = rgba(0xFF, 0xFF, 0xFF, 32);
pub const PILL_DIVIDER: Color32 = rgba(0xFF, 0xFF, 0xFF, 70);
pub const PILL_SHEEN: Color32 = rgba(0xFF, 0xFF, 0xFF, 52);
pub const MINIMAP_BAR: Color32 = rgba(0x95, 0xA3, 0xBE, 110);
pub const MINIMAP_VP_BORDER: Color32 = rgba(0xB3, 0x9A, 0xFF, 96);

// ── Text & semantic accents ────────────────────────────────────────────────

pub const SUCCESS_DARK_TEXT: Color32 = Color32::from_rgb(0x0B, 0x2B, 0x1F);
pub const SUCCESS_LINE_BG: Color32 = Color32::from_rgb(0x15, 0x31, 0x2B); // .inserted bg
pub const REMOVED_STRIPE: Color32 = Color32::from_rgb(0xED, 0x68, 0x78); // .deleted border
pub const REMOVED_LINE_BG: Color32 = Color32::from_rgb(0x39, 0x1F, 0x29); // .deleted bg
pub const CLOSE_HOVER: Color32 = Color32::from_rgb(0xE5, 0x48, 0x4D);

// ── Syntax palette (Editor.tsx CodeMirror HighlightStyle) ──────────────────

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
#[allow(dead_code)]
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
pub const BUBBLE_BG: Color32 = rgba(0x81, 0x61, 0xF4, 52);
pub const BUBBLE_BORDER: Color32 = Color32::from_rgb(0x46, 0x40, 0x5F);
pub const FOCUS_BTN_GLASS: Color32 = rgba(0x0B, 0x0D, 0x27, 178);

// -- Runtime-overridable palette (VS Code color themes from installed extensions) --
palette! {
    BG_BASE = Color32::from_rgb(0x10, 0x12, 0x21);
    PURPLE = Color32::from_rgb(0xB3, 0x9A, 0xFF);
    GLASS_FILL = rgba(0x17, 0x19, 0x2B, 238);
    GLASS_FILL_ACTIVE = rgba(0x81, 0x61, 0xF4, 52);
    GLASS_FILL_HOVER = rgba(0x81, 0x61, 0xF4, 28);
    GLASS_FILL_SELECTED = rgba(0x81, 0x61, 0xF4, 42);
    GLASS_FILL_STRONG = rgba(0x21, 0x24, 0x3D, 240);
    GLASS_BORDER = Color32::from_rgb(0x2B, 0x30, 0x48);
    GLASS_BORDER_BRIGHT = Color32::from_rgb(0x3D, 0x41, 0x69);
    DARK_PANEL_FILL = Color32::from_rgb(0x14, 0x16, 0x27);
    DARK_CODE_BOX = Color32::from_rgb(0x10, 0x12, 0x21);
    DARK_RESOURCE_BG = rgba(0x10, 0x12, 0x21, 215);
    DARK_PANEL_SOLID = Color32::from_rgb(0x17, 0x19, 0x2B);
    DARK_TAB_INACTIVE = Color32::from_rgb(0x12, 0x14, 0x24);
    DARK_BORDER = Color32::from_rgb(0x2B, 0x30, 0x48);
    DIVIDER_SUBTLE = Color32::from_rgb(0x2B, 0x30, 0x48);
    KEY_BADGE_BG = Color32::from_rgb(0x23, 0x26, 0x3E);
    MINIMAP_BG = rgba(0x10, 0x12, 0x21, 180);
    SCROLL_THUMB = Color32::from_rgb(0x39, 0x3A, 0x46);
    TEXT_PRIMARY = Color32::from_rgb(0xEE, 0xEE, 0xF6);
    TEXT_BODY = Color32::from_rgb(0xDC, 0xE3, 0xFC);
    TEXT_TREE = Color32::from_rgb(0xCE, 0xD0, 0xDC);
    TEXT_MUTED = Color32::from_rgb(0x9C, 0xA4, 0xC2);
    TEXT_DIM = Color32::from_rgb(0x76, 0x82, 0xA4);
    LINE_GUTTER_TEXT = Color32::from_rgb(0x76, 0x82, 0xA4);
    ACCENT_PILL_BG = Color32::from_rgb(0x69, 0x48, 0xE5);
    ACCENT_PILL_TEXT = Color32::from_rgb(0xFF, 0xFF, 0xFF);
    SUCCESS = Color32::from_rgb(0x67, 0xDE, 0xB2);
    REMOVED = Color32::from_rgb(0xFF, 0x85, 0x8F);
    WARNING = Color32::from_rgb(0xF0, 0xBC, 0x69);
    SELECTION_BG = rgba(0x81, 0x61, 0xF4, 72);
    SYN_KEYWORD = Color32::from_rgb(0xC8, 0x9A, 0xFF);
    SYN_FUNCTION = Color32::from_rgb(0x80, 0xBA, 0xFF);
    SYN_TYPE = Color32::from_rgb(0x6E, 0xDA, 0xCA);
    SYN_STRING = Color32::from_rgb(0xEA, 0xC1, 0x84);
    SYN_COMMENT = Color32::from_rgb(0x79, 0x85, 0x94);
    SYN_NUMBER = Color32::from_rgb(0xF2, 0x96, 0x89);
    RAIL_BG = Color32::from_rgb(0x14, 0x16, 0x27);
    RUN_BG = Color32::from_rgb(0x74, 0x53, 0xE6);
    REVIEW_BG = Color32::from_rgb(0x1C, 0x1B, 0x28);
    BLUE = Color32::from_rgb(0x7C, 0xBC, 0xFB);
}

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
        "crates" | "runtime" => PURPLE(),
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
        TEXT_MUTED()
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
        .fill(GLASS_FILL())
        .stroke(Stroke::new(1.0_f32, GLASS_BORDER()))
        .corner_radius(CornerRadius::same(RADIUS_PANEL))
        .inner_margin(Margin::same(8))
}

pub fn dark_card_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(DARK_PANEL_FILL())
        .stroke(Stroke::new(1.0_f32, DARK_BORDER()))
        .corner_radius(CornerRadius::same(RADIUS_PANEL))
        .inner_margin(Margin::same(0))
}

pub fn pill_frame(fill: Color32) -> egui::Frame {
    egui::Frame::new()
        .fill(fill)
        .stroke(Stroke::new(0.8_f32, GLASS_BORDER()))
        .corner_radius(CornerRadius::same(RADIUS_PILL))
        .inner_margin(Margin::symmetric(8, 5))
}

pub fn token_color(kind: TokenKind) -> Color32 {
    match kind {
        TokenKind::Keyword => SYN_KEYWORD(),
        TokenKind::Type => SYN_TYPE(),
        TokenKind::String => SYN_STRING(),
        TokenKind::Number => SYN_NUMBER(),
        TokenKind::Comment => SYN_COMMENT(),
        TokenKind::Heading => SYN_FUNCTION(),
        TokenKind::Plain | TokenKind::Punctuation => TEXT_BODY(),
    }
}

pub fn git_color(status: Option<GitFileStatus>) -> Color32 {
    match status {
        Some(GitFileStatus::Modified) => WARNING(),
        Some(GitFileStatus::Added | GitFileStatus::Untracked) => SUCCESS(),
        Some(GitFileStatus::Deleted) => REMOVED(),
        Some(GitFileStatus::Renamed) => SYN_FUNCTION(),
        None => TEXT_TREE(),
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
    visuals.window_fill = DARK_PANEL_SOLID();
    visuals.extreme_bg_color = DARK_CODE_BOX();
    visuals.faint_bg_color = GLASS_FILL();
    visuals.override_text_color = Some(TEXT_PRIMARY());
    visuals.window_corner_radius = CornerRadius::same(RADIUS_PANEL);
    visuals.window_stroke = Stroke::new(1.0_f32, GLASS_BORDER_BRIGHT());

    let r = CornerRadius::same(RADIUS_CHIP);
    visuals.widgets.noninteractive.corner_radius = r;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(0.8_f32, GLASS_BORDER());
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY());

    visuals.widgets.inactive.corner_radius = r;
    visuals.widgets.inactive.weak_bg_fill = GLASS_FILL_STRONG();
    visuals.widgets.inactive.bg_fill = SCROLL_THUMB();
    visuals.widgets.inactive.bg_stroke = Stroke::new(0.8_f32, GLASS_BORDER());

    visuals.widgets.hovered.corner_radius = r;
    visuals.widgets.hovered.weak_bg_fill = GLASS_FILL_HOVER();
    visuals.widgets.hovered.bg_fill = GLASS_FILL_SELECTED();
    visuals.widgets.hovered.bg_stroke = Stroke::new(0.8_f32, GLASS_BORDER_BRIGHT());

    visuals.widgets.active.corner_radius = r;
    visuals.widgets.active.weak_bg_fill = GLASS_FILL_ACTIVE();
    visuals.widgets.active.bg_fill = ACCENT_PILL_BG();
    visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, PURPLE());

    visuals.widgets.open.corner_radius = r;
    visuals.widgets.open.weak_bg_fill = GLASS_FILL_STRONG();
    visuals.widgets.open.bg_fill = GLASS_FILL_STRONG();
    visuals.widgets.open.bg_stroke = Stroke::new(1.0_f32, PURPLE());

    visuals.selection.bg_fill = SELECTION_BG();
    visuals.selection.stroke = Stroke::new(1.0_f32, PURPLE());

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
        if crate::vscode_theme::is_active() {
            return (BG_BASE(), ACCENT_PILL_BG(), BLUE());
        }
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
        if crate::vscode_theme::is_active() {
            return DARK_PANEL_SOLID();
        }
        match self {
            Self::Twilight => Color32::from_rgb(0x17, 0x19, 0x2B),
            Self::Lagoon => Color32::from_rgb(0x11, 0x23, 0x2F),
            Self::Rosewood => Color32::from_rgb(0x27, 0x1A, 0x27),
        }
    }

    pub fn border_color(self) -> Color32 {
        if crate::vscode_theme::is_active() {
            return GLASS_BORDER();
        }
        match self {
            Self::Twilight => Color32::from_rgb(0x2B, 0x30, 0x48),
            Self::Lagoon => Color32::from_rgb(0x20, 0x39, 0x45),
            Self::Rosewood => Color32::from_rgb(0x40, 0x2B, 0x3A),
        }
    }

    pub fn accent_color(self) -> Color32 {
        if crate::vscode_theme::is_active() {
            return ACCENT_PILL_BG();
        }
        match self {
            Self::Twilight => Color32::from_rgb(0x69, 0x48, 0xE5),
            Self::Lagoon => Color32::from_rgb(0x02, 0x7A, 0x80),
            Self::Rosewood => Color32::from_rgb(0xB4, 0x3B, 0x71),
        }
    }

    pub fn purple_color(self) -> Color32 {
        if crate::vscode_theme::is_active() {
            return PURPLE();
        }
        match self {
            Self::Twilight => Color32::from_rgb(0xB3, 0x9A, 0xFF),
            Self::Lagoon => Color32::from_rgb(0x55, 0xE3, 0xD8),
            Self::Rosewood => Color32::from_rgb(0xFF, 0xA6, 0xCE),
        }
    }

    pub fn end_color(self) -> Color32 {
        self.palette().2
    }

    pub fn warn_color(self) -> Color32 {
        if crate::vscode_theme::is_active() {
            return WARNING();
        }
        match self {
            Self::Twilight => Color32::from_rgb(0xF5, 0xBD, 0x6C),
            Self::Lagoon => Color32::from_rgb(0xF0, 0xC6, 0x74),
            Self::Rosewood => Color32::from_rgb(0xFF, 0xCE, 0x82),
        }
    }
}

/// Re-applies egui's theme visuals with the selected Figma Make preset tokens.
pub fn apply_theme_preset(ctx: &egui::Context, preset: ThemePreset) {
    crate::vscode_theme::deactivate();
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
    visuals.override_text_color = Some(TEXT_PRIMARY());
    visuals.window_corner_radius = CornerRadius::same(RADIUS_PANEL);
    visuals.window_stroke = Stroke::new(1.0_f32, GLASS_BORDER_BRIGHT());

    let r = CornerRadius::same(RADIUS_CHIP);
    visuals.widgets.noninteractive.corner_radius = r;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(0.8_f32, border);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY());

    visuals.widgets.inactive.corner_radius = r;
    visuals.widgets.inactive.weak_bg_fill = rgba(panel.r().saturating_add(10), panel.g().saturating_add(10), panel.b().saturating_add(16), 240);
    visuals.widgets.inactive.bg_fill = SCROLL_THUMB();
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
    visuals.widgets.open.weak_bg_fill = GLASS_FILL_STRONG();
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
    let r = r.min(rect.height() * 0.5).min(rect.width() * 0.5);
    let lerp_c = |a: Color32, b: Color32, t: f32| {
        Color32::from_rgb(
            (a.r() as f32 + (b.r() as f32 - a.r() as f32) * t) as u8,
            (a.g() as f32 + (b.g() as f32 - a.g() as f32) * t) as u8,
            (a.b() as f32 + (b.b() as f32 - a.b() as f32) * t) as u8,
        )
    };
    let top_tint = |c: Color32| {
        Color32::from_rgb(
            c.r().saturating_add(14),
            c.g().saturating_add(14),
            c.b().saturating_add(16),
        )
    };
    let bot_tint = |c: Color32| {
        Color32::from_rgb(
            c.r().saturating_sub(8),
            c.g().saturating_sub(8),
            c.b().saturating_sub(6),
        )
    };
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
    // Dense x-samples around both rounded corners + flat middle span for smooth capsule edges.
    let mut xs: Vec<f32> = Vec::with_capacity(28);
    let corner_steps = 12usize;
    for i in 0..=corner_steps {
        let a = i as f32 / corner_steps as f32;
        xs.push(rect.left() + a * r);
    }
    let mid_l = rect.left() + r;
    let mid_r = rect.right() - r;
    if mid_r > mid_l + 1.0 {
        xs.push(mid_l + (mid_r - mid_l) * 0.5);
    }
    for i in 0..=corner_steps {
        let a = i as f32 / corner_steps as f32;
        xs.push(mid_r + a * r);
    }
    let w = rect.width().max(1.0);
    let mut mesh = egui::Mesh::default();
    for pair in xs.windows(2) {
        let x0 = pair[0];
        let x1 = pair[1];
        if x1 <= x0 {
            continue;
        }
        let t0 = ((x0 - rect.left()) / w).clamp(0.0, 1.0);
        let t1 = ((x1 - rect.left()) / w).clamp(0.0, 1.0);
        let iy0 = inset_y(x0);
        let iy1 = inset_y(x1);
        let col0 = lerp_c(c0, c1, t0);
        let col1 = lerp_c(c0, c1, t1);
        let base = mesh.vertices.len() as u32;
        mesh.colored_vertex(egui::pos2(x0, rect.top() + iy0), top_tint(col0));
        mesh.colored_vertex(egui::pos2(x1, rect.top() + iy1), top_tint(col1));
        mesh.colored_vertex(egui::pos2(x1, rect.bottom() - iy1), bot_tint(col1));
        mesh.colored_vertex(egui::pos2(x0, rect.bottom() - iy0), bot_tint(col0));
        mesh.add_triangle(base, base + 1, base + 2);
        mesh.add_triangle(base, base + 2, base + 3);
    }
    painter.add(egui::Shape::mesh(mesh));
    // Crisp antialiased outer sheen border so rounded corners stay silky at all scales.
    painter.rect_stroke(
        rect,
        CornerRadius::same(radius),
        Stroke::new(0.75_f32, PILL_SHEEN),
        egui::StrokeKind::Inside,
    );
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

static ALPINE_HERO_TEX: Mutex<Option<egui::TextureHandle>> = Mutex::new(None);
const ALPINE_W: usize = 1280;
const ALPINE_H: usize = 220;
const ALPINE_RGB: &[u8] = include_bytes!("../assets/alpine_hero.rgb");

/// Paints a crisp quarter-circle corner cutout so rectangular textures respect rounded card corners.
fn paint_corner_cutout(p: &egui::Painter, rect: Rect, r: f32, bg: Color32) {
    let segs = 10usize;
    let corners = [
        (rect.left_top(), rect.left() + r, rect.top() + r, std::f32::consts::PI, std::f32::consts::FRAC_PI_2 * 3.0),
        (rect.right_top(), rect.right() - r, rect.top() + r, std::f32::consts::FRAC_PI_2 * 3.0, std::f32::consts::TAU),
        (rect.right_bottom(), rect.right() - r, rect.bottom() - r, 0.0, std::f32::consts::FRAC_PI_2),
        (rect.left_bottom(), rect.left() + r, rect.bottom() - r, std::f32::consts::FRAC_PI_2, std::f32::consts::PI),
    ];
    for (outer, cx, cy, a0, a1) in corners {
        let mut pts = Vec::with_capacity(segs + 2);
        pts.push(outer);
        for i in 0..=segs {
            let t = i as f32 / segs as f32;
            let a = a0 + (a1 - a0) * t;
            pts.push(egui::pos2(cx + a.cos() * r, cy + a.sin() * r));
        }
        p.add(egui::Shape::convex_polygon(pts, bg, Stroke::NONE));
    }
}

/// Paints Figma Make's photorealistic twilight alpine hero banner (`alpine_hero.rgb`, zero extra crates)
/// with exact 1:1 height-matched right-anchored framing, seamless theme fade, and true rounded corners.
pub fn paint_alpine_hero(
    ctx: &egui::Context,
    painter: &egui::Painter,
    rect: Rect,
    preset: ThemePreset,
) {
    let p = painter.with_clip_rect(rect);
    let mut guard = ALPINE_HERO_TEX.lock().unwrap();
    if guard.is_none() {
        let img = ColorImage::from_rgb([ALPINE_W, ALPINE_H], ALPINE_RGB);
        *guard = Some(ctx.load_texture("wininfer_alpine_hero_v7", img, egui::TextureOptions::LINEAR));
    }
    let panel = preset.panel_color();
    let window_bg = preset.palette().0;
    p.rect_filled(rect, CornerRadius::same(RADIUS_FOCUS_CARD), panel);
    if let Some(ref tex) = *guard {
        // True object-fit: cover across FULL banner width so mountains span 28%..100% with zero double-fade.
        let src_ar = ALPINE_W as f32 / ALPINE_H as f32; // 6.4
        let dst_ar = rect.width() / rect.height().max(1.0);
        let draw_h = rect.height();
        let draw_w = draw_h * src_ar;
        let (img_rect, uv_rect) = if dst_ar > src_ar {
            // Very wide banner -> stretch horizontally gently via full-width right-anchored cover crop
            let vh = (src_ar / dst_ar).clamp(0.65, 1.0);
            let v0 = (0.48 - vh * 0.5).clamp(0.0, 1.0 - vh);
            (
                rect,
                Rect::from_min_max(egui::pos2(0.0, v0), egui::pos2(1.0, v0 + vh)),
            )
        } else {
            // Standard width -> exact 1:1 height match right-aligned so moon & pines stay razor crisp.
            (
                Rect::from_min_max(egui::pos2(rect.right() - draw_w, rect.top()), rect.right_bottom()),
                Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
            )
        };
        let tint = match preset {
            ThemePreset::Twilight => Color32::WHITE,
            ThemePreset::Lagoon => Color32::from_rgb(0xB8, 0xF2, 0xF0),
            ThemePreset::Rosewood => Color32::from_rgb(0xFF, 0xC8, 0xDC),
        };
        let mut mesh = egui::Mesh::with_texture(tex.id());
        mesh.add_rect_with_uv(img_rect, uv_rect, tint);
        p.add(egui::Shape::mesh(mesh));

        // Keep full 40% left clean in the active theme's panel color (Lagoon/Rosewood/Twilight).
        let fade_end = rect.left() + rect.width() * 0.42;
        let solid = Color32::from_rgba_unmultiplied(panel.r(), panel.g(), panel.b(), 255);
        let clear = Color32::from_rgba_unmultiplied(panel.r(), panel.g(), panel.b(), 0);
        let mut fmesh = egui::Mesh::default();
        fmesh.colored_vertex(egui::pos2(rect.left(), rect.top()), solid);
        fmesh.colored_vertex(egui::pos2(fade_end, rect.top()), clear);
        fmesh.colored_vertex(egui::pos2(fade_end, rect.bottom()), clear);
        fmesh.colored_vertex(egui::pos2(rect.left(), rect.bottom()), solid);
        fmesh.add_triangle(0, 1, 2);
        fmesh.add_triangle(0, 2, 3);
        p.add(egui::Shape::mesh(fmesh));
    }
    // True rounded-corner cutout so sharp rectangular image edges never poke past radius 16.
    paint_corner_cutout(&p, rect, RADIUS_FOCUS_CARD as f32, window_bg);
    // Crisp rounded border on top.
    p.rect_stroke(
        rect,
        CornerRadius::same(RADIUS_FOCUS_CARD),
        Stroke::new(1.0_f32, preset.border_color()),
        egui::StrokeKind::Inside,
    );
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

/// Paints the Explorer Focus 25:00 card using the exact same photorealistic alpine moonlit
/// texture (`alpine_hero.rgb` / `ALPINE_HERO_TEX`) as the Agent Focus hero banner, with zero
/// extra texture memory, theme-matched tinting, bottom vignette, and crisp rounded corners.
pub fn paint_landscape_card(
    ctx: &egui::Context,
    painter: &egui::Painter,
    rect: Rect,
    preset: ThemePreset,
) {
    let p = painter.with_clip_rect(rect);
    let mut guard = ALPINE_HERO_TEX.lock().unwrap();
    if guard.is_none() {
        let img = ColorImage::from_rgb([ALPINE_W, ALPINE_H], ALPINE_RGB);
        *guard = Some(ctx.load_texture("wininfer_alpine_hero_v7", img, egui::TextureOptions::LINEAR));
    }
    let panel = preset.panel_color();
    p.rect_filled(rect, CornerRadius::same(10), panel);
    if let Some(ref tex) = *guard {
        // Compute a cover UV crop centered on the shooting star + moon + misty peaks + pines.
        let focus_u0 = 0.62_f32;
        let focus_u1 = 0.995_f32;
        let crop_ar = ((focus_u1 - focus_u0) * ALPINE_W as f32) / ALPINE_H as f32;
        let dst_ar = rect.width() / rect.height().max(1.0);
        let (u0, u1) = if dst_ar < crop_ar {
            // Narrower card (default 190x116): trim evenly around the moon center (u=0.815).
            let span = (dst_ar * ALPINE_H as f32 / ALPINE_W as f32).clamp(0.18, 0.99);
            let center = 0.815_f32;
            let start = (center - span * 0.5).clamp(0.0, 1.0 - span);
            (start, start + span)
        } else {
            // Wider card (when Explorer is widened): expand leftward smoothly to reveal valley.
            let span = (dst_ar * ALPINE_H as f32 / ALPINE_W as f32).clamp(0.28, 1.0);
            let start = (0.995 - span).clamp(0.0, 1.0 - span);
            (start, start + span)
        };
        let tint = match preset {
            ThemePreset::Twilight => Color32::WHITE,
            ThemePreset::Lagoon => Color32::from_rgb(0xB8, 0xF2, 0xF0),
            ThemePreset::Rosewood => Color32::from_rgb(0xFF, 0xC8, 0xDC),
        };
        let mut mesh = egui::Mesh::with_texture(tex.id());
        mesh.add_rect_with_uv(
            rect,
            Rect::from_min_max(egui::pos2(u0, 0.0), egui::pos2(u1, 1.0)),
            tint,
        );
        p.add(egui::Shape::mesh(mesh));

        // Subtle bottom vignette so the frosted Focus 25:00 pill integrates seamlessly.
        let fade_top = rect.top() + rect.height() * 0.55;
        let clear = Color32::from_rgba_unmultiplied(panel.r(), panel.g(), panel.b(), 0);
        let dark = Color32::from_rgba_unmultiplied(panel.r(), panel.g(), panel.b(), 175);
        let mut vmesh = egui::Mesh::default();
        vmesh.colored_vertex(egui::pos2(rect.left(), fade_top), clear);
        vmesh.colored_vertex(egui::pos2(rect.right(), fade_top), clear);
        vmesh.colored_vertex(egui::pos2(rect.right(), rect.bottom()), dark);
        vmesh.colored_vertex(egui::pos2(rect.left(), rect.bottom()), dark);
        vmesh.add_triangle(0, 1, 2);
        vmesh.add_triangle(0, 2, 3);
        p.add(egui::Shape::mesh(vmesh));
    }
    paint_corner_cutout(&p, rect, 10.0, panel);
    p.rect_stroke(
        rect,
        CornerRadius::same(10),
        Stroke::new(1.0_f32, preset.border_color()),
        egui::StrokeKind::Inside,
    );
}

/// Paints the cached 128x80 atmospheric backdrop matching the selected Figma Make theme.
pub fn paint_backdrop_preset(
    ctx: &egui::Context,
    painter: &egui::Painter,
    rect: Rect,
    preset: ThemePreset,
) {
    if crate::vscode_theme::is_active() {
        painter.rect_filled(rect, 0.0, BG_BASE());
        return;
    }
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
        assert!(contrast_ratio(TEXT_PRIMARY(), DARK_PANEL_SOLID()) >= 4.5);
        assert!(contrast_ratio(ACCENT_PILL_TEXT(), ACCENT_PILL_BG()) >= 4.5);
        assert!(contrast_ratio(SUCCESS_DARK_TEXT, SUCCESS()) >= 4.5);
        assert!(contrast_ratio(SUCCESS(), DARK_PANEL_SOLID()) >= 4.5);
        assert!(contrast_ratio(WARNING(), DARK_PANEL_SOLID()) >= 4.5);
        assert!(contrast_ratio(REMOVED(), DARK_PANEL_SOLID()) >= 4.5);
        assert!(contrast_ratio(TEXT_PRIMARY(), BG_BASE()) >= 4.5);
    }
}