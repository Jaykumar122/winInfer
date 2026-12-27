//! Single source of truth for WinInfer Antigravity app design tokens.
//! Clean obsidian dark surfaces, ultra-subtle hairline borders, crisp off-white typography,
//! and refined electric-indigo accents inspired by the Antigravity app aesthetic.

use eframe::egui::{self, Color32, CornerRadius, FontId, Margin, Rect, Stroke, Vec2};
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
#[allow(dead_code)]
pub fn set_slot(slot: Slot, color: Color32) {
    SLOT_VALUES[slot as usize].store(pack(color), std::sync::atomic::Ordering::Relaxed);
}

/// Restores every palette slot to the built-in Antigravity Obsidian defaults.
#[allow(dead_code)]
pub fn reset_palette() {
    for (i, c) in SLOT_DEFAULTS.iter().enumerate() {
        SLOT_VALUES[i].store(pack(*c), std::sync::atomic::Ordering::Relaxed);
    }
}

static LIGHT_MODE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static CORNER_STYLE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(1);
static UI_SCALE_BITS: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(1.18_f32.to_bits());

pub fn ui_scale() -> f32 {
    f32::from_bits(UI_SCALE_BITS.load(std::sync::atomic::Ordering::Relaxed)).clamp(0.85, 1.50)
}

pub fn set_ui_scale(scale: f32) {
    UI_SCALE_BITS.store(scale.clamp(0.85, 1.50).to_bits(), std::sync::atomic::Ordering::Relaxed);
}

pub fn is_light() -> bool {
    LIGHT_MODE.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn corner_radius_chip() -> u8 {
    match CORNER_STYLE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => 4,
        2 => 12,
        _ => RADIUS_CHIP,
    }
}

pub fn corner_radius_panel() -> u8 {
    match CORNER_STYLE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => 4,
        2 => 16,
        _ => RADIUS_PANEL,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CustomTheme {
    pub bg_base: Color32,
    pub panel: Color32,
    pub card: Color32,
    pub border: Color32,
    pub code_box: Color32,
    pub accent: Color32,
    pub purple: Color32,
    pub text_primary: Color32,
    pub text_muted: Color32,
    pub success: Color32,
    pub warning: Color32,
    pub removed: Color32,
    pub corner_style: u8, // 0=Sharp, 1=Balanced, 2=Rounded
}

impl Default for CustomTheme {
    fn default() -> Self {
        Self::from_preset_mode(ThemePreset::Twilight, ThemeMode::Dark)
    }
}

impl CustomTheme {
    pub fn from_preset_mode(preset: ThemePreset, mode: ThemeMode) -> Self {
        let light = mode.is_light();
        let (base, accent, _) = preset.mode_palette(mode);
        let panel = preset.mode_panel(mode);
        let border = preset.mode_border(mode);
        if light {
            Self {
                bg_base: base,
                panel,
                card: Color32::from_rgb(0xFF, 0xFF, 0xFF),
                border,
                code_box: Color32::from_rgb(
                    base.r().saturating_sub(6),
                    base.g().saturating_sub(6),
                    base.b().saturating_sub(6),
                ),
                accent,
                purple: accent,
                text_primary: Color32::from_rgb(0x18, 0x18, 0x1B),
                text_muted: Color32::from_rgb(0x52, 0x52, 0x5B),
                success: Color32::from_rgb(0x15, 0x80, 0x3D),
                warning: Color32::from_rgb(0xB4, 0x53, 0x09),
                removed: Color32::from_rgb(0xB9, 0x1C, 0x1C),
                corner_style: 1,
            }
        } else {
            Self {
                bg_base: base,
                panel,
                card: Color32::from_rgb(
                    panel.r().saturating_add(7),
                    panel.g().saturating_add(7),
                    panel.b().saturating_add(8),
                ),
                border,
                code_box: Color32::from_rgb(
                    base.r().saturating_add(4),
                    base.g().saturating_add(4),
                    base.b().saturating_add(5),
                ),
                accent,
                purple: preset.purple_color(),
                text_primary: Color32::from_rgb(0xF4, 0xF4, 0xF5),
                text_muted: Color32::from_rgb(0xA1, 0xA1, 0xAA),
                success: Color32::from_rgb(0x34, 0xD3, 0x99),
                warning: Color32::from_rgb(0xFB, 0xBF, 0x24),
                removed: Color32::from_rgb(0xF8, 0x71, 0x71),
                corner_style: 1,
            }
        }
    }
}

pub fn format_hex(c: Color32) -> String {
    format!("#{:02X}{:02X}{:02X}", c.r(), c.g(), c.b())
}

pub fn parse_hex(s: &str) -> Option<Color32> {
    let h = s.trim().trim_start_matches('#');
    if h.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(&h[0..2], 16).ok()?;
    let g = u8::from_str_radix(&h[2..4], 16).ok()?;
    let b = u8::from_str_radix(&h[4..6], 16).ok()?;
    Some(Color32::from_rgb(r, g, b))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThemeMode {
    Dark,
    Light,
}

impl ThemeMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Dark => "Dark",
            Self::Light => "Light",
        }
    }

    pub fn is_light(self) -> bool {
        matches!(self, Self::Light)
    }
}

// ── Mode-aware semantic helpers ────────────────────────────────────────────
pub const WIN_CTRL_HOVER: Color32 = rgba(0xFF, 0xFF, 0xFF, 18);
pub const WIN_CTRL_ACTIVE: Color32 = rgba(0x6E, 0x7B, 0xFF, 52);

pub fn win_ctrl_hover() -> Color32 {
    if is_light() {
        rgba(0x0F, 0x17, 0x2A, 16)
    } else {
        WIN_CTRL_HOVER
    }
}

pub fn win_ctrl_active() -> Color32 {
    if is_light() {
        rgba(0x43, 0x53, 0xE0, 36)
    } else {
        WIN_CTRL_ACTIVE
    }
}

pub fn timeline_line() -> Color32 {
    if is_light() {
        Color32::from_rgb(0xCB, 0xD5, 0xE1)
    } else {
        TIMELINE_LINE
    }
}

pub fn removed_line_bg() -> Color32 {
    if is_light() {
        Color32::from_rgb(0xFE, 0xE2, 0xE2)
    } else {
        REMOVED_LINE_BG
    }
}

pub const SUCCESS_DARK_TEXT: Color32 = Color32::from_rgb(0x06, 0x24, 0x14);
#[allow(dead_code)]
pub const SUCCESS_LINE_BG: Color32 = Color32::from_rgb(0x11, 0x2A, 0x1D);
pub const REMOVED_STRIPE: Color32 = Color32::from_rgb(0xF8, 0x71, 0x71);
pub const REMOVED_LINE_BG: Color32 = Color32::from_rgb(0x2E, 0x19, 0x1C);
pub const CLOSE_HOVER: Color32 = Color32::from_rgb(0xE0, 0x4A, 0x4F);

pub const TIMELINE_LINE: Color32 = Color32::from_rgb(0x2A, 0x2E, 0x3D);
#[allow(dead_code)]
pub const FOCUS_ACCEPT_FG: Color32 = Color32::from_rgb(0x0D, 0x0E, 0x12);
pub const FOCUS_OK_DOT: Color32 = Color32::from_rgb(0x4A, 0xDE, 0x80);

// ── Premium Carbon & Emerald (Default) Palette ─────────────────────────────
palette! {
    BG_BASE = Color32::from_rgb(0x0F, 0x11, 0x15);
    PURPLE = Color32::from_rgb(0x34, 0xD3, 0x99);
    GLASS_FILL = Color32::from_rgb(0x1C, 0x20, 0x29);
    GLASS_FILL_ACTIVE = Color32::from_rgb(0x18, 0x2C, 0x27);
    GLASS_FILL_HOVER = Color32::from_rgb(0x28, 0x2D, 0x3B);
    GLASS_FILL_SELECTED = Color32::from_rgb(0x1B, 0x36, 0x2E);
    GLASS_FILL_STRONG = Color32::from_rgb(0x23, 0x28, 0x34);
    GLASS_BORDER = Color32::from_rgb(0x2E, 0x34, 0x44);
    GLASS_BORDER_BRIGHT = Color32::from_rgb(0x41, 0x4A, 0x60);
    DARK_PANEL_FILL = Color32::from_rgb(0x15, 0x18, 0x1F);
    DARK_CODE_BOX = Color32::from_rgb(0x12, 0x15, 0x1C);
    DARK_RESOURCE_BG = Color32::from_rgb(0x12, 0x15, 0x1C);
    DARK_PANEL_SOLID = Color32::from_rgb(0x15, 0x18, 0x1F);
    DARK_TAB_INACTIVE = Color32::from_rgb(0x12, 0x15, 0x1C);
    DARK_BORDER = Color32::from_rgb(0x2E, 0x34, 0x44);
    DIVIDER_SUBTLE = Color32::from_rgb(0x2E, 0x34, 0x44);
    KEY_BADGE_BG = Color32::from_rgb(0x2C, 0x32, 0x42);
    MINIMAP_BG = Color32::from_rgb(0x12, 0x15, 0x1C);
    SCROLL_THUMB = Color32::from_rgb(0x4A, 0x55, 0x6C);
    TEXT_PRIMARY = Color32::from_rgb(0xF8, 0xFA, 0xFC);
    TEXT_BODY = Color32::from_rgb(0xE2, 0xE8, 0xF0);
    TEXT_TREE = Color32::from_rgb(0xD2, 0xDA, 0xE6);
    TEXT_MUTED = Color32::from_rgb(0xB0, 0xBA, 0xC9);
    TEXT_DIM = Color32::from_rgb(0x8B, 0x96, 0xA8);
    LINE_GUTTER_TEXT = Color32::from_rgb(0x6B, 0x76, 0x8A);
    ACCENT_PILL_BG = Color32::from_rgb(0x04, 0x78, 0x57);
    ACCENT_PILL_TEXT = Color32::from_rgb(0xFF, 0xFF, 0xFF);
    SUCCESS = Color32::from_rgb(0x34, 0xD3, 0x99);
    REMOVED = Color32::from_rgb(0xF8, 0x71, 0x71);
    WARNING = Color32::from_rgb(0xFB, 0xBF, 0x24);
    SELECTION_BG = Color32::from_rgb(0x1B, 0x36, 0x2E);
    SYN_KEYWORD = Color32::from_rgb(0x6E, 0xE7, 0xB7);
    SYN_FUNCTION = Color32::from_rgb(0x93, 0xC5, 0xFD);
    SYN_TYPE = Color32::from_rgb(0x5E, 0xEA, 0xD4);
    SYN_STRING = Color32::from_rgb(0xFD, 0xE6, 0x8A);
    SYN_COMMENT = Color32::from_rgb(0x8B, 0x96, 0xA8);
    SYN_NUMBER = Color32::from_rgb(0xFD, 0xBA, 0x74);
    RAIL_BG = Color32::from_rgb(0x15, 0x18, 0x1F);
    RUN_BG = Color32::from_rgb(0x04, 0x78, 0x57);
    REVIEW_BG = Color32::from_rgb(0x23, 0x28, 0x34);
    BLUE = Color32::from_rgb(0x2D, 0xD4, 0xBF);
}

// ── Radii & spacing ────────────────────────────────────────────────────────
pub const RADIUS_PANEL: u8 = 12;
#[allow(dead_code)]
pub const RADIUS_FOCUS_CARD: u8 = 16;
pub const RADIUS_PILL: u8 = 10;
pub const RADIUS_CHIP: u8 = 8;
pub const TITLE_BAR_H: f32 = 52.0;
pub const LEFT_SIDEBAR_W: f32 = 280.0;
pub const RIGHT_DRAWER_W: f32 = 440.0;

pub fn folder_color(name: &str) -> Color32 {
    match name {
        "crates" | "runtime" => PURPLE(),
        "src" | "context" => Color32::from_rgb(0x5E, 0xEA, 0xD4),
        "docs" | "app" => Color32::from_rgb(0xFD, 0xBA, 0x74),
        "scripts" => Color32::from_rgb(0xF9, 0xA8, 0xD4),
        _ => BLUE(),
    }
}

pub fn file_icon_color(path: &str) -> Color32 {
    let lower = path.to_ascii_lowercase();
    if lower.ends_with(".rs") {
        Color32::from_rgb(0xFB, 0x92, 0x3C)
    } else if lower.ends_with(".html") || lower.ends_with(".htm") {
        Color32::from_rgb(0xF8, 0x71, 0x71)
    } else if lower.ends_with(".js") || lower.ends_with(".ts") || lower.ends_with(".py") {
        Color32::from_rgb(0xFB, 0xBF, 0x24)
    } else if lower.ends_with(".css") || lower.ends_with(".md") {
        BLUE()
    } else if lower.ends_with(".toml") || lower.ends_with(".json") {
        Color32::from_rgb(0x5E, 0xEA, 0xD4)
    } else {
        TEXT_MUTED()
    }
}

pub fn ui_font(size: f32) -> FontId {
    let s = (size * ui_scale()).clamp(11.0, 44.0);
    FontId::proportional(s)
}

pub fn code_font(size: f32) -> FontId {
    let s = (size * ui_scale()).clamp(10.5, 36.0);
    FontId::monospace(s)
}

#[allow(dead_code)]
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
    apply_theme_with_mode(ctx, ThemePreset::Twilight, ThemeMode::Dark);

    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = Vec2::new(8.0, 6.0);
    style.spacing.button_padding = Vec2::new(10.0, 5.0);
    style.spacing.window_margin = Margin::same(14);
    style.spacing.scroll = egui::style::ScrollStyle {
        floating: true,
        bar_width: 6.0,
        handle_min_length: 28.0,
        bar_inner_margin: 2.0,
        bar_outer_margin: 2.0,
        foreground_color: false,
        ..Default::default()
    };
    ctx.set_style(style);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThemePreset {
    /// Carbon Emerald (matte zinc obsidian + rich emerald-jade).
    Twilight,
    /// Graphite Copper (matte charcoal + burnished copper-amber).
    Lagoon,
    /// Velvet Rose (matte plum-zinc + refined wine-rose).
    Rosewood,
}

impl ThemePreset {
    pub fn label(self) -> &'static str {
        match self {
            Self::Twilight => "Emerald",
            Self::Lagoon => "Copper",
            Self::Rosewood => "Rose",
        }
    }

    pub fn mode_palette(self, mode: ThemeMode) -> (Color32, Color32, Color32) {
        if mode.is_light() {
            match self {
                Self::Twilight => (
                    Color32::from_rgb(0xF8, 0xF8, 0xF7),
                    Color32::from_rgb(0x04, 0x78, 0x57),
                    Color32::from_rgb(0x14, 0xB8, 0xA6),
                ),
                Self::Lagoon => (
                    Color32::from_rgb(0xFA, 0xF8, 0xF5),
                    Color32::from_rgb(0xB4, 0x53, 0x09),
                    Color32::from_rgb(0xD9, 0x77, 0x06),
                ),
                Self::Rosewood => (
                    Color32::from_rgb(0xFB, 0xF7, 0xF8),
                    Color32::from_rgb(0x9F, 0x12, 0x39),
                    Color32::from_rgb(0xE1, 0x1D, 0x48),
                ),
            }
        } else {
            self.palette()
        }
    }

    pub fn mode_panel(self, mode: ThemeMode) -> Color32 {
        if mode.is_light() {
            Color32::from_rgb(0xFF, 0xFF, 0xFF)
        } else {
            self.panel_color()
        }
    }

    pub fn mode_border(self, mode: ThemeMode) -> Color32 {
        if mode.is_light() {
            match self {
                Self::Twilight => Color32::from_rgb(0xE4, 0xE4, 0xE7),
                Self::Lagoon => Color32::from_rgb(0xE7, 0xE1, 0xD8),
                Self::Rosewood => Color32::from_rgb(0xEC, 0xDD, 0xE1),
            }
        } else {
            self.border_color()
        }
    }

    pub fn palette(self) -> (Color32, Color32, Color32) {
        match self {
            Self::Twilight => (
                Color32::from_rgb(0x0F, 0x11, 0x15),
                Color32::from_rgb(0x04, 0x78, 0x57),
                Color32::from_rgb(0x2D, 0xD4, 0xBF),
            ),
            Self::Lagoon => (
                Color32::from_rgb(0x11, 0x10, 0x0E),
                Color32::from_rgb(0xB4, 0x53, 0x09),
                Color32::from_rgb(0xF5, 0x9E, 0x0B),
            ),
            Self::Rosewood => (
                Color32::from_rgb(0x13, 0x0F, 0x12),
                Color32::from_rgb(0x9F, 0x12, 0x39),
                Color32::from_rgb(0xFB, 0x71, 0x85),
            ),
        }
    }

    pub fn panel_color(self) -> Color32 {
        match self {
            Self::Twilight => Color32::from_rgb(0x15, 0x18, 0x1F),
            Self::Lagoon => Color32::from_rgb(0x18, 0x15, 0x12),
            Self::Rosewood => Color32::from_rgb(0x1A, 0x14, 0x18),
        }
    }

    pub fn border_color(self) -> Color32 {
        match self {
            Self::Twilight => Color32::from_rgb(0x2E, 0x34, 0x44),
            Self::Lagoon => Color32::from_rgb(0x35, 0x2F, 0x29),
            Self::Rosewood => Color32::from_rgb(0x39, 0x2A, 0x31),
        }
    }

    pub fn accent_color(self) -> Color32 {
        match self {
            Self::Twilight => Color32::from_rgb(0x04, 0x78, 0x57),
            Self::Lagoon => Color32::from_rgb(0xB4, 0x53, 0x09),
            Self::Rosewood => Color32::from_rgb(0x9F, 0x12, 0x39),
        }
    }

    pub fn purple_color(self) -> Color32 {
        match self {
            Self::Twilight => Color32::from_rgb(0x34, 0xD3, 0x99),
            Self::Lagoon => Color32::from_rgb(0xF5, 0x9E, 0x0B),
            Self::Rosewood => Color32::from_rgb(0xFB, 0x71, 0x85),
        }
    }

    pub fn warn_color(self) -> Color32 {
        match self {
            Self::Twilight => Color32::from_rgb(0xFB, 0xBF, 0x24),
            Self::Lagoon => Color32::from_rgb(0xF5, 0xC4, 0x51),
            Self::Rosewood => Color32::from_rgb(0xFD, 0xBA, 0x74),
        }
    }
}

/// Applies the selected theme preset keeping the current Dark/Light mode.
#[allow(dead_code)]
pub fn apply_theme_preset(ctx: &egui::Context, preset: ThemePreset) {
    let mode = if is_light() { ThemeMode::Light } else { ThemeMode::Dark };
    apply_theme_with_mode(ctx, preset, mode);
}

/// Applies the selected Antigravity theme preset and Dark/Light mode across all runtime slots.
pub fn apply_theme_with_mode(ctx: &egui::Context, preset: ThemePreset, mode: ThemeMode) {
    apply_theme_custom(ctx, preset, mode, None);
}

/// Applies preset + mode, optionally overriding every core palette token and corner style.
pub fn apply_theme_custom(
    ctx: &egui::Context,
    preset: ThemePreset,
    mode: ThemeMode,
    custom: Option<&CustomTheme>,
) {
    let light = mode.is_light();
    LIGHT_MODE.store(light, std::sync::atomic::Ordering::Relaxed);
    CORNER_STYLE.store(
        custom.map_or(1, |c| c.corner_style.min(2)),
        std::sync::atomic::Ordering::Relaxed,
    );

    let (mut base, mut accent, bright_end) = preset.mode_palette(mode);
    let mut panel = preset.mode_panel(mode);
    let mut border = preset.mode_border(mode);
    let mut purple = if light { accent } else { preset.purple_color() };
    let mut override_card = None;
    let mut override_code_box = None;
    if let Some(ct) = custom {
        base = ct.bg_base;
        panel = ct.panel;
        border = ct.border;
        accent = ct.accent;
        purple = ct.purple;
        override_card = Some(ct.card);
        override_code_box = Some(ct.code_box);
    }

    let (border_bright, card, strong, hover, code_box, wash_active, wash_sel) = if light {
        let bb = Color32::from_rgb(
            border.r().saturating_sub(24),
            border.g().saturating_sub(22),
            border.b().saturating_sub(18),
        );
        let c = Color32::from_rgb(0xFF, 0xFF, 0xFF);
        let st = Color32::from_rgb(0xF4, 0xF4, 0xF5);
        let hov = Color32::from_rgb(0xEC, 0xEE, 0xEE);
        let cb = Color32::from_rgb(0xF4, 0xF4, 0xF3);
        let wa = Color32::from_rgb(
            ((255u16 * 88 + accent.r() as u16 * 12) / 100) as u8,
            ((255u16 * 88 + accent.g() as u16 * 12) / 100) as u8,
            ((255u16 * 88 + accent.b() as u16 * 12) / 100) as u8,
        );
        let ws = Color32::from_rgb(
            ((255u16 * 84 + accent.r() as u16 * 16) / 100) as u8,
            ((255u16 * 84 + accent.g() as u16 * 16) / 100) as u8,
            ((255u16 * 84 + accent.b() as u16 * 16) / 100) as u8,
        );
        (bb, c, st, hov, cb, wa, ws)
    } else {
        let bb = Color32::from_rgb(
            border.r().saturating_add(16),
            border.g().saturating_add(16),
            border.b().saturating_add(22),
        );
        let c = Color32::from_rgb(
            panel.r().saturating_add(4),
            panel.g().saturating_add(4),
            panel.b().saturating_add(6),
        );
        let st = Color32::from_rgb(
            panel.r().saturating_add(9),
            panel.g().saturating_add(9),
            panel.b().saturating_add(13),
        );
        let hov = Color32::from_rgb(
            panel.r().saturating_add(13),
            panel.g().saturating_add(14),
            panel.b().saturating_add(19),
        );
        let cb = Color32::from_rgb(
            base.r().saturating_add(3),
            base.g().saturating_add(3),
            base.b().saturating_add(5),
        );
        let wa = Color32::from_rgb(
            ((panel.r() as u16 * 86 + accent.r() as u16 * 14) / 100) as u8,
            ((panel.g() as u16 * 86 + accent.g() as u16 * 14) / 100) as u8,
            ((panel.b() as u16 * 86 + accent.b() as u16 * 14) / 100) as u8,
        );
        let ws = Color32::from_rgb(
            ((panel.r() as u16 * 80 + accent.r() as u16 * 20) / 100) as u8,
            ((panel.g() as u16 * 80 + accent.g() as u16 * 20) / 100) as u8,
            ((panel.b() as u16 * 80 + accent.b() as u16 * 20) / 100) as u8,
        );
        (bb, c, st, hov, cb, wa, ws)
    };

    let card = override_card.unwrap_or(card);
    let code_box = override_code_box.unwrap_or(code_box);

    set_slot(Slot::BG_BASE, base);
    set_slot(Slot::DARK_PANEL_FILL, panel);
    set_slot(Slot::DARK_PANEL_SOLID, panel);
    set_slot(Slot::RAIL_BG, panel);
    set_slot(Slot::DARK_TAB_INACTIVE, code_box);
    set_slot(Slot::DARK_CODE_BOX, code_box);
    set_slot(Slot::DARK_RESOURCE_BG, code_box);
    set_slot(Slot::MINIMAP_BG, code_box);
    set_slot(Slot::GLASS_FILL, card);
    set_slot(Slot::GLASS_FILL_STRONG, strong);
    set_slot(Slot::GLASS_FILL_HOVER, hover);
    set_slot(Slot::GLASS_FILL_ACTIVE, wash_active);
    set_slot(Slot::GLASS_FILL_SELECTED, wash_sel);
    set_slot(Slot::REVIEW_BG, strong);
    set_slot(Slot::GLASS_BORDER, border);
    set_slot(Slot::DARK_BORDER, border);
    set_slot(Slot::DIVIDER_SUBTLE, border);
    set_slot(Slot::GLASS_BORDER_BRIGHT, border_bright);
    set_slot(Slot::ACCENT_PILL_BG, accent);
    set_slot(Slot::RUN_BG, accent);
    set_slot(Slot::PURPLE, purple);
    set_slot(Slot::BLUE, bright_end);
    set_slot(Slot::SELECTION_BG, wash_sel);

    if light {
        set_slot(Slot::KEY_BADGE_BG, Color32::from_rgb(0xE4, 0xE7, 0xEC));
        set_slot(Slot::SCROLL_THUMB, Color32::from_rgb(0xC2, 0xC9, 0xD4));
        set_slot(Slot::TEXT_PRIMARY, Color32::from_rgb(0x1E, 0x29, 0x3B));
        set_slot(Slot::TEXT_BODY, Color32::from_rgb(0x33, 0x41, 0x55));
        set_slot(Slot::TEXT_TREE, Color32::from_rgb(0x47, 0x55, 0x69));
        set_slot(Slot::TEXT_MUTED, Color32::from_rgb(0x52, 0x60, 0x72));
        set_slot(Slot::TEXT_DIM, Color32::from_rgb(0x64, 0x74, 0x8B));
        set_slot(Slot::LINE_GUTTER_TEXT, Color32::from_rgb(0x8E, 0x99, 0xA8));
        set_slot(Slot::ACCENT_PILL_TEXT, Color32::from_rgb(0xFF, 0xFF, 0xFF));
        set_slot(Slot::SUCCESS, Color32::from_rgb(0x15, 0x80, 0x3D));
        set_slot(Slot::REMOVED, Color32::from_rgb(0xB9, 0x1C, 0x1C));
        set_slot(Slot::WARNING, Color32::from_rgb(0xB4, 0x53, 0x09));
        set_slot(Slot::SYN_KEYWORD, Color32::from_rgb(0x04, 0x78, 0x57));
        set_slot(Slot::SYN_FUNCTION, Color32::from_rgb(0x0F, 0x76, 0x6E));
        set_slot(Slot::SYN_TYPE, Color32::from_rgb(0x11, 0x5E, 0x59));
        set_slot(Slot::SYN_STRING, Color32::from_rgb(0x92, 0x40, 0x0E));
        set_slot(Slot::SYN_COMMENT, Color32::from_rgb(0x64, 0x74, 0x8B));
        set_slot(Slot::SYN_NUMBER, Color32::from_rgb(0xC2, 0x41, 0x0C));
    } else {
        set_slot(Slot::KEY_BADGE_BG, Color32::from_rgb(0x2C, 0x32, 0x42));
        set_slot(Slot::SCROLL_THUMB, Color32::from_rgb(0x4A, 0x55, 0x6C));
        set_slot(Slot::TEXT_PRIMARY, Color32::from_rgb(0xF8, 0xFA, 0xFC));
        set_slot(Slot::TEXT_BODY, Color32::from_rgb(0xE2, 0xE8, 0xF0));
        set_slot(Slot::TEXT_TREE, Color32::from_rgb(0xD2, 0xDA, 0xE6));
        set_slot(Slot::TEXT_MUTED, Color32::from_rgb(0xB0, 0xBA, 0xC9));
        set_slot(Slot::TEXT_DIM, Color32::from_rgb(0x8B, 0x96, 0xA8));
        set_slot(Slot::LINE_GUTTER_TEXT, Color32::from_rgb(0x6B, 0x76, 0x8A));
        set_slot(Slot::ACCENT_PILL_TEXT, Color32::from_rgb(0xFF, 0xFF, 0xFF));
        set_slot(Slot::SUCCESS, Color32::from_rgb(0x34, 0xD3, 0x99));
        set_slot(Slot::REMOVED, Color32::from_rgb(0xF8, 0x71, 0x71));
        set_slot(Slot::WARNING, Color32::from_rgb(0xFB, 0xBF, 0x24));
        set_slot(Slot::SYN_KEYWORD, Color32::from_rgb(0x6E, 0xE7, 0xB7));
        set_slot(Slot::SYN_FUNCTION, Color32::from_rgb(0x93, 0xC5, 0xFD));
        set_slot(Slot::SYN_TYPE, Color32::from_rgb(0x5E, 0xEA, 0xD4));
        set_slot(Slot::SYN_STRING, Color32::from_rgb(0xFD, 0xE6, 0x8A));
        set_slot(Slot::SYN_COMMENT, Color32::from_rgb(0x8B, 0x96, 0xA8));
        set_slot(Slot::SYN_NUMBER, Color32::from_rgb(0xFD, 0xBA, 0x74));
    }

    if let Some(ct) = custom {
        set_slot(Slot::TEXT_PRIMARY, ct.text_primary);
        set_slot(Slot::TEXT_MUTED, ct.text_muted);
        set_slot(Slot::SUCCESS, ct.success);
        set_slot(Slot::WARNING, ct.warning);
        set_slot(Slot::REMOVED, ct.removed);
    }

    let mut visuals = if light { egui::Visuals::light() } else { egui::Visuals::dark() };
    visuals.panel_fill = Color32::TRANSPARENT;
    visuals.window_fill = panel;
    visuals.extreme_bg_color = code_box;
    visuals.faint_bg_color = card;
    visuals.override_text_color = Some(TEXT_PRIMARY());
    visuals.window_corner_radius = CornerRadius::same(corner_radius_panel());
    visuals.window_stroke = Stroke::new(1.0_f32, border_bright);

    let r = CornerRadius::same(corner_radius_chip());
    visuals.widgets.noninteractive.corner_radius = r;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(0.8_f32, border);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY());

    visuals.widgets.inactive.corner_radius = r;
    visuals.widgets.inactive.weak_bg_fill = strong;
    visuals.widgets.inactive.bg_fill = SCROLL_THUMB();
    visuals.widgets.inactive.bg_stroke = Stroke::new(0.7_f32, border);

    visuals.widgets.hovered.corner_radius = r;
    visuals.widgets.hovered.weak_bg_fill = hover;
    visuals.widgets.hovered.bg_fill = wash_active;
    visuals.widgets.hovered.bg_stroke = Stroke::new(0.8_f32, border_bright);

    visuals.widgets.active.corner_radius = r;
    visuals.widgets.active.weak_bg_fill = wash_active;
    visuals.widgets.active.bg_fill = accent;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, purple);

    visuals.widgets.open.corner_radius = r;
    visuals.widgets.open.weak_bg_fill = strong;
    visuals.widgets.open.bg_fill = panel;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0_f32, purple);

    visuals.selection.bg_fill = wash_sel;
    visuals.selection.stroke = Stroke::new(1.0_f32, purple);

    let active_egui_theme = if light { egui::Theme::Light } else { egui::Theme::Dark };
    ctx.set_theme(active_egui_theme);
    ctx.set_visuals_of(egui::Theme::Dark, visuals.clone());
    ctx.set_visuals_of(egui::Theme::Light, visuals);
    ctx.all_styles_mut(|style| {
        style.spacing.item_spacing = Vec2::new(8.0, 6.0);
        style.spacing.button_padding = Vec2::new(10.0, 5.0);
        style.spacing.window_margin = Margin::same(14);
        style.spacing.scroll = egui::style::ScrollStyle {
            floating: true,
            bar_width: 6.0,
            handle_min_length: 28.0,
            bar_inner_margin: 2.0,
            bar_outer_margin: 2.0,
            foreground_color: false,
            dormant_background_opacity: 0.0,
            active_background_opacity: 0.0,
            interact_background_opacity: 0.14,
            dormant_handle_opacity: 0.22,
            active_handle_opacity: 0.55,
            interact_handle_opacity: 0.85,
            ..Default::default()
        };
    });
}

pub fn specular_top() -> Color32 {
    if is_light() {
        rgba(0xFF, 0xFF, 0xFF, 190)
    } else {
        rgba(0xFF, 0xFF, 0xFF, 24)
    }
}

pub fn shadow_soft() -> Color32 {
    if is_light() {
        rgba(0x0F, 0x17, 0x2A, 16)
    } else {
        rgba(0x00, 0x00, 0x00, 92)
    }
}

pub fn hairline_subtle() -> Color32 {
    if is_light() {
        rgba(0x0F, 0x17, 0x2A, 16)
    } else {
        rgba(0xFF, 0xFF, 0xFF, 15)
    }
}

pub fn hairline_bright() -> Color32 {
    if is_light() {
        rgba(0x0F, 0x17, 0x2A, 32)
    } else {
        rgba(0xFF, 0xFF, 0xFF, 28)
    }
}

/// Paints silky translucent theme-tinted ribbon waves and a soft central halo across the hero.
pub fn paint_hero_ribbons(painter: &egui::Painter, rect: Rect, accent: Color32, secondary: Color32) {
    let a = if is_light() { 1.0_f32 } else { 0.85_f32 };
    let w = rect.width();
    let h = rect.height().min(460.0);
    let y0 = rect.top();
    let steps = 48usize;

    // Soft central ambient glow behind the hero emblem & headline
    let halo_c = egui::pos2(rect.center().x, y0 + h * 0.42);
    let halo_r = w.min(h).max(240.0) * 0.70;
    for (k, op) in [(1.0_f32, 0.020_f32), (0.68, 0.028), (0.42, 0.036)] {
        painter.circle_filled(halo_c, halo_r * k, secondary.gamma_multiply(op * a));
    }

    let bands: [(f32, f32, f32, f32, Color32, f32); 4] = [
        (0.46, -0.34, 0.22, 58.0, accent, 0.068),
        (0.30, 0.26, -0.18, 46.0, secondary, 0.056),
        (0.58, -0.22, 0.32, 38.0, accent, 0.048),
        (0.40, 0.14, -0.14, 22.0, secondary, 0.072),
    ];

    for (base_yf, amp1, amp2, half_t, col, op) in bands {
        let mut mesh = egui::epaint::Mesh::default();
        let mut top_pts = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            let t = i as f32 / steps as f32;
            let x = rect.left() + t * w;
            let wave = (t * std::f32::consts::PI * 1.45 - 0.5).sin() * amp1
                + (t * std::f32::consts::PI * 2.6 + 0.8).cos() * amp2 * 0.45;
            let taper = (t * std::f32::consts::PI).sin().clamp(0.10, 1.0);
            let cy = y0 + h * (base_yf + wave * 0.42);
            let thick = half_t * (0.40 + 0.60 * taper);
            let c_top = col.gamma_multiply(op * taper * a);
            let c_bot = col.gamma_multiply(op * 0.18 * taper * a);
            let top = egui::pos2(x, cy - thick);
            let bot = egui::pos2(x, cy + thick);
            top_pts.push(top);
            let idx = mesh.vertices.len() as u32;
            mesh.colored_vertex(top, c_top);
            mesh.colored_vertex(bot, c_bot);
            if i > 0 {
                mesh.add_triangle(idx - 2, idx - 1, idx);
                mesh.add_triangle(idx - 1, idx + 1, idx);
            }
        }
        painter.add(egui::Shape::mesh(mesh));
        painter.add(egui::Shape::line(top_pts, Stroke::new(1.1_f32, col.gamma_multiply(op * 1.45 * a))));
    }
}

/// Paints a soft, multi-layer ambient aurora wash behind a canvas (subtle modern depth).
pub fn paint_ambient_aura(painter: &egui::Painter, rect: Rect, accent: Color32, secondary: Color32) {
    let alpha_scale = if is_light() { 0.20_f32 } else { 0.85_f32 };
    let r1 = rect.width().min(rect.height()).max(260.0) * 0.58;
    let c1 = egui::pos2(rect.center().x - rect.width() * 0.16, rect.top() + rect.height() * 0.18);
    let c2 = egui::pos2(rect.center().x + rect.width() * 0.18, rect.top() + rect.height() * 0.24);
    for (k, frac) in [(1.0_f32, 0.014_f32), (0.72, 0.018), (0.48, 0.022), (0.28, 0.026)] {
        painter.circle_filled(c1, r1 * k, accent.gamma_multiply(frac * alpha_scale));
        painter.circle_filled(c2, r1 * 0.85 * k, secondary.gamma_multiply(frac * 0.78 * alpha_scale));
    }
}

/// Loads crisp static Regular Windows UI font (`segoeui.ttf`) + `CascadiaMono.ttf`.
/// Prefers static `segoeui.ttf` over `SegUIVar.ttf` because egui's rasterizer renders
/// variable fonts at an overly heavy/dark weight.
pub fn install_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    let ui_path = if std::path::Path::new(r"C:\Windows\Fonts\segoeui.ttf").exists() {
        r"C:\Windows\Fonts\segoeui.ttf"
    } else {
        r"C:\Windows\Fonts\SegUIVar.ttf"
    };
    if let Ok(bytes) = std::fs::read(ui_path) {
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

/// Paints a flat color-theme swatch.
#[allow(dead_code)]
pub fn paint_theme_swatch(painter: &egui::Painter, rect: Rect, preset: ThemePreset) {
    painter.rect_filled(rect, CornerRadius::same(6), preset.accent_color());
    painter.rect_stroke(
        rect,
        CornerRadius::same(6),
        Stroke::new(0.8_f32, GLASS_BORDER_BRIGHT()),
        egui::StrokeKind::Inside,
    );
}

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
        // Dark mode defaults
        assert!(contrast_ratio(TEXT_PRIMARY(), DARK_PANEL_SOLID()) >= 4.5);
        assert!(contrast_ratio(ACCENT_PILL_TEXT(), ACCENT_PILL_BG()) >= 4.5);
        assert!(contrast_ratio(SUCCESS_DARK_TEXT, SUCCESS()) >= 4.5);
        assert!(contrast_ratio(SUCCESS(), DARK_PANEL_SOLID()) >= 4.5);
        assert!(contrast_ratio(WARNING(), DARK_PANEL_SOLID()) >= 4.5);
        assert!(contrast_ratio(REMOVED(), DARK_PANEL_SOLID()) >= 4.5);
        assert!(contrast_ratio(TEXT_PRIMARY(), BG_BASE()) >= 4.5);
        // Light mode contrast check
        let ctx = egui::Context::default();
        apply_theme_with_mode(&ctx, ThemePreset::Twilight, ThemeMode::Light);
        assert!(contrast_ratio(TEXT_PRIMARY(), DARK_PANEL_SOLID()) >= 4.5);
        assert!(contrast_ratio(TEXT_PRIMARY(), BG_BASE()) >= 4.5);
        assert!(contrast_ratio(TEXT_MUTED(), DARK_PANEL_SOLID()) >= 4.5);
        assert!(contrast_ratio(ACCENT_PILL_TEXT(), ACCENT_PILL_BG()) >= 4.5);
        assert!(contrast_ratio(SUCCESS(), DARK_PANEL_SOLID()) >= 4.5);
        assert!(contrast_ratio(WARNING(), DARK_PANEL_SOLID()) >= 4.5);
        assert!(contrast_ratio(REMOVED(), DARK_PANEL_SOLID()) >= 4.5);
        apply_theme_with_mode(&ctx, ThemePreset::Twilight, ThemeMode::Dark);
    }
}
