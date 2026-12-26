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
                    base.g().saturating_sub(5),
                    base.b().saturating_sub(4),
                ),
                accent,
                purple: accent,
                text_primary: Color32::from_rgb(0x11, 0x18, 0x27),
                text_muted: Color32::from_rgb(0x52, 0x5F, 0x75),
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
                    panel.r().saturating_add(4),
                    panel.g().saturating_add(4),
                    panel.b().saturating_add(6),
                ),
                border,
                code_box: Color32::from_rgb(
                    base.r().saturating_add(3),
                    base.g().saturating_add(3),
                    base.b().saturating_add(5),
                ),
                accent,
                purple: preset.purple_color(),
                text_primary: Color32::from_rgb(0xF0, 0xF2, 0xF7),
                text_muted: Color32::from_rgb(0x8E, 0x95, 0xA8),
                success: Color32::from_rgb(0x4A, 0xDE, 0x80),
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

// ── Antigravity Obsidian (Default) Palette ─────────────────────────────────
palette! {
    BG_BASE = Color32::from_rgb(0x0D, 0x0E, 0x12);
    PURPLE = Color32::from_rgb(0x8B, 0x9B, 0xFF);
    GLASS_FILL = Color32::from_rgb(0x15, 0x17, 0x1E);
    GLASS_FILL_ACTIVE = Color32::from_rgb(0x1F, 0x24, 0x3D);
    GLASS_FILL_HOVER = Color32::from_rgb(0x1E, 0x21, 0x2B);
    GLASS_FILL_SELECTED = Color32::from_rgb(0x22, 0x27, 0x40);
    GLASS_FILL_STRONG = Color32::from_rgb(0x1B, 0x1D, 0x26);
    GLASS_BORDER = Color32::from_rgb(0x23, 0x26, 0x33);
    GLASS_BORDER_BRIGHT = Color32::from_rgb(0x32, 0x37, 0x4A);
    DARK_PANEL_FILL = Color32::from_rgb(0x13, 0x14, 0x19);
    DARK_CODE_BOX = Color32::from_rgb(0x0F, 0x10, 0x15);
    DARK_RESOURCE_BG = Color32::from_rgb(0x10, 0x12, 0x18);
    DARK_PANEL_SOLID = Color32::from_rgb(0x13, 0x14, 0x19);
    DARK_TAB_INACTIVE = Color32::from_rgb(0x10, 0x11, 0x16);
    DARK_BORDER = Color32::from_rgb(0x23, 0x26, 0x33);
    DIVIDER_SUBTLE = Color32::from_rgb(0x1E, 0x21, 0x2C);
    KEY_BADGE_BG = Color32::from_rgb(0x22, 0x25, 0x31);
    MINIMAP_BG = Color32::from_rgb(0x0F, 0x10, 0x15);
    SCROLL_THUMB = Color32::from_rgb(0x34, 0x39, 0x4B);
    TEXT_PRIMARY = Color32::from_rgb(0xF0, 0xF2, 0xF7);
    TEXT_BODY = Color32::from_rgb(0xCF, 0xD4, 0xE2);
    TEXT_TREE = Color32::from_rgb(0xC3, 0xC8, 0xD8);
    TEXT_MUTED = Color32::from_rgb(0x8E, 0x95, 0xA8);
    TEXT_DIM = Color32::from_rgb(0x63, 0x6A, 0x7E);
    LINE_GUTTER_TEXT = Color32::from_rgb(0x55, 0x5C, 0x70);
    ACCENT_PILL_BG = Color32::from_rgb(0x4F, 0x5F, 0xE8);
    ACCENT_PILL_TEXT = Color32::from_rgb(0xFF, 0xFF, 0xFF);
    SUCCESS = Color32::from_rgb(0x4A, 0xDE, 0x80);
    REMOVED = Color32::from_rgb(0xF8, 0x71, 0x71);
    WARNING = Color32::from_rgb(0xFB, 0xBF, 0x24);
    SELECTION_BG = Color32::from_rgb(0x2D, 0x37, 0x64);
    SYN_KEYWORD = Color32::from_rgb(0xA5, 0xB4, 0xFC);
    SYN_FUNCTION = Color32::from_rgb(0x7D, 0xD3, 0xFC);
    SYN_TYPE = Color32::from_rgb(0x5E, 0xEA, 0xD4);
    SYN_STRING = Color32::from_rgb(0x86, 0xEF, 0xAC);
    SYN_COMMENT = Color32::from_rgb(0x64, 0x70, 0x87);
    SYN_NUMBER = Color32::from_rgb(0xFD, 0xBA, 0x74);
    RAIL_BG = Color32::from_rgb(0x13, 0x14, 0x19);
    RUN_BG = Color32::from_rgb(0x4F, 0x5F, 0xE8);
    REVIEW_BG = Color32::from_rgb(0x1B, 0x1D, 0x26);
    BLUE = Color32::from_rgb(0x60, 0xA5, 0xFA);
}

// ── Radii & spacing ────────────────────────────────────────────────────────
pub const RADIUS_PANEL: u8 = 12;
#[allow(dead_code)]
pub const RADIUS_FOCUS_CARD: u8 = 16;
pub const RADIUS_PILL: u8 = 10;
pub const RADIUS_CHIP: u8 = 8;
pub const TITLE_BAR_H: f32 = 46.0;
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
    FontId::proportional(size)
}

pub fn code_font(size: f32) -> FontId {
    FontId::monospace(size)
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
    /// Antigravity Obsidian (deep neutral dark + electric indigo).
    Twilight,
    /// Midnight Slate (cool deep slate + soft cyan-teal).
    Lagoon,
    /// Warm Graphite (graphite dark + soft iris-rose).
    Rosewood,
}

impl ThemePreset {
    pub fn label(self) -> &'static str {
        match self {
            Self::Twilight => "Obsidian",
            Self::Lagoon => "Slate",
            Self::Rosewood => "Dusk",
        }
    }

    pub fn mode_palette(self, mode: ThemeMode) -> (Color32, Color32, Color32) {
        if mode.is_light() {
            match self {
                Self::Twilight => (
                    Color32::from_rgb(0xF4, 0xF5, 0xF9),
                    Color32::from_rgb(0x43, 0x53, 0xE0),
                    Color32::from_rgb(0x25, 0x63, 0xEB),
                ),
                Self::Lagoon => (
                    Color32::from_rgb(0xF2, 0xF6, 0xF8),
                    Color32::from_rgb(0x0E, 0x74, 0x90),
                    Color32::from_rgb(0x02, 0x84, 0xC7),
                ),
                Self::Rosewood => (
                    Color32::from_rgb(0xF6, 0xF3, 0xF8),
                    Color32::from_rgb(0x6D, 0x28, 0xD9),
                    Color32::from_rgb(0x7C, 0x3A, 0xED),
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
                Self::Twilight => Color32::from_rgb(0xDC, 0xE0, 0xEC),
                Self::Lagoon => Color32::from_rgb(0xD3, 0xE0, 0xE6),
                Self::Rosewood => Color32::from_rgb(0xE2, 0xDA, 0xEC),
            }
        } else {
            self.border_color()
        }
    }

    pub fn palette(self) -> (Color32, Color32, Color32) {
        match self {
            Self::Twilight => (
                Color32::from_rgb(0x0D, 0x0E, 0x12),
                Color32::from_rgb(0x4F, 0x5F, 0xE8),
                Color32::from_rgb(0x60, 0xA5, 0xFA),
            ),
            Self::Lagoon => (
                Color32::from_rgb(0x0B, 0x10, 0x14),
                Color32::from_rgb(0x1D, 0x7A, 0x8A),
                Color32::from_rgb(0x38, 0xBD, 0xF8),
            ),
            Self::Rosewood => (
                Color32::from_rgb(0x11, 0x0E, 0x14),
                Color32::from_rgb(0x7C, 0x4D, 0xB8),
                Color32::from_rgb(0xC0, 0x84, 0xFC),
            ),
        }
    }

    pub fn panel_color(self) -> Color32 {
        match self {
            Self::Twilight => Color32::from_rgb(0x13, 0x14, 0x19),
            Self::Lagoon => Color32::from_rgb(0x11, 0x17, 0x1D),
            Self::Rosewood => Color32::from_rgb(0x17, 0x13, 0x1C),
        }
    }

    pub fn border_color(self) -> Color32 {
        match self {
            Self::Twilight => Color32::from_rgb(0x23, 0x26, 0x33),
            Self::Lagoon => Color32::from_rgb(0x1E, 0x29, 0x33),
            Self::Rosewood => Color32::from_rgb(0x2B, 0x23, 0x35),
        }
    }

    pub fn accent_color(self) -> Color32 {
        match self {
            Self::Twilight => Color32::from_rgb(0x4F, 0x5F, 0xE8),
            Self::Lagoon => Color32::from_rgb(0x1D, 0x7A, 0x8A),
            Self::Rosewood => Color32::from_rgb(0x7C, 0x4D, 0xB8),
        }
    }

    pub fn purple_color(self) -> Color32 {
        match self {
            Self::Twilight => Color32::from_rgb(0x8B, 0x9B, 0xFF),
            Self::Lagoon => Color32::from_rgb(0x5E, 0xEA, 0xD4),
            Self::Rosewood => Color32::from_rgb(0xC0, 0x84, 0xFC),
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
        let st = Color32::from_rgb(0xEE, 0xF1, 0xF7);
        let hov = Color32::from_rgb(0xE8, 0xEC, 0xF5);
        let cb = Color32::from_rgb(
            base.r().saturating_sub(6),
            base.g().saturating_sub(5),
            base.b().saturating_sub(4),
        );
        let wa = Color32::from_rgb(
            ((255u16 * 84 + accent.r() as u16 * 16) / 100) as u8,
            ((255u16 * 84 + accent.g() as u16 * 16) / 100) as u8,
            ((255u16 * 84 + accent.b() as u16 * 16) / 100) as u8,
        );
        let ws = Color32::from_rgb(
            ((255u16 * 78 + accent.r() as u16 * 22) / 100) as u8,
            ((255u16 * 78 + accent.g() as u16 * 22) / 100) as u8,
            ((255u16 * 78 + accent.b() as u16 * 22) / 100) as u8,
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
            ((panel.r() as u16 * 80 + accent.r() as u16 * 20) / 100) as u8,
            ((panel.g() as u16 * 80 + accent.g() as u16 * 20) / 100) as u8,
            ((panel.b() as u16 * 80 + accent.b() as u16 * 20) / 100) as u8,
        );
        let ws = Color32::from_rgb(
            ((panel.r() as u16 * 72 + accent.r() as u16 * 28) / 100) as u8,
            ((panel.g() as u16 * 72 + accent.g() as u16 * 28) / 100) as u8,
            ((panel.b() as u16 * 72 + accent.b() as u16 * 28) / 100) as u8,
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
        set_slot(Slot::KEY_BADGE_BG, Color32::from_rgb(0xE6, 0xEA, 0xF2));
        set_slot(Slot::SCROLL_THUMB, Color32::from_rgb(0xC0, 0xC8, 0xD8));
        set_slot(Slot::TEXT_PRIMARY, Color32::from_rgb(0x11, 0x18, 0x27));
        set_slot(Slot::TEXT_BODY, Color32::from_rgb(0x26, 0x30, 0x42));
        set_slot(Slot::TEXT_TREE, Color32::from_rgb(0x33, 0x41, 0x55));
        set_slot(Slot::TEXT_MUTED, Color32::from_rgb(0x52, 0x5F, 0x75));
        set_slot(Slot::TEXT_DIM, Color32::from_rgb(0x64, 0x74, 0x8B));
        set_slot(Slot::LINE_GUTTER_TEXT, Color32::from_rgb(0x7C, 0x89, 0x9E));
        set_slot(Slot::ACCENT_PILL_TEXT, Color32::from_rgb(0xFF, 0xFF, 0xFF));
        set_slot(Slot::SUCCESS, Color32::from_rgb(0x15, 0x80, 0x3D));
        set_slot(Slot::REMOVED, Color32::from_rgb(0xB9, 0x1C, 0x1C));
        set_slot(Slot::WARNING, Color32::from_rgb(0xB4, 0x53, 0x09));
        set_slot(Slot::SYN_KEYWORD, Color32::from_rgb(0x43, 0x38, 0xCA));
        set_slot(Slot::SYN_FUNCTION, Color32::from_rgb(0x03, 0x69, 0xA1));
        set_slot(Slot::SYN_TYPE, Color32::from_rgb(0x0F, 0x76, 0x6E));
        set_slot(Slot::SYN_STRING, Color32::from_rgb(0x15, 0x80, 0x3D));
        set_slot(Slot::SYN_COMMENT, Color32::from_rgb(0x64, 0x74, 0x8B));
        set_slot(Slot::SYN_NUMBER, Color32::from_rgb(0xC2, 0x41, 0x0C));
    } else {
        set_slot(Slot::KEY_BADGE_BG, Color32::from_rgb(0x22, 0x25, 0x31));
        set_slot(Slot::SCROLL_THUMB, Color32::from_rgb(0x34, 0x39, 0x4B));
        set_slot(Slot::TEXT_PRIMARY, Color32::from_rgb(0xF0, 0xF2, 0xF7));
        set_slot(Slot::TEXT_BODY, Color32::from_rgb(0xCF, 0xD4, 0xE2));
        set_slot(Slot::TEXT_TREE, Color32::from_rgb(0xC3, 0xC8, 0xD8));
        set_slot(Slot::TEXT_MUTED, Color32::from_rgb(0x8E, 0x95, 0xA8));
        set_slot(Slot::TEXT_DIM, Color32::from_rgb(0x63, 0x6A, 0x7E));
        set_slot(Slot::LINE_GUTTER_TEXT, Color32::from_rgb(0x55, 0x5C, 0x70));
        set_slot(Slot::ACCENT_PILL_TEXT, Color32::from_rgb(0xFF, 0xFF, 0xFF));
        set_slot(Slot::SUCCESS, Color32::from_rgb(0x4A, 0xDE, 0x80));
        set_slot(Slot::REMOVED, Color32::from_rgb(0xF8, 0x71, 0x71));
        set_slot(Slot::WARNING, Color32::from_rgb(0xFB, 0xBF, 0x24));
        set_slot(Slot::SYN_KEYWORD, Color32::from_rgb(0xA5, 0xB4, 0xFC));
        set_slot(Slot::SYN_FUNCTION, Color32::from_rgb(0x7D, 0xD3, 0xFC));
        set_slot(Slot::SYN_TYPE, Color32::from_rgb(0x5E, 0xEA, 0xD4));
        set_slot(Slot::SYN_STRING, Color32::from_rgb(0x86, 0xEF, 0xAC));
        set_slot(Slot::SYN_COMMENT, Color32::from_rgb(0x64, 0x70, 0x87));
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
}

/// Loads crisp native Windows fonts (Segoe UI + Cascadia Mono) with egui defaults as fallbacks.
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
