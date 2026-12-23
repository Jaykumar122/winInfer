//! Applies VS Code color themes (`contributes.themes`) from installed extensions to the WinInfer
//! UI palette, syntax colors, egui visuals, and the integrated terminal ANSI palette.

use crate::terminal;
use crate::theme::{self, Slot};
use eframe::egui::{self, Color32};
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

static ACTIVE: AtomicBool = AtomicBool::new(false);

/// True while a VS Code color theme (not a built-in preset) is applied.
pub fn is_active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThemeRef {
    pub ext_id: String,
    pub label: String,
    pub path: PathBuf,
    pub dark: bool,
}

impl ThemeRef {
    /// Stable key persisted in settings (`<ext_id>|<label>`).
    pub fn key(&self) -> String {
        format!("{}|{}", self.ext_id, self.label)
    }
}

/// Removes `//` and `/* */` comments and trailing commas so JSONC theme files parse.
pub fn strip_jsonc(src: &str) -> String {
    let b = src.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    let mut in_str = false;
    while i < b.len() {
        let c = b[i];
        if in_str {
            out.push(c);
            if c == b'\\' && i + 1 < b.len() {
                out.push(b[i + 1]);
                i += 2;
                continue;
            }
            if c == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if c == b'"' {
            in_str = true;
            out.push(c);
            i += 1;
        } else if c == b'/' && i + 1 < b.len() && b[i + 1] == b'/' {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
        } else if c == b'/' && i + 1 < b.len() && b[i + 1] == b'*' {
            i += 2;
            while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                i += 1;
            }
            i += 2;
        } else if c == b',' {
            // Drop trailing commas before `}` / `]`.
            let mut j = i + 1;
            while j < b.len() && b[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < b.len() && (b[j] == b'}' || b[j] == b']') {
                i += 1;
            } else {
                out.push(c);
                i += 1;
            }
        } else {
            out.push(c);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub fn parse_jsonc(src: &str) -> Option<Value> {
    let s = src.trim_start_matches('\u{feff}');
    serde_json::from_str(s)
        .ok()
        .or_else(|| serde_json::from_str(&strip_jsonc(s)).ok())
}

/// Parses `#RGB`, `#RGBA`, `#RRGGBB`, `#RRGGBBAA`.
pub fn parse_color(s: &str) -> Option<Color32> {
    let h = s.trim().strip_prefix('#')?;
    let hex = |x: &str| u8::from_str_radix(x, 16).ok();
    let (r, g, b, a) = match h.len() {
        3 | 4 => {
            let d: Vec<u8> = h.chars().map(|c| c.to_digit(16).map(|v| (v * 17) as u8)).collect::<Option<_>>()?;
            (d[0], d[1], d[2], if d.len() == 4 { d[3] } else { 255 })
        }
        6 => (hex(&h[0..2])?, hex(&h[2..4])?, hex(&h[4..6])?, 255),
        8 => (hex(&h[0..2])?, hex(&h[2..4])?, hex(&h[4..6])?, hex(&h[6..8])?),
        _ => return None,
    };
    Some(Color32::from_rgba_unmultiplied(r, g, b, a))
}

/// Lists every color theme contributed by installed `.vsix` extensions under `vsx_root`.
pub fn discover(vsx_root: &Path) -> Vec<ThemeRef> {
    let mut out = Vec::new();
    let Ok(rd) = fs::read_dir(vsx_root) else {
        return out;
    };
    let mut dirs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    dirs.sort();
    for dir in dirs {
        if dir.file_name().is_some_and(|n| n.to_string_lossy().starts_with('_')) {
            continue;
        }
        let ext_dir = dir.join("extension");
        let Ok(raw) = fs::read_to_string(ext_dir.join("package.json")) else {
            continue;
        };
        let Some(pkg) = parse_jsonc(&raw) else {
            continue;
        };
        let id = format!(
            "{}.{}",
            pkg.get("publisher").and_then(Value::as_str).unwrap_or("local"),
            pkg.get("name").and_then(Value::as_str).unwrap_or("ext")
        );
        let Some(themes) = pkg.pointer("/contributes/themes").and_then(Value::as_array) else {
            continue;
        };
        for t in themes {
            let Some(rel) = t.get("path").and_then(Value::as_str) else {
                continue;
            };
            let label = t
                .get("label")
                .and_then(Value::as_str)
                .filter(|l| !l.starts_with('%'))
                .or_else(|| t.get("id").and_then(Value::as_str))
                .unwrap_or(rel)
                .to_string();
            let ui = t.get("uiTheme").and_then(Value::as_str).unwrap_or("vs-dark");
            out.push(ThemeRef {
                ext_id: id.clone(),
                label,
                path: ext_dir.join(rel.trim_start_matches("./")),
                dark: ui != "vs" && ui != "hc-light",
            });
        }
    }
    out
}

/// Loaded theme content: merged `colors` and flattened `tokenColors` rules.
#[derive(Debug, Default, Clone)]
pub struct ThemeData {
    pub colors: serde_json::Map<String, Value>,
    pub token_rules: Vec<(Vec<String>, Color32)>,
}

pub fn load_theme_file(path: &Path, depth: u8) -> Result<ThemeData, String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let v = parse_jsonc(&raw).ok_or_else(|| format!("{}: invalid theme JSON", path.display()))?;
    let mut data = ThemeData::default();
    if let Some(inc) = v.get("include").and_then(Value::as_str) {
        if depth < 4 {
            if let Some(parent) = path.parent() {
                if let Ok(base) = load_theme_file(&parent.join(inc), depth + 1) {
                    data = base;
                }
            }
        }
    }
    if let Some(c) = v.get("colors").and_then(Value::as_object) {
        for (k, val) in c {
            data.colors.insert(k.clone(), val.clone());
        }
    }
    if let Some(rules) = v.get("tokenColors").and_then(Value::as_array) {
        for r in rules {
            let Some(fg) = r
                .pointer("/settings/foreground")
                .and_then(Value::as_str)
                .and_then(parse_color)
            else {
                continue;
            };
            let scopes: Vec<String> = match r.get("scope") {
                Some(Value::String(s)) => s.split(',').map(|x| x.trim().to_string()).collect(),
                Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).map(|s| s.trim().to_string()).collect(),
                _ => Vec::new(),
            };
            if !scopes.is_empty() {
                data.token_rules.push((scopes, fg));
            }
        }
    }
    Ok(data)
}

impl ThemeData {
    fn color(&self, key: &str) -> Option<Color32> {
        self.colors.get(key).and_then(Value::as_str).and_then(parse_color)
    }

    fn first(&self, keys: &[&str]) -> Option<Color32> {
        keys.iter().find_map(|k| self.color(k))
    }

    /// Best TextMate scope match: exact scope or scope prefix (`keyword` matches `keyword.control`).
    fn token(&self, wanted: &[&str]) -> Option<Color32> {
        for w in wanted {
            for (scopes, c) in &self.token_rules {
                if scopes.iter().any(|s| s == w) {
                    return Some(*c);
                }
            }
        }
        for w in wanted {
            for (scopes, c) in &self.token_rules {
                if scopes.iter().any(|s| w.starts_with(s.as_str()) && w.as_bytes().get(s.len()) == Some(&b'.')) {
                    return Some(*c);
                }
            }
        }
        None
    }
}

fn opaque(c: Color32) -> Color32 {
    let [r, g, b, _] = c.to_srgba_unmultiplied();
    Color32::from_rgb(r, g, b)
}

fn mix(a: Color32, b: Color32, t: f32) -> Color32 {
    let l = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t).round().clamp(0.0, 255.0) as u8;
    Color32::from_rgb(l(a.r(), b.r()), l(a.g(), b.g()), l(a.b(), b.b()))
}

fn with_alpha(c: Color32, a: u8) -> Color32 {
    let [r, g, b, _] = opaque(c).to_array();
    Color32::from_rgba_unmultiplied(r, g, b, a)
}

/// Applies a VS Code theme. Returns a short status message.
pub fn apply(ctx: &egui::Context, tref: &ThemeRef) -> Result<String, String> {
    let d = load_theme_file(&tref.path, 0)?;
    theme::reset_palette();
    terminal::reset_terminal_palette();

    let dark = tref.dark;
    let editor_bg = d.first(&["editor.background"]).map(opaque).unwrap_or(if dark {
        Color32::from_rgb(0x1E, 0x1E, 0x1E)
    } else {
        Color32::from_rgb(0xFF, 0xFF, 0xFF)
    });
    let fg = d
        .first(&["editor.foreground", "foreground"])
        .map(opaque)
        .unwrap_or(if dark { Color32::from_rgb(0xD4, 0xD4, 0xD4) } else { Color32::from_rgb(0x33, 0x33, 0x33) });
    let side_bg = d.first(&["sideBar.background", "editorGroupHeader.tabsBackground"]).map(opaque).unwrap_or(mix(editor_bg, Color32::BLACK, if dark { 0.15 } else { 0.04 }));
    let panel_bg = d.first(&["panel.background", "terminal.background"]).map(opaque).unwrap_or(editor_bg);
    let rail_bg = d.first(&["activityBar.background"]).map(opaque).unwrap_or(side_bg);
    let title_bg = d.first(&["titleBar.activeBackground"]).map(opaque).unwrap_or(side_bg);
    let tab_inactive = d.first(&["tab.inactiveBackground", "editorGroupHeader.tabsBackground"]).map(opaque).unwrap_or(side_bg);
    // WinInfer draws every panel as a bordered card, so theme accent borders (often bright)
    // are softened; high-contrast themes (`contrastBorder`) keep their exact border.
    let border = d
        .first(&["contrastBorder"])
        .map(opaque)
        .unwrap_or(mix(side_bg, fg, if dark { 0.13 } else { 0.18 }));
    let border_bright = d
        .first(&["contrastActiveBorder", "contrastBorder"])
        .map(opaque)
        .unwrap_or(mix(side_bg, fg, if dark { 0.26 } else { 0.32 }));
    let accent = d
        .first(&["button.background", "activityBarBadge.background", "focusBorder", "textLink.foreground"])
        .map(opaque)
        .unwrap_or(Color32::from_rgb(0x00, 0x7A, 0xCC));
    let accent_fg = d.first(&["button.foreground"]).map(opaque).unwrap_or(Color32::WHITE);
    let link = d.first(&["textLink.foreground", "focusBorder"]).map(opaque).unwrap_or(accent);
    let muted = d
        .first(&["descriptionForeground", "tab.inactiveForeground", "editorLineNumber.foreground"])
        .map(opaque)
        .unwrap_or(mix(fg, editor_bg, 0.35));
    let gutter = d.first(&["editorLineNumber.foreground"]).map(opaque).unwrap_or(mix(fg, editor_bg, 0.5));
    let selection = d.first(&["editor.selectionBackground", "list.activeSelectionBackground"]).unwrap_or(with_alpha(accent, 90));
    let hover = d.first(&["list.hoverBackground"]).unwrap_or(with_alpha(fg, 20));
    let active_sel = d.first(&["list.activeSelectionBackground", "list.inactiveSelectionBackground"]).unwrap_or(with_alpha(accent, 60));
    let input_bg = d.first(&["input.background", "dropdown.background"]).map(opaque).unwrap_or(mix(side_bg, fg, 0.06));
    let scroll = d.first(&["scrollbarSlider.background"]).map(opaque).unwrap_or(mix(editor_bg, fg, 0.25));
    let widget_bg = d.first(&["editorWidget.background", "menu.background", "quickInput.background"]).map(opaque).unwrap_or(side_bg);
    let green = d.first(&["gitDecoration.addedResourceForeground", "terminal.ansiGreen"]).map(opaque);
    let red = d.first(&["errorForeground", "gitDecoration.deletedResourceForeground", "terminal.ansiRed"]).map(opaque);
    let yellow = d.first(&["editorWarning.foreground", "gitDecoration.modifiedResourceForeground", "terminal.ansiYellow"]).map(opaque);

    use theme::set_slot as set;
    set(Slot::BG_BASE, title_bg);
    set(Slot::DARK_CODE_BOX, editor_bg);
    set(Slot::DARK_PANEL_FILL, panel_bg);
    set(Slot::DARK_PANEL_SOLID, widget_bg);
    set(Slot::GLASS_FILL, side_bg);
    set(Slot::GLASS_FILL_STRONG, input_bg);
    set(Slot::GLASS_FILL_HOVER, hover);
    set(Slot::GLASS_FILL_SELECTED, active_sel);
    set(Slot::GLASS_FILL_ACTIVE, active_sel);
    set(Slot::GLASS_BORDER, border);
    set(Slot::GLASS_BORDER_BRIGHT, border_bright);
    set(Slot::DARK_BORDER, border);
    set(Slot::DIVIDER_SUBTLE, border);
    set(Slot::DARK_TAB_INACTIVE, tab_inactive);
    set(Slot::DARK_RESOURCE_BG, with_alpha(editor_bg, 215));
    set(Slot::KEY_BADGE_BG, input_bg);
    set(Slot::MINIMAP_BG, with_alpha(editor_bg, 180));
    set(Slot::SCROLL_THUMB, scroll);
    set(Slot::RAIL_BG, rail_bg);
    set(Slot::REVIEW_BG, widget_bg);
    set(Slot::TEXT_PRIMARY, fg);
    set(Slot::TEXT_BODY, fg);
    set(Slot::TEXT_TREE, d.first(&["sideBar.foreground", "foreground"]).map(opaque).unwrap_or(fg));
    set(Slot::TEXT_MUTED, muted);
    set(Slot::TEXT_DIM, mix(muted, editor_bg, 0.2));
    set(Slot::LINE_GUTTER_TEXT, gutter);
    set(Slot::ACCENT_PILL_BG, accent);
    set(Slot::ACCENT_PILL_TEXT, accent_fg);
    set(Slot::RUN_BG, accent);
    set(Slot::PURPLE, link);
    set(Slot::BLUE, link);
    set(Slot::SELECTION_BG, selection);
    if let Some(c) = green {
        set(Slot::SUCCESS, c);
    }
    if let Some(c) = red {
        set(Slot::REMOVED, c);
    }
    if let Some(c) = yellow {
        set(Slot::WARNING, c);
    }

    // Syntax colors from TextMate token rules.
    let tok = |scopes: &[&str]| d.token(scopes);
    if let Some(c) = tok(&["keyword", "keyword.control", "storage.type", "storage", "storage.modifier"]) {
        set(Slot::SYN_KEYWORD, c);
    }
    if let Some(c) = tok(&["entity.name.function", "support.function", "meta.function-call", "entity.name"]) {
        set(Slot::SYN_FUNCTION, c);
    }
    if let Some(c) = tok(&["entity.name.type", "support.type", "entity.name.class", "storage.type", "support.class"]) {
        set(Slot::SYN_TYPE, c);
    }
    if let Some(c) = tok(&["string", "string.quoted"]) {
        set(Slot::SYN_STRING, c);
    }
    if let Some(c) = tok(&["comment", "punctuation.definition.comment"]) {
        set(Slot::SYN_COMMENT, c);
    }
    if let Some(c) = tok(&["constant.numeric", "constant", "constant.language"]) {
        set(Slot::SYN_NUMBER, c);
    }

    // Terminal palette
    let names = [
        "Black", "Red", "Green", "Yellow", "Blue", "Magenta", "Cyan", "White",
    ];
    for (i, n) in names.iter().enumerate() {
        if let Some(c) = d.color(&format!("terminal.ansi{n}")) {
            terminal::set_ansi_color(i, opaque(c));
        }
        if let Some(c) = d.color(&format!("terminal.ansiBright{n}")) {
            terminal::set_ansi_color(i + 8, opaque(c));
        }
    }
    terminal::set_term_colors(
        d.color("terminal.background").map(opaque).or(Some(panel_bg)),
        d.color("terminal.foreground").map(opaque),
    );

    apply_visuals(ctx, dark);
    ACTIVE.store(true, Ordering::Relaxed);
    Ok(format!("Color theme: {}", tref.label))
}

/// Rebuilds egui visuals from the current palette slots.
pub fn apply_visuals(ctx: &egui::Context, dark: bool) {
    use egui::{CornerRadius, Stroke};
    let mut v = if dark { egui::Visuals::dark() } else { egui::Visuals::light() };
    v.panel_fill = Color32::TRANSPARENT;
    v.window_fill = theme::DARK_PANEL_SOLID();
    v.extreme_bg_color = theme::DARK_CODE_BOX();
    v.faint_bg_color = theme::GLASS_FILL();
    v.override_text_color = Some(theme::TEXT_PRIMARY());
    v.window_corner_radius = CornerRadius::same(theme::RADIUS_PANEL);
    v.window_stroke = Stroke::new(1.0_f32, theme::GLASS_BORDER_BRIGHT());
    let r = CornerRadius::same(theme::RADIUS_CHIP);
    v.widgets.noninteractive.corner_radius = r;
    v.widgets.noninteractive.bg_stroke = Stroke::new(0.8_f32, theme::GLASS_BORDER());
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, theme::TEXT_PRIMARY());
    v.widgets.inactive.corner_radius = r;
    v.widgets.inactive.weak_bg_fill = theme::GLASS_FILL_STRONG();
    v.widgets.inactive.bg_fill = theme::SCROLL_THUMB();
    v.widgets.inactive.bg_stroke = Stroke::new(0.8_f32, theme::GLASS_BORDER());
    v.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, theme::TEXT_PRIMARY());
    v.widgets.hovered.corner_radius = r;
    v.widgets.hovered.weak_bg_fill = theme::GLASS_FILL_HOVER();
    v.widgets.hovered.bg_fill = theme::GLASS_FILL_SELECTED();
    v.widgets.hovered.bg_stroke = Stroke::new(0.8_f32, theme::GLASS_BORDER_BRIGHT());
    v.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, theme::TEXT_PRIMARY());
    v.widgets.active.corner_radius = r;
    v.widgets.active.weak_bg_fill = theme::GLASS_FILL_ACTIVE();
    v.widgets.active.bg_fill = theme::ACCENT_PILL_BG();
    v.widgets.active.bg_stroke = Stroke::new(1.0_f32, theme::PURPLE());
    v.widgets.open.corner_radius = r;
    v.widgets.open.weak_bg_fill = theme::GLASS_FILL_STRONG();
    v.widgets.open.bg_fill = theme::GLASS_FILL_STRONG();
    v.widgets.open.bg_stroke = Stroke::new(1.0_f32, theme::PURPLE());
    v.selection.bg_fill = theme::SELECTION_BG();
    v.selection.stroke = Stroke::new(1.0_f32, theme::PURPLE());
    let t = if dark { egui::Theme::Dark } else { egui::Theme::Light };
    ctx.set_theme(t);
    ctx.set_visuals_of(egui::Theme::Dark, v.clone());
    ctx.set_visuals_of(egui::Theme::Light, v);
}

/// Restores built-in palette defaults (used when switching back to a WinInfer preset).
pub fn deactivate() {
    theme::reset_palette();
    terminal::reset_terminal_palette();
    ACTIVE.store(false, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jsonc_comments_and_trailing_commas() {
        let src = "{ // c\n \"a\": \"http://x\", /* b */ \"c\": [1,2,], }";
        let v = parse_jsonc(src).expect("parse");
        assert_eq!(v["a"], "http://x");
        assert_eq!(v["c"].as_array().map(|a| a.len()), Some(2));
    }

    #[test]
    fn color_parsing() {
        assert_eq!(parse_color("#fff"), Some(Color32::WHITE));
        assert_eq!(parse_color("#282a36"), Some(Color32::from_rgb(0x28, 0x2a, 0x36)));
        assert_eq!(parse_color("#ff000080").map(|c| c.a()), Some(0x80));
        assert_eq!(parse_color("red"), None);
    }

    #[test]
    fn token_scope_prefix_match() {
        let d = ThemeData {
            colors: Default::default(),
            token_rules: vec![(vec!["keyword".into()], Color32::RED), (vec!["string".into()], Color32::GREEN)],
        };
        assert_eq!(d.token(&["keyword.control"]), Some(Color32::RED));
        assert_eq!(d.token(&["string"]), Some(Color32::GREEN));
        assert_eq!(d.token(&["comment"]), None);
    }

    #[test]
    fn installed_dracula_theme_applies_if_present() {
        let root = Path::new(r"D:\WinInfer\editor\extensions\vsx");
        let themes = discover(root);
        if let Some(t) = themes.iter().find(|t| t.ext_id.contains("dracula")) {
            let d = load_theme_file(&t.path, 0).expect("load dracula");
            assert_eq!(d.first(&["editor.background"]), Some(Color32::from_rgb(0x28, 0x2A, 0x36)));
            assert!(d.token(&["keyword.control"]).is_some());
            assert!(d.token(&["string"]).is_some());
        }
    }
}
