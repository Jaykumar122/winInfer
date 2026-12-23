//! Zero-dependency built-in developer utilities modal (JSON, Base64, URL, Hash/Stats).
//! Uses only `theme::` design tokens and adds zero idle CPU/RAM overhead when closed.

use crate::theme;
use eframe::egui::{self, CornerRadius, Margin, RichText, ScrollArea, Stroke, TextEdit};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolTab {
    Json,
    Base64,
    Url,
    TextStats,
}

pub struct DevToolsState {
    pub open: bool,
    pub tab: ToolTab,
    pub input: String,
    pub output: String,
    pub status: String,
    pub status_is_err: bool,
}

impl Default for DevToolsState {
    fn default() -> Self {
        Self {
            open: false,
            tab: ToolTab::Json,
            input: String::new(),
            output: String::new(),
            status: "Ready".to_string(),
            status_is_err: false,
        }
    }
}

impl DevToolsState {
    pub fn show(&mut self, ctx: &egui::Context, active_text: Option<&str>) {
        if !self.open {
            return;
        }
        let mut open = self.open;
        egui::Window::new("Developer Tools")
            .open(&mut open)
            .collapsible(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
            .resizable(true)
            .default_size([560.0, 420.0])
            .min_size([420.0, 300.0])
            .frame(
                egui::Frame::new()
                    .fill(theme::DARK_PANEL_SOLID())
                    .stroke(Stroke::new(1.0_f32, theme::GLASS_BORDER_BRIGHT()))
                    .corner_radius(CornerRadius::same(theme::RADIUS_PANEL))
                    .inner_margin(Margin::same(12)),
            )
            .show(ctx, |ui| {
                // Tool tab bar
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    for (t, label) in [
                        (ToolTab::Json, "JSON"),
                        (ToolTab::Base64, "Base64"),
                        (ToolTab::Url, "URL"),
                        (ToolTab::TextStats, "Hash & Stats"),
                    ] {
                        let sel = self.tab == t;
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(label)
                                        .font(theme::ui_font(11.5))
                                        .color(if sel {
                                            theme::ACCENT_PILL_TEXT()
                                        } else {
                                            theme::TEXT_BODY()
                                        }),
                                )
                                .fill(if sel {
                                    theme::ACCENT_PILL_BG()
                                } else {
                                    theme::GLASS_FILL()
                                })
                                .corner_radius(CornerRadius::same(6)),
                            )
                            .clicked()
                        {
                            self.tab = t;
                            self.status.clear();
                            self.status_is_err = false;
                        }
                    }
                    if let Some(txt) = active_text {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new("Load Tab")
                                            .font(theme::ui_font(11.0))
                                            .color(theme::TEXT_PRIMARY()),
                                    )
                                    .fill(theme::GLASS_FILL_STRONG())
                                    .corner_radius(CornerRadius::same(6)),
                                )
                                .clicked()
                            {
                                self.input = txt.to_string();
                                self.status = format!("Loaded {} bytes from tab", txt.len());
                                self.status_is_err = false;
                            }
                        });
                    }
                });

                ui.add_space(8.0);
                ui.label(
                    RichText::new("Input")
                        .font(theme::ui_font(11.0))
                        .color(theme::TEXT_MUTED()),
                );
                ScrollArea::vertical()
                    .id_salt("devtools_in_scroll")
                    .max_height(110.0)
                    .show(ui, |ui| {
                        ui.add(
                            TextEdit::multiline(&mut self.input)
                                .font(theme::code_font(11.5))
                                .text_color(theme::TEXT_PRIMARY())
                                .desired_rows(5)
                                .desired_width(f32::INFINITY),
                        );
                    });

                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    match self.tab {
                        ToolTab::Json => {
                            if action_btn(ui, "Format", true) {
                                match format_json(&self.input, true) {
                                    Ok(s) => {
                                        self.output = s;
                                        self.set_ok("Formatted JSON");
                                    }
                                    Err(e) => self.set_err(e),
                                }
                            }
                            if action_btn(ui, "Minify", false) {
                                match format_json(&self.input, false) {
                                    Ok(s) => {
                                        self.output = s;
                                        self.set_ok("Minified JSON");
                                    }
                                    Err(e) => self.set_err(e),
                                }
                            }
                        }
                        ToolTab::Base64 => {
                            if action_btn(ui, "Encode", true) {
                                self.output = base64_encode(self.input.as_bytes());
                                self.set_ok("Encoded Base64");
                            }
                            if action_btn(ui, "Decode", false) {
                                match base64_decode(&self.input) {
                                    Ok(bytes) => {
                                        self.output = String::from_utf8_lossy(&bytes).into_owned();
                                        self.set_ok(format!("Decoded {} bytes", bytes.len()));
                                    }
                                    Err(e) => self.set_err(e),
                                }
                            }
                        }
                        ToolTab::Url => {
                            if action_btn(ui, "Encode", true) {
                                self.output = url_encode(&self.input);
                                self.set_ok("URL encoded");
                            }
                            if action_btn(ui, "Decode", false) {
                                match url_decode(&self.input) {
                                    Ok(s) => {
                                        self.output = s;
                                        self.set_ok("URL decoded");
                                    }
                                    Err(e) => self.set_err(e),
                                }
                            }
                        }
                        ToolTab::TextStats => {
                            if action_btn(ui, "Compute", true) {
                                self.output = compute_text_stats(&self.input);
                                self.set_ok("Computed hashes & stats");
                            }
                        }
                    }

                    if action_btn(ui, "Copy Output", false) {
                        ui.ctx().copy_text(self.output.clone());
                        self.set_ok("Copied output");
                    }
                    if action_btn(ui, "Clear", false) {
                        self.input.clear();
                        self.output.clear();
                        self.set_ok("Cleared");
                    }
                });

                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Output")
                            .font(theme::ui_font(11.0))
                            .color(theme::TEXT_MUTED()),
                    );
                    if !self.status.is_empty() {
                        ui.label(
                            RichText::new(&self.status)
                                .font(theme::ui_font(11.0))
                                .color(if self.status_is_err {
                                    theme::REMOVED()
                                } else {
                                    theme::SUCCESS()
                                }),
                        );
                    }
                });
                ScrollArea::vertical()
                    .id_salt("devtools_out_scroll")
                    .max_height(150.0)
                    .show(ui, |ui| {
                        ui.add(
                            TextEdit::multiline(&mut self.output)
                                .font(theme::code_font(11.5))
                                .text_color(theme::TEXT_BODY())
                                .desired_rows(7)
                                .desired_width(f32::INFINITY),
                        );
                    });
            });
        self.open = open;
    }

    fn set_ok(&mut self, msg: impl Into<String>) {
        self.status = msg.into();
        self.status_is_err = false;
    }

    fn set_err(&mut self, msg: impl Into<String>) {
        self.status = msg.into();
        self.status_is_err = true;
    }
}

fn action_btn(ui: &mut egui::Ui, label: &str, primary: bool) -> bool {
    ui.add(
        egui::Button::new(
            RichText::new(label)
                .font(theme::ui_font(11.0))
                .color(if primary {
                    theme::ACCENT_PILL_TEXT()
                } else {
                    theme::TEXT_PRIMARY()
                }),
        )
        .fill(if primary {
            theme::ACCENT_PILL_BG()
        } else {
            theme::GLASS_FILL_STRONG()
        })
        .corner_radius(CornerRadius::same(6)),
    )
    .clicked()
}

pub fn format_json(input: &str, pretty: bool) -> Result<String, String> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err("Empty JSON input".to_string());
    }
    let mut out = String::with_capacity(trimmed.len() + if pretty { 64 } else { 0 });
    let mut indent = 0usize;
    let mut in_str = false;
    let mut escape = false;
    let bytes = trimmed.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        let ch = trimmed[i..].chars().next().unwrap();
        let ch_len = ch.len_utf8();
        i += ch_len;

        if in_str {
            out.push(ch);
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }

        match ch {
            '"' => {
                in_str = true;
                out.push(ch);
            }
            '{' | '[' => {
                out.push(ch);
                if pretty {
                    indent += 1;
                    // Check empty container ahead
                    let rest = trimmed[i..].trim_start();
                    let next = rest.chars().next();
                    if !matches!((ch, next), ('{', Some('}')) | ('[', Some(']'))) {
                        out.push('\n');
                        push_indent(&mut out, indent);
                    }
                }
            }
            '}' | ']' => {
                if pretty {
                    let prev_non_ws = out.trim_end_matches([' ', '\n', '\r', '\t']).chars().last();
                    indent = indent.saturating_sub(1);
                    if !matches!((prev_non_ws, ch), (Some('{'), '}') | (Some('['), ']')) {
                        out.push('\n');
                        push_indent(&mut out, indent);
                    }
                }
                out.push(ch);
            }
            ',' => {
                out.push(',');
                if pretty {
                    out.push('\n');
                    push_indent(&mut out, indent);
                }
            }
            ':' => {
                out.push(':');
                if pretty {
                    out.push(' ');
                }
            }
            c if c.is_ascii_whitespace() => {}
            other => out.push(other),
        }
    }

    if in_str {
        return Err("Unterminated JSON string".to_string());
    }
    if pretty && indent != 0 {
        return Err("Unbalanced JSON braces/brackets".to_string());
    }
    Ok(out)
}

fn push_indent(out: &mut String, level: usize) {
    for _ in 0..level {
        out.push_str("  ");
    }
}

const B64_CHARS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn base64_encode(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_CHARS[((n >> 18) & 0x3F) as usize] as char);
        out.push(B64_CHARS[((n >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(B64_CHARS[((n >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(B64_CHARS[(n & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn b64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

pub fn base64_decode(input: &str) -> Result<Vec<u8>, String> {
    let clean: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if clean.is_empty() {
        return Ok(Vec::new());
    }
    if !clean.len().is_multiple_of(4) {
        return Err("Invalid Base64 length (must be multiple of 4)".to_string());
    }
    let mut out = Vec::with_capacity(clean.len() / 4 * 3);
    for chunk in clean.chunks(4) {
        let v0 = b64_val(chunk[0]).ok_or("Invalid Base64 character")? as u32;
        let v1 = b64_val(chunk[1]).ok_or("Invalid Base64 character")? as u32;
        let p2 = chunk[2] == b'=';
        let p3 = chunk[3] == b'=';
        let v2 = if p2 {
            0
        } else {
            b64_val(chunk[2]).ok_or("Invalid Base64 character")? as u32
        };
        let v3 = if p3 {
            0
        } else {
            b64_val(chunk[3]).ok_or("Invalid Base64 character")? as u32
        };
        let n = (v0 << 18) | (v1 << 12) | (v2 << 6) | v3;
        out.push(((n >> 16) & 0xFF) as u8);
        if !p2 {
            out.push(((n >> 8) & 0xFF) as u8);
        }
        if !p3 {
            out.push((n & 0xFF) as u8);
        }
    }
    Ok(out)
}

pub fn url_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for b in input.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(hex_upper(b >> 4));
            out.push(hex_upper(b & 0x0F));
        }
    }
    out
}

fn hex_upper(n: u8) -> char {
    match n {
        0..=9 => (b'0' + n) as char,
        10..=15 => (b'A' + (n - 10)) as char,
        _ => '0',
    }
}

pub fn url_decode(input: &str) -> Result<String, String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err("Incomplete percent-escape".to_string());
            }
            let hi = (bytes[i + 1] as char)
                .to_digit(16)
                .ok_or("Invalid hex in percent-escape")?;
            let lo = (bytes[i + 2] as char)
                .to_digit(16)
                .ok_or("Invalid hex in percent-escape")?;
            out.push(((hi << 4) | lo) as u8);
            i += 3;
        } else if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|e| format!("Invalid UTF-8: {e}"))
}

pub fn compute_text_stats(input: &str) -> String {
    let bytes = input.len();
    let chars = input.chars().count();
    let words = input.split_whitespace().count();
    let lines = if input.is_empty() {
        0
    } else {
        input.lines().count()
    };
    let mut fnv64: u64 = 0xcbf2_9ce4_8422_2325;
    let mut djb2: u32 = 5381;
    for b in input.bytes() {
        fnv64 ^= b as u64;
        fnv64 = fnv64.wrapping_mul(0x0100_0000_01b3);
        djb2 = djb2.wrapping_mul(33).wrapping_add(b as u32);
    }
    format!(
        "Bytes:    {bytes}\nChars:    {chars}\nWords:    {words}\nLines:    {lines}\nFNV-1a64: 0x{fnv64:016x}\nDJB2-32:  0x{djb2:08x}\n"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_format_and_minify() {
        let min = format_json("{\n  \"a\": 1,\n  \"b\": [2, 3]\n}", false).unwrap();
        assert_eq!(min, r#"{"a":1,"b":[2,3]}"#);
        let pretty = format_json(&min, true).unwrap();
        assert!(pretty.contains("  \"a\": 1,\n"));
        assert!(format_json("{\"a\": \"unterminated", true).is_err());
    }

    #[test]
    fn base64_roundtrip() {
        for s in ["", "f", "fo", "foo", "hello world!", "WinInfer Qwen4"] {
            let enc = base64_encode(s.as_bytes());
            let dec = base64_decode(&enc).unwrap();
            assert_eq!(String::from_utf8(dec).unwrap(), s);
        }
    }

    #[test]
    fn url_roundtrip() {
        let raw = "hello world?a=1&b=c+d";
        let enc = url_encode(raw);
        assert_eq!(enc, "hello%20world%3Fa%3D1%26b%3Dc%2Bd");
        assert_eq!(url_decode(&enc).unwrap(), raw);
    }
}
