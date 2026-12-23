//! Integrated interactive terminal: real Windows ConPTY sessions (`portable-pty`) rendered from a
//! `vt100` screen grid. Supports multiple sessions, shell profiles, ANSI/256/true color,
//! scrollback, mouse selection + copy/paste, resize, and full keyboard passthrough.

use crate::theme;
use eframe::egui::{
    self, Color32, CornerRadius, CursorIcon, Event, EventFilter, FontId, Key, Modifiers, Pos2,
    Rect, Sense, Stroke, Ui,
};
use portable_pty::{native_pty_system, CommandBuilder, MasterPty, PtySize};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

const SCROLLBACK_LINES: usize = 5000;

// ── ANSI palette (overridable by VS Code themes via `terminal.ansi*`) ───────────────────────────
const DEFAULT_ANSI: [u32; 16] = [
    0x000000, 0xCD3131, 0x0DBC79, 0xE5E510, 0x2472C8, 0xBC3FBC, 0x11A8CD, 0xE5E5E5, 0x666666,
    0xF14C4C, 0x23D18B, 0xF5F543, 0x3B8EEA, 0xD670D6, 0x29B8DB, 0xFFFFFF,
];
static ANSI: [AtomicU32; 16] = [
    AtomicU32::new(DEFAULT_ANSI[0]),
    AtomicU32::new(DEFAULT_ANSI[1]),
    AtomicU32::new(DEFAULT_ANSI[2]),
    AtomicU32::new(DEFAULT_ANSI[3]),
    AtomicU32::new(DEFAULT_ANSI[4]),
    AtomicU32::new(DEFAULT_ANSI[5]),
    AtomicU32::new(DEFAULT_ANSI[6]),
    AtomicU32::new(DEFAULT_ANSI[7]),
    AtomicU32::new(DEFAULT_ANSI[8]),
    AtomicU32::new(DEFAULT_ANSI[9]),
    AtomicU32::new(DEFAULT_ANSI[10]),
    AtomicU32::new(DEFAULT_ANSI[11]),
    AtomicU32::new(DEFAULT_ANSI[12]),
    AtomicU32::new(DEFAULT_ANSI[13]),
    AtomicU32::new(DEFAULT_ANSI[14]),
    AtomicU32::new(DEFAULT_ANSI[15]),
];
/// 0 = follow theme; otherwise 0xFF_RRGGBB override for terminal background / foreground.
static TERM_BG: AtomicU32 = AtomicU32::new(0);
static TERM_FG: AtomicU32 = AtomicU32::new(0);

fn rgb_u32(v: u32) -> Color32 {
    Color32::from_rgb((v >> 16) as u8, (v >> 8) as u8, v as u8)
}

/// Sets one of the 16 ANSI colors (index 0..16).
pub fn set_ansi_color(idx: usize, c: Color32) {
    if idx < 16 {
        ANSI[idx].store(
            ((c.r() as u32) << 16) | ((c.g() as u32) << 8) | c.b() as u32,
            Ordering::Relaxed,
        );
    }
}

/// Overrides terminal background/foreground (None = follow the UI theme).
pub fn set_term_colors(bg: Option<Color32>, fg: Option<Color32>) {
    let enc = |c: Option<Color32>| {
        c.map(|c| 0xFF00_0000 | ((c.r() as u32) << 16) | ((c.g() as u32) << 8) | c.b() as u32)
            .unwrap_or(0)
    };
    TERM_BG.store(enc(bg), Ordering::Relaxed);
    TERM_FG.store(enc(fg), Ordering::Relaxed);
}

pub fn reset_terminal_palette() {
    for (i, v) in DEFAULT_ANSI.iter().enumerate() {
        ANSI[i].store(*v, Ordering::Relaxed);
    }
    set_term_colors(None, None);
}

pub fn term_bg() -> Color32 {
    match TERM_BG.load(Ordering::Relaxed) {
        0 => theme::DARK_PANEL_FILL(),
        v => rgb_u32(v),
    }
}

fn term_fg() -> Color32 {
    match TERM_FG.load(Ordering::Relaxed) {
        0 => theme::TEXT_BODY(),
        v => rgb_u32(v),
    }
}

fn idx_color(i: u8) -> Color32 {
    match i {
        0..=15 => rgb_u32(ANSI[i as usize].load(Ordering::Relaxed)),
        16..=231 => {
            let n = i - 16;
            let lv = |x: u8| if x == 0 { 0 } else { 55 + x * 40 };
            Color32::from_rgb(lv(n / 36), lv((n / 6) % 6), lv(n % 6))
        }
        _ => {
            let g = 8 + (i - 232) * 10;
            Color32::from_rgb(g, g, g)
        }
    }
}

fn vt_color(c: vt100::Color, default: Color32, bold: bool) -> Color32 {
    match c {
        vt100::Color::Default => default,
        vt100::Color::Idx(i) if bold && i < 8 => idx_color(i + 8),
        vt100::Color::Idx(i) => idx_color(i),
        vt100::Color::Rgb(r, g, b) => Color32::from_rgb(r, g, b),
    }
}

// ── Shell profiles ──────────────────────────────────────────────────────────────────────────────
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShellProfile {
    pub name: String,
    pub program: String,
    pub args: Vec<String>,
}

fn which(exe: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|d| d.join(exe))
        .find(|p| p.is_file())
}

/// Detects the shells available on this machine (first entry is the default).
pub fn detect_shells() -> Vec<ShellProfile> {
    let mut out = Vec::new();
    #[cfg(windows)]
    {
        let pwsh = which("pwsh.exe").or_else(|| {
            let p = PathBuf::from(r"C:\Program Files\PowerShell\7\pwsh.exe");
            p.is_file().then_some(p)
        });
        if let Some(p) = pwsh {
            out.push(ShellProfile {
                name: "PowerShell 7".into(),
                program: p.to_string_lossy().into_owned(),
                args: vec!["-NoLogo".into()],
            });
        }
        out.push(ShellProfile {
            name: "PowerShell".into(),
            program: "powershell.exe".into(),
            args: vec!["-NoLogo".into()],
        });
        out.push(ShellProfile {
            name: "Command Prompt".into(),
            program: "cmd.exe".into(),
            args: Vec::new(),
        });
        for gb in [
            r"C:\Program Files\Git\bin\bash.exe",
            r"C:\Program Files (x86)\Git\bin\bash.exe",
        ] {
            if Path::new(gb).is_file() {
                out.push(ShellProfile {
                    name: "Git Bash".into(),
                    program: gb.into(),
                    args: vec!["--login".into(), "-i".into()],
                });
                break;
            }
        }
        if which("wsl.exe").is_some() {
            out.push(ShellProfile {
                name: "WSL".into(),
                program: "wsl.exe".into(),
                args: Vec::new(),
            });
        }
    }
    #[cfg(not(windows))]
    {
        let sh = std::env::var("SHELL").unwrap_or_else(|_| "/bin/sh".into());
        out.push(ShellProfile {
            name: "Shell".into(),
            program: sh,
            args: vec!["-i".into()],
        });
    }
    out
}

// ── Session ─────────────────────────────────────────────────────────────────────────────────────
#[derive(Default)]
struct TermCallbacks {
    title: Option<String>,
}

impl vt100::Callbacks for TermCallbacks {
    fn set_window_title(&mut self, _: &mut vt100::Screen, title: &[u8]) {
        let t = String::from_utf8_lossy(title).trim().to_string();
        if !t.is_empty() {
            self.title = Some(t);
        }
    }
}

type SharedParser = Arc<Mutex<vt100::Parser<TermCallbacks>>>;

pub struct TermSession {
    #[allow(dead_code)]
    pub id: usize,
    pub profile: ShellProfile,
    parser: SharedParser,
    writer: Arc<Mutex<Box<dyn Write + Send>>>,
    /// Input typed before ConPTY finished its startup handshake (it drops earlier input).
    pending: Arc<Mutex<Option<Vec<u8>>>>,
    master: Box<dyn MasterPty + Send>,
    child: Box<dyn portable_pty::Child + Send + Sync>,
    reader_done: Arc<AtomicBool>,
    pub exit_code: Option<u32>,
    size: (u16, u16),
    scroll: usize,
    /// Selection anchor/head in visible grid coordinates (row, col).
    sel: Option<((u16, u16), (u16, u16))>,
    selecting: bool,
}

impl TermSession {
    fn spawn(
        id: usize,
        profile: ShellProfile,
        cwd: &Path,
        ctx: egui::Context,
    ) -> Result<Self, String> {
        let (rows, cols) = (24u16, 100u16);
        let pair = native_pty_system()
            .openpty(PtySize {
                rows,
                cols,
                pixel_width: 0,
                pixel_height: 0,
            })
            .map_err(|e| format!("failed to open pseudo console: {e}"))?;
        let mut cmd = CommandBuilder::new(&profile.program);
        for a in &profile.args {
            cmd.arg(a);
        }
        if cwd.is_dir() {
            cmd.cwd(cwd);
        }
        cmd.env("TERM", "xterm-256color");
        cmd.env("COLORTERM", "truecolor");
        cmd.env("TERM_PROGRAM", "WinInfer");
        let child = pair
            .slave
            .spawn_command(cmd)
            .map_err(|e| format!("failed to start {}: {e}", profile.program))?;
        drop(pair.slave);
        let mut reader = pair
            .master
            .try_clone_reader()
            .map_err(|e| format!("pty reader: {e}"))?;
        let writer: Arc<Mutex<Box<dyn Write + Send>>> = Arc::new(Mutex::new(
            pair.master
                .take_writer()
                .map_err(|e| format!("pty writer: {e}"))?,
        ));
        let parser: SharedParser = Arc::new(Mutex::new(vt100::Parser::new_with_callbacks(
            rows,
            cols,
            SCROLLBACK_LINES,
            TermCallbacks::default(),
        )));
        let reader_done = Arc::new(AtomicBool::new(false));
        let pending: Arc<Mutex<Option<Vec<u8>>>> = Arc::new(Mutex::new(Some(Vec::new())));
        {
            let parser = parser.clone();
            let writer = writer.clone();
            let done = reader_done.clone();
            let pending = pending.clone();
            thread::Builder::new()
                .name(format!("pty-reader-{id}"))
                .spawn(move || {
                    let mut buf = vec![0u8; 16 * 1024];
                    loop {
                        match reader.read(&mut buf) {
                            Ok(0) | Err(_) => break,
                            Ok(n) => {
                                let answered = feed_with_dsr(&parser, &writer, &buf[..n]);
                                let has_visible = buf[..n].iter().any(|b| b.is_ascii_graphic())
                                    && !buf[..n].ends_with(b"\x1b[6n");
                                if answered || has_visible {
                                    // Handshake done: release queued keystrokes.
                                    let mut guard = pending.lock().unwrap();
                                    if let Some(q) = guard.take() {
                                        if !q.is_empty() {
                                            if let Ok(mut w) = writer.lock() {
                                                let _ = w.write_all(&q);
                                                let _ = w.flush();
                                            }
                                        }
                                    }
                                }
                                ctx.request_repaint();
                            }
                        }
                    }
                    done.store(true, Ordering::Relaxed);
                    ctx.request_repaint();
                })
                .map_err(|e| e.to_string())?;
        }
        Ok(Self {
            id,
            profile,
            parser,
            writer,
            pending,
            master: pair.master,
            child,
            reader_done,
            exit_code: None,
            size: (rows, cols),
            scroll: 0,
            sel: None,
            selecting: false,
        })
    }

    pub fn title(&self) -> String {
        let p = self.parser.lock().unwrap();
        let base = p
            .callbacks()
            .title
            .clone()
            .map(|t| {
                // Shorten long path titles to their final component.
                let t = t.trim_end_matches(['\\', '/']).to_string();
                t.rsplit(['\\', '/']).next().unwrap_or(&t).to_string()
            })
            .unwrap_or_else(|| self.profile.name.clone());
        if self.exit_code.is_some() {
            format!("{base} (exited)")
        } else {
            base
        }
    }

    pub fn is_alive(&self) -> bool {
        self.exit_code.is_none()
    }

    pub fn write_bytes(&self, bytes: &[u8]) {
        {
            let mut q = self.pending.lock().unwrap();
            if let Some(buf) = q.as_mut() {
                buf.extend_from_slice(bytes);
                return;
            }
        }
        if let Ok(mut w) = self.writer.lock() {
            let _ = w.write_all(bytes);
            let _ = w.flush();
        }
    }

    /// Sends text as if typed, followed by Enter.
    pub fn send_line(&mut self, text: &str) {
        self.scroll = 0;
        let mut s = text.replace("\r\n", "\n").replace('\n', "\r");
        s.push('\r');
        self.write_bytes(s.as_bytes());
    }

    pub fn clear(&mut self) {
        self.scroll = 0;
        let mut p = self.parser.lock().unwrap();
        // Reset scrollback + screen by re-creating the parser with the same size.
        let (rows, cols) = p.screen().size();
        let title = p.callbacks().title.clone();
        *p = vt100::Parser::new_with_callbacks(rows, cols, SCROLLBACK_LINES, TermCallbacks { title });
        drop(p);
        // Ask the shell to redraw its prompt.
        self.write_bytes(b"\x0c");
    }

    pub fn kill(&mut self) {
        let _ = self.child.kill();
    }

    fn poll_exit(&mut self) {
        if self.exit_code.is_none() {
            if let Ok(Some(st)) = self.child.try_wait() {
                self.exit_code = Some(st.exit_code());
            } else if self.reader_done.load(Ordering::Relaxed) {
                if let Ok(Some(st)) = self.child.try_wait() {
                    self.exit_code = Some(st.exit_code());
                }
            }
        }
    }

    fn resize(&mut self, rows: u16, cols: u16) {
        if (rows, cols) == self.size || rows < 2 || cols < 4 {
            return;
        }
        self.size = (rows, cols);
        let _ = self.master.resize(PtySize {
            rows,
            cols,
            pixel_width: 0,
            pixel_height: 0,
        });
        self.parser.lock().unwrap().screen_mut().set_size(rows, cols);
    }

    #[allow(dead_code)]
    pub fn screen_text(&self) -> String {
        self.parser.lock().unwrap().screen().contents()
    }

    fn selection_text(&self) -> Option<String> {
        let ((ar, ac), (hr, hc)) = self.sel?;
        let (s, e) = if (ar, ac) <= (hr, hc) {
            ((ar, ac), (hr, hc))
        } else {
            ((hr, hc), (ar, ac))
        };
        let p = self.parser.lock().unwrap();
        let txt = p.screen().contents_between(s.0, s.1, e.0, e.1 + 1);
        (!txt.is_empty()).then_some(txt)
    }
}

impl Drop for TermSession {
    fn drop(&mut self) {
        let _ = self.child.kill();
    }
}

/// Feeds PTY output into the parser, answering ConPTY cursor-position queries (`ESC[6n`).
fn feed_with_dsr(
    parser: &SharedParser,
    writer: &Arc<Mutex<Box<dyn Write + Send>>>,
    mut data: &[u8],
) -> bool {
    const DSR: &[u8] = b"\x1b[6n";
    let mut answered = false;
    let mut p = parser.lock().unwrap();
    while let Some(pos) = data.windows(DSR.len()).position(|w| w == DSR) {
        answered = true;
        p.process(&data[..pos]);
        let (r, c) = p.screen().cursor_position();
        if let Ok(mut w) = writer.lock() {
            // ConPTY parses the reply per write, so send it as one buffer.
            let reply = format!("\x1b[{};{}R", r + 1, c + 1);
            let _ = w.write_all(reply.as_bytes());
            let _ = w.flush();
        }
        data = &data[pos + DSR.len()..];
    }
    p.process(data);
    answered
}

// ── Manager + rendering ─────────────────────────────────────────────────────────────────────────
pub struct TerminalManager {
    pub sessions: Vec<TermSession>,
    pub active: usize,
    next_id: usize,
    pub profiles: Vec<ShellProfile>,
    pub default_profile: usize,
    pub font_size: f32,
    /// True when the terminal grid owned keyboard focus during the last frame.
    pub focused: bool,
    pub want_focus: bool,
    pub last_error: Option<String>,
}

impl Default for TerminalManager {
    fn default() -> Self {
        Self {
            sessions: Vec::new(),
            active: 0,
            next_id: 1,
            profiles: detect_shells(),
            default_profile: 0,
            font_size: 12.5,
            focused: false,
            want_focus: false,
            last_error: None,
        }
    }
}

impl TerminalManager {
    pub fn new_session(&mut self, ctx: &egui::Context, cwd: &Path, profile: Option<usize>) -> bool {
        let idx = profile.unwrap_or(self.default_profile);
        let Some(p) = self.profiles.get(idx).cloned() else {
            self.last_error = Some("no shell available".into());
            return false;
        };
        match TermSession::spawn(self.next_id, p, cwd, ctx.clone()) {
            Ok(s) => {
                self.next_id += 1;
                self.sessions.push(s);
                self.active = self.sessions.len() - 1;
                self.want_focus = true;
                self.last_error = None;
                true
            }
            Err(e) => {
                self.last_error = Some(e);
                false
            }
        }
    }

    pub fn ensure_session(&mut self, ctx: &egui::Context, cwd: &Path) {
        if self.sessions.is_empty() {
            self.new_session(ctx, cwd, None);
        }
    }

    pub fn active_mut(&mut self) -> Option<&mut TermSession> {
        self.sessions.get_mut(self.active)
    }

    pub fn close(&mut self, idx: usize) {
        if idx < self.sessions.len() {
            self.sessions.remove(idx);
            if self.active >= self.sessions.len() {
                self.active = self.sessions.len().saturating_sub(1);
            }
        }
    }

    pub fn close_all(&mut self) {
        self.sessions.clear();
        self.active = 0;
    }

    /// Sends a command line to the active terminal (creating one if needed).
    pub fn run_in_terminal(&mut self, ctx: &egui::Context, cwd: &Path, line: &str) {
        let need_new = self.sessions.get(self.active).is_none_or(|s| !s.is_alive());
        if need_new && !self.new_session(ctx, cwd, None) {
            return;
        }
        if let Some(s) = self.active_mut() {
            s.send_line(line);
        }
        self.want_focus = true;
    }

    pub fn poll(&mut self) {
        for s in &mut self.sessions {
            s.poll_exit();
        }
    }

    /// Renders the active session grid into the remaining space of `ui`.
    pub fn show(&mut self, ui: &mut Ui) {
        self.poll();
        let font = FontId::monospace(self.font_size);
        // Measure the real advance of a long monospace run (glyph_width can under-report due to
        // pixel snapping, which would make lines overflow the panel).
        let (cw, ch) = ui.fonts(|f| {
            let w = f
                .layout_no_wrap("M".repeat(80), font.clone(), Color32::WHITE)
                .size()
                .x
                / 80.0;
            (w.max(f.glyph_width(&font, 'M')), f.row_height(&font))
        });
        let avail = ui.available_size();
        let (rect, resp) = ui.allocate_exact_size(
            egui::vec2(avail.x.max(40.0), avail.y.max(ch * 2.0)),
            Sense::click_and_drag(),
        );
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, CornerRadius::same(4), term_bg());
        let id = resp.id;

        let Some(sess) = self.sessions.get_mut(self.active) else {
            let msg = self
                .last_error
                .clone()
                .unwrap_or_else(|| "No terminal. Click + to start a shell.".into());
            painter.text(
                rect.left_top() + egui::vec2(8.0, 6.0),
                egui::Align2::LEFT_TOP,
                msg,
                font,
                theme::TEXT_MUTED(),
            );
            self.focused = false;
            return;
        };

        let pad = 4.0;
        let cols = (((rect.width() - pad * 2.0 - 8.0) / cw).floor() as u16).max(4);
        let rows = (((rect.height() - pad * 2.0) / ch).floor() as u16).max(2);
        sess.resize(rows, cols);

        if resp.clicked() || resp.drag_started() || self.want_focus {
            resp.request_focus();
            self.want_focus = false;
        }
        let has_focus = resp.has_focus();
        self.focused = has_focus;
        if has_focus {
            ui.memory_mut(|m| {
                m.set_focus_lock_filter(
                    id,
                    EventFilter {
                        tab: true,
                        horizontal_arrows: true,
                        vertical_arrows: true,
                        escape: true,
                    },
                )
            });
        }
        if resp.hovered() {
            ui.ctx().set_cursor_icon(CursorIcon::Text);
        }

        let origin = rect.left_top() + egui::vec2(pad, pad);
        let to_cell = |p: Pos2| -> (u16, u16) {
            let c = ((p.x - origin.x) / cw).floor().clamp(0.0, (cols - 1) as f32) as u16;
            let r = ((p.y - origin.y) / ch).floor().clamp(0.0, (rows - 1) as f32) as u16;
            (r, c)
        };

        // Mouse selection
        if resp.drag_started() {
            if let Some(p) = resp.interact_pointer_pos() {
                let c = to_cell(p);
                sess.sel = Some((c, c));
                sess.selecting = true;
            }
        } else if resp.dragged() && sess.selecting {
            if let (Some(p), Some((a, _))) = (resp.interact_pointer_pos(), sess.sel) {
                sess.sel = Some((a, to_cell(p)));
            }
        } else if resp.drag_stopped() {
            sess.selecting = false;
        } else if resp.clicked() {
            sess.sel = None;
        }
        if resp.double_clicked() {
            if let Some(p) = resp.interact_pointer_pos() {
                let (r, c) = to_cell(p);
                let parser = sess.parser.lock().unwrap();
                let scr = parser.screen();
                let is_word = |col: u16| {
                    scr.cell(r, col)
                        .map(|x| {
                            let s = x.contents();
                            !s.is_empty() && !s.chars().all(char::is_whitespace)
                        })
                        .unwrap_or(false)
                };
                let (mut a, mut b) = (c, c);
                while a > 0 && is_word(a - 1) {
                    a -= 1;
                }
                while b + 1 < cols && is_word(b + 1) {
                    b += 1;
                }
                drop(parser);
                sess.sel = Some(((r, a), (r, b)));
            }
        }

        // Scrollback with the mouse wheel
        if resp.hovered() {
            let dy = ui.input(|i| i.raw_scroll_delta.y);
            if dy.abs() > 0.5 {
                let lines = (dy / ch).round() as i64;
                let lines = if lines == 0 { dy.signum() as i64 } else { lines };
                let alt = sess.parser.lock().unwrap().screen().alternate_screen();
                if alt {
                    let seq: &[u8] = if lines > 0 { b"\x1b[A" } else { b"\x1b[B" };
                    for _ in 0..lines.unsigned_abs().min(10) {
                        sess.write_bytes(seq);
                    }
                } else {
                    sess.scroll = (sess.scroll as i64 + lines).clamp(0, SCROLLBACK_LINES as i64) as usize;
                }
            }
        }

        // Keyboard input
        let mut copy_req = false;
        let mut paste_req: Option<String> = None;
        if has_focus {
            let (events, app_cursor, bracketed) = {
                let p = sess.parser.lock().unwrap();
                (
                    ui.input(|i| i.events.clone()),
                    p.screen().application_cursor(),
                    p.screen().bracketed_paste(),
                )
            };
            let mut out: Vec<u8> = Vec::new();
            for ev in events {
                match ev {
                    Event::Text(t) => out.extend_from_slice(t.as_bytes()),
                    Event::Paste(t) => {
                        if bracketed {
                            out.extend_from_slice(b"\x1b[200~");
                        }
                        out.extend_from_slice(t.replace("\r\n", "\r").replace('\n', "\r").as_bytes());
                        if bracketed {
                            out.extend_from_slice(b"\x1b[201~");
                        }
                    }
                    Event::Copy => {
                        if sess.sel.is_some() {
                            copy_req = true;
                        } else {
                            out.push(0x03);
                        }
                    }
                    Event::Cut => out.push(0x18),
                    Event::Key {
                        key,
                        pressed: true,
                        modifiers,
                        ..
                    } => {
                        if modifiers.ctrl && modifiers.shift {
                            match key {
                                Key::C => copy_req = true,
                                Key::V => {
                                    paste_req = arboard::Clipboard::new()
                                        .ok()
                                        .and_then(|mut c| c.get_text().ok());
                                }
                                _ => {}
                            }
                            continue;
                        }
                        if let Some(bytes) = key_bytes(key, modifiers, app_cursor) {
                            out.extend_from_slice(&bytes);
                        }
                    }
                    _ => {}
                }
            }
            if let Some(t) = paste_req.take() {
                out.extend_from_slice(t.replace("\r\n", "\r").replace('\n', "\r").as_bytes());
            }
            if !out.is_empty() {
                sess.scroll = 0;
                sess.sel = None;
                sess.write_bytes(&out);
            }
        }

        // Right-click context menu
        let sel_text_for_menu = sess.selection_text();
        let mut menu_paste = false;
        let mut menu_clear = false;
        let mut menu_kill = false;
        resp.context_menu(|ui| {
            if ui
                .add_enabled(sel_text_for_menu.is_some(), egui::Button::new("Copy").shortcut_text("Ctrl+Shift+C"))
                .clicked()
            {
                copy_req = true;
                ui.close_menu();
            }
            if ui.add(egui::Button::new("Paste").shortcut_text("Ctrl+V")).clicked() {
                menu_paste = true;
                ui.close_menu();
            }
            ui.separator();
            if ui.button("Clear").clicked() {
                menu_clear = true;
                ui.close_menu();
            }
            if ui.button("Kill Terminal").clicked() {
                menu_kill = true;
                ui.close_menu();
            }
        });
        if copy_req {
            if let Some(t) = sess.selection_text() {
                ui.ctx().copy_text(t);
            }
        }
        if menu_paste {
            if let Some(t) = arboard::Clipboard::new().ok().and_then(|mut c| c.get_text().ok()) {
                sess.write_bytes(t.replace("\r\n", "\r").replace('\n', "\r").as_bytes());
            }
            resp.request_focus();
        }
        if menu_clear {
            sess.clear();
        }
        if menu_kill {
            sess.kill();
        }

        // Paint grid
        let fg_default = term_fg();
        let bg_default = term_bg();
        let sel = sess.sel.map(|(a, b)| if a <= b { (a, b) } else { (b, a) });
        let mut parser = sess.parser.lock().unwrap();
        parser.screen_mut().set_scrollback(sess.scroll);
        sess.scroll = parser.screen().scrollback();
        let screen = parser.screen();
        let (srows, scols) = screen.size();
        let mut run = String::new();
        for r in 0..srows.min(rows) {
            let y = origin.y + r as f32 * ch;
            let mut run_start = 0u16;
            let mut run_fmt: Option<(Color32, bool, bool)> = None;
            run.clear();
            let flush = |run: &mut String, start: u16, fmt: Option<(Color32, bool, bool)>| {
                if let Some((fg, _bold, underline)) = fmt {
                    if !run.trim().is_empty() {
                        let pos = egui::pos2(origin.x + start as f32 * cw, y);
                        painter.text(pos, egui::Align2::LEFT_TOP, run.as_str(), font.clone(), fg);
                        if underline {
                            let w = run.chars().count() as f32 * cw;
                            painter.line_segment(
                                [egui::pos2(pos.x, y + ch - 1.0), egui::pos2(pos.x + w, y + ch - 1.0)],
                                Stroke::new(1.0_f32, fg),
                            );
                        }
                    }
                }
                run.clear();
            };
            for c in 0..scols.min(cols) {
                let Some(cell) = screen.cell(r, c) else {
                    continue;
                };
                if cell.is_wide_continuation() {
                    continue;
                }
                let mut fg = vt_color(cell.fgcolor(), fg_default, cell.bold());
                let mut bg = vt_color(cell.bgcolor(), bg_default, false);
                if cell.inverse() {
                    std::mem::swap(&mut fg, &mut bg);
                }
                if cell.dim() {
                    fg = fg.gamma_multiply(0.6);
                }
                let selected = sel.is_some_and(|((sr, sc), (er, ec))| {
                    (r, c) >= (sr, sc) && (r, c) <= (er, ec)
                });
                let width = if cell.is_wide() { 2.0 } else { 1.0 };
                if selected {
                    painter.rect_filled(
                        Rect::from_min_size(
                            egui::pos2(origin.x + c as f32 * cw, y),
                            egui::vec2(cw * width, ch),
                        ),
                        0.0,
                        theme::SELECTION_BG(),
                    );
                } else if bg != bg_default {
                    painter.rect_filled(
                        Rect::from_min_size(
                            egui::pos2(origin.x + c as f32 * cw, y),
                            egui::vec2(cw * width + 0.5, ch),
                        ),
                        0.0,
                        bg,
                    );
                }
                let contents = cell.contents();
                let text = if contents.is_empty() { " " } else { contents };
                let fmt = (fg, cell.bold(), cell.underline());
                if cell.is_wide() {
                    flush(&mut run, run_start, run_fmt);
                    let pos = egui::pos2(origin.x + c as f32 * cw, y);
                    painter.text(pos, egui::Align2::LEFT_TOP, text, font.clone(), fg);
                    run_fmt = None;
                    run_start = c + 2;
                    continue;
                }
                if run_fmt != Some(fmt) {
                    flush(&mut run, run_start, run_fmt);
                    run_fmt = Some(fmt);
                    run_start = c;
                }
                run.push_str(text);
            }
            flush(&mut run, run_start, run_fmt);
        }

        // Cursor
        if sess.scroll == 0 && !screen.hide_cursor() && sess.exit_code.is_none() {
            let (cr, cc) = screen.cursor_position();
            if cr < rows && cc < cols {
                let cr_rect = Rect::from_min_size(
                    egui::pos2(origin.x + cc as f32 * cw, origin.y + cr as f32 * ch),
                    egui::vec2(cw, ch),
                );
                if has_focus {
                    painter.rect_filled(cr_rect, 1.0, fg_default.gamma_multiply(0.75));
                    if let Some(cell) = screen.cell(cr, cc) {
                        let t = cell.contents();
                        if !t.is_empty() {
                            painter.text(cr_rect.min, egui::Align2::LEFT_TOP, t, font.clone(), bg_default);
                        }
                    }
                } else {
                    painter.rect_stroke(cr_rect, 1.0, Stroke::new(1.0_f32, fg_default.gamma_multiply(0.6)), egui::StrokeKind::Inside);
                }
            }
        }
        let scrolled = sess.scroll;
        let exited = sess.exit_code;
        drop(parser);
        if scrolled > 0 {
            let lbl = format!("↑ {scrolled} lines (scroll down to return)");
            painter.text(
                rect.right_top() + egui::vec2(-8.0, 4.0),
                egui::Align2::RIGHT_TOP,
                lbl,
                FontId::proportional(10.5),
                theme::TEXT_MUTED(),
            );
        }
        if let Some(code) = exited {
            painter.text(
                rect.left_bottom() + egui::vec2(8.0, -6.0),
                egui::Align2::LEFT_BOTTOM,
                format!("Process exited with code {code}. Press + to start a new terminal."),
                FontId::proportional(11.0),
                theme::WARNING(),
            );
        }
        if has_focus {
            painter.rect_stroke(
                rect.shrink(0.5),
                CornerRadius::same(4),
                Stroke::new(1.0_f32, theme::GLASS_BORDER_BRIGHT()),
                egui::StrokeKind::Inside,
            );
        }
    }
}

/// Keys the IDE keeps for itself even while the terminal is focused (VS Code `commandsToSkipShell`).
pub fn is_ide_shortcut(key: Key, m: Modifiers) -> bool {
    if !(m.ctrl || m.command) {
        return matches!(key, Key::F1);
    }
    if m.shift {
        return true;
    }
    matches!(
        key,
        Key::P | Key::B | Key::J | Key::Backtick | Key::Tab | Key::Equals | Key::Plus | Key::Minus | Key::Num0 | Key::Comma
    )
}

fn key_bytes(key: Key, m: Modifiers, app_cursor: bool) -> Option<Vec<u8>> {
    if is_ide_shortcut(key, m) {
        return None;
    }
    let ctrl = m.ctrl || m.command;
    let modp = 1 + (m.shift as u8) + 2 * (m.alt as u8) + 4 * (ctrl as u8);
    let csi = |final_: &str| -> Vec<u8> {
        if modp > 1 {
            format!("\x1b[1;{modp}{final_}").into_bytes()
        } else if app_cursor {
            format!("\x1bO{final_}").into_bytes()
        } else {
            format!("\x1b[{final_}").into_bytes()
        }
    };
    let tilde = |n: u8| -> Vec<u8> {
        if modp > 1 {
            format!("\x1b[{n};{modp}~").into_bytes()
        } else {
            format!("\x1b[{n}~").into_bytes()
        }
    };
    let b = match key {
        Key::Enter => vec![b'\r'],
        Key::Backspace => {
            if ctrl {
                vec![0x08]
            } else if m.alt {
                vec![0x1b, 0x7f]
            } else {
                vec![0x7f]
            }
        }
        Key::Tab => {
            if m.shift {
                b"\x1b[Z".to_vec()
            } else {
                vec![b'\t']
            }
        }
        Key::Escape => vec![0x1b],
        Key::ArrowUp => csi("A"),
        Key::ArrowDown => csi("B"),
        Key::ArrowRight => csi("C"),
        Key::ArrowLeft => csi("D"),
        Key::Home => csi("H"),
        Key::End => csi("F"),
        Key::Insert => tilde(2),
        Key::Delete => tilde(3),
        Key::PageUp => tilde(5),
        Key::PageDown => tilde(6),
        Key::F1 => b"\x1bOP".to_vec(),
        Key::F2 => b"\x1bOQ".to_vec(),
        Key::F3 => b"\x1bOR".to_vec(),
        Key::F4 => b"\x1bOS".to_vec(),
        Key::F5 => tilde(15),
        Key::F6 => tilde(17),
        Key::F7 => tilde(18),
        Key::F8 => tilde(19),
        Key::F9 => tilde(20),
        Key::F10 => tilde(21),
        Key::F11 => tilde(23),
        Key::F12 => tilde(24),
        _ => {
            let name = key.name();
            if ctrl && name.len() == 1 {
                let ch = name.as_bytes()[0].to_ascii_uppercase();
                if ch.is_ascii_uppercase() {
                    return Some(vec![ch - b'A' + 1]);
                }
            }
            if ctrl {
                return match key {
                    Key::OpenBracket => Some(vec![0x1b]),
                    Key::Backslash => Some(vec![0x1c]),
                    Key::CloseBracket => Some(vec![0x1d]),
                    Key::Space => Some(vec![0x00]),
                    _ => None,
                };
            }
            if m.alt && name.len() == 1 {
                let ch = name.as_bytes()[0].to_ascii_lowercase();
                return Some(vec![0x1b, ch]);
            }
            return None;
        }
    };
    Some(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctrl_letters_map_to_control_codes() {
        let ctrl = Modifiers {
            ctrl: true,
            ..Default::default()
        };
        assert_eq!(key_bytes(Key::C, ctrl, false), Some(vec![3]));
        assert_eq!(key_bytes(Key::D, ctrl, false), Some(vec![4]));
        assert_eq!(key_bytes(Key::P, ctrl, false), None, "Ctrl+P stays with the IDE");
    }

    #[test]
    fn arrows_respect_application_cursor_mode() {
        let none = Modifiers::default();
        assert_eq!(key_bytes(Key::ArrowUp, none, false), Some(b"\x1b[A".to_vec()));
        assert_eq!(key_bytes(Key::ArrowUp, none, true), Some(b"\x1bOA".to_vec()));
    }

    #[test]
    fn color_cube_and_grayscale() {
        assert_eq!(idx_color(16), Color32::from_rgb(0, 0, 0));
        assert_eq!(idx_color(231), Color32::from_rgb(255, 255, 255));
        assert_eq!(idx_color(232), Color32::from_rgb(8, 8, 8));
    }

    #[test]
    fn real_shell_session_echoes_output() {
        let ctx = egui::Context::default();
        let profiles = detect_shells();
        let prof = profiles
            .iter()
            .find(|p| p.program.eq_ignore_ascii_case("cmd.exe"))
            .cloned()
            .unwrap_or_else(|| profiles[0].clone());
        let mut s = TermSession::spawn(1, prof, &std::env::temp_dir(), ctx).expect("spawn shell");
        s.send_line("echo wininfer-pty-ok");
        let start = std::time::Instant::now();
        while start.elapsed() < std::time::Duration::from_secs(15) {
            if s.screen_text().matches("wininfer-pty-ok").count() >= 2 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        let txt = s.screen_text();
        assert!(txt.matches("wininfer-pty-ok").count() >= 2, "screen was:\n{txt}");
        s.kill();
    }
}
