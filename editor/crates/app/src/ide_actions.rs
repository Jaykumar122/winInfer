//! VS Code / Kiro-style IDE commands: full menu bar (File, Edit, Selection, View, Go, Run,
//! Terminal, Help), editor text operations, run/task detection, terminal toolbar, quick picks
//! and help windows.

use super::*;
use crate::snippets::SnippetIndex;
use crate::terminal::{ShellProfile, TerminalManager};
use eframe::egui::{Event, Id, Ui};
use egui::text::{CCursor, CCursorRange};

// ════════════════════════════════════════════════════════════════════════════════════════════
// Editor text operations
// ════════════════════════════════════════════════════════════════════════════════════════════

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum EditorCmd {
    Undo,
    Redo,
    Cut,
    Copy,
    Paste(String),
    SelectAll,
    ToggleLineComment,
    ToggleBlockComment,
    CopyLineUp,
    CopyLineDown,
    MoveLineUp,
    MoveLineDown,
    DeleteLine,
    SelectLine,
    InsertLineBelow,
    InsertLineAbove,
    Indent,
    Outdent,
    UpperCase,
    LowerCase,
    SortLines,
    SelectNextOccurrence,
    GoToBracket,
    InsertSnippet(String),
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct OpResult {
    pub text: Option<String>,
    /// (anchor, head) in chars
    pub sel: (usize, usize),
    pub clipboard: Option<String>,
}

fn c2b(text: &str, c: usize) -> usize {
    text.char_indices().nth(c).map(|(b, _)| b).unwrap_or(text.len())
}

fn b2c(text: &str, b: usize) -> usize {
    text[..b.min(text.len())].chars().count()
}

fn line_start(text: &str, b: usize) -> usize {
    text[..b].rfind('\n').map(|p| p + 1).unwrap_or(0)
}

fn line_end(text: &str, b: usize) -> usize {
    text[b..].find('\n').map(|p| b + p).unwrap_or(text.len())
}

fn leading_ws(line: &str) -> &str {
    let n = line.len() - line.trim_start_matches([' ', '\t']).len();
    &line[..n]
}

/// Indentation unit used by the file: a tab if most indented lines use tabs, else 4 spaces.
pub(crate) fn indent_unit(text: &str) -> &'static str {
    let (mut tabs, mut spaces) = (0, 0);
    for l in text.lines().take(400) {
        if l.starts_with('\t') {
            tabs += 1;
        } else if l.starts_with("  ") {
            spaces += 1;
        }
    }
    if tabs > spaces {
        "\t"
    } else {
        "    "
    }
}

/// Applies sorted, non-overlapping byte edits; returns new text and a byte-offset mapper.
fn apply_edits(text: &str, mut edits: Vec<(usize, usize, String)>) -> (String, Vec<(usize, usize, usize)>) {
    edits.sort_by_key(|e| e.0);
    let mut out = String::with_capacity(text.len() + 64);
    let mut last = 0;
    let mut rec = Vec::new();
    for (s, e, ins) in edits {
        if s < last {
            continue;
        }
        out.push_str(&text[last..s]);
        out.push_str(&ins);
        rec.push((s, e - s, ins.len()));
        last = e;
    }
    out.push_str(&text[last..]);
    (out, rec)
}

fn map_off(rec: &[(usize, usize, usize)], o: usize) -> usize {
    let mut delta: isize = 0;
    for &(s, old, new) in rec {
        if s + old <= o && !(old == 0 && s == o && new == 0) {
            if s == o && old == 0 {
                // insertion exactly at the offset pushes it right
                delta += new as isize;
            } else {
                delta += new as isize - old as isize;
            }
        } else if s < o {
            // offset inside a replaced range -> end of replacement
            return (s as isize + delta + new as isize).max(0) as usize;
        }
    }
    (o as isize + delta).max(0) as usize
}

/// Byte range of the full lines touched by selection [s, e).
fn line_block(text: &str, s: usize, e: usize) -> (usize, usize) {
    let ls = line_start(text, s);
    let e_adj = if e > s && e == line_start(text, e) { e - 1 } else { e };
    (ls, line_end(text, e_adj.max(s)))
}

fn matching_close(c: char) -> Option<char> {
    match c {
        '(' => Some(')'),
        '[' => Some(']'),
        '{' => Some('}'),
        _ => None,
    }
}

fn word_range(text: &str, b: usize) -> (usize, usize) {
    let is_w = |c: char| c.is_alphanumeric() || c == '_';
    let mut s = b;
    while s > 0 {
        let Some(c) = text[..s].chars().next_back() else { break };
        if !is_w(c) {
            break;
        }
        s -= c.len_utf8();
    }
    let mut e = b;
    while e < text.len() {
        let Some(c) = text[e..].chars().next() else { break };
        if !is_w(c) {
            break;
        }
        e += c.len_utf8();
    }
    (s, e)
}

/// Pure text transformation used by menus and shortcuts (testable without egui).
pub(crate) fn text_op(cmd: &EditorCmd, text: &str, sel: (usize, usize), lang: Language) -> Option<OpResult> {
    let (anchor_b, head_b) = (c2b(text, sel.0), c2b(text, sel.1));
    let (s, e) = (anchor_b.min(head_b), anchor_b.max(head_b));
    let unit = indent_unit(text);
    let done = |new: String, rec: &[(usize, usize, usize)], a: usize, h: usize| -> Option<OpResult> {
        let (na, nh) = (map_off(rec, a), map_off(rec, h));
        Some(OpResult {
            sel: (b2c(&new, na), b2c(&new, nh)),
            text: Some(new),
            clipboard: None,
        })
    };
    let select = |a: usize, h: usize| -> Option<OpResult> {
        Some(OpResult {
            text: None,
            sel: (b2c(text, a), b2c(text, h)),
            clipboard: None,
        })
    };
    match cmd {
        EditorCmd::Undo | EditorCmd::Redo | EditorCmd::InsertSnippet(_) => None,
        EditorCmd::SelectAll => select(0, text.len()),
        EditorCmd::Copy | EditorCmd::Cut => {
            let (cs, ce, clip) = if s == e {
                let (ls, le) = line_block(text, s, s);
                let le2 = (le + 1).min(text.len());
                let mut t = text[ls..le].to_string();
                t.push('\n');
                (ls, le2, t)
            } else {
                (s, e, text[s..e].to_string())
            };
            if matches!(cmd, EditorCmd::Copy) {
                return Some(OpResult {
                    text: None,
                    sel,
                    clipboard: Some(clip),
                });
            }
            let (new, rec) = apply_edits(text, vec![(cs, ce, String::new())]);
            let mut r = done(new, &rec, cs, cs)?;
            r.clipboard = Some(clip);
            Some(r)
        }
        EditorCmd::Paste(clip) => {
            let clip = clip.replace("\r\n", "\n");
            let (new, rec) = apply_edits(text, vec![(s, e, clip.clone())]);
            let end = s + clip.len();
            let _ = rec;
            Some(OpResult {
                sel: (b2c(&new, end), b2c(&new, end)),
                text: Some(new),
                clipboard: None,
            })
        }
        EditorCmd::ToggleLineComment => {
            let Some(tok) = lang.line_comment() else {
                return text_op(&EditorCmd::ToggleBlockComment, text, sel, lang);
            };
            let (ls, le) = line_block(text, s, e);
            let mut lines: Vec<(usize, &str)> = Vec::new();
            let mut p = ls;
            for l in text[ls..le].split('\n') {
                lines.push((p, l));
                p += l.len() + 1;
            }
            let non_empty: Vec<&(usize, &str)> = lines.iter().filter(|(_, l)| !l.trim().is_empty()).collect();
            if non_empty.is_empty() {
                return None;
            }
            let all_commented = non_empty.iter().all(|(_, l)| l.trim_start().starts_with(tok.trim_end()));
            let mut edits = Vec::new();
            if all_commented {
                let t = tok.trim_end();
                for (lp, l) in &non_empty {
                    let ind = leading_ws(l).len();
                    let mut n = t.len();
                    if l[ind + n..].starts_with(' ') {
                        n += 1;
                    }
                    edits.push((lp + ind, lp + ind + n, String::new()));
                }
            } else {
                let min_ind = non_empty.iter().map(|(_, l)| leading_ws(l).len()).min().unwrap_or(0);
                let ins = if tok.ends_with(' ') { tok.to_string() } else { format!("{tok} ") };
                for (lp, _) in &non_empty {
                    edits.push((lp + min_ind, lp + min_ind, ins.clone()));
                }
            }
            let (new, rec) = apply_edits(text, edits);
            done(new, &rec, anchor_b, head_b)
        }
        EditorCmd::ToggleBlockComment => {
            let Some((open, close)) = lang.block_comment() else {
                return if lang.line_comment().is_some() {
                    text_op(&EditorCmd::ToggleLineComment, text, sel, lang)
                } else {
                    None
                };
            };
            let inner = &text[s..e];
            let trimmed = inner.trim();
            if s != e && trimmed.starts_with(open) && trimmed.ends_with(close) && trimmed.len() >= open.len() + close.len() {
                let off = s + (inner.len() - inner.trim_start().len());
                let end = off + trimmed.len();
                let mut o_len = open.len();
                if text[off + o_len..].starts_with(' ') {
                    o_len += 1;
                }
                let mut c_start = end - close.len();
                if c_start > off + o_len && text[..c_start].ends_with(' ') {
                    c_start -= 1;
                }
                let (new, rec) = apply_edits(text, vec![(off, off + o_len, String::new()), (c_start, end, String::new())]);
                return done(new, &rec, s, map_off(&[], e).min(text.len()));
            }
            if s == e {
                let ins = format!("{open}  {close}");
                let (new, _) = apply_edits(text, vec![(s, s, ins)]);
                let caret = s + open.len() + 1;
                return Some(OpResult {
                    sel: (b2c(&new, caret), b2c(&new, caret)),
                    text: Some(new),
                    clipboard: None,
                });
            }
            let (new, _) = apply_edits(text, vec![(s, s, format!("{open} ")), (e, e, format!(" {close}"))]);
            let ne = e + open.len() + 1 + close.len() + 1;
            Some(OpResult {
                sel: (b2c(&new, s), b2c(&new, ne)),
                text: Some(new),
                clipboard: None,
            })
        }
        EditorCmd::CopyLineDown | EditorCmd::CopyLineUp => {
            let (ls, le) = line_block(text, s, e);
            let block = text[ls..le].to_string();
            if matches!(cmd, EditorCmd::CopyLineDown) {
                let (new, _) = apply_edits(text, vec![(le, le, format!("\n{block}"))]);
                let d = block.len() + 1;
                Some(OpResult {
                    sel: (b2c(&new, anchor_b + d), b2c(&new, head_b + d)),
                    text: Some(new),
                    clipboard: None,
                })
            } else {
                let (new, _) = apply_edits(text, vec![(ls, ls, format!("{block}\n"))]);
                Some(OpResult {
                    sel: (b2c(&new, anchor_b), b2c(&new, head_b)),
                    text: Some(new),
                    clipboard: None,
                })
            }
        }
        EditorCmd::MoveLineUp => {
            let (ls, le) = line_block(text, s, e);
            if ls == 0 {
                return None;
            }
            let pls = line_start(text, ls - 1);
            let prev = &text[pls..ls - 1];
            let block = &text[ls..le];
            let rep = format!("{block}\n{prev}");
            let (new, _) = apply_edits(text, vec![(pls, le, rep)]);
            let d = prev.len() + 1;
            Some(OpResult {
                sel: (b2c(&new, anchor_b - d), b2c(&new, head_b - d)),
                text: Some(new),
                clipboard: None,
            })
        }
        EditorCmd::MoveLineDown => {
            let (ls, le) = line_block(text, s, e);
            if le >= text.len() {
                return None;
            }
            let nle = line_end(text, le + 1);
            let next = &text[le + 1..nle];
            let block = &text[ls..le];
            let rep = format!("{next}\n{block}");
            let (new, _) = apply_edits(text, vec![(ls, nle, rep)]);
            let d = next.len() + 1;
            Some(OpResult {
                sel: (b2c(&new, anchor_b + d), b2c(&new, head_b + d)),
                text: Some(new),
                clipboard: None,
            })
        }
        EditorCmd::DeleteLine => {
            let (ls, le) = line_block(text, s, e);
            let (ds, de) = if le < text.len() {
                (ls, le + 1)
            } else if ls > 0 {
                (ls - 1, le)
            } else {
                (ls, le)
            };
            let (new, _) = apply_edits(text, vec![(ds, de, String::new())]);
            let caret = line_start(&new, ds.min(new.len()));
            Some(OpResult {
                sel: (b2c(&new, caret), b2c(&new, caret)),
                text: Some(new),
                clipboard: None,
            })
        }
        EditorCmd::SelectLine => {
            let (ls, le) = line_block(text, s, e);
            let full = s == ls && (e == (le + 1).min(text.len()) || e == le) && s != e;
            if full {
                let nle = if le < text.len() { line_end(text, (le + 1).min(text.len())) } else { le };
                select(ls, (nle + 1).min(text.len()))
            } else {
                select(ls, (le + 1).min(text.len()))
            }
        }
        EditorCmd::InsertLineBelow | EditorCmd::InsertLineAbove => {
            let ls = line_start(text, head_b);
            let le = line_end(text, head_b);
            let ind = leading_ws(&text[ls..le]).to_string();
            if matches!(cmd, EditorCmd::InsertLineBelow) {
                let (new, _) = apply_edits(text, vec![(le, le, format!("\n{ind}"))]);
                let c = le + 1 + ind.len();
                Some(OpResult {
                    sel: (b2c(&new, c), b2c(&new, c)),
                    text: Some(new),
                    clipboard: None,
                })
            } else {
                let (new, _) = apply_edits(text, vec![(ls, ls, format!("{ind}\n"))]);
                let c = ls + ind.len();
                Some(OpResult {
                    sel: (b2c(&new, c), b2c(&new, c)),
                    text: Some(new),
                    clipboard: None,
                })
            }
        }
        EditorCmd::Indent | EditorCmd::Outdent => {
            let (ls, le) = line_block(text, s, e);
            let multi = text[ls..le].contains('\n');
            let mut edits = Vec::new();
            let mut p = ls;
            for l in text[ls..le].split('\n') {
                if matches!(cmd, EditorCmd::Indent) {
                    if !(multi && l.trim().is_empty()) {
                        edits.push((p, p, unit.to_string()));
                    }
                } else {
                    let n = if l.starts_with('\t') {
                        1
                    } else {
                        l.len() - l.trim_start_matches(' ').len()
                    }
                    .min(if l.starts_with('\t') { 1 } else { 4 });
                    if n > 0 {
                        edits.push((p, p + n, String::new()));
                    }
                }
                p += l.len() + 1;
            }
            if edits.is_empty() {
                return None;
            }
            let (new, rec) = apply_edits(text, edits);
            done(new, &rec, anchor_b, head_b)
        }
        EditorCmd::UpperCase | EditorCmd::LowerCase => {
            let (ws, we) = if s == e { word_range(text, s) } else { (s, e) };
            if ws == we {
                return None;
            }
            let t = &text[ws..we];
            let rep = if matches!(cmd, EditorCmd::UpperCase) { t.to_uppercase() } else { t.to_lowercase() };
            let (new, _) = apply_edits(text, vec![(ws, we, rep.clone())]);
            Some(OpResult {
                sel: (b2c(&new, ws), b2c(&new, ws + rep.len())),
                text: Some(new),
                clipboard: None,
            })
        }
        EditorCmd::SortLines => {
            let (ls, le) = line_block(text, s, e);
            let mut lines: Vec<&str> = text[ls..le].split('\n').collect();
            if lines.len() < 2 {
                return None;
            }
            lines.sort();
            let rep = lines.join("\n");
            let (new, _) = apply_edits(text, vec![(ls, le, rep)]);
            Some(OpResult {
                sel: (b2c(&new, ls), b2c(&new, le)),
                text: Some(new),
                clipboard: None,
            })
        }
        EditorCmd::SelectNextOccurrence => {
            if s == e {
                let (ws, we) = word_range(text, s);
                return if ws == we { None } else { select(ws, we) };
            }
            let needle = &text[s..e];
            let found = text[e..]
                .find(needle)
                .map(|p| e + p)
                .or_else(|| text[..s].find(needle));
            found.and_then(|p| select(p, p + needle.len()))
        }
        EditorCmd::GoToBracket => {
            let opens = ['(', '[', '{'];
            let closes = [')', ']', '}'];
            let at = text[head_b..].chars().next();
            let before = text[..head_b].chars().next_back();
            let (pos, ch) = match (at, before) {
                (Some(c), _) if opens.contains(&c) || closes.contains(&c) => (head_b, c),
                (_, Some(c)) if opens.contains(&c) || closes.contains(&c) => (head_b - c.len_utf8(), c),
                _ => return None,
            };
            if let Some(close) = matching_close(ch) {
                let mut depth = 0i32;
                for (i, c) in text[pos..].char_indices() {
                    if c == ch {
                        depth += 1;
                    } else if c == close {
                        depth -= 1;
                        if depth == 0 {
                            return select(pos + i, pos + i);
                        }
                    }
                }
            } else {
                let open = opens[closes.iter().position(|c| *c == ch)?];
                let mut depth = 0i32;
                for (i, c) in text[..=pos].char_indices().rev() {
                    if c == ch {
                        depth += 1;
                    } else if c == open {
                        depth -= 1;
                        if depth == 0 {
                            return select(i, i);
                        }
                    }
                }
            }
            None
        }
    }
}

/// Smart Enter: keeps indentation, indents after an opening bracket/colon, splits `{|}`.
fn smart_newline(text: &str, s: usize, e: usize, lang: Language) -> (String, usize) {
    let ls = line_start(text, s);
    let line_before = &text[ls..s];
    let ind = leading_ws(line_before).to_string();
    let unit = indent_unit(text);
    let prev = line_before.trim_end().chars().next_back();
    let next = text[e..].chars().next();
    let opens_block = matches!(prev, Some('{' | '(' | '['))
        || (matches!(lang, Language::Python | Language::Yaml) && prev == Some(':'));
    if opens_block && prev.and_then(matching_close) == next && next.is_some() {
        let ins = format!("\n{ind}{unit}\n{ind}");
        let caret = 1 + ind.len() + unit.len();
        (ins, caret)
    } else if opens_block {
        let ins = format!("\n{ind}{unit}");
        let n = ins.len();
        (ins, n)
    } else {
        let ins = format!("\n{ind}");
        let n = ins.len();
        (ins, n)
    }
}

/// Removes a key-press event with exactly these modifiers. Returns true if one was found.
fn take_key(ui: &mut Ui, key: Key, ctrl: bool, shift: bool, alt: bool) -> bool {
    ui.input_mut(|i| {
        let before = i.events.len();
        i.events.retain(|ev| {
            !matches!(ev, Event::Key { key: k, pressed: true, modifiers: m, .. }
                if *k == key && (m.ctrl || m.command) == ctrl && m.shift == shift && m.alt == alt)
        });
        before != i.events.len()
    })
}

pub(crate) fn editor_id(path: &Path) -> Id {
    Id::new("code_editor").with(path)
}

pub(crate) struct EditorHooks<'a> {
    pub cmd: &'a mut Option<EditorCmd>,
    pub caret: &'a mut Option<(usize, usize)>,
    pub reveal: &'a mut bool,
    pub snippets: &'a SnippetIndex,
    pub status: &'a mut String,
}

/// Runs before the code `TextEdit` each frame: applies queued commands, VS Code keybindings,
/// smart Enter/Tab/brackets and snippet expansion. Returns true if the text changed.
pub(crate) fn editor_pre_input(
    ui: &mut Ui,
    id: Id,
    text: &mut String,
    lang: Language,
    file_name: &str,
    h: &mut EditorHooks,
) -> bool {
    let ctx = ui.ctx().clone();
    let mut state = egui::TextEdit::load_state(&ctx, id).unwrap_or_default();
    let nchars = text.chars().count();
    let cur = state
        .cursor
        .char_range()
        .map(|r| (r.secondary.index.min(nchars), r.primary.index.min(nchars)))
        .unwrap_or((0, 0));
    let focused = ctx.memory(|m| m.has_focus(id));
    let mut changed = false;
    let mut new_sel: Option<(usize, usize)> = None;

    if let Some(c) = h.caret.take() {
        new_sel = Some((c.0.min(nchars), c.1.min(nchars)));
        ctx.memory_mut(|m| m.request_focus(id));
        *h.reveal = true;
    }

    let mut cmd = h.cmd.take();
    if focused && cmd.is_none() {
        let code_lang = lang != Language::Plain && lang != Language::Markdown;
        if take_key(ui, Key::Slash, true, false, false) {
            cmd = Some(EditorCmd::ToggleLineComment);
        } else if take_key(ui, Key::A, false, true, true) {
            cmd = Some(EditorCmd::ToggleBlockComment);
        } else if take_key(ui, Key::ArrowUp, false, true, true) {
            cmd = Some(EditorCmd::CopyLineUp);
        } else if take_key(ui, Key::ArrowDown, false, true, true) {
            cmd = Some(EditorCmd::CopyLineDown);
        } else if take_key(ui, Key::ArrowUp, false, false, true) {
            cmd = Some(EditorCmd::MoveLineUp);
        } else if take_key(ui, Key::ArrowDown, false, false, true) {
            cmd = Some(EditorCmd::MoveLineDown);
        } else if take_key(ui, Key::K, true, true, false) {
            cmd = Some(EditorCmd::DeleteLine);
        } else if take_key(ui, Key::L, true, false, false) {
            cmd = Some(EditorCmd::SelectLine);
        } else if take_key(ui, Key::Enter, true, true, false) {
            cmd = Some(EditorCmd::InsertLineAbove);
        } else if take_key(ui, Key::Enter, true, false, false) {
            cmd = Some(EditorCmd::InsertLineBelow);
        } else if take_key(ui, Key::CloseBracket, true, false, false) {
            cmd = Some(EditorCmd::Indent);
        } else if take_key(ui, Key::OpenBracket, true, false, false) {
            cmd = Some(EditorCmd::Outdent);
        } else if take_key(ui, Key::D, true, false, false) {
            cmd = Some(EditorCmd::SelectNextOccurrence);
        } else if take_key(ui, Key::Backslash, true, true, false) {
            cmd = Some(EditorCmd::GoToBracket);
        } else if take_key(ui, Key::Tab, false, true, false) {
            cmd = Some(EditorCmd::Outdent);
        } else if ui.input(|i| i.key_pressed(Key::Tab) && i.modifiers.is_none()) {
            let (a, hd) = cur;
            let (s, e) = (a.min(hd), a.max(hd));
            let (sb, eb) = (c2b(text, s), c2b(text, e));
            if text[sb..eb].contains('\n') {
                take_key(ui, Key::Tab, false, false, false);
                cmd = Some(EditorCmd::Indent);
            } else if s == e {
                // Snippet prefix immediately before the caret?
                let ls = line_start(text, sb);
                let before = &text[ls..sb];
                let word_start = before
                    .char_indices()
                    .rev()
                    .take_while(|(_, c)| c.is_alphanumeric() || matches!(c, '_' | '-' | '.' | '!'))
                    .last()
                    .map(|(i, _)| ls + i)
                    .unwrap_or(sb);
                let word = &text[word_start..sb];
                let snip = (!word.is_empty())
                    .then(|| h.snippets.find(lang.vscode_id(), word))
                    .flatten()
                    .cloned();
                take_key(ui, Key::Tab, false, false, false);
                if let Some(sn) = snip {
                    let ind = leading_ws(&text[ls..sb]).to_string();
                    let (body, caret, len) = snippets::expand(&sn.body, &ind, indent_unit(text), file_name);
                    let ws_c = b2c(text, word_start);
                    text.replace_range(word_start..sb, &body);
                    new_sel = Some((ws_c + caret, ws_c + caret + len));
                    changed = true;
                    *h.status = format!("Snippet: {}", sn.name);
                } else {
                    let unit = indent_unit(text);
                    text.insert_str(sb, unit);
                    let c = s + unit.chars().count();
                    new_sel = Some((c, c));
                    changed = true;
                }
            }
        } else if ui.input(|i| i.key_pressed(Key::Enter) && i.modifiers.is_none()) && code_lang {
            take_key(ui, Key::Enter, false, false, false);
            let (a, hd) = cur;
            let (s, e) = (c2b(text, a.min(hd)), c2b(text, a.max(hd)));
            let (ins, caret_rel) = smart_newline(text, s, e, lang);
            text.replace_range(s..e, &ins);
            let c = b2c(text, s + caret_rel);
            new_sel = Some((c, c));
            changed = true;
        } else if code_lang {
            // Auto-closing pairs / type-over / pair delete.
            let (a, hd) = cur;
            let (s, e) = (c2b(text, a.min(hd)), c2b(text, a.max(hd)));
            let typed: Option<String> = ui.input(|i| {
                i.events.iter().find_map(|ev| match ev {
                    Event::Text(t) if t.chars().count() == 1 => Some(t.clone()),
                    _ => None,
                })
            });
            let backspace = ui.input(|i| i.key_pressed(Key::Backspace) && i.modifiers.is_none());
            if let Some(t) = typed {
                let ch = t.chars().next().unwrap_or(' ');
                let next = text[e..].chars().next();
                let prev = text[..s].chars().next_back();
                let mut handled = None::<(String, usize, usize, usize)>; // (insert, start, end, caret_rel)
                if matches!(ch, ')' | ']' | '}') && s == e && next == Some(ch) {
                    let c = b2c(text, s) + 1;
                    new_sel = Some((c, c));
                    ui.input_mut(|i| i.events.retain(|ev| !matches!(ev, Event::Text(x) if *x == t)));
                } else if let Some(close) = matching_close(ch) {
                    if s != e {
                        let inner = text[s..e].to_string();
                        handled = Some((format!("{ch}{inner}{close}"), s, e, 1 + inner.len()));
                    } else if next.is_none_or(|n| n.is_whitespace() || ")]};,".contains(n)) {
                        handled = Some((format!("{ch}{close}"), s, e, 1));
                    }
                } else if matches!(ch, '"' | '\'' | '`') {
                    if s == e && next == Some(ch) {
                        let c = b2c(text, s) + 1;
                        new_sel = Some((c, c));
                        ui.input_mut(|i| i.events.retain(|ev| !matches!(ev, Event::Text(x) if *x == t)));
                    } else if s != e {
                        let inner = text[s..e].to_string();
                        handled = Some((format!("{ch}{inner}{ch}"), s, e, 1 + inner.len()));
                    } else if !(ch == '\'' && matches!(lang, Language::Rust))
                        && prev.is_none_or(|p| !p.is_alphanumeric() && p != ch)
                        && next.is_none_or(|n| n.is_whitespace() || ")]};,".contains(n))
                    {
                        handled = Some((format!("{ch}{ch}"), s, e, 1));
                    }
                }
                if let Some((ins, st, en, rel)) = handled {
                    ui.input_mut(|i| i.events.retain(|ev| !matches!(ev, Event::Text(x) if *x == t)));
                    text.replace_range(st..en, &ins);
                    let c = b2c(text, st + rel);
                    new_sel = Some((c, c));
                    changed = true;
                }
            } else if backspace && s == e && s > 0 {
                let prev = text[..s].chars().next_back();
                let next = text[s..].chars().next();
                let pair = matches!((prev, next), (Some('('), Some(')')) | (Some('['), Some(']')) | (Some('{'), Some('}')) | (Some('"'), Some('"')) | (Some('\''), Some('\'')) | (Some('`'), Some('`')));
                if pair {
                    take_key(ui, Key::Backspace, false, false, false);
                    text.replace_range(s - 1..s + 1, "");
                    let c = b2c(text, s - 1);
                    new_sel = Some((c, c));
                    changed = true;
                }
            }
        }
    }

    if let Some(cmd) = cmd {
        let sel = cur;
        match cmd {
            EditorCmd::Undo | EditorCmd::Redo => {
                let mut undoer = state.undoer();
                let cur_range = CCursorRange::two(CCursor::new(sel.0), CCursor::new(sel.1));
                let current = (cur_range, text.clone());
                let res = if cmd == EditorCmd::Undo {
                    undoer.undo(&current).cloned()
                } else {
                    undoer.redo(&current).cloned()
                };
                if let Some((range, t)) = res {
                    *text = t;
                    new_sel = Some((range.secondary.index, range.primary.index));
                    changed = true;
                }
                state.set_undoer(undoer);
            }
            EditorCmd::InsertSnippet(name) => {
                if let Some(sn) = h.snippets.for_lang(lang.vscode_id()).into_iter().find(|s| s.name == name).cloned() {
                    let (s, e) = (c2b(text, sel.0.min(sel.1)), c2b(text, sel.0.max(sel.1)));
                    let ind = leading_ws(&text[line_start(text, s)..s]).to_string();
                    let (body, caret, len) = snippets::expand(&sn.body, &ind, indent_unit(text), file_name);
                    let sc = b2c(text, s);
                    text.replace_range(s..e, &body);
                    new_sel = Some((sc + caret, sc + caret + len));
                    changed = true;
                }
            }
            other => {
                if let Some(r) = text_op(&other, text, sel, lang) {
                    if let Some(clip) = r.clipboard {
                        ctx.copy_text(clip);
                    }
                    if let Some(t) = r.text {
                        *text = t;
                        changed = true;
                    }
                    new_sel = Some(r.sel);
                }
            }
        }
        ctx.memory_mut(|m| m.request_focus(id));
        *h.reveal = true;
    }

    if let Some((a, hd)) = new_sel {
        state
            .cursor
            .set_char_range(Some(CCursorRange::two(CCursor::new(a), CCursor::new(hd))));
        state.store(&ctx, id);
    }
    changed
}

/// Scrolls the editor so the caret is visible (after jumps / programmatic edits).
pub(crate) fn reveal_caret(ui: &Ui, out: &egui::text_edit::TextEditOutput) {
    if let Some(r) = out.cursor_range {
        let cur = out.galley.from_ccursor(r.primary.ccursor);
        let rect = out.galley.pos_from_cursor(&cur).translate(out.galley_pos.to_vec2());
        ui.scroll_to_rect(rect.expand2(egui::vec2(40.0, 60.0)), Some(Align::Center));
    }
}

// ════════════════════════════════════════════════════════════════════════════════════════════
// Tasks / run detection
// ════════════════════════════════════════════════════════════════════════════════════════════

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TaskGroup {
    Build,
    Test,
    Run,
    Other,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TaskDef {
    pub label: String,
    pub command: String,
    pub group: TaskGroup,
    pub source: &'static str,
}

fn task(label: impl Into<String>, command: impl Into<String>, group: TaskGroup, source: &'static str) -> TaskDef {
    TaskDef {
        label: label.into(),
        command: command.into(),
        group,
        source,
    }
}

fn quote_arg(a: &str) -> String {
    if a.contains(' ') && !a.starts_with('"') {
        format!("\"{a}\"")
    } else {
        a.to_string()
    }
}

/// Detects runnable tasks: `.vscode/tasks.json`, Cargo, npm/pnpm/yarn/bun scripts, Make, Go,
/// .NET, Maven/Gradle, CMake, Python.
pub(crate) fn detect_tasks(root: &Path) -> Vec<TaskDef> {
    let mut out = Vec::new();
    if let Some(v) = fs::read_to_string(root.join(".vscode").join("tasks.json"))
        .ok()
        .and_then(|r| vscode_theme::parse_jsonc(&r))
    {
        if let Some(list) = v.get("tasks").and_then(|t| t.as_array()) {
            for t in list {
                let Some(cmd) = t.get("command").and_then(|c| c.as_str()) else { continue };
                let mut full = quote_arg(cmd);
                if let Some(args) = t.get("args").and_then(|a| a.as_array()) {
                    for a in args.iter().filter_map(|a| a.as_str()) {
                        full.push(' ');
                        full.push_str(&quote_arg(a));
                    }
                }
                let label = t.get("label").and_then(|l| l.as_str()).unwrap_or(cmd).to_string();
                let g = t
                    .get("group")
                    .and_then(|g| g.as_str().or_else(|| g.get("kind").and_then(|k| k.as_str())))
                    .unwrap_or("");
                let group = match g {
                    "build" => TaskGroup::Build,
                    "test" => TaskGroup::Test,
                    _ => TaskGroup::Other,
                };
                out.push(task(label, full, group, "tasks.json"));
            }
        }
    }
    if root.join("Cargo.toml").is_file() {
        out.push(task("cargo run", "cargo run", TaskGroup::Run, "Cargo"));
        out.push(task("cargo build", "cargo build", TaskGroup::Build, "Cargo"));
        out.push(task("cargo test", "cargo test", TaskGroup::Test, "Cargo"));
        out.push(task("cargo check", "cargo check", TaskGroup::Other, "Cargo"));
        out.push(task("cargo clippy", "cargo clippy", TaskGroup::Other, "Cargo"));
    }
    if let Some(pkg) = fs::read_to_string(root.join("package.json"))
        .ok()
        .and_then(|r| vscode_theme::parse_jsonc(&r))
    {
        let pm = if root.join("pnpm-lock.yaml").is_file() {
            "pnpm"
        } else if root.join("yarn.lock").is_file() {
            "yarn"
        } else if root.join("bun.lockb").is_file() || root.join("bun.lock").is_file() {
            "bun run"
        } else {
            "npm run"
        };
        if !root.join("node_modules").is_dir() {
            let install = if pm == "npm run" { "npm install" } else if pm == "bun run" { "bun install" } else { pm };
            out.push(task(format!("{} install", install.split(' ').next().unwrap_or("npm")), install, TaskGroup::Other, "package.json"));
        }
        if let Some(scripts) = pkg.get("scripts").and_then(|s| s.as_object()) {
            for name in scripts.keys() {
                let group = match name.as_str() {
                    "build" | "compile" => TaskGroup::Build,
                    "test" | "test:unit" => TaskGroup::Test,
                    "dev" | "start" | "serve" | "preview" => TaskGroup::Run,
                    _ => TaskGroup::Other,
                };
                out.push(task(format!("{pm} {name}"), format!("{pm} {name}"), group, "package.json"));
            }
        }
        if let Some(main) = pkg.get("main").and_then(|m| m.as_str()) {
            if !out.iter().any(|t| t.group == TaskGroup::Run) {
                out.push(task(format!("node {main}"), format!("node {main}"), TaskGroup::Run, "package.json"));
            }
        }
    }
    if root.join("Makefile").is_file() || root.join("makefile").is_file() {
        out.push(task("make", "make", TaskGroup::Build, "Makefile"));
        out.push(task("make test", "make test", TaskGroup::Test, "Makefile"));
    }
    if root.join("go.mod").is_file() {
        out.push(task("go run .", "go run .", TaskGroup::Run, "Go"));
        out.push(task("go build ./...", "go build ./...", TaskGroup::Build, "Go"));
        out.push(task("go test ./...", "go test ./...", TaskGroup::Test, "Go"));
    }
    let has_dotnet = fs::read_dir(root)
        .map(|rd| {
            rd.flatten().any(|e| {
                let n = e.file_name().to_string_lossy().to_ascii_lowercase();
                n.ends_with(".sln") || n.ends_with(".csproj") || n.ends_with(".fsproj")
            })
        })
        .unwrap_or(false);
    if has_dotnet {
        out.push(task("dotnet run", "dotnet run", TaskGroup::Run, ".NET"));
        out.push(task("dotnet build", "dotnet build", TaskGroup::Build, ".NET"));
        out.push(task("dotnet test", "dotnet test", TaskGroup::Test, ".NET"));
    }
    if root.join("pom.xml").is_file() {
        out.push(task("mvn package", "mvn package", TaskGroup::Build, "Maven"));
        out.push(task("mvn test", "mvn test", TaskGroup::Test, "Maven"));
    }
    if root.join("build.gradle").is_file() || root.join("build.gradle.kts").is_file() {
        let g = if root.join("gradlew.bat").is_file() { ".\\gradlew.bat" } else { "gradle" };
        out.push(task("gradle build", format!("{g} build"), TaskGroup::Build, "Gradle"));
        out.push(task("gradle test", format!("{g} test"), TaskGroup::Test, "Gradle"));
        out.push(task("gradle run", format!("{g} run"), TaskGroup::Run, "Gradle"));
    }
    if root.join("CMakeLists.txt").is_file() {
        out.push(task("cmake configure", "cmake -S . -B build", TaskGroup::Other, "CMake"));
        out.push(task("cmake build", "cmake --build build", TaskGroup::Build, "CMake"));
    }
    if root.join("pyproject.toml").is_file() || root.join("requirements.txt").is_file() || root.join("setup.py").is_file() {
        if root.join("requirements.txt").is_file() {
            out.push(task("pip install -r requirements.txt", "python -m pip install -r requirements.txt", TaskGroup::Other, "Python"));
        }
        out.push(task("pytest", "python -m pytest", TaskGroup::Test, "Python"));
        for main in ["main.py", "app.py", "manage.py"] {
            if root.join(main).is_file() {
                let cmd = if main == "manage.py" { "python manage.py runserver".to_string() } else { format!("python {main}") };
                out.push(task(cmd.clone(), cmd, TaskGroup::Run, "Python"));
                break;
            }
        }
    }
    out
}

fn is_posix_shell(p: &ShellProfile) -> bool {
    let l = p.program.to_ascii_lowercase();
    l.contains("bash") || l.contains("wsl") || l.ends_with("sh")
}

fn and_then(p: &ShellProfile, a: &str, b: &str) -> String {
    if p.program.eq_ignore_ascii_case("powershell.exe") {
        format!("{a}; if ($?) {{ {b} }}")
    } else {
        format!("{a} && {b}")
    }
}

/// Builds the command used by "Run Active File" for the given file and shell.
pub(crate) fn run_file_command(root: &Path, path: &Path, lang: Language, shell: &ShellProfile) -> Option<String> {
    let rel = path
        .strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/");
    let q = format!("\"{rel}\"");
    let stem = path.file_stem()?.to_string_lossy().to_string();
    let exe = if is_posix_shell(shell) { format!("./{stem}.exe") } else { format!(".\\{stem}.exe") };
    let ps = shell.program.to_ascii_lowercase().contains("powershell") || shell.program.to_ascii_lowercase().contains("pwsh");
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    Some(match lang {
        Language::Python => format!("python {q}"),
        Language::JavaScript => format!("node {q}"),
        Language::TypeScript => format!("npx --yes tsx {q}"),
        Language::Go => format!("go run {q}"),
        Language::Java => format!("java {q}"),
        Language::Ruby => format!("ruby {q}"),
        Language::Php => format!("php {q}"),
        Language::Lua => format!("lua {q}"),
        Language::Dart => format!("dart run {q}"),
        Language::Kotlin => format!("kotlinc -script {q}"),
        Language::Swift => format!("swift {q}"),
        Language::Shell => format!("bash {q}"),
        Language::PowerShell => {
            if ps {
                format!("& {q}")
            } else {
                format!("powershell -NoProfile -ExecutionPolicy Bypass -File {q}")
            }
        }
        Language::Batch => {
            if ps {
                format!("cmd /c {q}")
            } else {
                q.clone()
            }
        }
        Language::CSharp => "dotnet run".to_string(),
        Language::Rust => {
            if root.join("Cargo.toml").is_file() {
                "cargo run".to_string()
            } else {
                and_then(shell, &format!("rustc {q} -o {stem}.exe"), &exe)
            }
        }
        Language::Cpp => {
            let compiler = if ext == "c" { "gcc" } else { "g++" };
            and_then(shell, &format!("{compiler} {q} -o {stem}.exe"), &exe)
        }
        Language::Html => {
            if ps {
                format!("Start-Process {q}")
            } else {
                format!("start \"\" {q}")
            }
        }
        _ => return None,
    })
}

// ════════════════════════════════════════════════════════════════════════════════════════════
// Terminal toolbar
// ════════════════════════════════════════════════════════════════════════════════════════════

pub(crate) enum TermToolbarAction {
    None,
    New(Option<usize>),
    Select(usize),
    Close(usize),
    Kill,
    Clear,
    ToggleMax,
    ClosePanel,
    SetDefault(usize),
}

fn small_icon(ui: &mut Ui, icon: Icon, tip: &str) -> bool {
    icon_button(
        ui,
        icon,
        18.0,
        11.0,
        egui::Color32::TRANSPARENT,
        theme::GLASS_FILL_HOVER(),
        Stroke::NONE,
        theme::TEXT_MUTED(),
        4.0,
    )
    .on_hover_text(tip)
    .clicked()
}

impl AppState {
    pub(crate) fn render_terminal_toolbar(&mut self, ui: &mut Ui) -> TermToolbarAction {
        let mut act = TermToolbarAction::None;
        let tm: &TerminalManager = &self.terminals;
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            if small_icon(ui, Icon::Close, "Close Panel") {
                act = TermToolbarAction::ClosePanel;
            }
            if small_icon(
                ui,
                if self.terminal_max { Icon::ArrowsMinimize } else { Icon::Scan },
                if self.terminal_max { "Restore Panel Size" } else { "Maximize Panel Size" },
            ) {
                act = TermToolbarAction::ToggleMax;
            }
            if small_icon(ui, Icon::Trash, "Kill Terminal") {
                act = TermToolbarAction::Kill;
            }
            if ui.available_width() > 260.0
                && ui
                .add(egui::Button::new(RichText::new("Clear").font(theme::ui_font(10.5)).color(theme::TEXT_MUTED())).frame(false))
                .on_hover_text("Clear Terminal")
                .clicked()
            {
                act = TermToolbarAction::Clear;
            }
            ui.menu_button(RichText::new("▾").font(theme::ui_font(11.0)).color(theme::TEXT_MUTED()), |ui| {
                ui.label(RichText::new("New terminal with profile").font(theme::ui_font(10.5)).color(theme::TEXT_MUTED()));
                for (i, p) in tm.profiles.iter().enumerate() {
                    if ui.button(&p.name).on_hover_text(&p.program).clicked() {
                        act = TermToolbarAction::New(Some(i));
                        ui.close_menu();
                    }
                }
                ui.separator();
                ui.menu_button("Set default profile", |ui| {
                    for (i, p) in tm.profiles.iter().enumerate() {
                        if ui.radio(tm.default_profile == i, &p.name).clicked() {
                            act = TermToolbarAction::SetDefault(i);
                            ui.close_menu();
                        }
                    }
                });
            })
            .response
            .on_hover_text("Launch profile...");
            if small_icon(ui, Icon::Plus, "New Terminal (Ctrl+Shift+`)") {
                act = TermToolbarAction::New(None);
            }
            ui.add_space(6.0);
            // Session tabs (right-to-left so reverse to keep natural order)
            for (i, s) in tm.sessions.iter().enumerate().rev() {
                let narrow = ui.available_width() < 110.0;
                if narrow && i != tm.active {
                    continue;
                }
                let active = i == tm.active;
                let label = if narrow {
                    format!("{}", i + 1)
                } else {
                    format!("{} {}", i + 1, truncate_chars(&s.title(), 14))
                };
                let resp = ui.add(
                    egui::Button::new(
                        RichText::new(label)
                            .font(theme::code_font(10.5))
                            .color(if active { theme::TEXT_PRIMARY() } else { theme::TEXT_MUTED() }),
                    )
                    .fill(if active { theme::GLASS_FILL_SELECTED() } else { egui::Color32::TRANSPARENT })
                    .stroke(Stroke::NONE)
                    .min_size(egui::vec2(0.0, 20.0)),
                );
                if resp.clicked() {
                    act = TermToolbarAction::Select(i);
                }
                if resp.middle_clicked() {
                    act = TermToolbarAction::Close(i);
                }
                resp.context_menu(|ui| {
                    if ui.button("Kill Terminal").clicked() {
                        act = TermToolbarAction::Close(i);
                        ui.close_menu();
                    }
                });
            }
        });
        act
    }

    pub(crate) fn apply_terminal_action(&mut self, ctx: &egui::Context, action: TermToolbarAction) {
        match action {
            TermToolbarAction::None => {}
            TermToolbarAction::New(p) => {
                self.terminals.new_session(ctx, &self.terminal_cwd(), p);
            }
            TermToolbarAction::Select(i) => {
                self.terminals.active = i;
                self.terminals.want_focus = true;
            }
            TermToolbarAction::Close(i) => self.terminals.close(i),
            TermToolbarAction::Kill => {
                let a = self.terminals.active;
                self.terminals.close(a);
            }
            TermToolbarAction::Clear => {
                if let Some(s) = self.terminals.active_mut() {
                    s.clear();
                }
            }
            TermToolbarAction::ToggleMax => self.terminal_max = !self.terminal_max,
            TermToolbarAction::ClosePanel => {
                self.bottom_panel_open = false;
                self.terminal_max = false;
            }
            TermToolbarAction::SetDefault(i) => {
                self.terminals.default_profile = i;
                if let Some(p) = self.terminals.profiles.get(i) {
                    self.settings.set("terminal.profile", p.name.clone());
                }
            }
        }
    }

    // ── Run / tasks ────────────────────────────────────────────────────────────────────────
    pub(crate) fn show_terminal_panel(&mut self) {
        self.bottom_panel_open = true;
        self.bottom_tab = BottomTab::Terminal;
    }

    /// Runs a command line in the interactive terminal (VS Code task style).
    pub(crate) fn run_in_terminal(&mut self, ctx: &egui::Context, line: &str) {
        self.show_terminal_panel();
        let root = self.root.clone();
        self.terminals.run_in_terminal(ctx, &root, line);
        self.status_msg = format!("Running: {}", truncate_chars(line, 60));
        self.output_log.push_str(&format!("[run] {line}\n"));
    }

    fn active_shell(&self) -> ShellProfile {
        self.terminals
            .sessions
            .get(self.terminals.active)
            .filter(|s| s.is_alive())
            .map(|s| s.profile.clone())
            .or_else(|| self.terminals.profiles.get(self.terminals.default_profile).cloned())
            .unwrap_or(ShellProfile {
                name: "PowerShell".into(),
                program: "powershell.exe".into(),
                args: Vec::new(),
            })
    }

    pub(crate) fn run_active_file(&mut self, ctx: &egui::Context) {
        let Some(idx) = self.active_tab else {
            self.status_msg = "Open a file to run it".to_string();
            return;
        };
        self.save_all();
        let (path, lang) = (self.tabs[idx].path.clone(), self.tabs[idx].lang);
        match run_file_command(&self.root, &path, lang, &self.active_shell()) {
            Some(cmd) => self.run_in_terminal(ctx, &cmd),
            None => self.status_msg = format!("Don't know how to run {} files", lang.display_name()),
        }
    }

    /// F5: run the project's primary Run task, else the active file.
    pub(crate) fn run_project(&mut self, ctx: &egui::Context) {
        let tasks = detect_tasks(&self.root);
        if let Some(t) = tasks.iter().find(|t| t.group == TaskGroup::Run) {
            self.save_all();
            let c = t.command.clone();
            self.run_in_terminal(ctx, &c);
        } else {
            self.run_active_file(ctx);
        }
    }

    pub(crate) fn run_task_group(&mut self, ctx: &egui::Context, group: TaskGroup) {
        let tasks = detect_tasks(&self.root);
        if let Some(t) = tasks.iter().find(|t| t.group == group) {
            self.save_all();
            let c = t.command.clone();
            self.run_in_terminal(ctx, &c);
        } else {
            self.open_quick_pick(QuickPickKind::Task);
            self.status_msg = format!("No {group:?} task detected; pick one or add .vscode/tasks.json");
        }
    }

    pub(crate) fn stop_running(&mut self) {
        if self.active_cmd_rx.is_some() {
            self.stop_command();
        }
        if let Some(s) = self.terminals.active_mut() {
            s.write_bytes(&[0x03]);
        }
        self.status_msg = "Sent Ctrl+C".to_string();
    }

    pub(crate) fn editor_selection_text(&self, ctx: &egui::Context) -> Option<String> {
        let tab = self.tabs.get(self.active_tab?)?;
        let st = egui::TextEdit::load_state(ctx, editor_id(&tab.path))?;
        let r = st.cursor.char_range()?;
        let (a, b) = (r.primary.index.min(r.secondary.index), r.primary.index.max(r.secondary.index));
        let t = &tab.text_shadow;
        if a == b {
            // current line
            let bb = c2b(t, a);
            let (ls, le) = (line_start(t, bb), line_end(t, bb));
            return Some(t[ls..le].to_string());
        }
        Some(t[c2b(t, a)..c2b(t, b)].to_string())
    }

    pub(crate) fn editor_caret_line(&self, ctx: &egui::Context) -> usize {
        let Some(tab) = self.active_tab.and_then(|i| self.tabs.get(i)) else { return 1 };
        let caret = egui::TextEdit::load_state(ctx, editor_id(&tab.path))
            .and_then(|s| s.cursor.char_range())
            .map(|r| r.primary.index)
            .unwrap_or(0);
        let t = &tab.text_shadow;
        t[..c2b(t, caret)].matches('\n').count() + 1
    }

    /// Moves the caret of the active editor to a 1-based line (and scrolls it into view).
    pub(crate) fn goto_line_col(&mut self, line_1based: usize, col: usize) {
        if let Some(idx) = self.active_tab {
            let t = &self.tabs[idx].text_shadow;
            let mut b = 0usize;
            for _ in 1..line_1based.max(1) {
                match t[b..].find('\n') {
                    Some(p) => b += p + 1,
                    None => break,
                }
            }
            let le = line_end(t, b);
            let c = b2c(t, (b + col).min(le));
            self.pending_caret = Some((c, c));
        }
    }

    pub(crate) fn push_nav(&mut self, ctx: &egui::Context) {
        if let Some(i) = self.active_tab {
            let line = self.editor_caret_line(ctx);
            let entry = (self.tabs[i].path.clone(), line);
            if self.nav_back.last() != Some(&entry) {
                self.nav_back.push(entry);
                if self.nav_back.len() > 50 {
                    self.nav_back.remove(0);
                }
            }
            self.nav_fwd.clear();
        }
    }

    fn nav_go(&mut self, ctx: &egui::Context, back: bool) {
        let target = if back { self.nav_back.pop() } else { self.nav_fwd.pop() };
        if let Some((path, line)) = target {
            if let Some(i) = self.active_tab {
                let cur = (self.tabs[i].path.clone(), self.editor_caret_line(ctx));
                if back {
                    self.nav_fwd.push(cur);
                } else {
                    self.nav_back.push(cur);
                }
            }
            self.open_file(path);
            self.goto_line_col(line, 0);
        }
    }

    fn goto_problem(&mut self, ctx: &egui::Context, next: bool) {
        if self.problems.is_empty() {
            self.status_msg = "No problems".to_string();
            return;
        }
        let n = self.problems.len();
        self.problem_cursor = if next {
            (self.problem_cursor + 1) % n
        } else {
            (self.problem_cursor + n - 1) % n
        };
        let p = &self.problems[self.problem_cursor];
        let (file, line, msg) = (p.file_rel.clone(), p.line, p.message.clone());
        self.push_nav(ctx);
        self.open_file(self.root.join(&file));
        self.goto_line_col(line, 0);
        self.status_msg = format!("{file}:{line} {msg}");
    }

    pub(crate) fn new_untitled_file(&mut self) {
        let mut n = 1;
        let path = loop {
            let p = self.root.join(format!("Untitled-{n}.txt"));
            if !p.exists() && !self.tabs.iter().any(|t| t.path == p) {
                break p;
            }
            n += 1;
        };
        let tab = EditorTab::from_file(&self.root, path, String::new());
        self.tabs.push(tab);
        self.active_tab = Some(self.tabs.len() - 1);
        self.status_msg = "New file (Save As to choose a name)".to_string();
    }

    pub(crate) fn save_active_as(&mut self) {
        let Some(idx) = self.active_tab else { return };
        let name = self.tabs[idx]
            .path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| "untitled.txt".into());
        let Some(dest) = win32_snap::save_file_dialog("Save As", &name) else { return };
        let tab = &mut self.tabs[idx];
        tab.sync_from_shadow();
        match save_utf8_file(&dest, tab.buffer.text()) {
            Ok(()) => {
                let content = tab.buffer.text().to_string();
                let new_tab = EditorTab::from_file(&self.root, dest, content);
                self.tabs[idx] = new_tab;
                self.status_msg = format!("Saved as {}", self.tabs[idx].rel_path);
                self.refresh_workspace();
            }
            Err(e) => self.status_msg = format!("Save failed: {e}"),
        }
    }

    pub(crate) fn close_active_editor(&mut self) {
        if let Some(ci) = self.active_tab {
            self.tabs.remove(ci);
            self.active_tab = if self.tabs.is_empty() { None } else { Some(ci.min(self.tabs.len() - 1)) };
        }
    }

    pub(crate) fn cycle_editor(&mut self, forward: bool) {
        if self.tabs.is_empty() {
            return;
        }
        let n = self.tabs.len();
        let cur = self.active_tab.unwrap_or(0);
        self.active_tab = Some(if forward { (cur + 1) % n } else { (cur + n - 1) % n });
    }

    // ── Color themes ───────────────────────────────────────────────────────────────────────
    pub(crate) fn refresh_vsx_themes(&mut self) {
        self.vsx_themes = vscode_theme::discover(&self.extensions.local_dir.join("vsx"));
    }

    pub(crate) fn apply_vsx_theme(&mut self, ctx: &egui::Context, key: &str) {
        if self.vsx_themes.is_empty() {
            self.refresh_vsx_themes();
        }
        let Some(t) = self.vsx_themes.iter().find(|t| t.key() == key).cloned() else {
            self.status_msg = format!("Theme not installed: {key}");
            return;
        };
        match vscode_theme::apply(ctx, &t) {
            Ok(msg) => {
                self.active_vsx_theme = Some(key.to_string());
                self.settings.set("color_theme", format!("vsx:{key}"));
                self.status_msg = msg;
                for tab in &mut self.tabs {
                    tab.cached_galley = None;
                }
            }
            Err(e) => self.status_msg = format!("Theme error: {e}"),
        }
    }

    pub(crate) fn apply_builtin_theme(&mut self, ctx: &egui::Context, preset: theme::ThemePreset) {
        self.theme_preset = preset;
        theme::apply_theme_preset(ctx, preset);
        self.active_vsx_theme = None;
        self.settings.set("color_theme", format!("preset:{}", preset.label()));
        for tab in &mut self.tabs {
            tab.cached_galley = None;
        }
    }

    pub(crate) fn color_theme_menu(&mut self, ui: &mut Ui, ctx: &egui::Context) {
        ui.label(RichText::new("WinInfer").font(theme::ui_font(10.5)).color(theme::TEXT_MUTED()));
        for preset in [theme::ThemePreset::Twilight, theme::ThemePreset::Lagoon, theme::ThemePreset::Rosewood] {
            let sel = self.active_vsx_theme.is_none() && self.theme_preset == preset;
            if ui.selectable_label(sel, preset.label()).clicked() {
                self.apply_builtin_theme(ctx, preset);
                ui.close_menu();
            }
        }
        self.refresh_vsx_themes();
        if !self.vsx_themes.is_empty() {
            ui.separator();
            ui.label(RichText::new("Installed extensions").font(theme::ui_font(10.5)).color(theme::TEXT_MUTED()));
            let themes = self.vsx_themes.clone();
            for t in themes {
                let key = t.key();
                let sel = self.active_vsx_theme.as_deref() == Some(key.as_str());
                if ui
                    .selectable_label(sel, format!("{}{}", t.label, if t.dark { "" } else { "  (light)" }))
                    .on_hover_text(&t.ext_id)
                    .clicked()
                {
                    self.apply_vsx_theme(ctx, &key);
                    ui.close_menu();
                }
            }
        }
        ui.separator();
        if ui.button("Browse Color Themes in Marketplace...").clicked() {
            self.left_panel_open = true;
            self.left_tab = LeftTab::Extensions;
            self.extensions.query = "theme".to_string();
            self.extensions.market_category = "Themes".to_string();
            self.extensions.search_marketplace();
            ui.close_menu();
        }
    }

    // ── Settings ───────────────────────────────────────────────────────────────────────────
    pub(crate) fn apply_saved_settings(&mut self) {
        self.auto_save = self.settings.get_bool("auto_save", false);
        self.code_font_size = self.settings.get_f32("editor.font_size", 12.0).clamp(9.0, 28.0);
        self.terminals.font_size = (self.code_font_size + 0.5).clamp(9.0, 28.0);
        self.word_wrap = self.settings.get_bool("editor.word_wrap", self.word_wrap);
        self.show_minimap = self.settings.get_bool("editor.minimap", self.show_minimap);
        if let Some(name) = self.settings.get("terminal.profile") {
            if let Some(i) = self.terminals.profiles.iter().position(|p| p.name == name) {
                self.terminals.default_profile = i;
            }
        }
        self.max_reply_tokens = self
            .settings
            .get("chat.max_reply_tokens")
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(0);
        self.skills = crate::skills::load_skills(&self.root, self.has_folder);
        self.enabled_skills = self
            .settings
            .get("chat.enabled_skills")
            .map(|v| {
                v.split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        self.snippets = SnippetIndex::load(&self.extensions.local_dir.join("vsx"), &self.root);
        self.refresh_vsx_themes();
    }

    /// First-frame work that needs the egui context (restores the saved color theme).
    pub(crate) fn first_frame(&mut self, ctx: &egui::Context) {
        self.ectx = ctx.clone();
        if self.theme_applied {
            return;
        }
        self.theme_applied = true;
        let cli_theme = std::env::args().any(|a| a == "--theme");
        if cli_theme {
            return;
        }
        if let Some(v) = self.settings.get("color_theme").map(str::to_string) {
            if let Some(key) = v.strip_prefix("vsx:") {
                self.apply_vsx_theme(ctx, key);
            } else if let Some(p) = v.strip_prefix("preset:") {
                let preset = match p {
                    "Lagoon" => theme::ThemePreset::Lagoon,
                    "Rosewood" => theme::ThemePreset::Rosewood,
                    _ => theme::ThemePreset::Twilight,
                };
                self.theme_preset = preset;
                theme::apply_theme_preset(ctx, preset);
            }
        }
    }

    /// Auto-save (VS Code "afterDelay", 1s) + persist view toggles.
    pub(crate) fn tick_auto_save(&mut self, ctx: &egui::Context) {
        self.settings.set("editor.word_wrap", if self.word_wrap { "1" } else { "0" });
        self.settings.set("editor.minimap", if self.show_minimap { "1" } else { "0" });
        if !self.auto_save {
            return;
        }
        let dirty = self.tabs.iter().any(|t| t.shadow_dirty || t.buffer.is_dirty());
        if !dirty {
            self.last_edit_at = None;
            return;
        }
        let since = *self.last_edit_at.get_or_insert_with(std::time::Instant::now);
        if since.elapsed() >= std::time::Duration::from_millis(1000) {
            for tab in &mut self.tabs {
                tab.sync_from_shadow();
                if tab.buffer.is_dirty()
                    && tab.path.parent().is_some_and(|p| p.is_dir())
                    && save_utf8_file(&tab.path, tab.buffer.text()).is_ok()
                {
                    tab.buffer.mark_saved();
                }
            }
            self.last_edit_at = None;
        } else {
            ctx.request_repaint_after(std::time::Duration::from_millis(1000));
        }
    }

    /// Kiro-style steering: Markdown rules from `.kiro/steering/` (and `AGENTS.md`) that are
    /// prepended to the agent's system prompt. Cached by directory mtime.
    pub(crate) fn steering_text(&mut self) -> String {
        let dirs = [self.root.join(".kiro").join("steering"), self.root.join(".wininfer").join("steering")];
        let mut files: Vec<PathBuf> = Vec::new();
        for d in &dirs {
            if let Ok(rd) = fs::read_dir(d) {
                for e in rd.flatten() {
                    let p = e.path();
                    if p.extension().is_some_and(|x| x == "md") {
                        files.push(p);
                    }
                }
            }
        }
        for f in ["AGENTS.md", ".kiro/AGENTS.md"] {
            let p = self.root.join(f);
            if p.is_file() {
                files.push(p);
            }
        }
        files.sort();
        let stamp: u64 = files
            .iter()
            .filter_map(|p| fs::metadata(p).ok()?.modified().ok())
            .filter_map(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs())
            .fold(files.len() as u64, |a, b| a.wrapping_mul(31).wrapping_add(b));
        if self.steering_cache.0 == stamp {
            return self.steering_cache.1.clone();
        }
        let mut out = String::new();
        for p in &files {
            if let Ok(t) = fs::read_to_string(p) {
                // Respect Kiro front-matter `inclusion: manual` (skip) ; default is always.
                if t.starts_with("---") && t.lines().take(8).any(|l| l.trim() == "inclusion: manual") {
                    continue;
                }
                let rel = p.strip_prefix(&self.root).unwrap_or(p).display().to_string();
                out.push_str(&format!("## Steering: {rel}\n{}\n\n", truncate_utf8_bytes(t.trim(), 6000)));
            }
        }
        self.steering_cache = (stamp, out.clone());
        out
    }

    // ── Quick picks ────────────────────────────────────────────────────────────────────────
    pub(crate) fn open_quick_pick(&mut self, kind: QuickPickKind) {
        self.quick_pick = Some(kind);
        self.quick_pick_query.clear();
        self.quick_pick_sel = 0;
        self.quick_pick_fresh = true;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum QuickPickKind {
    Symbol,
    Task,
    Snippet,
    Theme,
    TerminalProfile,
}

// ════════════════════════════════════════════════════════════════════════════════════════════
// Menu bar
// ════════════════════════════════════════════════════════════════════════════════════════════

fn item(ui: &mut Ui, label: &str, shortcut: &str) -> bool {
    let mut b = egui::Button::new(label);
    if !shortcut.is_empty() {
        b = b.shortcut_text(shortcut);
    }
    let clicked = ui.add(b).clicked();
    if clicked {
        ui.close_menu();
    }
    clicked
}

fn item_enabled(ui: &mut Ui, enabled: bool, label: &str, shortcut: &str) -> bool {
    let mut b = egui::Button::new(label);
    if !shortcut.is_empty() {
        b = b.shortcut_text(shortcut);
    }
    let clicked = ui.add_enabled(enabled, b).clicked();
    if clicked {
        ui.close_menu();
    }
    clicked
}

fn toggle(ui: &mut Ui, on: bool, label: &str, shortcut: &str) -> bool {
    item(ui, &format!("{} {label}", if on { "✓" } else { "   " }), shortcut)
}

impl AppState {
    fn editor_cmd(&mut self, cmd: EditorCmd) {
        if self.active_tab.is_some() {
            self.pending_editor_cmd = Some(cmd);
        } else {
            self.status_msg = "No active editor".to_string();
        }
    }

    /// Renders the full menu bar. Returns the right edge (for layout of the title bar).
    pub(crate) fn render_menu_bar(&mut self, ui: &mut Ui, ctx: &egui::Context, compact: bool) {
        let title = |s: &str| RichText::new(s).font(theme::ui_font(12.0)).color(theme::TEXT_BODY());
        ui.style_mut().spacing.menu_width = 260.0;
        if compact {
            ui.menu_button(title("☰"), |ui| {
                ui.menu_button("File", |ui| self.menu_file(ui, ctx));
                ui.menu_button("Edit", |ui| self.menu_edit(ui, ctx));
                ui.menu_button("Selection", |ui| self.menu_selection(ui));
                ui.menu_button("View", |ui| self.menu_view(ui, ctx));
                ui.menu_button("Go", |ui| self.menu_go(ui, ctx));
                ui.menu_button("Run", |ui| self.menu_run(ui, ctx));
                ui.menu_button("Terminal", |ui| self.menu_terminal(ui, ctx));
                ui.menu_button("Help", |ui| self.menu_help(ui));
            });
            return;
        }
        ui.menu_button(title("File"), |ui| self.menu_file(ui, ctx));
        ui.menu_button(title("Edit"), |ui| self.menu_edit(ui, ctx));
        ui.menu_button(title("Selection"), |ui| self.menu_selection(ui));
        ui.menu_button(title("View"), |ui| self.menu_view(ui, ctx));
        ui.menu_button(title("Go"), |ui| self.menu_go(ui, ctx));
        ui.menu_button(title("Run"), |ui| self.menu_run(ui, ctx));
        ui.menu_button(title("Terminal"), |ui| self.menu_terminal(ui, ctx));
        ui.menu_button(title("Help"), |ui| self.menu_help(ui));
    }

    fn menu_file(&mut self, ui: &mut Ui, ctx: &egui::Context) {
        let has_tab = self.active_tab.is_some();
        if item(ui, "New Text File", "Ctrl+N") {
            self.new_untitled_file();
        }
        if item(ui, "New File...", "Ctrl+Alt+N") {
            self.left_panel_open = true;
            self.left_tab = LeftTab::Files;
            self.new_entry_kind = Some(false);
            self.new_entry_name.clear();
        }
        if item(ui, "New Folder...", "") {
            self.left_panel_open = true;
            self.left_tab = LeftTab::Files;
            self.new_entry_kind = Some(true);
            self.new_entry_name.clear();
        }
        if item(ui, "New Window", "Ctrl+Shift+N") {
            self.spawn_empty_window();
        }
        ui.separator();
        if item(ui, "Open File...", "") {
            if let Some(p) = win32_snap::pick_file("Open File") {
                self.open_file(p);
            }
        }
        if item(ui, "Open Folder...", "Ctrl+O") {
            if let Some(dir) = win32_snap::pick_folder("Open Folder") {
                self.open_project_folder(dir);
            }
        }
        if item(ui, "Open Folder in New Window...", "") {
            if let Some(dir) = win32_snap::pick_folder("Open Folder in New Window") {
                self.spawn_new_window(&dir);
            }
        }
        ui.menu_button("Open Recent", |ui| {
            if self.recent_projects.is_empty() {
                ui.label(RichText::new("No recent folders").color(theme::TEXT_MUTED()));
            }
            for p in self.recent_projects.clone() {
                let lbl = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| p.to_string_lossy().to_string());
                if ui.button(lbl).on_hover_text(p.to_string_lossy()).clicked() {
                    ui.close_menu();
                    self.open_project_folder(p);
                }
            }
        });
        ui.separator();
        if item_enabled(ui, has_tab, "Save", "Ctrl+S") {
            self.save_active();
        }
        if item_enabled(ui, has_tab, "Save As...", "Ctrl+Shift+Alt+S") {
            self.save_active_as();
        }
        if item(ui, "Save All", "Ctrl+Shift+S") {
            self.save_all();
        }
        if toggle(ui, self.auto_save, "Auto Save", "") {
            self.auto_save = !self.auto_save;
            self.settings.set("auto_save", if self.auto_save { "1" } else { "0" });
        }
        ui.separator();
        if item_enabled(ui, has_tab, "Revert File", "") {
            self.reload_active_file();
        }
        if item_enabled(ui, has_tab, "Close Editor", "Ctrl+W") {
            self.close_active_editor();
        }
        if item(ui, "Close All Editors", "") {
            self.tabs.clear();
            self.active_tab = None;
        }
        ui.separator();
        if item(ui, "Reveal in File Explorer", "Shift+Alt+R") {
            self.reveal_active_in_explorer();
        }
        if item(ui, "Open External Terminal", "") {
            self.open_external_terminal();
        }
        ui.menu_button("Preferences", |ui| {
            if item(ui, "Settings", "Ctrl+,") {
                self.show_settings = true;
            }
            if item(ui, "Keyboard Shortcuts", "") {
                self.show_shortcuts = true;
            }
            ui.menu_button("Color Theme", |ui| self.color_theme_menu(ui, ctx));
            if item(ui, "Extensions", "Ctrl+Shift+X") {
                self.left_panel_open = true;
                self.left_tab = LeftTab::Extensions;
            }
        });
        ui.separator();
        if item(ui, "Exit", "Alt+F4") {
            ctx.send_viewport_cmd(ViewportCommand::Close);
        }
    }

    fn menu_edit(&mut self, ui: &mut Ui, ctx: &egui::Context) {
        let has_tab = self.active_tab.is_some();
        if item_enabled(ui, has_tab, "Undo", "Ctrl+Z") {
            self.editor_cmd(EditorCmd::Undo);
        }
        if item_enabled(ui, has_tab, "Redo", "Ctrl+Y") {
            self.editor_cmd(EditorCmd::Redo);
        }
        ui.separator();
        if item_enabled(ui, has_tab, "Cut", "Ctrl+X") {
            self.editor_cmd(EditorCmd::Cut);
        }
        if item_enabled(ui, has_tab, "Copy", "Ctrl+C") {
            self.editor_cmd(EditorCmd::Copy);
        }
        if item_enabled(ui, has_tab, "Paste", "Ctrl+V") {
            if let Some(t) = arboard::Clipboard::new().ok().and_then(|mut c| c.get_text().ok()) {
                self.editor_cmd(EditorCmd::Paste(t));
            }
        }
        ui.separator();
        if item_enabled(ui, has_tab, "Find", "Ctrl+F") {
            self.show_find = true;
        }
        if item_enabled(ui, has_tab, "Replace", "Ctrl+H") {
            self.show_find = true;
        }
        ui.separator();
        if item(ui, "Find in Files", "Ctrl+Shift+F") {
            self.left_panel_open = true;
            self.left_tab = LeftTab::Search;
        }
        ui.separator();
        if item_enabled(ui, has_tab, "Toggle Line Comment", "Ctrl+/") {
            self.editor_cmd(EditorCmd::ToggleLineComment);
        }
        if item_enabled(ui, has_tab, "Toggle Block Comment", "Shift+Alt+A") {
            self.editor_cmd(EditorCmd::ToggleBlockComment);
        }
        if item_enabled(ui, has_tab, "Insert Snippet...", "") {
            self.open_quick_pick(QuickPickKind::Snippet);
        }
        ui.separator();
        if item_enabled(ui, has_tab, "Format Document", "Shift+Alt+F") {
            self.format_active_file();
        }
        if item_enabled(ui, has_tab, "Trim Trailing Whitespace", "") {
            self.trim_trailing_whitespace();
        }
        ui.menu_button("Line Endings", |ui| {
            if item(ui, "Convert to LF", "") {
                self.convert_line_endings(false);
            }
            if item(ui, "Convert to CRLF", "") {
                self.convert_line_endings(true);
            }
        });
        ui.separator();
        if item_enabled(ui, has_tab, "Copy File Path", "Shift+Alt+C") {
            if let Some(i) = self.active_tab {
                ctx.copy_text(self.tabs[i].path.display().to_string());
                self.status_msg = "Copied file path".to_string();
            }
        }
        if item_enabled(ui, has_tab, "Copy Relative Path", "") {
            if let Some(i) = self.active_tab {
                ctx.copy_text(self.tabs[i].rel_path.clone());
                self.status_msg = "Copied relative path".to_string();
            }
        }
    }

    fn menu_selection(&mut self, ui: &mut Ui) {
        let e = self.active_tab.is_some();
        let entries: [(&str, &str, Option<EditorCmd>); 17] = [
            ("Select All", "Ctrl+A", Some(EditorCmd::SelectAll)),
            ("Expand Line Selection", "Ctrl+L", Some(EditorCmd::SelectLine)),
            ("", "", None),
            ("Copy Line Up", "Shift+Alt+Up", Some(EditorCmd::CopyLineUp)),
            ("Copy Line Down", "Shift+Alt+Down", Some(EditorCmd::CopyLineDown)),
            ("Move Line Up", "Alt+Up", Some(EditorCmd::MoveLineUp)),
            ("Move Line Down", "Alt+Down", Some(EditorCmd::MoveLineDown)),
            ("Delete Line", "Ctrl+Shift+K", Some(EditorCmd::DeleteLine)),
            ("", "", None),
            ("Insert Line Below", "Ctrl+Enter", Some(EditorCmd::InsertLineBelow)),
            ("Insert Line Above", "Ctrl+Shift+Enter", Some(EditorCmd::InsertLineAbove)),
            ("Indent Line", "Ctrl+]", Some(EditorCmd::Indent)),
            ("Outdent Line", "Ctrl+[", Some(EditorCmd::Outdent)),
            ("", "", None),
            ("Select Next Occurrence", "Ctrl+D", Some(EditorCmd::SelectNextOccurrence)),
            ("Go to Bracket", "Ctrl+Shift+\\", Some(EditorCmd::GoToBracket)),
            ("Sort Lines Ascending", "", Some(EditorCmd::SortLines)),
        ];
        for (label, sc, cmd) in entries {
            match cmd {
                None => {
                    ui.separator();
                }
                Some(c) => {
                    if item_enabled(ui, e, label, sc) {
                        self.editor_cmd(c);
                    }
                }
            }
        }
        ui.menu_button("Transform", |ui| {
            if item_enabled(ui, e, "Transform to Uppercase", "") {
                self.editor_cmd(EditorCmd::UpperCase);
            }
            if item_enabled(ui, e, "Transform to Lowercase", "") {
                self.editor_cmd(EditorCmd::LowerCase);
            }
        });
    }

    fn menu_view(&mut self, ui: &mut Ui, ctx: &egui::Context) {
        if item(ui, "Command Palette...", "Ctrl+Shift+P") {
            self.show_palette = true;
            self.palette_query.clear();
            self.palette_selected = 0;
        }
        ui.separator();
        let views: [(&str, &str, LeftTab); 6] = [
            ("Explorer", "Ctrl+Shift+E", LeftTab::Files),
            ("Search", "Ctrl+Shift+F", LeftTab::Search),
            ("Source Control", "Ctrl+Shift+G", LeftTab::Git),
            ("Run and Debug", "Ctrl+Shift+D", LeftTab::RunDebug),
            ("Extensions", "Ctrl+Shift+X", LeftTab::Extensions),
            ("Agents", "", LeftTab::Agents),
        ];
        for (label, sc, tab) in views {
            if item(ui, label, sc) {
                self.left_panel_open = true;
                self.left_tab = tab;
            }
        }
        if item(ui, "Outline", "") {
            self.left_panel_open = true;
            self.left_tab = LeftTab::Outline;
        }
        ui.separator();
        let panels: [(&str, &str, BottomTab); 5] = [
            ("Terminal", "Ctrl+`", BottomTab::Terminal),
            ("Tasks", "", BottomTab::Tasks),
            ("Problems", "Ctrl+Shift+M", BottomTab::Problems),
            ("Output", "Ctrl+Shift+U", BottomTab::Output),
            ("Debug Console", "Ctrl+Shift+Y", BottomTab::DebugConsole),
        ];
        for (label, sc, tab) in panels {
            if item(ui, label, sc) {
                self.bottom_panel_open = true;
                self.bottom_tab = tab;
            }
        }
        ui.separator();
        if item(ui, "Agent Chat", "Ctrl+Shift+A") {
            self.right_panel_open = true;
            self.right_tab = RightTab::Agent;
        }
        if toggle(ui, self.agent_focus_mode, "Agent Focus Mode", "Ctrl+Shift+Space") {
            self.agent_focus_mode = !self.agent_focus_mode;
        }
        if item(ui, "Review Agent Edits", "") {
            self.show_review_modal = true;
        }
        if item(ui, "Models", "") {
            self.hub.show_models_tab = true;
self.hub.models_tab_focused = true;
            self.hub.refresh_local_models();
        }
        ui.separator();
        ui.menu_button("Appearance", |ui| {
            if toggle(ui, self.left_panel_open, "Primary Side Bar", "Ctrl+B") {
                self.left_panel_open = !self.left_panel_open;
            }
            if toggle(ui, self.right_panel_open, "Secondary Side Bar (Agent)", "Ctrl+Alt+B") {
                self.right_panel_open = !self.right_panel_open;
            }
            if toggle(ui, self.bottom_panel_open, "Panel", "Ctrl+J") {
                self.bottom_panel_open = !self.bottom_panel_open;
            }
            if toggle(ui, self.focus_mode, "Zen Mode", "") {
                self.focus_mode = !self.focus_mode;
            }
            ui.separator();
            if toggle(ui, self.show_minimap, "Minimap", "") {
                self.show_minimap = !self.show_minimap;
            }
            if toggle(ui, self.show_line_numbers, "Line Numbers", "") {
                self.show_line_numbers = !self.show_line_numbers;
            }
            ui.separator();
            if item(ui, "Zoom In", "Ctrl+=") {
                self.set_font_size(self.code_font_size + 1.0);
            }
            if item(ui, "Zoom Out", "Ctrl+-") {
                self.set_font_size(self.code_font_size - 1.0);
            }
            if item(ui, "Reset Zoom", "Ctrl+0") {
                self.set_font_size(12.0);
            }
        });
        ui.menu_button("Editor Layout", |ui| {
            if item_enabled(ui, self.active_tab.is_some(), "Split Editor Right", "Ctrl+\\") {
                self.split_tab = if self.split_tab.is_some() { None } else { self.active_tab };
            }
        });
        ui.menu_button("Color Theme", |ui| self.color_theme_menu(ui, ctx));
        if toggle(ui, self.word_wrap, "Word Wrap", "Alt+Z") {
            self.word_wrap = !self.word_wrap;
            for t in &mut self.tabs {
                t.cached_galley = None;
            }
        }
    }

    pub(crate) fn set_font_size(&mut self, sz: f32) {
        self.code_font_size = sz.clamp(9.0, 28.0);
        self.terminals.font_size = (self.code_font_size + 0.5).clamp(9.0, 28.0);
        for t in &mut self.tabs {
            t.cached_galley = None;
        }
        self.settings.set("editor.font_size", format!("{}", self.code_font_size));
        self.status_msg = format!("Font size: {:.0}px", self.code_font_size);
    }

    fn menu_go(&mut self, ui: &mut Ui, ctx: &egui::Context) {
        let e = self.active_tab.is_some();
        if item_enabled(ui, !self.nav_back.is_empty(), "Back", "Alt+Left") {
            self.nav_go(ctx, true);
        }
        if item_enabled(ui, !self.nav_fwd.is_empty(), "Forward", "Alt+Right") {
            self.nav_go(ctx, false);
        }
        ui.separator();
        if item(ui, "Go to File...", "Ctrl+P") {
            self.show_quick_open = true;
        }
        if item_enabled(ui, e, "Go to Symbol in Editor...", "Ctrl+Shift+O") {
            self.open_quick_pick(QuickPickKind::Symbol);
        }
        if item_enabled(ui, e, "Go to Line/Column...", "Ctrl+G") {
            self.show_goto_line = true;
        }
        if item_enabled(ui, e, "Go to Bracket", "Ctrl+Shift+\\") {
            self.editor_cmd(EditorCmd::GoToBracket);
        }
        ui.separator();
        if item_enabled(ui, self.tabs.len() > 1, "Next Editor", "Ctrl+PageDown") {
            self.cycle_editor(true);
        }
        if item_enabled(ui, self.tabs.len() > 1, "Previous Editor", "Ctrl+PageUp") {
            self.cycle_editor(false);
        }
        ui.separator();
        if item(ui, "Next Problem", "F8") {
            self.goto_problem(ctx, true);
        }
        if item(ui, "Previous Problem", "Shift+F8") {
            self.goto_problem(ctx, false);
        }
    }

    fn menu_run(&mut self, ui: &mut Ui, ctx: &egui::Context) {
        if item(ui, "Run Project", "F5") {
            self.run_project(ctx);
        }
        if item_enabled(ui, self.active_tab.is_some(), "Run Active File", "Ctrl+F5") {
            self.run_active_file(ctx);
        }
        if item(ui, "Stop", "Shift+F5") {
            self.stop_running();
        }
        ui.separator();
        if item(ui, "Run Build Task", "Ctrl+Shift+B") {
            self.run_task_group(ctx, TaskGroup::Build);
        }
        if item(ui, "Run Test Task", "") {
            self.run_task_group(ctx, TaskGroup::Test);
        }
        if item(ui, "Run Task...", "") {
            self.open_quick_pick(QuickPickKind::Task);
        }
        ui.separator();
        if item(ui, "Configure Tasks (tasks.json)", "") {
            self.configure_tasks_json();
        }
    }

    pub(crate) fn configure_tasks_json(&mut self) {
        let dir = self.root.join(".vscode");
        let path = dir.join("tasks.json");
        if !path.exists() {
            let _ = fs::create_dir_all(&dir);
            let detected = detect_tasks(&self.root);
            let mut tasks = Vec::new();
            for t in detected.iter().filter(|t| t.source != "tasks.json").take(6) {
                let group = match t.group {
                    TaskGroup::Build => ",\n      \"group\": \"build\"",
                    TaskGroup::Test => ",\n      \"group\": \"test\"",
                    _ => "",
                };
                tasks.push(format!(
                    "    {{\n      \"label\": {:?},\n      \"type\": \"shell\",\n      \"command\": {:?}{group}\n    }}",
                    t.label, t.command
                ));
            }
            if tasks.is_empty() {
                tasks.push("    {\n      \"label\": \"echo\",\n      \"type\": \"shell\",\n      \"command\": \"echo Hello from WinInfer\"\n    }".to_string());
            }
            let body = format!("{{\n  \"version\": \"2.0.0\",\n  \"tasks\": [\n{}\n  ]\n}}\n", tasks.join(",\n"));
            let _ = fs::write(&path, body);
            self.refresh_workspace();
        }
        self.open_file(path);
    }

    fn menu_terminal(&mut self, ui: &mut Ui, ctx: &egui::Context) {
        if item(ui, "New Terminal", "Ctrl+Shift+`") {
            self.show_terminal_panel();
            self.terminals.new_session(ctx, &self.terminal_cwd(), None);
        }
        ui.menu_button("New Terminal With Profile", |ui| {
            for (i, p) in self.terminals.profiles.clone().iter().enumerate() {
                if item(ui, &p.name, "") {
                    self.show_terminal_panel();
                    self.terminals.new_session(ctx, &self.terminal_cwd(), Some(i));
                }
            }
        });
        ui.separator();
        if item(ui, "Run Task...", "") {
            self.open_quick_pick(QuickPickKind::Task);
        }
        if item(ui, "Run Build Task...", "Ctrl+Shift+B") {
            self.run_task_group(ctx, TaskGroup::Build);
        }
        if item_enabled(ui, self.active_tab.is_some(), "Run Active File", "") {
            self.run_active_file(ctx);
        }
        if item_enabled(ui, self.active_tab.is_some(), "Run Selected Text", "") {
            if let Some(t) = self.editor_selection_text(ctx) {
                self.run_in_terminal(ctx, &t);
            }
        }
        ui.separator();
        let has = !self.terminals.sessions.is_empty();
        if item_enabled(ui, has, "Clear Terminal", "") {
            if let Some(s) = self.terminals.active_mut() {
                s.clear();
            }
        }
        if item_enabled(ui, has, "Kill Terminal", "") {
            let a = self.terminals.active;
            self.terminals.close(a);
        }
        if item_enabled(ui, has, "Kill All Terminals", "") {
            self.terminals.close_all();
        }
        ui.separator();
        ui.menu_button("Configure Default Profile", |ui| {
            for (i, p) in self.terminals.profiles.clone().iter().enumerate() {
                if ui.radio(self.terminals.default_profile == i, &p.name).clicked() {
                    self.apply_terminal_action(ctx, TermToolbarAction::SetDefault(i));
                    ui.close_menu();
                }
            }
        });
        if item(ui, "Open External Terminal", "") {
            self.open_external_terminal();
        }
    }

    fn menu_help(&mut self, ui: &mut Ui) {
        if item(ui, "Welcome", "") {
            self.show_welcome = true;
        }
        if item(ui, "Show All Commands", "Ctrl+Shift+P") {
            self.show_palette = true;
            self.palette_query.clear();
        }
        if item(ui, "Keyboard Shortcuts Reference", "") {
            self.show_shortcuts = true;
        }
        if item(ui, "Documentation (README)", "") {
            let readme = settings::ide_home().join("README.md");
            if readme.is_file() {
                self.open_file(readme);
            }
        }
        ui.separator();
        if item(ui, "Local Model Status", "") {
            self.hub.show_backend_popover = true;
            self.hub.refresh_status();
        }
        if item(ui, "Show Logs (Output)", "Ctrl+Shift+U") {
            self.bottom_panel_open = true;
            self.bottom_tab = BottomTab::Output;
        }
        if item(ui, "Developer Utilities", "Ctrl+Shift+T") {
            self.dev_tools.open = true;
        }
        ui.separator();
        if item(ui, "About WinInfer IDE", "") {
            self.show_about = true;
        }
    }

    // ── Global keybindings added on top of `handle_shortcuts` ─────────────────────────────────
    pub(crate) fn handle_ide_shortcuts(&mut self, ctx: &egui::Context) {
        let pressed = |key: Key, ctrl: bool, shift: bool, alt: bool| {
            ctx.input(|i| {
                i.events.iter().any(|ev| {
                    matches!(ev, Event::Key { key: k, pressed: true, modifiers: m, .. }
                        if *k == key && (m.ctrl || m.command) == ctrl && m.shift == shift && m.alt == alt)
                })
            })
        };
        if self.terminals.focused {
            // Only IDE-level chords while typing in the terminal.
            if pressed(Key::Backtick, true, true, false) {
                self.terminals.new_session(ctx, &self.terminal_cwd(), None);
            }
            if pressed(Key::F5, false, false, false) {
                self.run_project(ctx);
            }
            return;
        }
        if pressed(Key::Backtick, true, true, false) {
            self.show_terminal_panel();
            self.terminals.new_session(ctx, &self.terminal_cwd(), None);
        } else if pressed(Key::Backtick, true, false, false) {
            // Ctrl+`: focus the terminal (toggle handled by existing Ctrl+J/` binding)
            self.bottom_tab = BottomTab::Terminal;
            self.terminals.want_focus = true;
        } else if pressed(Key::F5, true, false, false) {
            self.run_active_file(ctx);
        } else if pressed(Key::F5, false, true, false) {
            self.stop_running();
        } else if pressed(Key::F5, false, false, false) {
            self.run_project(ctx);
        } else if pressed(Key::B, true, true, false) {
            self.run_task_group(ctx, TaskGroup::Build);
        } else if pressed(Key::N, true, false, false) {
            self.new_untitled_file();
        } else if pressed(Key::N, true, false, true) {
            self.left_panel_open = true;
            self.left_tab = LeftTab::Files;
            self.new_entry_kind = Some(false);
            self.new_entry_name.clear();
        } else if pressed(Key::S, true, true, true) {
            self.save_active_as();
        } else if pressed(Key::O, true, true, false) {
            self.open_quick_pick(QuickPickKind::Symbol);
        } else if pressed(Key::P, true, true, false) || pressed(Key::F1, false, false, false) {
            self.show_palette = true;
            self.palette_query.clear();
            self.palette_selected = 0;
        } else if pressed(Key::E, true, true, false) {
            self.left_panel_open = true;
            self.left_tab = LeftTab::Files;
        } else if pressed(Key::G, true, true, false) {
            self.left_panel_open = true;
            self.left_tab = LeftTab::Git;
        } else if pressed(Key::D, true, true, false) {
            self.left_panel_open = true;
            self.left_tab = LeftTab::RunDebug;
        } else if pressed(Key::M, true, true, false) {
            self.bottom_panel_open = true;
            self.bottom_tab = BottomTab::Problems;
        } else if pressed(Key::U, true, true, false) {
            self.bottom_panel_open = true;
            self.bottom_tab = BottomTab::Output;
        } else if pressed(Key::Y, true, true, false) {
            self.bottom_panel_open = true;
            self.bottom_tab = BottomTab::DebugConsole;
        } else if pressed(Key::Comma, true, false, false) {
            self.show_settings = true;
        } else if pressed(Key::H, true, false, false) {
            self.show_find = true;
        } else if pressed(Key::PageDown, true, false, false) {
            self.cycle_editor(true);
        } else if pressed(Key::PageUp, true, false, false) {
            self.cycle_editor(false);
        } else if pressed(Key::F8, false, false, false) {
            self.goto_problem(ctx, true);
        } else if pressed(Key::F8, false, true, false) {
            self.goto_problem(ctx, false);
        } else if pressed(Key::ArrowLeft, false, false, true) {
            self.nav_go(ctx, true);
        } else if pressed(Key::ArrowRight, false, false, true) {
            self.nav_go(ctx, false);
        } else if pressed(Key::F, false, true, true) {
            self.format_active_file();
        } else if pressed(Key::R, false, true, true) {
            self.reveal_active_in_explorer();
        } else if pressed(Key::Backslash, true, false, false) {
            self.split_tab = if self.split_tab.is_some() { None } else { self.active_tab };
        } else if pressed(Key::B, true, false, true) {
            self.right_panel_open = !self.right_panel_open;
        }
    }

    // ── Windows: quick picks, about, shortcuts, welcome ───────────────────────────────────────
    pub(crate) fn render_ide_windows(&mut self, ctx: &egui::Context) {
        if let Some(kind) = self.quick_pick {
            self.render_quick_pick(ctx, kind);
        }
        if self.show_about {
            let mut open = true;
            egui::Window::new("About WinInfer IDE")
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
                .show(ctx, |ui| {
                    ui.label(RichText::new("WinInfer Agent IDE").font(theme::ui_font(16.0)).strong());
                    ui.label(format!("Version {}", env!("CARGO_PKG_VERSION")));
                    ui.label("Native Rust IDE (egui/wgpu) with a fully local LLM agent.");
                    ui.separator();
                    ui.label(format!("Local model: {} ({})", self.hub.status.short_label(), if self.hub.status.model.is_empty() { "none loaded" } else { &self.hub.status.model }));
                    ui.label(format!("Host: {}", self.hub.host_addr));
                    ui.label(format!("Workspace: {}", self.root.display()));
                    ui.label(format!("Data dir: {}", settings::ide_home().display()));
                    ui.label(format!("Extensions dir: {}", self.extensions.local_dir.display()));
                    ui.label(format!("Snippets loaded: {}", self.snippets.count()));
                    ui.label(format!("Shells: {}", self.terminals.profiles.iter().map(|p| p.name.as_str()).collect::<Vec<_>>().join(", ")));
                    ui.separator();
                    ui.label(RichText::new("VS Code extension compatibility: color themes, snippets and manifests are applied natively. Extensions that need the Node.js extension host (language servers, debuggers, webviews) are installed but not executed.").font(theme::ui_font(11.0)).color(theme::TEXT_MUTED()));
                });
            self.show_about = open;
        }
        if self.show_shortcuts {
            let mut open = true;
            egui::Window::new("Keyboard Shortcuts")
                .open(&mut open)
                .default_size([520.0, 520.0])
                .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
                .show(ctx, |ui| {
                    ScrollArea::vertical().show(ui, |ui| {
                        egui::Grid::new("kb_grid").striped(true).num_columns(2).show(ui, |ui| {
                            for (k, d) in SHORTCUTS {
                                ui.label(RichText::new(*k).font(theme::code_font(11.5)).color(theme::PURPLE()));
                                ui.label(*d);
                                ui.end_row();
                            }
                        });
                    });
                });
            self.show_shortcuts = open;
        }
        if self.show_welcome {
            let mut open = true;
            egui::Window::new("Welcome to WinInfer")
                .open(&mut open)
                .collapsible(false)
                .default_width(460.0)
                .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
                .show(ctx, |ui| {
                    ui.label(RichText::new("Start").font(theme::ui_font(14.0)).strong());
                    if ui.link("New File...").clicked() {
                        self.new_untitled_file();
                    }
                    if ui.link("Open Folder...").clicked() {
                        if let Some(dir) = win32_snap::pick_folder("Open Folder") {
                            self.open_project_folder(dir);
                        }
                    }
                    if ui.link("New Terminal").clicked() {
                        self.show_terminal_panel();
                        self.terminals.new_session(ctx, &self.terminal_cwd(), None);
                    }
                    ui.add_space(6.0);
                    ui.label(RichText::new("Local AI").font(theme::ui_font(14.0)).strong());
                    if ui.link("Load local model").clicked() {
                        self.hub.quick_load_first(&mut self.selected_model);
                    }
                    if ui.link("Manage / download models").clicked() {
                        self.hub.show_models_tab = true;
self.hub.models_tab_focused = true;
                        self.hub.refresh_local_models();
                    }
                    if ui.link("Open Agent chat").clicked() {
                        self.right_panel_open = true;
                        self.right_tab = RightTab::Agent;
                    }
                    ui.add_space(6.0);
                    ui.label(RichText::new("Customize").font(theme::ui_font(14.0)).strong());
                    if ui.link("Browse extensions (Open VSX)").clicked() {
                        self.left_panel_open = true;
                        self.left_tab = LeftTab::Extensions;
                    }
                    if ui.link("Keyboard shortcuts").clicked() {
                        self.show_shortcuts = true;
                    }
                    if ui.link("Steering: create .kiro/steering/project.md").clicked() {
                        self.create_steering_file();
                    }
                    if !self.recent_projects.is_empty() {
                        ui.add_space(6.0);
                        ui.label(RichText::new("Recent").font(theme::ui_font(14.0)).strong());
                        for p in self.recent_projects.clone().into_iter().take(6) {
                            if ui.link(p.display().to_string()).clicked() {
                                self.open_project_folder(p);
                            }
                        }
                    }
                });
            self.show_welcome = open;
        }
    }

    pub(crate) fn create_steering_file(&mut self) {
        let dir = self.root.join(".kiro").join("steering");
        let path = dir.join("project.md");
        if !path.exists() {
            let _ = fs::create_dir_all(&dir);
            let _ = fs::write(
                &path,
                "# Project steering\n\nRules the local agent follows in this workspace (loaded into every chat).\n\n- Describe the tech stack and conventions here.\n- Say which commands build and test the project.\n",
            );
            self.refresh_workspace();
        }
        self.open_file(path);
    }

    fn render_quick_pick(&mut self, ctx: &egui::Context, kind: QuickPickKind) {
        // Build items: (label, detail)
        let items: Vec<(String, String)> = match kind {
            QuickPickKind::Symbol => self
                .active_tab
                .map(|i| {
                    extract_symbols(self.tabs[i].lang, &self.tabs[i].text_shadow)
                        .into_iter()
                        .map(|s| (format!("{} {}", s.kind, s.name), format!("{}", s.line)))
                        .collect()
                })
                .unwrap_or_default(),
            QuickPickKind::Task => detect_tasks(&self.root)
                .into_iter()
                .map(|t| (t.label, format!("{} · {:?} · {}", t.source, t.group, t.command)))
                .collect(),
            QuickPickKind::Snippet => self
                .active_tab
                .map(|i| {
                    self.snippets
                        .for_lang(self.tabs[i].lang.vscode_id())
                        .into_iter()
                        .map(|s| (s.name.clone(), format!("{} · {} {}", s.prefix, s.source, truncate_chars(&s.description, 40))))
                        .collect()
                })
                .unwrap_or_default(),
            QuickPickKind::Theme => {
                let mut v: Vec<(String, String)> = ["Twilight", "Lagoon", "Rosewood"]
                    .iter()
                    .map(|n| (n.to_string(), "preset".to_string()))
                    .collect();
                v.extend(self.vsx_themes.iter().map(|t| (t.label.clone(), t.key())));
                v
            }
            QuickPickKind::TerminalProfile => self
                .terminals
                .profiles
                .iter()
                .map(|p| (p.name.clone(), p.program.clone()))
                .collect(),
        };
        let title = match kind {
            QuickPickKind::Symbol => "Go to Symbol",
            QuickPickKind::Task => "Run Task",
            QuickPickKind::Snippet => "Insert Snippet",
            QuickPickKind::Theme => "Color Theme",
            QuickPickKind::TerminalProfile => "Select Terminal Profile",
        };
        let q = self.quick_pick_query.to_ascii_lowercase();
        let filtered: Vec<usize> = items
            .iter()
            .enumerate()
            .filter(|(_, (l, d))| q.is_empty() || l.to_ascii_lowercase().contains(&q) || d.to_ascii_lowercase().contains(&q))
            .map(|(i, _)| i)
            .take(200)
            .collect();
        if self.quick_pick_sel >= filtered.len() {
            self.quick_pick_sel = filtered.len().saturating_sub(1);
        }
        let mut picked: Option<usize> = None;
        let mut close = false;
        let screen = ctx.screen_rect();
        // The key that opened this picker (e.g. Enter in the palette) must not also select.
        let keys_live = !std::mem::take(&mut self.quick_pick_fresh);
        egui::Area::new(Id::new("ide_quick_pick"))
            .order(egui::Order::Foreground)
            .fixed_pos(egui::pos2(screen.center().x - 260.0, screen.top() + 56.0))
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(theme::DARK_PANEL_SOLID())
                    .stroke(Stroke::new(1.0_f32, theme::GLASS_BORDER_BRIGHT()))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(Margin::same(8))
                    .shadow(egui::Shadow {
                        offset: [0, 8],
                        blur: 24,
                        spread: 0,
                        color: theme::DARK_RESOURCE_BG(),
                    })
                    .show(ui, |ui| {
                        ui.set_width(520.0);
                        ui.label(RichText::new(title).font(theme::ui_font(11.0)).color(theme::TEXT_MUTED()));
                        let r = ui.add(
                            TextEdit::singleline(&mut self.quick_pick_query)
                                .desired_width(f32::INFINITY)
                                .hint_text(if items.is_empty() { "No items" } else { "Type to filter" }),
                        );
                        r.request_focus();
                        if keys_live && ui.input(|i| i.key_pressed(Key::ArrowDown)) {
                            self.quick_pick_sel = (self.quick_pick_sel + 1).min(filtered.len().saturating_sub(1));
                        }
                        if keys_live && ui.input(|i| i.key_pressed(Key::ArrowUp)) {
                            self.quick_pick_sel = self.quick_pick_sel.saturating_sub(1);
                        }
                        if keys_live && ui.input(|i| i.key_pressed(Key::Enter)) && !filtered.is_empty() {
                            picked = Some(filtered[self.quick_pick_sel]);
                        }
                        if keys_live && ui.input(|i| i.key_pressed(Key::Escape)) {
                            close = true;
                        }
                        ScrollArea::vertical().max_height(360.0).show(ui, |ui| {
                            for (row, &i) in filtered.iter().enumerate() {
                                let (l, d) = &items[i];
                                let sel = row == self.quick_pick_sel;
                                let resp = ui.add(
                                    egui::Button::new(
                                        RichText::new(format!("{l}    {d}")).font(theme::ui_font(12.0)).color(theme::TEXT_PRIMARY()),
                                    )
                                    .fill(if sel { theme::GLASS_FILL_SELECTED() } else { egui::Color32::TRANSPARENT })
                                    .stroke(Stroke::NONE)
                                    .min_size(egui::vec2(504.0, 24.0)),
                                );
                                if sel {
                                    resp.scroll_to_me(None);
                                }
                                if resp.clicked() {
                                    picked = Some(i);
                                }
                            }
                        });
                    });
            });
        if close {
            self.quick_pick = None;
            return;
        }
        let Some(i) = picked else { return };
        self.quick_pick = None;
        match kind {
            QuickPickKind::Symbol => {
                if let Ok(line) = items[i].1.parse::<usize>() {
                    self.push_nav(ctx);
                    self.goto_line_col(line, 0);
                }
            }
            QuickPickKind::Task => {
                if let Some(t) = detect_tasks(&self.root).into_iter().find(|t| t.label == items[i].0) {
                    self.save_all();
                    self.run_in_terminal(ctx, &t.command);
                }
            }
            QuickPickKind::Snippet => {
                let name = items[i].0.clone();
                self.editor_cmd(EditorCmd::InsertSnippet(name));
            }
            QuickPickKind::Theme => {
                let (l, d) = items[i].clone();
                if d == "preset" {
                    let p = match l.as_str() {
                        "Lagoon" => theme::ThemePreset::Lagoon,
                        "Rosewood" => theme::ThemePreset::Rosewood,
                        _ => theme::ThemePreset::Twilight,
                    };
                    self.apply_builtin_theme(ctx, p);
                } else {
                    self.apply_vsx_theme(ctx, &d);
                }
            }
            QuickPickKind::TerminalProfile => {
                self.show_terminal_panel();
                self.terminals.new_session(ctx, &self.terminal_cwd(), Some(i));
            }
        }
    }
}

pub(crate) const SHORTCUTS: &[(&str, &str)] = &[
    ("Ctrl+Shift+P / F1", "Command Palette"),
    ("Ctrl+P", "Go to File"),
    ("Ctrl+Shift+O", "Go to Symbol in Editor"),
    ("Ctrl+G", "Go to Line"),
    ("Alt+Left / Alt+Right", "Navigate Back / Forward"),
    ("Ctrl+N / Ctrl+Alt+N", "New Text File / New File in Explorer"),
    ("Ctrl+O", "Open Folder"),
    ("Ctrl+S / Ctrl+Shift+S", "Save / Save All"),
    ("Ctrl+Shift+Alt+S", "Save As"),
    ("Ctrl+W", "Close Editor"),
    ("Ctrl+Tab / Ctrl+PageDown", "Next Editor"),
    ("Ctrl+Z / Ctrl+Y", "Undo / Redo"),
    ("Ctrl+X / Ctrl+C / Ctrl+V", "Cut / Copy / Paste (line when no selection)"),
    ("Ctrl+F / Ctrl+H", "Find / Replace"),
    ("Ctrl+Shift+F", "Find in Files"),
    ("Ctrl+/", "Toggle Line Comment"),
    ("Shift+Alt+A", "Toggle Block Comment"),
    ("Alt+Up / Alt+Down", "Move Line Up / Down"),
    ("Shift+Alt+Up / Down", "Copy Line Up / Down"),
    ("Ctrl+Shift+K", "Delete Line"),
    ("Ctrl+L", "Expand Line Selection"),
    ("Ctrl+D", "Select Next Occurrence"),
    ("Ctrl+Enter / Ctrl+Shift+Enter", "Insert Line Below / Above"),
    ("Ctrl+] / Ctrl+[ / Shift+Tab", "Indent / Outdent"),
    ("Ctrl+Shift+\\", "Go to Bracket"),
    ("Tab", "Expand snippet prefix / indent"),
    ("Shift+Alt+F", "Format Document"),
    ("Alt+Z", "Toggle Word Wrap"),
    ("Ctrl+= / Ctrl+- / Ctrl+0", "Zoom In / Out / Reset"),
    ("Ctrl+B / Ctrl+Alt+B", "Toggle Side Bar / Agent Panel"),
    ("Ctrl+J / Ctrl+`", "Toggle Panel / Focus Terminal"),
    ("Ctrl+Shift+`", "New Terminal"),
    ("Ctrl+Shift+C / Ctrl+V (terminal)", "Copy / Paste in Terminal"),
    ("Ctrl+Shift+E/G/D/X", "Explorer / Source Control / Run / Extensions"),
    ("Ctrl+Shift+M / U", "Problems / Output"),
    ("F5 / Ctrl+F5 / Shift+F5", "Run Project / Run Active File / Stop"),
    ("Ctrl+Shift+B", "Run Build Task"),
    ("F8 / Shift+F8", "Next / Previous Problem"),
    ("Ctrl+Shift+A", "Toggle Agent Chat"),
    ("Ctrl+Shift+Space", "Agent Focus Mode"),
    ("Ctrl+K", "Ask agent or search"),
    ("Ctrl+,", "Settings"),
];

#[cfg(test)]
mod tests {
    use super::*;

    fn op(cmd: EditorCmd, text: &str, a: usize, h: usize, lang: Language) -> OpResult {
        text_op(&cmd, text, (a, h), lang).expect("op applies")
    }

    #[test]
    fn toggle_line_comment_round_trip() {
        let src = "fn a() {\n    x();\n}\n";
        let r = op(EditorCmd::ToggleLineComment, src, 0, 14, Language::Rust);
        assert_eq!(r.text.as_deref(), Some("// fn a() {\n//     x();\n}\n"));
        let back = op(EditorCmd::ToggleLineComment, r.text.as_deref().unwrap(), 0, 20, Language::Rust);
        assert_eq!(back.text.as_deref(), Some(src));
        let py = op(EditorCmd::ToggleLineComment, "x = 1", 0, 0, Language::Python);
        assert_eq!(py.text.as_deref(), Some("# x = 1"));
    }

    #[test]
    fn move_and_copy_lines() {
        let src = "a\nb\nc";
        let r = op(EditorCmd::MoveLineDown, src, 0, 0, Language::Plain);
        assert_eq!(r.text.as_deref(), Some("b\na\nc"));
        assert_eq!(r.sel, (2, 2));
        let r = op(EditorCmd::MoveLineUp, src, 4, 4, Language::Plain);
        assert_eq!(r.text.as_deref(), Some("a\nc\nb"));
        let r = op(EditorCmd::CopyLineDown, src, 2, 2, Language::Plain);
        assert_eq!(r.text.as_deref(), Some("a\nb\nb\nc"));
        assert_eq!(r.sel, (4, 4));
        let r = op(EditorCmd::DeleteLine, src, 2, 2, Language::Plain);
        assert_eq!(r.text.as_deref(), Some("a\nc"));
    }

    #[test]
    fn indent_outdent_and_block_comment() {
        let r = op(EditorCmd::Indent, "a\nb", 0, 3, Language::Plain);
        assert_eq!(r.text.as_deref(), Some("    a\n    b"));
        let r = op(EditorCmd::Outdent, "    a\n  b", 0, 9, Language::Plain);
        assert_eq!(r.text.as_deref(), Some("a\nb"));
        let r = op(EditorCmd::ToggleBlockComment, "abc", 0, 3, Language::Cpp);
        assert_eq!(r.text.as_deref(), Some("/* abc */"));
        let r = op(EditorCmd::ToggleBlockComment, "/* abc */", 0, 9, Language::Cpp);
        assert_eq!(r.text.as_deref(), Some("abc"));
    }

    #[test]
    fn copy_without_selection_copies_line_and_select_next() {
        let r = op(EditorCmd::Copy, "one\ntwo", 5, 5, Language::Plain);
        assert_eq!(r.clipboard.as_deref(), Some("two\n"));
        assert!(r.text.is_none());
        let r = op(EditorCmd::SelectNextOccurrence, "foo bar foo", 0, 0, Language::Plain);
        assert_eq!(r.sel, (0, 3));
        let r = op(EditorCmd::SelectNextOccurrence, "foo bar foo", 0, 3, Language::Plain);
        assert_eq!(r.sel, (8, 11));
    }

    #[test]
    fn bracket_matching_and_smart_newline() {
        let r = op(EditorCmd::GoToBracket, "f(a(b))", 1, 1, Language::Rust);
        assert_eq!(r.sel, (6, 6));
        let (ins, caret) = smart_newline("    if x {}", 10, 10, Language::Rust);
        assert_eq!(ins, "\n        \n    ");
        assert_eq!(caret, 9);
    }

    #[test]
    fn run_commands_per_language() {
        let ps = ShellProfile { name: "PowerShell".into(), program: "powershell.exe".into(), args: vec![] };
        let root = Path::new(r"C:\proj");
        assert_eq!(
            run_file_command(root, Path::new(r"C:\proj\src\app.py"), Language::Python, &ps).as_deref(),
            Some("python \"src/app.py\"")
        );
        assert_eq!(
            run_file_command(root, Path::new(r"C:\proj\main.cpp"), Language::Cpp, &ps).as_deref(),
            Some("g++ \"main.cpp\" -o main.exe; if ($?) { .\\main.exe }")
        );
    }

    #[test]
    fn detects_cargo_and_npm_tasks() {
        let dir = std::env::temp_dir().join(format!("wininfer-tasks-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        fs::write(dir.join("package.json"), r#"{"scripts":{"dev":"vite","build":"vite build","test":"vitest"}}"#).unwrap();
        let tasks = detect_tasks(&dir);
        assert!(tasks.iter().any(|t| t.command == "npm run dev" && t.group == TaskGroup::Run));
        assert!(tasks.iter().any(|t| t.command == "npm run build" && t.group == TaskGroup::Build));
        let _ = fs::remove_dir_all(&dir);
    }
}
