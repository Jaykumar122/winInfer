//! Core text buffer, cursor/selection, grouped undo/redo, and find/replace.

use regex::Regex;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Pos {
    pub line: usize,
    pub col: usize,
}

impl Pos {
    pub fn new(line: usize, col: usize) -> Self {
        Self { line, col }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Selection {
    pub anchor: usize,
    pub head: usize,
}

impl Selection {
    pub fn caret(offset: usize) -> Self {
        Self {
            anchor: offset,
            head: offset,
        }
    }

    pub fn range(&self) -> (usize, usize) {
        if self.anchor <= self.head {
            (self.anchor, self.head)
        } else {
            (self.head, self.anchor)
        }
    }

    pub fn is_empty(&self) -> bool {
        self.anchor == self.head
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextMatch {
    pub start: usize,
    pub end: usize,
}

#[derive(Debug, Clone)]
struct Edit {
    start: usize,
    deleted: String,
    inserted: String,
}

#[derive(Debug, Clone)]
struct UndoGroup {
    edits: Vec<Edit>,
    before_sel: Selection,
    after_sel: Selection,
}

#[derive(Debug, Clone)]
pub struct TextBuffer {
    text: String,
    selection: Selection,
    undo_stack: Vec<UndoGroup>,
    redo_stack: Vec<UndoGroup>,
    saved_version: usize,
    version: usize,
    open_group: Option<UndoGroup>,
}

impl Default for TextBuffer {
    fn default() -> Self {
        Self::new("")
    }
}

impl TextBuffer {
    pub fn new(initial: &str) -> Self {
        Self {
            text: initial.replace("\r\n", "\n"),
            selection: Selection::caret(0),
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            saved_version: 0,
            version: 0,
            open_group: None,
        }
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn len_bytes(&self) -> usize {
        self.text.len()
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    pub fn is_dirty(&self) -> bool {
        self.version != self.saved_version
    }

    pub fn mark_saved(&mut self) {
        self.saved_version = self.version;
    }

    pub fn selection(&self) -> Selection {
        self.selection
    }

    pub fn set_selection(&mut self, anchor: usize, head: usize) {
        self.selection = Selection {
            anchor: self.clamp_char_boundary(anchor),
            head: self.clamp_char_boundary(head),
        };
    }

    pub fn set_caret(&mut self, offset: usize) {
        let clamped = self.clamp_char_boundary(offset);
        self.selection = Selection::caret(clamped);
    }

    fn clamp_char_boundary(&self, mut offset: usize) -> usize {
        if offset > self.text.len() {
            offset = self.text.len();
        }
        while offset > 0 && !self.text.is_char_boundary(offset) {
            offset -= 1;
        }
        offset
    }

    pub fn line_count(&self) -> usize {
        self.text.bytes().filter(|&b| b == b'\n').count() + 1
    }

    pub fn line_start_byte(&self, line: usize) -> usize {
        if line == 0 {
            return 0;
        }
        let mut cur_line = 0;
        for (i, b) in self.text.bytes().enumerate() {
            if b == b'\n' {
                cur_line += 1;
                if cur_line == line {
                    return i + 1;
                }
            }
        }
        self.text.len()
    }

    pub fn line_str(&self, line: usize) -> &str {
        let start = self.line_start_byte(line);
        let rest = &self.text[start..];
        match rest.find('\n') {
            Some(end) => &rest[..end],
            None => rest,
        }
    }

    pub fn offset_to_pos(&self, offset: usize) -> Pos {
        let off = self.clamp_char_boundary(offset);
        let prefix = &self.text[..off];
        let line = prefix.bytes().filter(|&b| b == b'\n').count();
        let line_start = prefix.rfind('\n').map(|i| i + 1).unwrap_or(0);
        let col = prefix[line_start..].chars().count();
        Pos::new(line, col)
    }

    pub fn pos_to_offset(&self, pos: Pos) -> usize {
        let line_start = self.line_start_byte(pos.line);
        let line_txt = self.line_str(pos.line);
        let mut byte_in_line = line_txt.len();
        for (col_idx, (b_idx, _)) in line_txt.char_indices().enumerate() {
            if col_idx == pos.col {
                byte_in_line = b_idx;
                break;
            }
        }
        line_start + byte_in_line
    }

    pub fn begin_undo_group(&mut self) {
        if self.open_group.is_none() {
            self.open_group = Some(UndoGroup {
                edits: Vec::new(),
                before_sel: self.selection,
                after_sel: self.selection,
            });
        }
    }

    pub fn end_undo_group(&mut self) {
        if let Some(mut g) = self.open_group.take() {
            if !g.edits.is_empty() {
                g.after_sel = self.selection;
                self.undo_stack.push(g);
                self.redo_stack.clear();
            }
        }
    }

    fn apply_raw_edit(&mut self, start: usize, end: usize, insert: &str) {
        let s = self.clamp_char_boundary(start);
        let e = self.clamp_char_boundary(end.max(s));
        let deleted = self.text[s..e].to_string();
        let clean = insert.replace("\r\n", "\n");
        self.text.replace_range(s..e, &clean);
        let after_offset = s + clean.len();
        let before_sel = self.selection;
        self.selection = Selection::caret(after_offset);
        self.version += 1;

        let edit = Edit {
            start: s,
            deleted,
            inserted: clean,
        };
        if let Some(ref mut group) = self.open_group {
            group.edits.push(edit);
            group.after_sel = self.selection;
        } else {
            self.undo_stack.push(UndoGroup {
                edits: vec![edit],
                before_sel,
                after_sel: self.selection,
            });
            self.redo_stack.clear();
        }
    }

    pub fn insert_at(&mut self, offset: usize, s: &str) {
        if s.is_empty() {
            return;
        }
        self.apply_raw_edit(offset, offset, s);
    }

    pub fn insert_at_cursor(&mut self, s: &str) {
        let (start, end) = self.selection.range();
        self.apply_raw_edit(start, end, s);
    }

    pub fn delete_range(&mut self, start: usize, end: usize) {
        if start >= end {
            return;
        }
        self.apply_raw_edit(start, end, "");
    }

    pub fn backspace(&mut self) {
        if !self.selection.is_empty() {
            let (s, e) = self.selection.range();
            self.delete_range(s, e);
            return;
        }
        let head = self.selection.head;
        if head == 0 {
            return;
        }
        let prev = self.text[..head]
            .char_indices()
            .last()
            .map(|(i, _)| i)
            .unwrap_or(0);
        self.delete_range(prev, head);
    }

    pub fn undo(&mut self) -> bool {
        self.end_undo_group();
        let Some(group) = self.undo_stack.pop() else {
            return false;
        };
        for edit in group.edits.iter().rev() {
            let end = edit.start + edit.inserted.len();
            self.text.replace_range(edit.start..end, &edit.deleted);
        }
        self.selection = group.before_sel;
        self.version = self.version.saturating_sub(group.edits.len());
        self.redo_stack.push(group);
        true
    }

    pub fn redo(&mut self) -> bool {
        self.end_undo_group();
        let Some(group) = self.redo_stack.pop() else {
            return false;
        };
        for edit in &group.edits {
            let end = edit.start + edit.deleted.len();
            self.text.replace_range(edit.start..end, &edit.inserted);
        }
        self.selection = group.after_sel;
        self.version += group.edits.len();
        self.undo_stack.push(group);
        true
    }

    pub fn find_all(&self, pattern: &str, use_regex: bool) -> Result<Vec<TextMatch>, String> {
        if pattern.is_empty() {
            return Ok(Vec::new());
        }
        if use_regex {
            let re = Regex::new(pattern).map_err(|e| e.to_string())?;
            Ok(re
                .find_iter(&self.text)
                .map(|m| TextMatch {
                    start: m.start(),
                    end: m.end(),
                })
                .collect())
        } else {
            let mut matches = Vec::new();
            let mut offset = 0;
            while let Some(rel) = self.text[offset..].find(pattern) {
                let start = offset + rel;
                let end = start + pattern.len();
                matches.push(TextMatch { start, end });
                offset = end;
            }
            Ok(matches)
        }
    }

    /// Replaces all matches as a single undoable step.
    pub fn replace_all(
        &mut self,
        pattern: &str,
        replacement: &str,
        use_regex: bool,
    ) -> Result<usize, String> {
        let matches = self.find_all(pattern, use_regex)?;
        if matches.is_empty() {
            return Ok(0);
        }
        self.begin_undo_group();
        let count = matches.len();
        for m in matches.into_iter().rev() {
            self.apply_raw_edit(m.start, m.end, replacement);
        }
        self.end_undo_group();
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_delete_undo_redo() {
        let mut buf = TextBuffer::new("hello world");
        assert!(!buf.is_dirty());
        buf.set_caret(5);
        buf.insert_at_cursor(" rust");
        assert_eq!(buf.text(), "hello rust world");
        assert!(buf.is_dirty());

        buf.undo();
        assert_eq!(buf.text(), "hello world");
        assert!(!buf.is_dirty());

        buf.redo();
        assert_eq!(buf.text(), "hello rust world");
        assert!(buf.is_dirty());
        buf.mark_saved();
        assert!(!buf.is_dirty());
    }

    #[test]
    fn line_col_and_unicode() {
        let buf = TextBuffer::new("alpha\nβeta\ngamma");
        assert_eq!(buf.line_count(), 3);
        let pos = Pos::new(1, 2);
        let off = buf.pos_to_offset(pos);
        assert_eq!(buf.offset_to_pos(off), pos);
        assert_eq!(buf.line_str(1), "βeta");
    }

    #[test]
    fn replace_all_is_single_undo_step() {
        let mut buf = TextBuffer::new("foo = 1;\nfoo = foo + 2;\n");
        let n = buf.replace_all("foo", "bar", false).unwrap();
        assert_eq!(n, 3);
        assert_eq!(buf.text(), "bar = 1;\nbar = bar + 2;\n");
        assert!(buf.undo());
        assert_eq!(buf.text(), "foo = 1;\nfoo = foo + 2;\n");
        assert!(buf.redo());
        assert_eq!(buf.text(), "bar = 1;\nbar = bar + 2;\n");
    }

    #[test]
    fn regex_find_and_replace() {
        let mut buf = TextBuffer::new("a1 b22 c333");
        let hits = buf.find_all(r"\d+", true).unwrap();
        assert_eq!(hits.len(), 3);
        let n = buf.replace_all(r"\d+", "#", true).unwrap();
        assert_eq!(n, 3);
        assert_eq!(buf.text(), "a# b# c#");
        buf.undo();
        assert_eq!(buf.text(), "a1 b22 c333");
    }

    #[test]
    fn grouped_edits_and_backspace() {
        let mut buf = TextBuffer::new("abc");
        buf.set_caret(3);
        buf.begin_undo_group();
        buf.insert_at_cursor("d");
        buf.insert_at_cursor("e");
        buf.end_undo_group();
        assert_eq!(buf.text(), "abcde");
        buf.undo();
        assert_eq!(buf.text(), "abc");
        buf.backspace();
        assert_eq!(buf.text(), "ab");
    }
}
