//! Model edit protocol: parse `<edit path="...">` SEARCH/REPLACE blocks into
//! `PendingHunk`s and apply them deterministically to text buffers / files.

use crate::agent::PendingHunk;
use std::path::Path;

/// Normalize a model-supplied relative path and reject escapes outside the workspace.
pub fn sanitize_rel_path(raw: &str) -> Result<String, String> {
    let mut p = raw.trim().replace('\\', "/");
    while let Some(rest) = p.strip_prefix("./") {
        p = rest.to_string();
    }
    if p.is_empty() {
        return Err("empty path".to_string());
    }
    if p.starts_with('/') || p.contains(':') {
        return Err(format!("path must be workspace-relative: {raw}"));
    }
    let mut parts: Vec<&str> = Vec::new();
    for comp in p.split('/') {
        match comp {
            "" | "." => continue,
            ".." => return Err(format!("path escapes workspace: {raw}")),
            other => parts.push(other),
        }
    }
    if parts.is_empty() {
        return Err("empty path".to_string());
    }
    Ok(parts.join("/"))
}

fn normalized_lines(content: &str) -> Vec<String> {
    let s = content.replace("\r\n", "\n");
    if s.is_empty() {
        return Vec::new();
    }
    let body = s.strip_suffix('\n').unwrap_or(&s);
    body.split('\n')
        .map(|l| l.trim_end_matches('\r').to_string())
        .collect()
}

fn find_window(lines: &[String], needle: &[String], hint: Option<usize>) -> Option<usize> {
    if needle.is_empty() || needle.len() > lines.len() {
        return None;
    }
    if let Some(h) = hint {
        if h + needle.len() <= lines.len() && lines[h..h + needle.len()] == *needle {
            return Some(h);
        }
    }
    (0..=lines.len() - needle.len()).find(|&i| lines[i..i + needle.len()] == *needle)
}

/// Remove all ASCII whitespace for robust line-wrap / indentation comparison.
fn strip_ws(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}

/// Returns a unique `(start_line, line_count)` span when exact line matching fails:
/// 1. Unique match after trimming each line's leading/trailing whitespace.
/// 2. Unique line-span match after stripping whitespace (handles wrapped signatures
///    like `def sub(\n    a, b\n):` matching `def sub(a, b):`).
fn find_span_fuzzy(lines: &[String], needle: &[String]) -> Option<(usize, usize)> {
    if needle.is_empty() || lines.is_empty() {
        return None;
    }
    // Pass 1: trimmed line-window match (must be unique).
    if needle.len() <= lines.len() {
        let trimmed_needle: Vec<&str> = needle.iter().map(|s| s.trim()).collect();
        let mut found: Option<usize> = None;
        let mut count = 0usize;
        for i in 0..=lines.len() - needle.len() {
            let ok = (0..needle.len()).all(|j| lines[i + j].trim() == trimmed_needle[j]);
            if ok {
                found = Some(i);
                count += 1;
                if count > 1 {
                    break;
                }
            }
        }
        if count == 1 {
            return found.map(|i| (i, needle.len()));
        }
    }
    // Pass 2: whitespace-stripped line-span match (must be unique).
    let target = strip_ws(&needle.join(""));
    if target.len() < 4 {
        return None;
    }
    let line_ws: Vec<String> = lines.iter().map(|l| strip_ws(l)).collect();
    let mut found: Option<(usize, usize)> = None;
    let mut count = 0usize;
    for i in 0..lines.len() {
        if line_ws[i].is_empty() {
            continue;
        }
        let mut acc = String::new();
        for (j, lw) in line_ws.iter().enumerate().skip(i) {
            acc.push_str(lw);
            if acc.len() == target.len() {
                if acc == target {
                    found = Some((i, j - i + 1));
                    count += 1;
                }
                break;
            }
            if acc.len() > target.len() || !target.starts_with(&acc) {
                break;
            }
        }
        if count > 1 {
            return None;
        }
    }
    if count == 1 { found } else { None }
}

fn locate_start_line(content: &str, removed: &[String]) -> usize {
    if removed.is_empty() {
        return 1;
    }
    let lines = normalized_lines(content);
    find_window(&lines, removed, None)
        .or_else(|| find_span_fuzzy(&lines, removed).map(|(i, _)| i))
        .map(|i| i + 1)
        .unwrap_or(1)
}

fn extract_attr(tag: &str, names: &[&str]) -> Option<String> {
    let lower = tag.to_ascii_lowercase();
    for name in names {
        let pat = format!("{name}=");
        let mut search_from = 0usize;
        while let Some(rel) = lower[search_from..].find(&pat) {
            let pos = search_from + rel;
            let before_ok = pos == 0
                || matches!(
                    lower.as_bytes()[pos - 1],
                    b' ' | b'\t' | b'\n' | b'\r'
                );
            if !before_ok {
                search_from = pos + pat.len();
                continue;
            }
            let rest = &tag[pos + pat.len()..];
            let quote = rest.chars().next()?;
            if quote == '"' || quote == '\'' {
                let tail = &rest[1..];
                let end = tail.find(quote)?;
                return Some(tail[..end].to_string());
            }
            let end = rest
                .find(|c: char| c.is_whitespace() || c == '>')
                .unwrap_or(rest.len());
            if end > 0 {
                return Some(rest[..end].to_string());
            }
        }
    }
    None
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RawEdit {
    path: String,
    removed: Vec<String>,
    added: Vec<String>,
}

/// Every `<<<<<<< SEARCH` / `=======` / `>>>>>>> REPLACE` pair in one edit block, in order.
fn parse_block_inner(inner: &str) -> Vec<(Vec<String>, Vec<String>)> {
    let lines: Vec<&str> = inner.lines().collect();
    let owned = |range: &[&str]| -> Vec<String> {
        range.iter().map(|s| s.trim_end_matches('\r').to_string()).collect()
    };
    let mut pairs = Vec::new();
    let mut i = 0usize;
    while i < lines.len() {
        let Some(open) = (i..lines.len()).find(|&k| lines[k].trim().starts_with("<<<<<<<")) else {
            break;
        };
        let search_start = open + 1;
        let Some(divider) = (search_start..lines.len()).find(|&k| {
            let t = lines[k].trim();
            t.len() >= 7 && t.chars().all(|c| c == '=')
        }) else {
            break;
        };
        let Some(end) = (divider + 1..lines.len()).find(|&k| lines[k].trim().starts_with(">>>>>>>")) else {
            break;
        };
        pairs.push((owned(&lines[search_start..divider]), owned(&lines[divider + 1..end])));
        i = end + 1;
    }
    pairs
}

fn parse_raw_edits(text: &str) -> Vec<RawEdit> {
    let lower = text.to_ascii_lowercase();
    let mut out = Vec::new();
    let mut cursor = 0usize;
    while cursor < text.len() {
        let edit_pos = lower[cursor..].find("<edit");
        let win_pos = lower[cursor..].find("<wininfer_edit");
        let candidates = [
            edit_pos.map(|p| (cursor + p, "<edit", "</edit>")),
            win_pos.map(|p| (cursor + p, "<wininfer_edit", "</wininfer_edit>")),
        ];
        let Some((tag_start, _, close_tag)) = candidates
            .into_iter()
            .flatten()
            .filter(|(pos, tag_name, _)| {
                let after = *pos + tag_name.len();
                lower
                    .as_bytes()
                    .get(after)
                    .map(|b| b.is_ascii_whitespace() || *b == b'>')
                    .unwrap_or(false)
            })
            .min_by_key(|(pos, _, _)| *pos)
        else {
            break;
        };
        let Some(gt_rel) = lower[tag_start..].find('>') else {
            break;
        };
        let tag_end = tag_start + gt_rel;
        let tag_text = &text[tag_start..=tag_end];
        let content_start = tag_end + 1;
        let close = lower[content_start..].find(close_tag);
        let (content_end, next_cursor) = match close {
            Some(rel) => {
                let ce = content_start + rel;
                (ce, ce + close_tag.len())
            }
            None => (text.len(), text.len()),
        };
        if let Some(raw_path) = extract_attr(tag_text, &["path", "file", "file_path", "filename"])
        {
            if let Ok(path) = sanitize_rel_path(&raw_path) {
                for (removed, added) in parse_block_inner(&text[content_start..content_end]) {
                    out.push(RawEdit {
                        path: path.clone(),
                        removed,
                        added,
                    });
                }
            }
        }
        cursor = next_cursor;
    }
    out
}

/// Parse all complete edit blocks in `text`. `start_line` is located against the
/// current workspace file when `workspace_root` is supplied (1-based).
pub fn parse_edit_hunks(text: &str, workspace_root: Option<&Path>) -> Vec<PendingHunk> {
    parse_raw_edits(text)
        .into_iter()
        .map(|raw| {
            let start_line = if raw.removed.is_empty() {
                1
            } else if let Some(root) = workspace_root {
                match std::fs::read_to_string(root.join(&raw.path)) {
                    Ok(content) => locate_start_line(&content, &raw.removed),
                    Err(_) => 1,
                }
            } else {
                1
            };
            PendingHunk {
                id: 0,
                file_rel: raw.path,
                start_line,
                removed_lines: raw.removed,
                added_lines: raw.added,
            }
        })
        .collect()
}

/// Models often drop the indentation from a SEARCH block and its replacement. When the match had
/// to ignore it, the same shift goes onto the replacement.
fn reindent(added: Vec<String>, searched: &[String], found: &[String]) -> Vec<String> {
    let first = |lines: &[String]| lines.iter().find(|l| !l.trim().is_empty()).cloned().unwrap_or_default();
    let indent = |l: &str| l[..l.len() - l.trim_start().len()].to_string();
    let (had, found_first) = (indent(&first(searched)), first(found));
    let want = indent(&found_first);
    let defines = |l: &str| ["def ", "async def ", "class ", "@"].iter().any(|k| l.starts_with(k));
    // A new definition written after a statement belongs outside that statement's block, and so
    // does everything that follows it.
    let in_body = !defines(found_first.trim_start());
    let mut outside = false;
    added
        .into_iter()
        .map(|line| {
            outside |= in_body && defines(&line);
            if line.trim().is_empty() || outside {
                line
            } else if let Some(extra) = want.strip_prefix(had.as_str()) {
                format!("{extra}{line}")
            } else if let Some(extra) = had.strip_prefix(want.as_str()) {
                line.strip_prefix(extra).map_or_else(|| line.clone(), str::to_string)
            } else {
                line
            }
        })
        .collect()
}

/// Apply a single hunk to file text, returning the updated content.
pub fn apply_hunk_text(content: &str, hunk: &PendingHunk) -> Result<String, String> {
    let removed: Vec<String> = hunk
        .removed_lines
        .iter()
        .map(|l| l.trim_end_matches('\r').to_string())
        .collect();
    let added: Vec<String> = hunk
        .added_lines
        .iter()
        .map(|l| l.trim_end_matches('\r').to_string())
        .collect();

    if removed.is_empty() {
        if content.trim().is_empty() {
            let mut out = added.join("\n");
            if !out.is_empty() && !out.ends_with('\n') {
                out.push('\n');
            }
            return Ok(out);
        }
        return Err(format!(
            "empty SEARCH block for existing non-empty file {}",
            hunk.file_rel
        ));
    }

    let lines = normalized_lines(content);
    let hint = if hunk.start_line > 0 {
        Some(hunk.start_line - 1)
    } else {
        None
    };
    let (idx, span_len) = find_window(&lines, &removed, hint)
        .map(|i| (i, removed.len()))
        .or_else(|| find_span_fuzzy(&lines, &removed))
        .ok_or_else(|| {
            format!(
                "SEARCH block not found in {} ({} line(s))",
                hunk.file_rel,
                removed.len()
            )
        })?;
    let added = reindent(added, &removed, &lines[idx..idx + span_len]);
    let keep_trailing_nl = content.is_empty() || content.ends_with('\n');
    let mut new_lines: Vec<String> = Vec::with_capacity(lines.len() - span_len + added.len());
    new_lines.extend_from_slice(&lines[..idx]);
    new_lines.extend(added);
    new_lines.extend_from_slice(&lines[idx + span_len..]);
    let mut out = new_lines.join("\n");
    if keep_trailing_nl && !out.is_empty() {
        out.push('\n');
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_apply_replace_block() {
        let text = "Here is the change:\n<edit path=\"src/a.rs\">\n<<<<<<< SEARCH\nlet x = 1;\n=======\nlet x = 2;\n>>>>>>> REPLACE\n</edit>\nDone.";
        let hunks = parse_edit_hunks(text, None);
        assert_eq!(hunks.len(), 1);
        assert_eq!(hunks[0].file_rel, "src/a.rs");
        assert_eq!(hunks[0].removed_lines, vec!["let x = 1;"]);
        assert_eq!(hunks[0].added_lines, vec!["let x = 2;"]);

        let content = "fn main() {\nlet x = 1;\n}\n";
        let out = apply_hunk_text(content, &hunks[0]).unwrap();
        assert_eq!(out, "fn main() {\nlet x = 2;\n}\n");
    }

    #[test]
    fn parse_and_apply_new_file_block() {
        let text = "<edit path=\"notes/new.txt\">\n<<<<<<< SEARCH\n=======\nhello\nworld\n>>>>>>> REPLACE\n</edit>";
        let hunks = parse_edit_hunks(text, None);
        assert_eq!(hunks.len(), 1);
        assert!(hunks[0].removed_lines.is_empty());
        assert_eq!(hunks[0].added_lines, vec!["hello", "world"]);
        assert_eq!(apply_hunk_text("", &hunks[0]).unwrap(), "hello\nworld\n");
        assert!(apply_hunk_text("existing\n", &hunks[0]).is_err());
    }

    #[test]
    fn rejects_path_traversal_and_absolute_paths() {
        assert!(sanitize_rel_path("../secret.txt").is_err());
        assert!(sanitize_rel_path("/etc/passwd").is_err());
        assert!(sanitize_rel_path("C:/Windows/win.ini").is_err());
        assert_eq!(sanitize_rel_path("./a\\b/c.rs").unwrap(), "a/b/c.rs");

        let text = "<edit path=\"../evil.rs\">\n<<<<<<< SEARCH\n=======\nx\n>>>>>>> REPLACE\n</edit>";
        assert!(parse_edit_hunks(text, None).is_empty());
    }

    #[test]
    fn missing_search_returns_error_and_start_line_hint_is_used() {
        let text = "<edit path=\"a.rs\">\n<<<<<<< SEARCH\nline three\n=======\nline 3\n>>>>>>> REPLACE\n</edit>";
        let mut hunks = parse_edit_hunks(text, None);
        assert_eq!(hunks.len(), 1);
        hunks[0].start_line = 3;
        let content = "line one\nline two\nline three\nline four\n";
        assert_eq!(
            apply_hunk_text(content, &hunks[0]).unwrap(),
            "line one\nline two\nline 3\nline four\n"
        );
        let mut missing = hunks[0].clone();
        missing.removed_lines = vec!["not present".to_string()];
        assert!(apply_hunk_text(content, &missing).is_err());
    }

    #[test]
    fn fuzzy_fallback_handles_wrapped_signature_and_indent() {
        let content = "def add(a, b):\n    return a + b\n\ndef sub(a, b):\n    return a - b\n";
        let text = "<edit path=\"calc.py\">\n<<<<<<< SEARCH\ndef sub(\n    a, b\n):\n    return a - b\n=======\ndef sub(a, b):\n    return a - b\n\ndef mul(a, b):\n    return a * b\n>>>>>>> REPLACE\n</edit>";
        let hunks = parse_edit_hunks(text, None);
        assert_eq!(hunks.len(), 1);
        let out = apply_hunk_text(content, &hunks[0]).unwrap();
        assert!(out.contains("def mul(a, b):"), "got:\n{out}");
        assert!(out.contains("def add(a, b):"), "got:\n{out}");
    }

    #[test]
    fn edit_without_indentation_keeps_the_files_indentation() {
        let lines = |s: &str| s.lines().map(str::to_string).collect::<Vec<_>>();
        let hunk = |search: &str, replace: &str| PendingHunk {
            id: 0,
            file_rel: "a.py".into(),
            start_line: 1,
            removed_lines: lines(search),
            added_lines: lines(replace),
        };
        let content = "def average(xs):\n    return sum(xs) / 2\n";
        let out = apply_hunk_text(content, &hunk("return sum(xs) / 2", "n = len(xs)\nreturn sum(xs) / n")).unwrap();
        assert_eq!(out, "def average(xs):\n    n = len(xs)\n    return sum(xs) / n\n");
        // A function added after a statement stays at the top level.
        let out = apply_hunk_text(content, &hunk("return sum(xs) / 2", "return sum(xs) / 2\n\ndef one():\n    return 1")).unwrap();
        assert!(out.contains("    return sum(xs) / 2\n\ndef one():\n    return 1\n"), "{out}");
    }

    #[test]
    fn parses_multiple_blocks_and_alt_tag() {
        let text = "<wininfer_edit file='b.rs'>\n<<<<<<< SEARCH\na\n=======\nA\n>>>>>>> REPLACE\n</wininfer_edit>\n<edit path=\"c.rs\">\n<<<<<<< SEARCH\nb\n=======\nB\n>>>>>>> REPLACE\n</edit>";
        let hunks = parse_edit_hunks(text, None);
        assert_eq!(hunks.len(), 2);
        assert_eq!(hunks[0].file_rel, "b.rs");
        assert_eq!(hunks[1].file_rel, "c.rs");
    }
}
