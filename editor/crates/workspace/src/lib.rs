//! Workspace scanning, .gitignore filtering, UTF-8 safe I/O, git status, and fuzzy finder.

use regex::Regex;
use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

pub const MAX_FILE_BYTES: u64 = 5 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GitFileStatus {
    Modified,
    Added,
    Deleted,
    Renamed,
    Untracked,
}

#[derive(Debug, Clone)]
pub struct FileEntry {
    pub path: PathBuf,
    pub rel_path: String,
    pub is_dir: bool,
    pub git_status: Option<GitFileStatus>,
}

fn load_gitignore_patterns(root: &Path) -> Vec<String> {
    let mut patterns = vec![
        ".git".to_string(),
        "target".to_string(),
        "node_modules".to_string(),
    ];
    let gi_path = root.join(".gitignore");
    if let Ok(content) = fs::read_to_string(gi_path) {
        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with('!') {
                continue;
            }
            patterns.push(
                trimmed
                    .trim_end_matches('/')
                    .trim_start_matches('/')
                    .to_string(),
            );
        }
    }
    patterns
}

fn is_ignored(rel: &str, name: &str, patterns: &[String]) -> bool {
    let rel_norm = rel.replace('\\', "/");
    for pat in patterns {
        if let Some(ext) = pat.strip_prefix("*.") {
            if name.ends_with(&format!(".{ext}")) {
                return true;
            }
        } else if name == pat || rel_norm == *pat || rel_norm.starts_with(&format!("{pat}/")) {
            return true;
        }
    }
    false
}

pub fn scan_workspace(
    root: &Path,
    git_statuses: &HashMap<String, GitFileStatus>,
) -> io::Result<Vec<FileEntry>> {
    let patterns = load_gitignore_patterns(root);
    let mut out = Vec::new();
    scan_dir(root, root, &patterns, git_statuses, &mut out, 0)?;
    out.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    Ok(out)
}

fn scan_dir(
    root: &Path,
    dir: &Path,
    patterns: &[String],
    git_statuses: &HashMap<String, GitFileStatus>,
    out: &mut Vec<FileEntry>,
    depth: usize,
) -> io::Result<()> {
    if depth > 12 {
        return Ok(());
    }
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        let rel = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        if is_ignored(&rel, &name, patterns) {
            continue;
        }
        let is_dir = entry.file_type()?.is_dir();
        let git_status = git_statuses.get(&rel).copied();
        out.push(FileEntry {
            path: path.clone(),
            rel_path: rel,
            is_dir,
            git_status,
        });
        if is_dir {
            let _ = scan_dir(root, &path, patterns, git_statuses, out, depth + 1);
        }
    }
    Ok(())
}

pub fn open_utf8_file(path: &Path) -> Result<String, String> {
    let meta = fs::metadata(path).map_err(|e| format!("metadata error: {e}"))?;
    if meta.len() > MAX_FILE_BYTES {
        return Err(format!(
            "refusing to open file larger than {} MiB ({} bytes)",
            MAX_FILE_BYTES / (1024 * 1024),
            meta.len()
        ));
    }
    let bytes = fs::read(path).map_err(|e| format!("read error: {e}"))?;
    if bytes.iter().take(8192).any(|&b| b == 0) {
        return Err("refusing to open binary file (contains NUL byte)".to_string());
    }
    String::from_utf8(bytes).map_err(|e| format!("invalid UTF-8: {e}"))
}

pub fn save_utf8_file(path: &Path, content: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create_dir_all error: {e}"))?;
    }
    fs::write(path, content.as_bytes()).map_err(|e| format!("write error: {e}"))
}

pub fn parse_git_status_porcelain_z(raw: &[u8]) -> HashMap<String, GitFileStatus> {
    let mut map = HashMap::new();
    let mut iter = raw.split(|&b| b == 0).filter(|s| !s.is_empty());
    while let Some(entry) = iter.next() {
        if entry.len() < 4 {
            continue;
        }
        let x = entry[0] as char;
        let y = entry[1] as char;
        let path_bytes = &entry[3..];
        let path = String::from_utf8_lossy(path_bytes).replace('\\', "/");
        if x == 'R' || y == 'R' {
            let _old = iter.next();
            map.insert(path, GitFileStatus::Renamed);
        } else if x == '?' && y == '?' {
            map.insert(path, GitFileStatus::Untracked);
        } else if x == 'A' {
            map.insert(path, GitFileStatus::Added);
        } else if x == 'D' || y == 'D' {
            map.insert(path, GitFileStatus::Deleted);
        } else {
            map.insert(path, GitFileStatus::Modified);
        }
    }
    map
}

pub fn git_status(root: &Path) -> HashMap<String, GitFileStatus> {
    let output = git_cmd()
        .arg("-C")
        .arg(root)
        .args(["status", "--porcelain=v1", "-z"])
        .output();
    match output {
        Ok(o) if o.status.success() => parse_git_status_porcelain_z(&o.stdout),
        _ => HashMap::new(),
    }
}

pub fn git_stage(root: &Path, rel_path: &str) -> Result<(), String> {
    let out = git_cmd()
        .arg("-C")
        .arg(root)
        .args(["add", "--", rel_path])
        .output()
        .map_err(|e| e.to_string())?;
    if out.status.success() {
        Ok(())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).trim().to_string())
    }
}

pub fn git_unstage(root: &Path, rel_path: &str) -> Result<(), String> {
    let out = git_cmd()
        .arg("-C")
        .arg(root)
        .args(["restore", "--staged", "--", rel_path])
        .output()
        .map_err(|e| e.to_string())?;
    if out.status.success() {
        Ok(())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).trim().to_string())
    }
}

pub fn git_diff_file(root: &Path, rel_path: &str) -> String {
    let out = git_cmd()
        .arg("-C")
        .arg(root)
        .args(["diff", "--", rel_path])
        .output();
    match out {
        Ok(o) if o.status.success() => {
            let s = String::from_utf8_lossy(&o.stdout).to_string();
            if s.trim().is_empty() {
                "No unstaged diff (file may be staged or untracked).".to_string()
            } else {
                s
            }
        }
        _ => "Unable to compute git diff.".to_string(),
    }
}

pub fn fuzzy_score(query: &str, candidate: &str) -> Option<i64> {
    if query.is_empty() {
        return Some(0);
    }
    let q = query.to_ascii_lowercase();
    let c = candidate.to_ascii_lowercase();
    let mut score: i64 = 0;
    let mut ci = 0usize;
    let mut prev_match: Option<usize> = None;
    let c_chars: Vec<char> = c.chars().collect();

    for qc in q.chars() {
        let mut found = None;
        while ci < c_chars.len() {
            if c_chars[ci] == qc {
                found = Some(ci);
                ci += 1;
                break;
            }
            ci += 1;
        }
        let idx = found?;
        score += 10;
        if let Some(p) = prev_match {
            if idx == p + 1 {
                score += 15; // consecutive bonus
            }
        }
        if idx == 0 || matches!(c_chars.get(idx - 1), Some('/' | '_' | '-' | '.')) {
            score += 12; // boundary bonus
        }
        prev_match = Some(idx);
    }
    score -= (c_chars.len() as i64) / 4;
    Some(score)
}

pub fn fuzzy_filter<'a>(query: &str, candidates: &'a [String]) -> Vec<(&'a String, i64)> {
    let mut scored: Vec<_> = candidates
        .iter()
        .filter_map(|c| fuzzy_score(query, c).map(|s| (c, s)))
        .collect();
    scored.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    scored
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchHit {
    pub path: PathBuf,
    pub rel_path: String,
    pub line: usize, // 1-based
    pub snippet: String,
}

/// Search all non-ignored UTF-8 files in `entries` (capped at `max_hits`).
pub fn search_workspace(
    entries: &[FileEntry],
    query: &str,
    use_regex: bool,
    max_hits: usize,
) -> Result<Vec<SearchHit>, String> {
    if query.is_empty() {
        return Ok(Vec::new());
    }
    let re = if use_regex {
        Some(Regex::new(query).map_err(|e| e.to_string())?)
    } else {
        None
    };
    let needle_lower = query.to_ascii_lowercase();
    let mut hits = Vec::new();
    for entry in entries {
        if entry.is_dir {
            continue;
        }
        let Ok(content) = open_utf8_file(&entry.path) else {
            continue;
        };
        for (idx, line) in content.lines().enumerate() {
            let matched = match &re {
                Some(r) => r.is_match(line),
                None => line.to_ascii_lowercase().contains(&needle_lower),
            };
            if matched {
                let snippet = if line.len() > 120 {
                    format!("{}...", line.chars().take(120).collect::<String>())
                } else {
                    line.trim().to_string()
                };
                hits.push(SearchHit {
                    path: entry.path.clone(),
                    rel_path: entry.rel_path.clone(),
                    line: idx + 1,
                    snippet,
                });
                if hits.len() >= max_hits {
                    return Ok(hits);
                }
            }
        }
    }
    Ok(hits)
}

/// git without a console window on Windows.
fn git_cmd() -> Command {
    #[allow(unused_mut)]
    let mut c = Command::new("git");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0800_0000);
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = PathBuf::from(r"D:\WinInfer\temp").join(format!("ws_{tag}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn scan_respects_gitignore_and_refuses_binary() {
        let dir = temp_dir("ignore");
        fs::write(dir.join(".gitignore"), "*.log\nignored_dir/\n").unwrap();
        fs::write(dir.join("main.rs"), "fn main() {}\n").unwrap();
        fs::write(dir.join("debug.log"), "noise").unwrap();
        fs::create_dir_all(dir.join("ignored_dir")).unwrap();
        fs::write(dir.join("ignored_dir/skip.rs"), "skip").unwrap();
        fs::write(dir.join("blob.bin"), [0u8, 1, 2, 3]).unwrap();

        let entries = scan_workspace(&dir, &HashMap::new()).unwrap();
        let names: Vec<_> = entries.iter().map(|e| e.rel_path.as_str()).collect();
        assert!(names.contains(&"main.rs"));
        assert!(!names.contains(&"debug.log"));
        assert!(!names.contains(&"ignored_dir/skip.rs"));

        assert_eq!(
            open_utf8_file(&dir.join("main.rs")).unwrap(),
            "fn main() {}\n"
        );
        assert!(open_utf8_file(&dir.join("blob.bin")).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn porcelain_z_and_fuzzy() {
        let raw = b" M src/main.rs\0?? notes.md\0A  src/new.rs\0R  dest.rs\0orig.rs\0";
        let st = parse_git_status_porcelain_z(raw);
        assert_eq!(st.get("src/main.rs"), Some(&GitFileStatus::Modified));
        assert_eq!(st.get("notes.md"), Some(&GitFileStatus::Untracked));
        assert_eq!(st.get("src/new.rs"), Some(&GitFileStatus::Added));
        assert_eq!(st.get("dest.rs"), Some(&GitFileStatus::Renamed));

        let cands = vec![
            "crates/editor-core/src/lib.rs".into(),
            "README.md".into(),
            "src/main.rs".into(),
        ];
        let hits = fuzzy_filter("edcore", &cands);
        assert_eq!(hits[0].0, "crates/editor-core/src/lib.rs");
    }

    #[test]
    fn project_search_literal_and_regex() {
        let dir = temp_dir("search");
        fs::write(dir.join("a.rs"), "fn alpha() {\n    let x = 42;\n}\n").unwrap();
        fs::write(dir.join("b.txt"), "hello world\nALPHA_2\n").unwrap();
        fs::write(dir.join("bin.dat"), [0u8, 1, 2]).unwrap();
        let entries = scan_workspace(&dir, &HashMap::new()).unwrap();

        let lit = search_workspace(&entries, "alpha", false, 50).unwrap();
        assert_eq!(lit.len(), 2);
        assert_eq!(lit[0].line, 1);
        assert_eq!(lit[1].line, 2);

        let rx = search_workspace(&entries, r"\b\d+\b", true, 50).unwrap();
        assert_eq!(rx.len(), 1);
        assert_eq!(rx[0].rel_path, "a.rs");
        assert_eq!(rx[0].line, 2);

        let _ = fs::remove_dir_all(&dir);
    }
}
