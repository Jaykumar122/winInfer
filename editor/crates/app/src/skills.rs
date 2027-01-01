//! Agent Skills loader and slash-command matcher for WinInfer IDE.
//!
//! Discovers skills from:
//! - `<workspace>/.wininfer/skills/*.md` and `<workspace>/.wininfer/skills/*/SKILL.md`
//! - `<workspace>/.kiro/skills/*.md` and `<workspace>/.kiro/skills/*/SKILL.md`
//! - `<ide_home>/skills/*.md` and `<ide_home>/skills/*/SKILL.md`
//!
//! Also provides three compact built-in skills (default OFF so prompts stay lean until toggled
//! or invoked via `/<skill-id>`).

use crate::settings;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct Skill {
    pub id: String,
    pub name: String,
    pub description: String,
    pub body: String,
    pub source: &'static str,
    pub always: bool,
}

/// Built-in skill that is switched on automatically for "create/make/write/fix ..." tasks in Act mode.
pub const CODE_WRITER_ID: &str = "code-writer";

fn builtin_skills() -> Vec<Skill> {
    vec![
        Skill {
            id: CODE_WRITER_ID.to_string(),
            name: "Code Writer".to_string(),
            description: "Creates and edits workspace files directly with complete, runnable code (auto-on for create/make/fix tasks).".to_string(),
            body: "1. Act in this reply: start by writing the files, do not describe what you would do. The workspace folder already exists; do not create it.\n2. Put every new or fully rewritten file in its own raw block: <write_file path=\"relative/path.ext\"> then the full file, then </write_file>. No markdown fences, no JSON, no escaping.\n3. For a project with several files, write all of them in this reply, one block each, in dependency order (e.g. index.html, style.css, app.js).\n4. Write the whole file: every import, function and closing tag. No placeholders such as \"...\" or \"rest of code here\".\n5. Match the file names, language and framework the user asked for. Default to plain HTML/CSS/JS for web pages and Python for scripts when unspecified.\n6. To change part of an existing file, read it first if it is not in context, then use an <edit> SEARCH/REPLACE block.\n7. After the IDE reports the result, reply with one short line listing the files written.".to_string(),
            source: "built-in",
            always: false,
        },
        Skill {
            id: "fast-code".to_string(),
            name: "Fast Code".to_string(),
            description: "Concise, direct code changes with minimal prose (faster replies).".to_string(),
            body: "Respond concisely. Lead directly with the minimal code change or edit block, skip redundant narration, and keep explanations to 1-3 short bullets.".to_string(),
            source: "built-in",
            always: false,
        },
        Skill {
            id: "debug-root-cause".to_string(),
            name: "Debug Root Cause".to_string(),
            description: "Reproduce first, isolate the exact defect, apply the minimal fix, and verify.".to_string(),
            body: "Follow root-cause debugging: reproduce the failure, inspect logs/code to pinpoint the exact cause, make the smallest clean fix, and run targeted verification tests.".to_string(),
            source: "built-in",
            always: false,
        },
        Skill {
            id: "ml-perf-engineer".to_string(),
            name: "ML Perf Engineer".to_string(),
            description: "Profile-first optimization: compute vs bandwidth roofline, parity checks, no regressions.".to_string(),
            body: "Optimize systematically: measure stage timings before editing, compare against compute and memory-bandwidth rooflines, check numerical parity and output coherence after every kernel change, and revert any change that regresses measured throughput.".to_string(),
            source: "built-in",
            always: false,
        },
    ]
}

pub fn slugify_id(raw: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in raw.trim().chars() {
        let low = ch.to_ascii_lowercase();
        if low.is_ascii_alphanumeric() {
            out.push(low);
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    if out.is_empty() {
        "custom-skill".to_string()
    } else {
        out
    }
}

/// Parses optional YAML frontmatter (`--- ... ---`) for `name`, `description`, and `always`.
pub fn parse_skill_markdown(fallback_id: &str, raw: &str, source: &'static str) -> Skill {
    let trimmed = raw.trim_start_matches('\u{feff}');
    let mut name = fallback_id.to_string();
    let mut description = String::new();
    let mut always = false;
    let mut body = trimmed;

    if let Some(rest) = trimmed.strip_prefix("---\n").or_else(|| trimmed.strip_prefix("---\r\n")) {
        if let Some(end) = rest.find("\n---") {
            let fm = &rest[..end];
            for line in fm.lines() {
                if let Some((k, v)) = line.split_once(':') {
                    let key = k.trim().to_ascii_lowercase();
                    let val = v.trim().trim_matches('"').trim_matches('\'');
                    match key.as_str() {
                        "name" if !val.is_empty() => name = val.to_string(),
                        "description" => description = val.to_string(),
                        "always" => always = matches!(val.to_ascii_lowercase().as_str(), "true" | "1" | "yes"),
                        _ => {}
                    }
                }
            }
            let after = &rest[end + 4..];
            body = after.trim_start_matches(['\r', '\n']);
        }
    }

    if description.is_empty() {
        description = body
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty() && !l.starts_with('#'))
            .unwrap_or("Custom skill instructions.")
            .chars()
            .take(100)
            .collect();
    }

    let id = slugify_id(&name);
    Skill {
        id,
        name,
        description,
        body: body.trim().to_string(),
        source,
        always,
    }
}

fn scan_skill_dir(dir: &Path, source: &'static str, out: &mut Vec<Skill>) {
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        if p.is_file() && p.extension().is_some_and(|x| x.eq_ignore_ascii_case("md")) {
            if let Ok(raw) = fs::read_to_string(&p) {
                let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("skill").to_string();
                out.push(parse_skill_markdown(&stem, &raw, source));
            }
        } else if p.is_dir() {
            let sm = p.join("SKILL.md");
            if sm.is_file() {
                if let Ok(raw) = fs::read_to_string(&sm) {
                    let stem = p.file_name().and_then(|s| s.to_str()).unwrap_or("skill").to_string();
                    out.push(parse_skill_markdown(&stem, &raw, source));
                }
            }
        }
    }
}

/// Load built-in + global + workspace skills (workspace overrides global overrides built-in by id).
pub fn load_skills(workspace_root: &Path, has_folder: bool) -> Vec<Skill> {
    let mut ordered_ids: Vec<String> = Vec::new();
    let mut by_id: HashMap<String, Skill> = HashMap::new();
    let mut push_all = |items: Vec<Skill>| {
        for s in items {
            if !by_id.contains_key(&s.id) {
                ordered_ids.push(s.id.clone());
            }
            by_id.insert(s.id.clone(), s);
        }
    };

    push_all(builtin_skills());

    let mut disk = Vec::new();
    scan_skill_dir(&settings::ide_home().join("skills"), "global", &mut disk);
    push_all(disk);

    if has_folder {
        let mut ws = Vec::new();
        scan_skill_dir(&workspace_root.join(".kiro").join("skills"), "workspace", &mut ws);
        scan_skill_dir(&workspace_root.join(".wininfer").join("skills"), "workspace", &mut ws);
        push_all(ws);
    }

    ordered_ids.into_iter().filter_map(|id| by_id.remove(&id)).collect()
}

/// Create `<workspace>/.wininfer/skills/<slug>/SKILL.md` (or global if no folder is open).
pub fn create_skill_template(workspace_root: &Path, has_folder: bool, raw_name: &str) -> Result<(String, PathBuf), String> {
    let display = if raw_name.trim().is_empty() {
        "My Skill".to_string()
    } else {
        raw_name.trim().to_string()
    };
    let id = slugify_id(&display);
    let base = if has_folder {
        workspace_root.join(".wininfer").join("skills")
    } else {
        settings::ide_home().join("skills")
    };
    let dir = base.join(&id);
    fs::create_dir_all(&dir).map_err(|e| format!("failed to create {}: {e}", dir.display()))?;
    let path = dir.join("SKILL.md");
    if !path.exists() {
        let body = format!(
            "---\nname: {display}\ndescription: Describe when the agent should use this skill.\nalways: false\n---\n\n# {display}\n\n- Follow these instructions when this skill is enabled or invoked with `/{id}`.\n"
        );
        fs::write(&path, body).map_err(|e| format!("failed to write {}: {e}", path.display()))?;
    }
    Ok((id, path))
}

/// Extracts leading `/skill-id` tokens matching known skills, returning `(matched_ids, remaining_question)`.
pub fn extract_slash_skills(question: &str, skills: &[Skill]) -> (Vec<String>, String) {
    let known: HashSet<&str> = skills.iter().map(|s| s.id.as_str()).collect();
    let mut matched = Vec::new();
    let mut rest = question.trim_start();
    while let Some(after_slash) = rest.strip_prefix('/') {
        let end = after_slash
            .find(|c: char| c.is_whitespace())
            .unwrap_or(after_slash.len());
        let token = after_slash[..end].to_ascii_lowercase();
        if known.contains(token.as_str()) {
            if !matched.contains(&token) {
                matched.push(token);
            }
            rest = after_slash[end..].trim_start();
        } else {
            break;
        }
    }
    let clean = if matched.is_empty() || rest.is_empty() {
        question.to_string()
    } else {
        rest.to_string()
    };
    (matched, clean)
}

pub fn format_active_skills(skills: &[Skill], enabled: &HashSet<String>, extra_ids: &[String]) -> String {
    render_skills(skills.iter().filter(|s| {
        s.always || enabled.contains(&s.id) || extra_ids.iter().any(|x| x == &s.id)
    }))
}

/// Skills requested for this turn only, i.e. those not already in the system prompt.
pub fn format_turn_skills(skills: &[Skill], enabled: &HashSet<String>, extra_ids: &[String]) -> String {
    render_skills(skills.iter().filter(|s| {
        !s.always && !enabled.contains(&s.id) && extra_ids.iter().any(|x| x == &s.id)
    }))
}

fn render_skills<'a>(skills: impl Iterator<Item = &'a Skill>) -> String {
    let mut out = String::new();
    for s in skills {
        if s.body.is_empty() {
            continue;
        }
        let body: String = s.body.chars().take(2000).collect();
        out.push_str(&format!("### Skill: {} (`/{}`)\n{}\n\n", s.name, s.id, body.trim()));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_frontmatter_and_body() {
        let raw = "---\nname: Rust Review\ndescription: Strict clippy review\nalways: true\n---\n\nCheck lifetimes.";
        let s = parse_skill_markdown("fallback", raw, "workspace");
        assert_eq!(s.id, "rust-review");
        assert_eq!(s.name, "Rust Review");
        assert_eq!(s.description, "Strict clippy review");
        assert!(s.always);
        assert_eq!(s.body, "Check lifetimes.");
    }

    #[test]
    fn code_writer_skill_is_builtin() {
        let skills = builtin_skills();
        let cw = skills.iter().find(|s| s.id == CODE_WRITER_ID).unwrap();
        assert!(cw.body.contains("<write_file"));
        let text = format_active_skills(&skills, &HashSet::new(), &[CODE_WRITER_ID.to_string()]);
        assert!(text.contains("Code Writer"));
    }

    #[test]
    fn extracts_leading_slash_skills() {
        let skills = builtin_skills();
        let (ids, q) = extract_slash_skills("/fast-code /debug-root-cause fix crash", &skills);
        assert_eq!(ids, vec!["fast-code", "debug-root-cause"]);
        assert_eq!(q, "fix crash");
    }

    #[test]
    fn ignores_unknown_slash_prefix() {
        let skills = builtin_skills();
        let (ids, q) = extract_slash_skills("/unknown hello", &skills);
        assert!(ids.is_empty());
        assert_eq!(q, "/unknown hello");
    }

    #[test]
    fn loads_workspace_skill_md_and_overrides_builtin() {
        let tmp = std::env::temp_dir().join(format!("wininfer_skill_test_{}", std::process::id()));
        let dir = tmp.join(".wininfer").join("skills").join("fast-code");
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("SKILL.md"),
            "---\nname: Fast Code\ndescription: Custom override\n---\nUse short diffs.",
        )
        .unwrap();
        let loaded = load_skills(&tmp, true);
        let fc = loaded.iter().find(|s| s.id == "fast-code").unwrap();
        assert_eq!(fc.source, "workspace");
        assert_eq!(fc.body, "Use short diffs.");
        let _ = fs::remove_dir_all(&tmp);
    }
}
