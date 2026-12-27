//! Deterministic prefix-cache-friendly repo context packer.
//! Ordering: [system][repo map][pinned files][history][current file + question LAST].

use llm::ChatMessage;

pub const DEFAULT_TOKEN_BUDGET: usize = 12_000;

pub fn estimate_tokens(text: &str) -> usize {
    // ~2.5 bytes per token. Source code runs near 2.7 on Qwen4, so a 4-byte estimate packed
    // prompts past the engine's context window.
    (text.len() * 2).div_ceil(5)
}

#[derive(Debug, Clone)]
pub struct FileSnippet {
    pub rel_path: String,
    pub content: String,
}

#[derive(Debug, Clone)]
pub struct PackInput {
    pub system_prompt: String,
    pub repo_map: Vec<String>,
    pub pinned_files: Vec<FileSnippet>,
    pub history: Vec<ChatMessage>,
    pub current_file: Option<FileSnippet>,
    pub question: String,
    pub token_budget: usize,
}

#[derive(Debug, Clone)]
pub struct PackedContext {
    pub messages: Vec<ChatMessage>,
    pub estimated_tokens: usize,
    pub truncated: bool,
}

pub fn pack_context(input: &PackInput) -> PackedContext {
    let budget = input.token_budget.max(256);
    let mut used = 0usize;
    let mut truncated = false;

    let mut sys_parts = Vec::new();
    sys_parts.push(input.system_prompt.clone());
    used += estimate_tokens(&input.system_prompt);

    if !input.repo_map.is_empty() {
        let mut sorted_map = input.repo_map.clone();
        sorted_map.sort();
        let map_block = format!("\n\n## Repository Map\n{}", sorted_map.join("\n"));
        let t = estimate_tokens(&map_block);
        if used + t < budget / 2 {
            sys_parts.push(map_block);
            used += t;
        } else {
            truncated = true;
        }
    }

    let mut pinned_sorted = input.pinned_files.clone();
    pinned_sorted.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    for f in pinned_sorted {
        let block = format!(
            "\n\n## Pinned File: {}\n```\n{}\n```",
            f.rel_path, f.content
        );
        let t = estimate_tokens(&block);
        if used + t < (budget * 3) / 4 {
            sys_parts.push(block);
            used += t;
        } else {
            truncated = true;
        }
    }

    let mut messages = vec![ChatMessage::system(sys_parts.join(""))];

    // Reserve room for current file + question LAST
    let mut tail_content = String::new();
    if let Some(ref cur) = input.current_file {
        tail_content.push_str(&format!(
            "## Current File: {}\n```\n{}\n```\n\n",
            cur.rel_path, cur.content
        ));
    }
    tail_content.push_str(&input.question);
    let tail_tokens = estimate_tokens(&tail_content);
    let max_history_tokens = budget.saturating_sub(used + tail_tokens);

    let mut kept_history = Vec::new();
    let mut hist_used = 0usize;
    for msg in input.history.iter().rev() {
        let t = estimate_tokens(&msg.content) + 4;
        if hist_used + t <= max_history_tokens {
            kept_history.push(msg.clone());
            hist_used += t;
        } else {
            truncated = true;
            break;
        }
    }
    kept_history.reverse();
    messages.extend(kept_history);

    messages.push(ChatMessage::user(tail_content));
    let total = used + hist_used + tail_tokens;

    PackedContext {
        messages,
        estimated_tokens: total,
        truncated,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stable_prefix_when_question_changes() {
        let base = PackInput {
            system_prompt: "You are WinInfer coding assistant.".into(),
            repo_map: vec!["src/main.rs".into(), "src/lib.rs".into()],
            pinned_files: vec![FileSnippet {
                rel_path: "Cargo.toml".into(),
                content: "[package]\nname = \"demo\"".into(),
            }],
            history: vec![
                ChatMessage::user("first q"),
                ChatMessage::assistant("first a"),
            ],
            current_file: Some(FileSnippet {
                rel_path: "src/main.rs".into(),
                content: "fn main() {}".into(),
            }),
            question: "Explain main".into(),
            token_budget: DEFAULT_TOKEN_BUDGET,
        };
        let mut second = base.clone();
        second.question = "Add error handling".into();

        let p1 = pack_context(&base);
        let p2 = pack_context(&second);
        assert_eq!(p1.messages[0], p2.messages[0]);
        assert_eq!(p1.messages[1], p2.messages[1]);
        assert_eq!(p1.messages[2], p2.messages[2]);
        assert_ne!(p1.messages.last(), p2.messages.last());
        assert!(!p1.truncated);
    }

    #[test]
    fn respects_budget_by_truncating_old_history() {
        let input = PackInput {
            system_prompt: "sys".into(),
            repo_map: vec![],
            pinned_files: vec![],
            history: vec![
                ChatMessage::user("a".repeat(800)),
                ChatMessage::assistant("b".repeat(800)),
            ],
            current_file: None,
            question: "short question".into(),
            token_budget: 256,
        };
        let packed = pack_context(&input);
        assert!(packed.truncated);
        assert!(packed
            .messages
            .last()
            .unwrap()
            .content
            .contains("short question"));
    }

    #[test]
    fn byte_identical_for_identical_inputs() {
        let input = PackInput {
            system_prompt: "You are WinInfer.".into(),
            repo_map: vec!["z.rs".into(), "a.rs".into()],
            pinned_files: vec![
                FileSnippet {
                    rel_path: "b.rs".into(),
                    content: "pub fn b() {}".into(),
                },
                FileSnippet {
                    rel_path: "a.rs".into(),
                    content: "pub fn a() {}".into(),
                },
            ],
            history: vec![ChatMessage::user("hi"), ChatMessage::assistant("hello")],
            current_file: Some(FileSnippet {
                rel_path: "main.rs".into(),
                content: "fn main() {}".into(),
            }),
            question: "refactor".into(),
            token_budget: 4_000,
        };
        let p1 = pack_context(&input);
        let p2 = pack_context(&input);
        assert_eq!(p1.messages, p2.messages);
        assert_eq!(p1.estimated_tokens, p2.estimated_tokens);
        assert_eq!(p1.truncated, p2.truncated);
    }

    #[test]
    fn editing_current_file_does_not_shift_prefix() {
        let base = PackInput {
            system_prompt: "sys".into(),
            repo_map: vec!["src/lib.rs".into()],
            pinned_files: vec![FileSnippet {
                rel_path: "Cargo.toml".into(),
                content: "[package]".into(),
            }],
            history: vec![ChatMessage::user("q1"), ChatMessage::assistant("a1")],
            current_file: Some(FileSnippet {
                rel_path: "src/lib.rs".into(),
                content: "pub fn v1() {}".into(),
            }),
            question: "review".into(),
            token_budget: 4_000,
        };
        let mut edited = base.clone();
        edited.current_file = Some(FileSnippet {
            rel_path: "src/lib.rs".into(),
            content: "pub fn v2_longer_implementation() -> u32 { 42 }".into(),
        });
        let p1 = pack_context(&base);
        let p2 = pack_context(&edited);
        assert_eq!(
            &p1.messages[..p1.messages.len() - 1],
            &p2.messages[..p2.messages.len() - 1]
        );
    }
}
