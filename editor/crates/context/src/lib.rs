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
    /// Shorter stand-ins for `history` entries (same indexes; may be empty), used oldest first
    /// before any message is dropped.
    pub history_compact: Vec<Option<String>>,
    /// The oldest `compacted_before` history messages are sent shortened and the oldest
    /// `dropped_before` are left out, as in the previous request of this chat (0 for a new chat).
    /// Earlier choices are kept so the start of the prompt does not change between requests.
    pub compacted_before: usize,
    pub dropped_before: usize,
    pub current_file: Option<FileSnippet>,
    pub question: String,
    pub token_budget: usize,
}

#[derive(Debug, Clone)]
pub struct PackedContext {
    pub messages: Vec<ChatMessage>,
    pub estimated_tokens: usize,
    pub truncated: bool,
    /// Values to pass as `compacted_before` / `dropped_before` with the next request.
    pub compacted_before: usize,
    pub dropped_before: usize,
}

/// When history must shrink, it shrinks to this share of the room it has, so the next few
/// requests fit without changing the start of the prompt again.
const SHRINK_TARGET_PERCENT: usize = 60;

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

    let cost = |m: &ChatMessage| estimate_tokens(&m.content) + 4;
    let mut history = input.history.clone();
    let n = history.len();
    let mut compacted = input.compacted_before.min(n);
    let mut dropped = input.dropped_before.min(n);
    let shorten = |history: &mut Vec<ChatMessage>, i: usize| -> bool {
        match input.history_compact.get(i).and_then(Option::as_ref) {
            Some(short) if *short != history[i].content => {
                history[i].content = short.clone();
                true
            }
            _ => false,
        }
    };
    for i in 0..compacted {
        truncated |= shorten(&mut history, i);
    }
    let mut total: usize = history[dropped..].iter().map(cost).sum();
    if total > max_history_tokens {
        // Shrink well below the limit in one step rather than a little on every request.
        let target = max_history_tokens * SHRINK_TARGET_PERCENT / 100;
        while total > target && compacted < n {
            if compacted >= dropped {
                let before = cost(&history[compacted]);
                if shorten(&mut history, compacted) {
                    total = total - before + cost(&history[compacted]);
                    truncated = true;
                }
            }
            compacted += 1;
        }
        while total > target && dropped < n {
            total -= cost(&history[dropped]);
            dropped += 1;
            truncated = true;
        }
    }
    let hist_used = total;
    messages.extend(history.drain(dropped..));

    messages.push(ChatMessage::user(tail_content));
    let total = used + hist_used + tail_tokens;

    PackedContext {
        messages,
        estimated_tokens: total,
        truncated,
        compacted_before: compacted,
        dropped_before: dropped,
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
            history_compact: vec![],
            compacted_before: 0,
            dropped_before: 0,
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
            history_compact: vec![],
            compacted_before: 0,
            dropped_before: 0,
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
    fn shortens_old_messages_before_dropping_them() {
        let input = PackInput {
            system_prompt: "sys".into(),
            repo_map: vec![],
            pinned_files: vec![],
            history: vec![
                ChatMessage::user("make big.py"),
                ChatMessage::assistant("a".repeat(2000)),
                ChatMessage::user("ok"),
            ],
            history_compact: vec![None, Some("(wrote big.py)".into()), None],
            compacted_before: 0,
            dropped_before: 0,
            current_file: None,
            question: "next".into(),
            token_budget: 256,
        };
        let packed = pack_context(&input);
        let texts: Vec<&str> = packed.messages.iter().map(|m| m.content.as_str()).collect();
        assert_eq!(texts, ["sys", "make big.py", "(wrote big.py)", "ok", "next"]);
    }

    #[test]
    fn prompt_start_stays_the_same_while_the_chat_grows() {
        // An agent loop: every step adds a bulky reply and a tool result.
        let mut history = vec![ChatMessage::user("build it")];
        let mut compact = vec![None];
        let (mut compacted_before, mut dropped_before) = (0, 0);
        let mut previous: Option<Vec<ChatMessage>> = None;
        let mut prefix_changes = 0;
        for step in 0..12 {
            history.push(ChatMessage::assistant(format!("step {step} {}", "x".repeat(600))));
            compact.push(Some(format!("(step {step} shortened)")));
            history.push(ChatMessage::user(format!("result {step} {}", "y".repeat(300))));
            compact.push(Some(format!("(result {step} shortened)")));
            let packed = pack_context(&PackInput {
                system_prompt: "sys".into(),
                repo_map: vec![],
                pinned_files: vec![],
                history: history.clone(),
                history_compact: compact.clone(),
                compacted_before,
                dropped_before,
                current_file: None,
                question: "go on".into(),
                token_budget: 1_500,
            });
            assert!(packed.estimated_tokens <= 1_500, "step {step}: {}", packed.estimated_tokens);
            (compacted_before, dropped_before) = (packed.compacted_before, packed.dropped_before);
            let msgs = packed.messages[..packed.messages.len() - 1].to_vec();
            if let Some(prev) = &previous {
                // The previous request (minus its final question) must still be the start.
                if msgs.len() < prev.len() || msgs[..prev.len()] != prev[..] {
                    prefix_changes += 1;
                }
            }
            previous = Some(msgs);
        }
        // Shrinking happens in a few large steps, not on every request.
        assert!(prefix_changes <= 4, "prompt start changed {prefix_changes} times in 12 steps");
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
            history_compact: vec![],
            compacted_before: 0,
            dropped_before: 0,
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
            history_compact: vec![],
            compacted_before: 0,
            dropped_before: 0,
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
