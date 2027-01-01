//! Keeps conversations in `<IDE data folder>/chats.json`, so the Chats list survives a restart.

use crate::antigravity_ui::SavedChat;
use crate::{settings, ChatEntry};
use llm::UsageStats;
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};

/// Conversations kept, newest first (the Chats list shows the same number).
pub const MAX_CHATS: usize = 25;
/// Messages kept per conversation (the newest).
const MAX_MESSAGES: usize = 400;
/// A reply that wrote whole files can be large; longer messages are cut.
const MAX_MESSAGE_BYTES: usize = 256 * 1024;

fn store_path() -> PathBuf {
    settings::ide_home().join("chats.json")
}

fn clip(text: &str) -> String {
    if text.len() <= MAX_MESSAGE_BYTES {
        return text.to_string();
    }
    let mut end = MAX_MESSAGE_BYTES;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}\n[... shortened when saved ...]", &text[..end])
}

fn entry_to_json(e: &ChatEntry) -> Value {
    json!({
        "role": e.role,
        "content": clip(&e.content),
        "sent": e.sent.as_deref().map(clip),
        "finish_reason": e.finish_reason,
        "stats": e.stats.as_ref().and_then(|s| serde_json::to_value(s).ok()),
    })
}

fn entry_from_json(v: &Value) -> Option<ChatEntry> {
    let role = v.get("role")?.as_str()?;
    let content = v.get("content")?.as_str()?;
    let mut e = ChatEntry::new(role, content);
    e.sent = v.get("sent").and_then(Value::as_str).map(str::to_string);
    e.finish_reason = v.get("finish_reason").and_then(Value::as_str).map(str::to_string);
    e.stats = v.get("stats").cloned().and_then(|s| serde_json::from_value::<UsageStats>(s).ok());
    Some(e)
}

fn chat_to_json(c: &SavedChat) -> Value {
    let skip = c.messages.len().saturating_sub(MAX_MESSAGES);
    json!({
        "title": c.title,
        "changed_files": c.changed_files,
        "messages": c.messages[skip..].iter().map(entry_to_json).collect::<Vec<_>>(),
    })
}

fn chat_from_json(v: &Value) -> Option<SavedChat> {
    let messages: Vec<ChatEntry> = v.get("messages")?.as_array()?.iter().filter_map(entry_from_json).collect();
    if messages.is_empty() {
        return None;
    }
    Some(SavedChat {
        title: v.get("title").and_then(Value::as_str).unwrap_or("Conversation").to_string(),
        messages,
        changed_files: v
            .get("changed_files")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect())
            .unwrap_or_default(),
    })
}

/// Writes the open conversation (if any) followed by the saved ones. Replaces the file in one
/// step so a crash mid-write never leaves a half-written store.
pub fn save_to(path: &Path, current: Option<&SavedChat>, saved: &[SavedChat]) -> Result<(), String> {
    let chats: Vec<Value> = current
        .into_iter()
        .chain(saved)
        .filter(|c| !c.messages.is_empty())
        .take(MAX_CHATS)
        .map(chat_to_json)
        .collect();
    let body = serde_json::to_string(&json!({ "version": 1, "chats": chats })).map_err(|e| e.to_string())?;
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, body).map_err(|e| e.to_string())?;
    fs::rename(&tmp, path).map_err(|e| e.to_string())
}

/// Saved conversations, newest first. A missing or unreadable store gives an empty list.
pub fn load_from(path: &Path) -> Vec<SavedChat> {
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let Ok(v) = serde_json::from_str::<Value>(&raw) else {
        return Vec::new();
    };
    v.get("chats")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(chat_from_json).take(MAX_CHATS).collect())
        .unwrap_or_default()
}

pub fn save(current: Option<&SavedChat>, saved: &[SavedChat]) -> Result<(), String> {
    save_to(&store_path(), current, saved)
}

pub fn load() -> Vec<SavedChat> {
    load_from(&store_path())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversations_round_trip_through_the_store() {
        let path = std::env::temp_dir().join(format!("wininfer_chats_{}.json", std::process::id()));
        let mut reply = ChatEntry::new("assistant", "x".repeat(MAX_MESSAGE_BYTES + 10));
        reply.finish_reason = Some("stop".into());
        reply.stats = Some(UsageStats { completion_tokens: 42, ..Default::default() });
        let mut question = ChatEntry::new("user", "make a game");
        question.sent = Some("skills + make a game".into());
        let current = SavedChat { title: "make a game".into(), messages: vec![question, reply], changed_files: vec!["game.py".into()] };
        let older = SavedChat { title: "older".into(), messages: vec![ChatEntry::new("user", "hi")], changed_files: vec![] };
        let empty = SavedChat { title: "empty".into(), messages: vec![], changed_files: vec![] };
        save_to(&path, Some(&current), &[empty, older]).unwrap();

        let loaded = load_from(&path);
        assert_eq!(loaded.iter().map(|c| c.title.as_str()).collect::<Vec<_>>(), ["make a game", "older"]);
        let first = &loaded[0];
        assert_eq!(first.changed_files, ["game.py"]);
        assert_eq!(first.messages[0].sent.as_deref(), Some("skills + make a game"));
        assert!(first.messages[1].content.len() < MAX_MESSAGE_BYTES + 100);
        assert_eq!(first.messages[1].stats.as_ref().map(|s| s.completion_tokens), Some(42));
        assert_eq!(first.messages[1].finish_reason.as_deref(), Some("stop"));
        let _ = fs::remove_file(&path);
        assert!(load_from(&path).is_empty());
    }
}
