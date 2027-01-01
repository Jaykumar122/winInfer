//! Pre-reads the system prompt while the user is still typing the first message of a chat,
//! so only the question itself is left to process after Send.

use super::AppState;
use context::{pack_context, PackInput};
use llm::HostBackend;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::thread::{self, JoinHandle};

#[derive(Default)]
pub struct Warmer {
    pending: Option<JoinHandle<()>>,
    last_prompt: u64,
    checked_draft: bool,
}

impl Warmer {
    pub fn take_pending(&mut self) -> Option<JoinHandle<()>> {
        self.pending.take()
    }
}

impl AppState {
    pub(crate) fn tick_warm(&mut self) {
        let state = self.hub.status.state.as_str();
        if !matches!(state, "ready" | "generating") {
            // A reloaded engine starts with an empty cache.
            self.warmer.last_prompt = 0;
        }
        if self.chat_input.trim().is_empty() {
            self.warmer.checked_draft = false;
            return;
        }
        // Only for a new chat: warming mid-chat would rewind the cached conversation. The engine
        // only reuses this pre-read for greedy (temperature 0) requests.
        if self.warmer.checked_draft
            || state != "ready"
            || !self.chat_history.is_empty()
            || self.active_stream_rx.is_some()
            || self.hub.cfg_temperature > 0.0
        {
            return;
        }
        self.warmer.checked_draft = true;

        let (system_prompt, repo_map) = self.system_prompt_and_map();
        let (_, token_budget) = self.prompt_limits();
        let packed = pack_context(&PackInput {
            system_prompt,
            repo_map,
            pinned_files: Vec::new(),
            history: Vec::new(),
            history_compact: Vec::new(),
            compacted_before: 0,
            dropped_before: 0,
            current_file: None,
            question: String::new(),
            token_budget,
        });
        let prompt = llm::format_qwen_chat_prompt(&packed.messages[..1]);
        let mut hasher = DefaultHasher::new();
        prompt.hash(&mut hasher);
        let key = hasher.finish();
        if key == self.warmer.last_prompt {
            return;
        }
        self.warmer.last_prompt = key;

        let token = if self.hub.host_token.is_empty() {
            self.bearer_token.clone()
        } else {
            self.hub.host_token.clone()
        };
        let backend = HostBackend::new(self.host_addr.clone(), (!token.is_empty()).then_some(token));
        self.warmer.pending = Some(thread::spawn(move || {
            // Best effort: if it fails, Send simply reads the whole prompt itself.
            let _ = backend.warm("ide-main", &prompt);
        }));
    }
}
