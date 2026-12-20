//! Agent state, diff-review hunks, permissions, checkpoints, and `AgentBackend` trait.
//! Strictly decoupled from egui so all state transitions are unit-testable.

use std::collections::HashSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentStatus {
    Working,
    Waiting,
    Done,
    Paused,
    Fixing,
}

impl AgentStatus {
    pub fn label(self) -> &'static str {
        match self {
            Self::Working => "Working",
            Self::Waiting => "Waiting",
            Self::Done => "Done",
            Self::Paused => "Paused",
            Self::Fixing => "Fixing",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepState {
    Done,
    Running,
    Pending,
}

#[derive(Debug, Clone)]
pub struct PlanStep {
    pub title: String,
    pub tool_detail: String,
    pub state: StepState,
}

#[derive(Debug, Clone)]
pub struct PendingHunk {
    pub id: usize,
    pub file_rel: String,
    pub start_line: usize,
    pub removed_lines: Vec<String>,
    pub added_lines: Vec<String>,
}

impl PendingHunk {
    pub fn added_count(&self) -> usize {
        self.added_lines.len()
    }
    pub fn removed_count(&self) -> usize {
        self.removed_lines.len()
    }
}

#[derive(Debug, Clone)]
pub struct PermissionRequest {
    pub command: String,
    #[allow(dead_code)]
    pub reason: String,
}

#[derive(Debug, Clone)]
pub struct Checkpoint {
    #[allow(dead_code)]
    pub id: usize,
    pub label: String,
    pub timestamp: String,
    pub snapshot_hunks: Vec<PendingHunk>,
    pub status: AgentStatus,
}

#[derive(Debug, Clone)]
pub struct AgentSession {
    pub name: String,
    pub worktree: String,
    pub status: AgentStatus,
}

#[derive(Debug, Clone)]
pub struct ContextItem {
    pub rel_path: String,
    pub tokens: usize,
}

#[derive(Debug, Clone)]
pub struct ProblemItem {
    pub file_rel: String,
    pub line: usize,
    pub message: String,
}

/// Abstract agent execution backend.
/// TODO(real-backend): wire to `wininfer-host` tool-calling & git worktree/snapshot ops.
pub trait AgentBackend {
    #[allow(dead_code)]
    fn plan(&self, task: &str) -> Vec<PlanStep>;
    #[allow(dead_code)]
    fn apply_edit(&self, file_rel: &str, hunks: &mut Vec<PendingHunk>);
    #[allow(dead_code)]
    fn run_command(&self, cmd: &str) -> String;
    #[allow(dead_code)]
    fn checkpoint(&self, label: &str, hunks: &[PendingHunk], status: AgentStatus) -> Checkpoint;
    fn restore(&self, cp: &Checkpoint) -> (Vec<PendingHunk>, AgentStatus);
}

#[derive(Default)]
pub struct MockAgentBackend {
    #[allow(dead_code)]
    next_cp_id: std::cell::Cell<usize>,
}

impl AgentBackend for MockAgentBackend {
    fn plan(&self, task: &str) -> Vec<PlanStep> {
        vec![
            PlanStep {
                title: "Read active file and inspect API".to_string(),
                tool_detail: "read 2 files".to_string(),
                state: StepState::Done,
            },
            PlanStep {
                title: if task.to_ascii_lowercase().contains("guard") {
                    "Add empty-model guard".to_string()
                } else {
                    let s: String = task.chars().take(36).collect();
                    format!("Apply edit: {s}")
                },
                tool_detail: "edit lib.rs +4 -1".to_string(),
                state: StepState::Done,
            },
            PlanStep {
                title: "Add unit test coverage".to_string(),
                tool_detail: "edit tests.rs +12".to_string(),
                state: StepState::Done,
            },
            PlanStep {
                title: "Run cargo test".to_string(),
                tool_detail: "needs approval".to_string(),
                state: StepState::Running,
            },
            PlanStep {
                title: "Summarize diff & report".to_string(),
                tool_detail: "pending approval".to_string(),
                state: StepState::Pending,
            },
        ]
    }

    fn apply_edit(&self, file_rel: &str, hunks: &mut Vec<PendingHunk>) {
        let id = hunks.iter().map(|h| h.id).max().unwrap_or(0) + 1;
        hunks.push(PendingHunk {
            id,
            file_rel: file_rel.to_string(),
            start_line: 6,
            removed_lines: vec!["log::info!(\"loaded\");".to_string()],
            added_lines: vec![
                "if m.is_empty() {".to_string(),
                "    return Err(Error::Empty);".to_string(),
                "}".to_string(),
                "log::info!(\"loaded {}\", m.name());".to_string(),
            ],
        });
    }

    fn run_command(&self, cmd: &str) -> String {
        format!("$ {cmd}\n[mock] queued for execution in workspace\n")
    }

    fn checkpoint(&self, label: &str, hunks: &[PendingHunk], status: AgentStatus) -> Checkpoint {
        let id = self.next_cp_id.get() + 1;
        self.next_cp_id.set(id);
        Checkpoint {
            id,
            label: label.to_string(),
            timestamp: "just now".to_string(),
            snapshot_hunks: hunks.to_vec(),
            status,
        }
    }

    fn restore(&self, cp: &Checkpoint) -> (Vec<PendingHunk>, AgentStatus) {
        (cp.snapshot_hunks.clone(), cp.status)
    }
}

pub fn hunk_totals(hunks: &[PendingHunk]) -> (usize, usize, usize) {
    let mut unique_files = 0usize;
    let mut added = 0usize;
    let mut removed = 0usize;
    for (i, h) in hunks.iter().enumerate() {
        if !hunks[..i].iter().any(|prev| prev.file_rel == h.file_rel) {
            unique_files += 1;
        }
        added += h.added_count();
        removed += h.removed_count();
    }
    (unique_files, added, removed)
}

pub fn resolve_hunk(hunks: &mut Vec<PendingHunk>, hunk_id: usize) -> Option<PendingHunk> {
    let pos = hunks.iter().position(|h| h.id == hunk_id)?;
    Some(hunks.remove(pos))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PermissionDecision {
    AllowOnce,
    Always,
    Deny,
}

pub fn apply_permission_decision(
    decision: PermissionDecision,
    command: &str,
    allowed_commands: &mut HashSet<String>,
) -> (bool, AgentStatus) {
    match decision {
        PermissionDecision::AllowOnce => (true, AgentStatus::Working),
        PermissionDecision::Always => {
            allowed_commands.insert(command.to_string());
            (true, AgentStatus::Working)
        }
        PermissionDecision::Deny => (false, AgentStatus::Paused),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accept_reject_hunk_updates_totals() {
        let backend = MockAgentBackend::default();
        let mut hunks = Vec::new();
        backend.apply_edit("crates/llm/src/lib.rs", &mut hunks);
        assert_eq!(hunk_totals(&hunks), (1, 4, 1));
        assert!(resolve_hunk(&mut hunks, 1).is_some());
        assert_eq!(hunk_totals(&hunks), (0, 0, 0));
    }

    #[test]
    fn permission_allow_always_and_deny() {
        let mut allowed = HashSet::new();
        let (run1, st1) =
            apply_permission_decision(PermissionDecision::AllowOnce, "cargo test", &mut allowed);
        assert!(run1);
        assert_eq!(st1, AgentStatus::Working);
        assert!(!allowed.contains("cargo test"));

        let (run2, st2) =
            apply_permission_decision(PermissionDecision::Always, "cargo test", &mut allowed);
        assert!(run2);
        assert_eq!(st2, AgentStatus::Working);
        assert!(allowed.contains("cargo test"));

        let (run3, st3) =
            apply_permission_decision(PermissionDecision::Deny, "rm -rf /", &mut allowed);
        assert!(!run3);
        assert_eq!(st3, AgentStatus::Paused);
    }

    #[test]
    fn checkpoint_save_and_restore() {
        let backend = MockAgentBackend::default();
        let mut hunks = Vec::new();
        backend.apply_edit("lib.rs", &mut hunks);
        let cp = backend.checkpoint("After guard edit", &hunks, AgentStatus::Waiting);
        hunks.clear();
        assert!(hunks.is_empty());
        let (restored, st) = backend.restore(&cp);
        assert_eq!(restored.len(), 1);
        assert_eq!(st, AgentStatus::Waiting);
    }
}
