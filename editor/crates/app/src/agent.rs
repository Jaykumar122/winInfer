//! Agent state, diff-review hunks, permissions, checkpoints, and `AgentBackend` trait.
//! Strictly decoupled from egui so all state transitions are unit-testable.

const MAX_TOOL_COMMAND_BYTES: usize = 4096;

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

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AgentToolCall {
    ReadFile { path: String },
    CreateFile { path: String, content: String },
    CreateDir { path: String },
    RenameFile { from: String, to: String },
    DeleteFile { path: String },
    SearchWorkspace { query: String, regex: bool },
    GitStatus,
    GitDiff { path: Option<String> },
    RunCommand { command: String },
    GitStage { path: String },
    GitCommit { message: String },
}

impl AgentToolCall {
    pub fn approval_prompt(&self) -> Option<String> {
        match self {
            Self::RunCommand { command } => Some(command.clone()),
            Self::GitStage { path } => Some(format!("git add -- {path}")),
            Self::GitCommit { message } => Some(format!("git commit -m {message:?}")),
            Self::DeleteFile { path } => Some(format!("delete {path}")),
            _ => None,
        }
    }

    pub fn is_bounded_test_command(&self) -> bool {
        let Self::RunCommand { command } = self else {
            return false;
        };
        matches!(
            command.trim(),
            "cargo test --workspace"
                | "cargo test -p llm"
                | "cargo check --workspace"
                | "cargo clippy --workspace --all-targets -- -D warnings"
        )
    }
}

fn find_known_tool_json(
    response: &str,
    known_tools: &[&str],
) -> Result<Option<serde_json::Value>, String> {
    let mut found = None;
    for (idx, _) in response.match_indices('{') {
        let Some(Ok(value)) = serde_json::Deserializer::from_str(&response[idx..])
            .into_iter::<serde_json::Value>()
            .next()
        else {
            continue;
        };
        let is_known = value
            .get("name")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|name| known_tools.contains(&name))
            && value
                .get("arguments")
                .and_then(serde_json::Value::as_object)
                .is_some();
        if is_known {
            if found.is_some() {
                return Err("Only one tool call is allowed per response".to_string());
            }
            found = Some(value);
        }
    }
    Ok(found)
}

/// Read one explicit JSON tool request wrapped in `<tool_call>...</tool_call>`,
/// or a bare `{"name": "<known_tool>", "arguments": {...}}` JSON object emitted
/// by local models that omit the XML wrapper.
/// Only one tool call is accepted per model response.
pub fn parse_tool_call(response: &str) -> Result<Option<AgentToolCall>, String> {
    const OPEN: &str = "<tool_call>";
    const CLOSE: &str = "</tool_call>";
    const KNOWN_TOOLS: &[&str] = &[
        "read_file",
        "create_file",
        "write_file",
        "create_dir",
        "mkdir",
        "rename_file",
        "move_file",
        "rename",
        "delete_file",
        "remove_file",
        "search_workspace",
        "git_status",
        "git_diff",
        "run_command",
        "git_stage",
        "git_commit",
    ];
    // Fast path: raw XML `<write_file path="rel/path">...raw content...</write_file>`
    // Avoids JSON escaping failures on large HTML/JS/code files and uses far fewer tokens.
    if let Some(wf_start) = response.find("<write_file ") {
        let after_tag = &response[wf_start + "<write_file ".len()..];
        if let Some(gt_rel) = after_tag.find('>') {
            let attrs = &after_tag[..gt_rel];
            let path = attrs
                .split_once("path=\"")
                .and_then(|(_, rest)| rest.split_once('"').map(|(p, _)| p))
                .or_else(|| {
                    attrs
                        .split_once("path='")
                        .and_then(|(_, rest)| rest.split_once('\'').map(|(p, _)| p))
                })
                .map(|p| p.trim().to_string());
            if let Some(path) = path.filter(|p| !p.is_empty()) {
                let body_start = wf_start + "<write_file ".len() + gt_rel + 1;
                if let Some(end_rel) = response[body_start..].find("</write_file>") {
                    let raw = &response[body_start..body_start + end_rel];
                    let content = raw
                        .strip_prefix("\r\n")
                        .or_else(|| raw.strip_prefix('\n'))
                        .unwrap_or(raw)
                        .to_string();
                    return Ok(Some(AgentToolCall::CreateFile { path, content }));
                }
                return Err("Incomplete <write_file> block; reply was cut off before </write_file>".to_string());
            }
        }
    }

    let value: serde_json::Value = if let Some(start) = response.find(OPEN) {
        let body_start = start + OPEN.len();
        let after_open = &response[body_start..];
        let close_pos = [CLOSE, "</invoke>", "</code></invoke>", "</code>", "</function_call>"]
            .iter()
            .filter_map(|tag| after_open.find(tag))
            .min();
        if let Some(end_rel) = close_pos {
            let after_close = &after_open[end_rel..];
            let skip = [CLOSE, "</invoke>", "</code></invoke>", "</code>", "</function_call>"]
                .iter()
                .find(|tag| after_close.starts_with(*tag))
                .map_or(0, |tag| tag.len());
            if after_close[skip..].contains(OPEN) {
                return Err("Only one tool call is allowed per response".to_string());
            }
            let slice = after_open[..end_rel].trim();
            serde_json::from_str(slice).or_else(|e| {
                find_known_tool_json(slice, KNOWN_TOOLS)?
                    .ok_or_else(|| format!("Invalid tool-call JSON: {e}"))
            })?
        } else {
            // Tolerate wrapper text or a missing closing tag around one complete tool object.
            find_known_tool_json(after_open, KNOWN_TOOLS)?
                .ok_or_else(|| "Incomplete tool call; expected </tool_call>".to_string())?
        }
    } else {
        match find_known_tool_json(response, KNOWN_TOOLS)? {
            Some(v) => v,
            None => return Ok(None),
        }
    };
    let name = value
        .get("name")
        .and_then(serde_json::Value::as_str)
        .ok_or("Tool call is missing a string `name`")?;
    let args = value
        .get("arguments")
        .and_then(serde_json::Value::as_object)
        .ok_or("Tool call is missing an `arguments` object")?;
    let string_arg = |key: &str| {
        args.get(key)
            .and_then(serde_json::Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| format!("Tool `{name}` requires a string `{key}`"))
    };
    let call = match name {
        "read_file" => AgentToolCall::ReadFile {
            path: string_arg("path")?,
        },
        "create_file" | "write_file" => AgentToolCall::CreateFile {
            path: string_arg("path")?,
            content: string_arg("content")?,
        },
        "create_dir" | "mkdir" => AgentToolCall::CreateDir {
            path: string_arg("path")?,
        },
        "rename_file" | "move_file" | "rename" => {
            let from = args
                .get("from")
                .or_else(|| args.get("old_path"))
                .or_else(|| args.get("source"))
                .and_then(serde_json::Value::as_str)
                .map(str::to_string)
                .ok_or_else(|| format!("Tool `{name}` requires a string `from`"))?;
            let to = args
                .get("to")
                .or_else(|| args.get("new_path"))
                .or_else(|| args.get("destination"))
                .and_then(serde_json::Value::as_str)
                .map(str::to_string)
                .ok_or_else(|| format!("Tool `{name}` requires a string `to`"))?;
            AgentToolCall::RenameFile { from, to }
        }
        "delete_file" | "remove_file" => AgentToolCall::DeleteFile {
            path: string_arg("path")?,
        },
        "search_workspace" => {
            let query = string_arg("query")?;
            if query.is_empty() || query.len() > 512 {
                return Err("Search query must contain 1-512 bytes".to_string());
            }
            AgentToolCall::SearchWorkspace {
                query,
                regex: args
                    .get("regex")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false),
            }
        }
        "git_status" => AgentToolCall::GitStatus,
        "git_diff" => AgentToolCall::GitDiff {
            path: args
                .get("path")
                .and_then(serde_json::Value::as_str)
                .map(str::to_string),
        },
        "run_command" => {
            let command = string_arg("command")?;
            if command.trim().is_empty() || command.len() > MAX_TOOL_COMMAND_BYTES {
                return Err("Command must contain 1-4096 bytes".to_string());
            }
            AgentToolCall::RunCommand { command }
        }
        "git_stage" => AgentToolCall::GitStage {
            path: string_arg("path")?,
        },
        "git_commit" => {
            let message = string_arg("message")?;
            if message.trim().is_empty() || message.len() > 200 {
                return Err("Commit message must contain 1–200 bytes".to_string());
            }
            AgentToolCall::GitCommit { message }
        }
        _ => return Err(format!("Unsupported tool `{name}`")),
    };
    Ok(Some(call))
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
    Deny,
}

pub fn apply_permission_decision(decision: PermissionDecision) -> (bool, AgentStatus) {
    match decision {
        PermissionDecision::AllowOnce => (true, AgentStatus::Working),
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
    fn permission_allow_once_and_deny() {
        let (run1, st1) = apply_permission_decision(PermissionDecision::AllowOnce);
        assert!(run1);
        assert_eq!(st1, AgentStatus::Working);

        let (run2, st2) = apply_permission_decision(PermissionDecision::Deny);
        assert!(!run2);
        assert_eq!(st2, AgentStatus::Paused);
    }

    #[test]
    fn parses_tool_calls_and_rejects_multiple_or_malformed_requests() {
        assert_eq!(
            parse_tool_call(r#"Need context. <tool_call>{"name":"read_file","arguments":{"path":"src/lib.rs"}}</tool_call>"#).unwrap(),
            Some(AgentToolCall::ReadFile {
                path: "src/lib.rs".to_string()
            })
        );
        assert!(
            parse_tool_call(r#"<tool_call>{"name":"run_command","arguments":{"command":"cargo test --workspace"}}</tool_call>"#)
                .unwrap()
                .unwrap()
                .is_bounded_test_command()
        );
        assert!(parse_tool_call(
            r#"<tool_call>{"name":"git_status","arguments":{}}</tool_call><tool_call>{"name":"git_status","arguments":{}}</tool_call>"#
        )
        .is_err());
        assert!(parse_tool_call("<tool_call>{").is_err());
        assert_eq!(
            parse_tool_call(
                "<tool_call>toolu_local\n{\"name\":\"create_dir\",\"arguments\":{\"path\":\"assets\"}}</tool_call>"
            )
            .unwrap(),
            Some(AgentToolCall::CreateDir {
                path: "assets".to_string(),
            })
        );
        assert!(parse_tool_call(
            "prefix {\"name\":\"git_status\",\"arguments\":{}} then {\"name\":\"git_status\",\"arguments\":{}}"
        )
        .is_err());
    }

    #[test]
    fn only_exact_workspace_test_commands_are_allowlisted() {
        let allowed = AgentToolCall::RunCommand {
            command: "cargo test --workspace".to_string(),
        };
        let chained = AgentToolCall::RunCommand {
            command: "cargo test --workspace && del important.txt".to_string(),
        };
        assert!(allowed.is_bounded_test_command());
        assert!(!chained.is_bounded_test_command());
    }

    #[test]
    fn parses_file_and_folder_tools() {
        assert_eq!(
            parse_tool_call(
                r#"<tool_call>{"name":"create_file","arguments":{"path":"src/hello.html","content":"<h1>Hi</h1>"}}</tool_call>"#
            )
            .unwrap(),
            Some(AgentToolCall::CreateFile {
                path: "src/hello.html".to_string(),
                content: "<h1>Hi</h1>".to_string(),
            })
        );
        assert_eq!(
            parse_tool_call(
                r#"<tool_call>{"name":"create_dir","arguments":{"path":"assets/css"}}</tool_call>"#
            )
            .unwrap(),
            Some(AgentToolCall::CreateDir {
                path: "assets/css".to_string(),
            })
        );
        assert_eq!(
            parse_tool_call(
                r#"<tool_call>{"name":"rename_file","arguments":{"from":"login.html","to":"hello.html"}}</tool_call>"#
            )
            .unwrap(),
            Some(AgentToolCall::RenameFile {
                from: "login.html".to_string(),
                to: "hello.html".to_string(),
            })
        );
        assert_eq!(
            parse_tool_call(
                r#"<tool_call>{"name":"move_file","arguments":{"old_path":"a.txt","new_path":"b.txt"}}</tool_call>"#
            )
            .unwrap(),
            Some(AgentToolCall::RenameFile {
                from: "a.txt".to_string(),
                to: "b.txt".to_string(),
            })
        );
        let del = parse_tool_call(
            r#"<tool_call>{"name":"delete_file","arguments":{"path":"old.html"}}</tool_call>"#,
        )
        .unwrap()
        .unwrap();
        assert_eq!(del.approval_prompt().as_deref(), Some("delete old.html"));
        // Exact unwrapped format emitted by Qwen4-35B-A3B in live IDE screenshot:
        assert_eq!(
            parse_tool_call(
                "I'll rename the file from `login.html` to `hello.html`.\n\n{\"name\": \"rename_file\", \"arguments\": {\"from\": \"login.html\", \"to\": \"hello.html\"}}"
            )
            .unwrap(),
            Some(AgentToolCall::RenameFile {
                from: "login.html".to_string(),
                to: "hello.html".to_string(),
            })
        );
        // Non-tool JSON with unknown name is ignored:
        assert_eq!(
            parse_tool_call(r#"{"name": "example", "arguments": {"a": 1}}"#).unwrap(),
            None
        );
    }

    #[test]
    fn parses_tool_call_with_mismatched_closing_tag() {
        let resp = "<write_文件>\n</write_文件>\n<tool_call>{\"name\":\"create_file\",\"arguments\":{\"path\":\"pagoda-garden.html\",\"content\":\"<h1>Hi</h1>\"}}</code></invoke>";
        assert_eq!(
            parse_tool_call(resp).unwrap(),
            Some(AgentToolCall::CreateFile {
                path: "pagoda-garden.html".to_string(),
                content: "<h1>Hi</h1>".to_string(),
            })
        );
    }

    #[test]
    fn parses_raw_write_file_tag_with_html() {
        let resp = "Creating garden.\n<write_file path=\"garden.html\">\n<!DOCTYPE html>\n<html><script>console.log(\"hi\");</script></html>\n</write_file>";
        assert_eq!(
            parse_tool_call(resp).unwrap(),
            Some(AgentToolCall::CreateFile {
                path: "garden.html".to_string(),
                content: "<!DOCTYPE html>\n<html><script>console.log(\"hi\");</script></html>\n".to_string(),
            })
        );
        assert!(parse_tool_call("<write_file path=\"a.html\"><div>cut off").is_err());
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
