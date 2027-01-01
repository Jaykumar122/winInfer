//! Agent state, model reply parsing (tool calls, file blocks, edits), diff-review hunks and
//! permissions.
//! Strictly decoupled from egui so all state transitions are unit-testable.

const MAX_TOOL_COMMAND_BYTES: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentStatus {
    Working,
    Waiting,
    Done,
    Paused,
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

/// Edits to one file: (lines to find, lines to put there).
pub type Hunks = Vec<(Vec<String>, Vec<String>)>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AgentToolCall {
    /// `start_line` is 1-based; large files are returned a page at a time.
    ReadFile { path: String, start_line: usize },
    CreateFile { path: String, content: String },
    /// Replace exact line blocks.
    EditFile { path: String, hunks: Hunks },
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

/// Tool names the IDE understands (plus common aliases local models emit).
const KNOWN_TOOLS: &[&str] = &[
    "read_file",
    "create_file",
    "write_file",
    "write_to_file",
    "save_file",
    "edit_file",
    "edit",
    "replace_in_file",
    "str_replace",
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

/// Upper bound on actions accepted from a single model reply.
pub const MAX_CALLS_PER_REPLY: usize = 12;

/// Maps a tool name to a known one, accepting a unique prefix (`run_` -> `run_command`)
/// because local models sometimes stop a name early.
fn resolve_tool_name(raw: &str) -> Option<&'static str> {
    let raw = raw.trim();
    if let Some(k) = KNOWN_TOOLS.iter().find(|k| **k == raw) {
        return Some(k);
    }
    if raw.len() < 3 {
        return None;
    }
    let hits: Vec<&'static str> = KNOWN_TOOLS.iter().copied().filter(|k| k.starts_with(raw)).collect();
    (hits.len() == 1).then(|| hits[0])
}

/// Removes hidden `<think>...</think>` reasoning so tool markers quoted while thinking are ignored.
/// Handles the template-opened form where the reply starts inside the think block.
pub fn strip_reasoning(response: &str) -> String {
    let mut out = response.to_string();
    if let Some(close) = out.find("</think>") {
        if !out[..close].contains("<think>") {
            out = out[close + "</think>".len()..].to_string();
        }
    }
    while let Some(a) = out.find("<think>") {
        match out[a..].find("</think>") {
            Some(b) => out.replace_range(a..a + b + "</think>".len(), ""),
            None => {
                out.truncate(a);
                break;
            }
        }
    }
    out
}

/// First `{"name": <known tool>, "arguments": {...}}` object in `s`: (start, end, value).
fn first_known_json(s: &str) -> Option<(usize, usize, serde_json::Value)> {
    for (idx, _) in s.match_indices('{') {
        let mut stream = serde_json::Deserializer::from_str(&s[idx..]).into_iter::<serde_json::Value>();
        let Some(Ok(value)) = stream.next() else {
            continue;
        };
        let end = idx + stream.byte_offset();
        let is_known = value
            .get("name")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|name| resolve_tool_name(name).is_some())
            && value
                .get("arguments")
                .and_then(serde_json::Value::as_object)
                .is_some();
        if is_known {
            return Some((idx, end, value));
        }
    }
    None
}

#[derive(Clone, Copy)]
enum Marker {
    WriteFile,
    Edit,
    Tag,
    ToolCall,
    Function,
}

/// First `<tool_name ...` shorthand. Read-only tools only: a tag quoted in an explanation must
/// never change or delete anything.
fn find_tool_tag(s: &str) -> Option<usize> {
    const READ_ONLY: [&str; 4] = ["read_file", "search_workspace", "git_status", "git_diff"];
    s.match_indices('<').map(|(i, _)| i).find(|&i| {
        READ_ONLY.iter().any(|name| {
            s[i + 1..].strip_prefix(name).is_some_and(|rest| rest.starts_with([' ', '/', '>']))
        })
    })
}

fn next_marker(s: &str) -> Option<(usize, Marker)> {
    [
        ("<write_file ", Marker::WriteFile),
        ("<edit ", Marker::Edit),
        ("<wininfer_edit ", Marker::Edit),
        ("<tool_call>", Marker::ToolCall),
        ("<function=", Marker::Function),
    ]
    .iter()
    .filter_map(|(tag, kind)| s.find(tag).map(|i| (i, *kind)))
    .chain(find_tool_tag(s).map(|i| (i, Marker::Tag)))
    .min_by_key(|(i, _)| *i)
}

/// Leading `key="value"` pairs of `s`, and what follows them.
fn read_attributes(mut s: &str) -> (serde_json::Map<String, serde_json::Value>, &str) {
    let mut args = serde_json::Map::new();
    loop {
        s = s.trim_start();
        let attribute = s.split_once('=').and_then(|(key, value)| {
            let quote = value.chars().next().filter(|c| matches!(c, '"' | '\''))?;
            let (text, after) = value[1..].split_once(quote)?;
            let key = key.trim();
            let is_name = !key.is_empty() && key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
            is_name.then_some((key, text, after))
        });
        let Some((key, text, after)) = attribute else {
            return (args, s);
        };
        args.insert(key.to_string(), serde_json::Value::String(text.to_string()));
        s = after;
    }
}

/// `<read_file path="a.py" />`: the XML shorthand some replies use instead of a tool call.
fn parse_tag_call_at(s: &str) -> Result<(Option<AgentToolCall>, usize), String> {
    let name: String = s[1..].chars().take_while(|c| c.is_ascii_lowercase() || *c == '_').collect();
    let (args, rest) = read_attributes(&s[1 + name.len()..]);
    let closing = format!("</{name}>");
    let after = rest.strip_prefix("/>").or_else(|| {
        let body = rest.strip_prefix('>')?;
        let trimmed = body.trim_start();
        // `<read_file path="a.py"></read_file>`, or an opening tag that ends the reply: the model
        // stopped to wait for the result.
        trimmed
            .strip_prefix(closing.as_str())
            .or_else(|| trimmed.is_empty().then_some(trimmed))
    });
    let Some(after) = after else {
        // Not a tag call after all: carry on after the `<`.
        return Ok((None, 1));
    };
    let value = serde_json::json!({"name": name, "arguments": args});
    Ok((call_from_value(&value).ok(), s.len() - after.len()))
}

fn strip_one_newline(v: &str) -> &str {
    let v = v
        .strip_prefix("\r\n")
        .or_else(|| v.strip_prefix('\n'))
        .unwrap_or(v);
    v.strip_suffix("\r\n")
        .or_else(|| v.strip_suffix('\n'))
        .unwrap_or(v)
}

/// Repairs mangled `write_file` tags that small local models emit, e.g. `<write_ file`,
/// `</write file>` or `<write-file`, so the parser sees `<write_file` / `</write_file`.
fn normalize_write_tags(s: &str) -> std::borrow::Cow<'_, str> {
    if !s.contains("<write") && !s.contains("</write") {
        return std::borrow::Cow::Borrowed(s);
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find("<") {
        out.push_str(&rest[..i]);
        let tag = &rest[i + 1..];
        let (slash, name) = match tag.strip_prefix('/') {
            Some(n) => ("/", n),
            None => ("", tag),
        };
        let fixed = name.strip_prefix("write").and_then(|after| {
            let sep = after.len() - after.trim_start_matches([' ', '_', '-']).len();
            let tail = after[sep..].strip_prefix("file")?;
            let boundary = tail.chars().next().is_none_or(|c| c.is_whitespace() || c == '>');
            (sep > 0 && boundary).then(|| 1 + slash.len() + "write".len() + sep + "file".len())
        });
        match fixed {
            Some(used) => {
                out.push('<');
                out.push_str(slash);
                out.push_str("write_file");
                rest = &rest[i + used..];
            }
            None => {
                out.push('<');
                rest = &rest[i + 1..];
            }
        }
    }
    out.push_str(rest);
    std::borrow::Cow::Owned(out)
}

/// End of a `<write_file>` body: (content length, bytes consumed including closing tags).
/// Accepts `</write_file>`, the `</parameter>` / `</function>` / `</tool_call>` closers models
/// mix in, and a final closer missing its `>` at the very end of the reply.
fn find_write_file_close(body: &str) -> Option<(usize, usize)> {
    const NAMES: [&str; 4] = ["write_file", "parameter", "function", "tool_call"];
    // Length of a closing tag at the start of `s`; without `>` only when nothing follows.
    let closer_len = |s: &str| {
        NAMES.iter().find_map(|n| {
            let tag = s.strip_prefix("</")?.strip_prefix(n)?;
            if tag.starts_with('>') {
                Some(2 + n.len() + 1)
            } else if tag.trim().is_empty() {
                Some(s.len())
            } else {
                None
            }
        })
    };
    let end = body.match_indices("</").map(|(i, _)| i).find(|&i| closer_len(&body[i..]).is_some())?;
    // Swallow the whole run of closing tags (`</parameter></function></tool_call>` ...).
    let mut used = end;
    loop {
        let rest = &body[used..];
        let ws = rest.len() - rest.trim_start().len();
        match closer_len(&rest[ws..]) {
            Some(n) => used += ws + n,
            None => break,
        }
    }
    Some((end, used))
}

/// `<write_file path="...">raw</write_file>` at the start of `s`.
fn parse_write_file_at(s: &str) -> Result<(Option<AgentToolCall>, usize), String> {
    let open_len = "<write_file ".len();
    let after_tag = &s[open_len..];
    let Some(gt_rel) = after_tag.find('>') else {
        return Err("Incomplete <write_file> block; reply was cut off before </write_file>".to_string());
    };
    let attrs = &after_tag[..gt_rel];
    let path = attrs
        .split_once("path=\"")
        .and_then(|(_, rest)| rest.split_once('"').map(|(p, _)| p))
        .or_else(|| {
            attrs
                .split_once("path='")
                .and_then(|(_, rest)| rest.split_once('\'').map(|(p, _)| p))
        })
        .map(|p| p.trim().to_string())
        .filter(|p| !p.is_empty());
    let body_start = open_len + gt_rel + 1;
    let Some(path) = path else {
        return Ok((None, body_start));
    };
    let Some((end_rel, used_rel)) = find_write_file_close(&s[body_start..]) else {
        return Err("Incomplete <write_file> block; reply was cut off before </write_file>".to_string());
    };
    let raw = &s[body_start..body_start + end_rel];
    let content = raw
        .strip_prefix("\r\n")
        .or_else(|| raw.strip_prefix('\n'))
        .unwrap_or(raw)
        .to_string();
    Ok((
        Some(AgentToolCall::CreateFile { path, content }),
        body_start + used_rel,
    ))
}

/// `<edit path="...">` SEARCH/REPLACE block at the start of `s`.
fn parse_edit_at(s: &str) -> Result<(Option<AgentToolCall>, usize), String> {
    let close = if s.starts_with("<edit") { "</edit>" } else { "</wininfer_edit>" };
    let Some(end) = s.find(close) else {
        // A tag merely mentioned in prose has no SEARCH marker and is not a block.
        if !s.contains("<<<<<<<") {
            return Ok((None, "<edit".len()));
        }
        return Err(format!("Incomplete edit block; reply was cut off before {close}"));
    };
    let used = end + close.len();
    // One block may hold several SEARCH/REPLACE pairs for the same file.
    let found = crate::edits::parse_edit_hunks(&s[..used], None);
    let call = found.first().map(|first| AgentToolCall::EditFile {
        path: first.file_rel.clone(),
        hunks: found
            .iter()
            .map(|h| (h.removed_lines.clone(), h.added_lines.clone()))
            .collect(),
    });
    Ok((call, used))
}

/// The hunks of an `edit_file` call: `search`/`replace` arguments, or a `blocks` list of them.
fn edit_hunks(args: &serde_json::Map<String, serde_json::Value>) -> Result<Hunks, String> {
    let lines = |text: &str| -> Vec<String> {
        if text.is_empty() {
            return Vec::new();
        }
        text.strip_suffix('\n')
            .unwrap_or(text)
            .split('\n')
            .map(|l| l.trim_end_matches('\r').to_string())
            .collect()
    };
    let pick = |map: &serde_json::Map<String, serde_json::Value>, keys: &[&str]| {
        keys.iter().find_map(|k| map.get(*k).and_then(serde_json::Value::as_str)).map(str::to_string)
    };
    const SEARCH: &[&str] = &["search", "old", "old_string", "old_str", "old_text"];
    const REPLACE: &[&str] = &["replace", "new", "new_string", "new_str", "new_text"];
    let listed = match args.get("blocks").or_else(|| args.get("edits")) {
        Some(serde_json::Value::String(json)) => serde_json::from_str::<serde_json::Value>(json).ok(),
        other => other.cloned(),
    };
    let maps: Vec<&serde_json::Map<String, serde_json::Value>> = match &listed {
        Some(serde_json::Value::Array(items)) => items.iter().filter_map(serde_json::Value::as_object).collect(),
        _ => vec![args],
    };
    let mut hunks = Vec::new();
    for map in maps {
        match (pick(map, SEARCH), pick(map, REPLACE)) {
            (Some(search), Some(replace)) if !search.is_empty() => hunks.push((lines(&search), lines(&replace))),
            _ => return Err("Tool `edit_file` requires a non-empty `search` and a `replace`".to_string()),
        }
    }
    if hunks.is_empty() {
        return Err("Tool `edit_file` requires a `search` and a `replace`".to_string());
    }
    Ok(hunks)
}

/// Qwen-native XML tool call at the start of `s`:
/// `<function=NAME><parameter=KEY>VALUE</parameter>...</function>`.
fn parse_function_at(s: &str) -> Result<(Option<AgentToolCall>, usize), String> {
    let after = &s["<function=".len()..];
    let Some(gt) = after.find('>') else {
        return Err("Incomplete tool call; reply was cut off inside <function=...>".to_string());
    };
    let header = after[..gt].trim();
    // `<function=create_dir path="docs" />` is complete as it stands, with no body to look for.
    if let Some(open) = header.strip_suffix('/') {
        let (name, attrs) = open.split_once(char::is_whitespace).unwrap_or((open, ""));
        let value = serde_json::json!({"name": name.trim(), "arguments": read_attributes(attrs).0});
        return Ok((Some(call_from_value(&value)?), "<function=".len() + gt + 1));
    }
    let (name_raw, attrs) = header
        .split_once(char::is_whitespace)
        .unwrap_or((header, ""));
    let name = name_raw.trim().trim_matches('"').trim_matches('\'').to_string();
    let body_start = "<function=".len() + gt + 1;
    let body_all = &s[body_start..];
    // Hybrid form Qwen4 emits: `<function=write_file path="a.py">raw code</write_file>`.
    let attr_path = attrs
        .split_once("path=\"")
        .and_then(|(_, r)| r.split_once('"').map(|(p, _)| p))
        .or_else(|| attrs.split_once("path='").and_then(|(_, r)| r.split_once('\'').map(|(p, _)| p)))
        .map(|p| p.trim().to_string())
        .filter(|p| !p.is_empty());
    if let Some(path) = attr_path {
        if !body_all.trim_start().starts_with("<parameter=") {
            let end = ["</write_file>", "</function>", "</tool_call>"]
                .iter()
                .filter_map(|t| body_all.find(t))
                .min()
                .ok_or_else(|| {
                    "Incomplete <write_file> block; reply was cut off before </write_file>".to_string()
                })?;
            let mut raw = &body_all[..end];
            if let Some(stripped) = raw.trim_end().strip_suffix("</parameter>") {
                raw = stripped;
            }
            let content = raw
                .strip_prefix("\r\n")
                .or_else(|| raw.strip_prefix('\n'))
                .unwrap_or(raw)
                .to_string();
            // Swallow any run of closing tags (`</write_file></function></tool_call>` ...).
            let mut used = body_start + end;
            loop {
                let rest = &s[used..];
                let ws = rest.len() - rest.trim_start().len();
                match ["</write_file>", "</function>", "</tool_call>"]
                    .iter()
                    .find(|t| rest[ws..].starts_with(*t))
                {
                    Some(t) => used += ws + t.len(),
                    None => break,
                }
            }
            let value = serde_json::json!({"name": name, "arguments": {"path": path, "content": content}});
            return Ok((Some(call_from_value(&value)?), used));
        }
    }
    let (body, mut consumed, closed) = match body_all.find("</function>") {
        Some(end) => (&body_all[..end], body_start + end + "</function>".len(), true),
        None => (body_all, s.len(), false),
    };
    let mut args = serde_json::Map::new();
    let mut rest = body;
    while let Some(p) = rest.find("<parameter=") {
        let after_p = &rest[p + "<parameter=".len()..];
        let Some(pgt) = after_p.find('>') else {
            return Err("Incomplete tool call; reply was cut off inside <parameter=...>".to_string());
        };
        let key = after_p[..pgt].trim().trim_matches('"').trim_matches('\'').to_string();
        let value_all = &after_p[pgt + 1..];
        // Models often close a file body with `</write_file>` instead of `</parameter>`.
        let (value, used) = match value_all.find("</parameter>") {
            Some(v) => (strip_one_newline(&value_all[..v]), v + "</parameter>".len()),
            None => {
                let raw_close = matches!(key.as_str(), "content" | "contents")
                    .then(|| find_write_file_close(value_all))
                    .flatten();
                let Some((v, used)) = raw_close else {
                    return Err(format!(
                        "Incomplete tool call; reply was cut off inside parameter `{key}` of `{name}`"
                    ));
                };
                // As in a raw <write_file> block, the file keeps its final newline.
                let body = &value_all[..v];
                (body.strip_prefix("\r\n").or_else(|| body.strip_prefix('\n')).unwrap_or(body), used)
            }
        };
        let json_value = match (key.as_str(), value.trim()) {
            ("regex", "true") => serde_json::Value::Bool(true),
            ("regex", "false") => serde_json::Value::Bool(false),
            _ => serde_json::Value::String(value.to_string()),
        };
        args.insert(key, json_value);
        rest = &value_all[used..];
        if !closed {
            // Without `</function>`, the call ends after its last parameter.
            consumed = s.len() - rest.len();
        }
    }
    if closed && args.is_empty() && resolve_tool_name(&name) == Some("run_command") {
        let command = body.trim();
        let command = command.strip_suffix("</parameter>").unwrap_or(command).trim();
        if !command.is_empty() && !command.starts_with('<') {
            args.insert("command".to_string(), serde_json::Value::String(command.to_string()));
        }
    }
    if !closed && args.is_empty() {
        return Err(format!("Incomplete tool call; reply was cut off inside `{name}`"));
    }
    let value = serde_json::json!({"name": name, "arguments": args});
    Ok((Some(call_from_value(&value)?), consumed))
}

/// `<tool_call>` block (JSON body or Qwen XML body) at the start of `s`.
fn parse_tool_call_at(s: &str) -> Result<(Option<AgentToolCall>, usize), String> {
    const OPEN: &str = "<tool_call>";
    const CLOSERS: [&str; 5] = ["</tool_call>", "</invoke>", "</code></invoke>", "</code>", "</function_call>"];
    let after_open = &s[OPEN.len()..];
    let lead = after_open.len() - after_open.trim_start().len();
    // `<tool_call>` wrapped around another block (`<tool_call><write_file ...>`) or left
    // empty: skip the wrapper and parse what follows.
    if after_open[lead..].starts_with('<') && !after_open[lead..].starts_with("<function=") {
        return Ok((None, OPEN.len() + lead));
    }
    if after_open[lead..].starts_with("<function=") {
        let (call, used) = parse_function_at(&after_open[lead..])?;
        let mut end = OPEN.len() + lead + used;
        let tail = &s[end..];
        let ws = tail.len() - tail.trim_start().len();
        if tail[ws..].starts_with("</tool_call>") {
            end += ws + "</tool_call>".len();
        }
        return Ok((call, end));
    }
    let close_pos = CLOSERS.iter().filter_map(|tag| after_open.find(tag)).min();
    // Stop at the next tool call so one malformed block cannot swallow the following ones.
    let next_open = after_open.find(OPEN);
    if let Some(end_rel) = close_pos.filter(|c| next_open.is_none_or(|n| *c < n)) {
        let after_close = &after_open[end_rel..];
        let skip = CLOSERS
            .iter()
            .find(|tag| after_close.starts_with(*tag))
            .map_or(0, |tag| tag.len());
        let slice = after_open[..end_rel].trim();
        let value = match serde_json::from_str::<serde_json::Value>(slice) {
            Ok(v) => v,
            Err(e) => first_known_json(slice)
                .map(|(_, _, v)| v)
                .ok_or_else(|| format!("Invalid tool-call JSON: {e}"))?,
        };
        return Ok((Some(call_from_value(&value)?), OPEN.len() + end_rel + skip));
    }
    // Missing closing tag: accept one complete known JSON object.
    let scope = next_open.map_or(after_open, |n| &after_open[..n]);
    match first_known_json(scope) {
        Some((_, end, value)) => Ok((Some(call_from_value(&value)?), OPEN.len() + end)),
        None => Err("Incomplete tool call; expected </tool_call>".to_string()),
    }
}

/// Every workspace action in a model reply, in order. Accepts raw `<write_file>` blocks,
/// `<tool_call>` JSON, Qwen-native `<function=...>` XML, and bare known-tool JSON objects.
pub fn parse_tool_calls(response: &str) -> Result<Vec<AgentToolCall>, String> {
    let text = normalize_write_tags(&strip_reasoning(response)).into_owned();
    let mut calls: Vec<AgentToolCall> = Vec::new();
    let mut pos = 0usize;
    let mut saw_marker = false;
    while pos < text.len() {
        let Some((rel, kind)) = next_marker(&text[pos..]) else {
            break;
        };
        saw_marker = true;
        let at = pos + rel;
        let parsed = match kind {
            Marker::WriteFile => parse_write_file_at(&text[at..]),
            Marker::Edit => parse_edit_at(&text[at..]),
            Marker::Tag => parse_tag_call_at(&text[at..]),
            Marker::ToolCall => parse_tool_call_at(&text[at..]),
            Marker::Function => parse_function_at(&text[at..]),
        };
        let (call, used) = match parsed {
            Ok(v) => v,
            // A malformed later block must not discard the actions before it; the model
            // gets their results and can redo the rest. Cut-off blocks still report so the
            // IDE can ask for the remainder.
            Err(e) if !e.starts_with("Incomplete") && !calls.is_empty() => break,
            Err(e) => return Err(e),
        };
        if let Some(call) = call {
            // A model that redrafts a file in the same reply ("discard that draft...") means
            // the later copy; keep only that one.
            if let AgentToolCall::CreateFile { path, .. } = &call {
                calls.retain(|c| !matches!(c, AgentToolCall::CreateFile { path: p, .. } if p == path));
            }
            if calls.last() != Some(&call) {
                calls.push(call);
            }
        }
        if calls.len() > MAX_CALLS_PER_REPLY {
            return Err(format!("Too many actions in one reply (max {MAX_CALLS_PER_REPLY})"));
        }
        pos = at + used.max(1);
    }
    if !saw_marker {
        let mut rest = text.as_str();
        while let Some((_, end, value)) = first_known_json(rest) {
            let call = call_from_value(&value)?;
            if calls.last() != Some(&call) {
                calls.push(call);
            }
            if calls.len() > MAX_CALLS_PER_REPLY {
                return Err(format!("Too many actions in one reply (max {MAX_CALLS_PER_REPLY})"));
            }
            rest = &rest[end..];
        }
    }
    Ok(calls)
}

/// First workspace action in a model reply (see [`parse_tool_calls`]).
#[cfg(test)]
pub fn parse_tool_call(response: &str) -> Result<Option<AgentToolCall>, String> {
    Ok(parse_tool_calls(response)?.into_iter().next())
}

fn call_from_value(value: &serde_json::Value) -> Result<AgentToolCall, String> {
    let raw_name = value
        .get("name")
        .and_then(serde_json::Value::as_str)
        .ok_or("Tool call is missing a string `name`")?;
    let name = resolve_tool_name(raw_name).unwrap_or(raw_name);
    let args = value
        .get("arguments")
        .and_then(serde_json::Value::as_object)
        .ok_or("Tool call is missing an `arguments` object")?;
    let any_arg = |keys: &[&str]| {
        keys.iter()
            .find_map(|k| args.get(*k).and_then(serde_json::Value::as_str))
            .map(str::to_string)
            .ok_or_else(|| format!("Tool `{name}` requires a string `{}`", keys[0]))
    };
    const PATH_KEYS: &[&str] = &["path", "file_path", "filepath", "filename", "file"];
    let call = match name {
        "read_file" => AgentToolCall::ReadFile {
            path: any_arg(PATH_KEYS)?,
            start_line: ["start_line", "offset", "line"]
                .iter()
                .find_map(|k| args.get(*k))
                .and_then(|v| v.as_u64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok())))
                .map_or(1, |n| n.max(1) as usize),
        },
        "edit_file" | "edit" | "replace_in_file" | "str_replace" => AgentToolCall::EditFile {
            path: any_arg(PATH_KEYS)?,
            hunks: edit_hunks(args)?,
        },
        "create_file" | "write_file" | "write_to_file" | "save_file" => AgentToolCall::CreateFile {
            path: any_arg(PATH_KEYS)?,
            content: any_arg(&["content", "contents", "text", "code", "file_text"])?,
        },
        "create_dir" | "mkdir" => AgentToolCall::CreateDir {
            path: any_arg(&["path", "dir", "directory", "folder"])?,
        },
        "rename_file" | "move_file" | "rename" => AgentToolCall::RenameFile {
            from: any_arg(&["from", "old_path", "source", "src"])?,
            to: any_arg(&["to", "new_path", "destination", "dest"])?,
        },
        "delete_file" | "remove_file" => AgentToolCall::DeleteFile {
            path: any_arg(PATH_KEYS)?,
        },
        "search_workspace" => {
            let query = any_arg(&["query", "pattern"])?;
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
            let command = any_arg(&["command", "cmd"])?;
            if command.trim().is_empty() || command.len() > MAX_TOOL_COMMAND_BYTES {
                return Err("Command must contain 1-4096 bytes".to_string());
            }
            AgentToolCall::RunCommand { command }
        }
        "git_stage" => AgentToolCall::GitStage {
            path: any_arg(PATH_KEYS)?,
        },
        "git_commit" => {
            let message = any_arg(&["message"])?;
            if message.trim().is_empty() || message.len() > 200 {
                return Err("Commit message must contain 1-200 bytes".to_string());
            }
            AgentToolCall::GitCommit { message }
        }
        _ => return Err(format!("Unsupported tool `{name}`")),
    };
    Ok(call)
}

/// Looks like a workspace file name (`hello.py`, `src/app.js`): has a short alphabetic extension.
fn looks_like_file_name(tok: &str) -> bool {
    let tok = tok.trim_matches(|c: char| "`*\"'()[]{}<>,;:!?".contains(c));
    if tok.len() < 3 || tok.len() > 160 || tok.contains("://") || tok.starts_with('.') || tok.ends_with('.') {
        return false;
    }
    if !tok
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || "._-/\\".contains(c))
    {
        return false;
    }
    let Some((stem, ext)) = tok.rsplit_once('.') else {
        return false;
    };
    !stem.is_empty()
        && (1..=6).contains(&ext.len())
        && ext.chars().all(|c| c.is_ascii_alphanumeric())
        && ext.chars().any(|c| c.is_ascii_alphabetic())
        && !matches!(ext.to_ascii_lowercase().as_str(), "e" | "g" | "i" | "x" | "eg" | "ie" | "etc")
}

fn clean_file_token(tok: &str) -> String {
    tok.trim_matches(|c: char| "`*\"'()[]{}<>,;:!?".contains(c))
        .replace('\\', "/")
}

/// File names mentioned in free text, in order, without duplicates.
pub fn file_names_in(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for tok in text.split(|c: char| c.is_whitespace()) {
        if looks_like_file_name(tok) {
            let t = clean_file_token(tok);
            if !out.contains(&t) {
                out.push(t);
            }
        }
    }
    out
}

fn default_file_for_lang(lang: &str) -> Option<&'static str> {
    Some(match lang.to_ascii_lowercase().as_str() {
        "html" | "htm" => "index.html",
        "css" => "style.css",
        "js" | "javascript" => "script.js",
        "ts" | "typescript" => "main.ts",
        "py" | "python" | "python3" => "main.py",
        "rs" | "rust" => "main.rs",
        "go" | "golang" => "main.go",
        "c" => "main.c",
        "cpp" | "c++" | "cxx" => "main.cpp",
        "java" => "Main.java",
        "cs" | "csharp" | "c#" => "Program.cs",
        "json" => "data.json",
        "md" | "markdown" => "README.md",
        _ => return None,
    })
}

/// Fallback for replies that put code in markdown fences instead of a tool call.
/// Each fenced block becomes a file when a target path can be found: the fence info string,
/// a file name on the line just before the fence, a first-line file-name comment, the single
/// file named in the task, or (one block, no names anywhere) a default name for its language.
pub fn fenced_files_from_reply(task: &str, reply: &str) -> Vec<AgentToolCall> {
    let text = strip_reasoning(reply).replace("\r\n", "\n");
    let lines: Vec<&str> = text.lines().collect();
    struct Block {
        lang: String,
        path: Option<String>,
        body: String,
    }
    let mut blocks: Vec<Block> = Vec::new();
    let mut i = 0usize;
    while i < lines.len() {
        let line = lines[i].trim_start();
        let Some(info) = line.strip_prefix("```") else {
            i += 1;
            continue;
        };
        let info = info.trim();
        let mut lang = String::new();
        let mut path = None;
        for part in info.split(|c: char| c.is_whitespace() || c == ':' || c == '=') {
            let part = part.trim_matches('"');
            if part.is_empty() || part.eq_ignore_ascii_case("title") || part.eq_ignore_ascii_case("file") {
                continue;
            }
            if looks_like_file_name(part) {
                path = Some(clean_file_token(part));
            } else if lang.is_empty() {
                lang = part.to_ascii_lowercase();
            }
        }
        if path.is_none() {
            // Nearest non-empty line above the fence, e.g. "**hello.py**" or "Create `app.js`:".
            if let Some(prev) = lines[..i].iter().rev().map(|l| l.trim()).find(|l| !l.is_empty()) {
                if !prev.starts_with("```") && prev.len() <= 200 {
                    path = file_names_in(prev).pop();
                }
            }
        }
        let mut j = i + 1;
        let mut body_lines: Vec<&str> = Vec::new();
        let mut closed = false;
        while j < lines.len() {
            if lines[j].trim_start().starts_with("```") {
                closed = true;
                break;
            }
            body_lines.push(lines[j]);
            j += 1;
        }
        if !closed {
            break; // cut-off block: never write half a file
        }
        if path.is_none() {
            if let Some(first) = body_lines.iter().map(|l| l.trim()).find(|l| !l.is_empty()) {
                let is_comment = ["#", "//", "<!--", "/*", "--", ";"].iter().any(|p| first.starts_with(p));
                if is_comment && first.len() <= 120 {
                    path = file_names_in(first).pop();
                }
            }
        }
        let mut body = body_lines.join("\n");
        if !body.is_empty() {
            body.push('\n');
        }
        blocks.push(Block { lang, path, body });
        i = j + 1;
    }
    let shell_like = |l: &str| {
        matches!(
            l,
            "bash" | "sh" | "shell" | "console" | "powershell" | "ps1" | "pwsh" | "cmd" | "bat" | "text" | "txt" | "output"
        )
    };
    let task_files = file_names_in(task);
    let code_blocks: Vec<&Block> = blocks
        .iter()
        .filter(|b| !b.body.trim().is_empty() && (b.path.is_some() || !shell_like(&b.lang)))
        .collect();
    let mut out: Vec<AgentToolCall> = Vec::new();
    let mut push = |path: String, content: String| {
        if let Some(AgentToolCall::CreateFile { content: c, .. }) = out
            .iter_mut()
            .find(|c| matches!(c, AgentToolCall::CreateFile { path: p, .. } if *p == path))
        {
            *c = content;
        } else {
            out.push(AgentToolCall::CreateFile { path, content });
        }
    };
    for b in &code_blocks {
        let path = b.path.clone().or_else(|| {
            if code_blocks.len() == 1 && task_files.len() == 1 {
                Some(task_files[0].clone())
            } else if code_blocks.len() == 1 && task_files.is_empty() {
                default_file_for_lang(&b.lang).map(str::to_string)
            } else {
                // Several blocks: match by extension against the files the task asked for.
                let ext = default_file_for_lang(&b.lang)
                    .and_then(|d| d.rsplit_once('.').map(|(_, e)| e.to_string()));
                ext.and_then(|e| {
                    let hits: Vec<&String> = task_files
                        .iter()
                        .filter(|f| f.to_ascii_lowercase().ends_with(&format!(".{e}")))
                        .collect();
                    (hits.len() == 1).then(|| hits[0].clone())
                })
            }
        });
        if let Some(path) = path {
            push(path, b.body.clone());
        }
    }
    out
}

/// One display segment of a model reply (see [`split_reply`]).
#[derive(Debug, Clone, PartialEq)]
pub enum ReplyPart {
    Text(String),
    Thought { text: String, done: bool },
    Action(AgentToolCall),
    Edit { path: String, added: usize, removed: usize },
    /// A block that is still streaming or was cut off.
    Partial { tool: String, path: Option<String>, bytes: usize },
}

fn grab_attr(s: &str, key: &str, end: char) -> Option<String> {
    s.split_once(key)
        .and_then(|(_, r)| r.split_once(end).map(|(p, _)| p.trim().to_string()))
        .filter(|p| !p.is_empty() && p.len() < 200 && !p.contains('\n'))
}

fn partial_part(block: &str) -> ReplyPart {
    let tool = if block.starts_with("<write_file") {
        "write_file".to_string()
    } else {
        grab_attr(block, "<function=", '>')
            .map(|n| n.split_whitespace().next().unwrap_or("").to_string())
            .or_else(|| grab_attr(block, "\"name\":\"", '"'))
            .or_else(|| grab_attr(block, "\"name\": \"", '"'))
            .unwrap_or_else(|| "tool".to_string())
    };
    let path = grab_attr(block, "path=\"", '"')
        .or_else(|| grab_attr(block, "<parameter=path>", '<'))
        .or_else(|| grab_attr(block, "\"path\":\"", '"'))
        .or_else(|| grab_attr(block, "\"path\": \"", '"'));
    ReplyPart::Partial {
        tool,
        path,
        bytes: block.len(),
    }
}

fn push_text(parts: &mut Vec<ReplyPart>, s: &str) {
    let t = s.trim();
    // Stray closing tags left between blocks are noise, not prose.
    let t = t
        .trim_start_matches("</tool_call>")
        .trim_start_matches("</function>")
        .trim();
    if !t.is_empty() {
        parts.push(ReplyPart::Text(t.to_string()));
    }
}

/// `<edit path="...">` SEARCH/REPLACE block at the start of `s`: (part, bytes used).
fn edit_part_at(s: &str) -> (ReplyPart, usize) {
    let close = if s.starts_with("<edit") { "</edit>" } else { "</wininfer_edit>" };
    let Some(end) = s.find(close) else {
        return (partial_part(s).with_tool("edit"), s.len());
    };
    let body = &s[..end];
    let path = grab_attr(body, "path=\"", '"').unwrap_or_default();
    let (mut added, mut removed) = (0usize, 0usize);
    let mut side = 0u8; // 1 = search (removed), 2 = replace (added)
    for line in body.lines() {
        let l = line.trim_end();
        if l.starts_with("<<<<<<<") {
            side = 1;
        } else if l.starts_with("=======") {
            side = 2;
        } else if l.starts_with(">>>>>>>") {
            side = 0;
        } else if side == 1 {
            removed += 1;
        } else if side == 2 {
            added += 1;
        }
    }
    (ReplyPart::Edit { path, added, removed }, end + close.len())
}

impl ReplyPart {
    fn with_tool(self, name: &str) -> Self {
        match self {
            ReplyPart::Partial { path, bytes, .. } => ReplyPart::Partial {
                tool: name.to_string(),
                path,
                bytes,
            },
            other => other,
        }
    }
}

/// Splits a reply into prose, reasoning, completed actions and any still-open block,
/// in the order they appear. Never fails: unknown or broken blocks become text or `Partial`.
pub fn split_reply(response: &str) -> Vec<ReplyPart> {
    let normalized = normalize_write_tags(response);
    let mut parts = Vec::new();
    let mut rest: &str = &normalized;
    // Template-opened reasoning: reply starts inside the think block.
    if let Some(close) = rest.find("</think>") {
        if !rest[..close].contains("<think>") {
            let t = rest[..close].trim();
            if !t.is_empty() {
                parts.push(ReplyPart::Thought {
                    text: t.to_string(),
                    done: true,
                });
            }
            rest = &rest[close + "</think>".len()..];
        }
    }
    let mut text = String::new();
    while let Some(a) = rest.find("<think>") {
        text.push_str(&rest[..a]);
        let after = &rest[a + "<think>".len()..];
        if !text.trim().is_empty() {
            split_actions(&std::mem::take(&mut text), &mut parts);
        }
        text.clear();
        match after.find("</think>") {
            Some(b) => {
                let t = after[..b].trim();
                if !t.is_empty() {
                    parts.push(ReplyPart::Thought {
                        text: t.to_string(),
                        done: true,
                    });
                }
                rest = &after[b + "</think>".len()..];
            }
            None => {
                parts.push(ReplyPart::Thought {
                    text: after.trim().to_string(),
                    done: false,
                });
                return parts;
            }
        }
    }
    text.push_str(rest);
    split_actions(&text, &mut parts);
    parts
}

fn split_actions(text: &str, parts: &mut Vec<ReplyPart>) {
    let mut pos = 0usize;
    let mut saw_marker = false;
    loop {
        let tail = &text[pos..];
        let Some((rel, kind)) = next_marker(tail) else {
            break;
        };
        saw_marker = true;
        push_text(parts, &tail[..rel]);
        let block = &tail[rel..];
        let parsed = match kind {
            // Edit blocks are shown with their line counts rather than as a generic action.
            Marker::Edit => {
                let (part, used) = edit_part_at(block);
                parts.push(part);
                pos += rel + used.max(1);
                continue;
            }
            Marker::WriteFile => parse_write_file_at(block),
            Marker::Tag => parse_tag_call_at(block),
            Marker::ToolCall => parse_tool_call_at(block),
            Marker::Function => parse_function_at(block),
        };
        match parsed {
            Ok((Some(call), used)) => {
                if parts.last() != Some(&ReplyPart::Action(call.clone())) {
                    parts.push(ReplyPart::Action(call));
                }
                pos += rel + used.max(1);
            }
            Ok((None, used)) => pos += rel + used.max(1),
            Err(_) => {
                parts.push(partial_part(block));
                return;
            }
        }
    }
    let tail = &text[pos..];
    if saw_marker {
        push_text(parts, tail);
        return;
    }
    // Bare JSON tool objects without any wrapper.
    let mut rest = tail;
    while let Some((start, end, value)) = first_known_json(rest) {
        push_text(parts, &rest[..start]);
        match call_from_value(&value) {
            Ok(call) => parts.push(ReplyPart::Action(call)),
            Err(_) => push_text(parts, &rest[start..end]),
        }
        rest = &rest[end..];
    }
    push_text(parts, rest);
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
    #[test]
    fn repairs_tool_calls_seen_from_the_local_model() {
        let reply = "<tool_call>\n<function=write_file path=\"calc.py\">\nprint(1)\n</parameter>\n</function>\n</tool_call>";
        assert_eq!(
            super::parse_tool_calls(reply).unwrap(),
            vec![super::AgentToolCall::CreateFile { path: "calc.py".into(), content: "print(1)\n".into() }]
        );
        let reply = "<tool_call>\n<function=run_command>\ngit commit -m \"x\"\n</parameter>\n</function>\n</tool_call>";
        assert_eq!(
            super::parse_tool_calls(reply).unwrap(),
            vec![super::AgentToolCall::RunCommand { command: "git commit -m \"x\"".into() }]
        );
    }

    use super::*;

    #[test]
    fn accept_reject_hunk_updates_totals() {
        let mut hunks = vec![PendingHunk {
            id: 1,
            file_rel: "crates/llm/src/lib.rs".to_string(),
            start_line: 6,
            removed_lines: vec!["log::info!(\"loaded\");".to_string()],
            added_lines: ["if m.is_empty() {", "    return Err(Error::Empty);", "}", "log::info!(\"loaded\");"]
                .map(String::from)
                .to_vec(),
        }];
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
                path: "src/lib.rs".to_string(),
                start_line: 1
            })
        );
        assert!(
            parse_tool_call(r#"<tool_call>{"name":"run_command","arguments":{"command":"cargo test --workspace"}}</tool_call>"#)
                .unwrap()
                .unwrap()
                .is_bounded_test_command()
        );
        // Several actions in one reply are returned in order (identical neighbours collapse).
        assert_eq!(
            parse_tool_calls(
                r#"<tool_call>{"name":"git_status","arguments":{}}</tool_call><tool_call>{"name":"git_diff","arguments":{}}</tool_call>"#
            )
            .unwrap(),
            vec![AgentToolCall::GitStatus, AgentToolCall::GitDiff { path: None }]
        );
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
        assert_eq!(
            parse_tool_calls(
                "prefix {\"name\":\"git_status\",\"arguments\":{}} then {\"name\":\"git_status\",\"arguments\":{}}"
            )
            .unwrap(),
            vec![AgentToolCall::GitStatus]
        );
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
        let resp = "<write_\u{6587}\u{4ef6}>\n</write_\u{6587}\u{4ef6}>\n<tool_call>{\"name\":\"create_file\",\"arguments\":{\"path\":\"pagoda-garden.html\",\"content\":\"<h1>Hi</h1>\"}}</code></invoke>";
        assert_eq!(
            parse_tool_call(resp).unwrap(),
            Some(AgentToolCall::CreateFile {
                path: "pagoda-garden.html".to_string(),
                content: "<h1>Hi</h1>".to_string(),
            })
        );
    }

    #[test]
    fn parses_mangled_write_file_tags_from_live_ide() {
        let file = |calls: Vec<AgentToolCall>| match calls.as_slice() {
            [AgentToolCall::CreateFile { path, content }] => (path.clone(), content.clone()),
            other => panic!("expected one file, got {other:?}"),
        };
        // Space inside the tag name, closer missing its `>` at the end of the reply.
        let resp = "<write_ file path=\"index.html\">\n<html></html>\n</write_ file";
        assert_eq!(file(parse_tool_calls(resp).unwrap()), ("index.html".into(), "<html></html>\n".into()));
        // Opened as write_file, closed as a function call (last closer missing its `>`).
        let resp = "<write_file path=\"index.html\">\n<html></html>\n</parameter>\n</function>\n</tool_call";
        assert_eq!(file(parse_tool_calls(resp).unwrap()), ("index.html".into(), "<html></html>\n".into()));
        let resp = "<write_file path=\"index.html\">\n<html></html>\n</function>\n</tool_call>";
        assert_eq!(file(parse_tool_calls(resp).unwrap()), ("index.html".into(), "<html></html>\n".into()));
        // A redraft of the same file in one reply: the later copy wins.
        let resp = "<write_file path=\"index.html\">\n<p>bad</p>\n</function>\n</tool_call>I'll discard that draft.\n\n<write_ file path=\"index.html\">\n<p>good</p>\n</function>\n</tool_call></write_file>";
        assert_eq!(file(parse_tool_calls(resp).unwrap()), ("index.html".into(), "<p>good</p>\n".into()));
        // Truly cut off: still reported as incomplete so the IDE asks for the rest.
        assert!(parse_tool_calls("<write_ file path=\"a.html\">\n<div>").unwrap_err().starts_with("Incomplete"));
        // Ordinary text that merely mentions writing a file is untouched.
        assert!(parse_tool_calls("I will <write a file> soon").unwrap().is_empty());
        assert!(matches!(
            split_reply("<write_ file path=\"a.txt\">\nx\n</write_ file>").as_slice(),
            [ReplyPart::Action(AgentToolCall::CreateFile { .. })]
        ));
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
    fn parses_qwen_xml_function_call_from_live_ide() {
        // Exact shape Qwen4 emitted in Agent Focus (screenshot): XML parameters, no JSON.
        let resp = "<tool_call>\n<function=create_file>\n<parameter=path>hello.py\n</parameter>\n<parameter=content>\na, b = 0, 1\nfor _ in range(20):\n    print(a, end=\" \")\n    a, b = b, a + b\nprint()\n\n</parameter>\n</function>\n</tool_call>";
        assert_eq!(
            parse_tool_call(resp).unwrap(),
            Some(AgentToolCall::CreateFile {
                path: "hello.py".to_string(),
                content: "a, b = 0, 1\nfor _ in range(20):\n    print(a, end=\" \")\n    a, b = b, a + b\nprint()\n".to_string(),
            })
        );
        assert!(parse_tool_call("<tool_call>\n<function=create_file>\n<parameter=path>a.py\n</parameter>\n<parameter=content>\nprint(1)").is_err());
    }

    #[test]
    fn parses_hybrid_function_write_file_from_live_ide() {
        // Exact reply captured from Qwen4-35B-A3B in Agent Focus.
        let resp = "<tool_call>\n<function=write_file path=\"hello.py\">\ndef fib(n):\n    return n\n</write_file></write_file>hello.py written.";
        assert_eq!(
            parse_tool_calls(resp).unwrap(),
            vec![AgentToolCall::CreateFile {
                path: "hello.py".to_string(),
                content: "def fib(n):\n    return n\n".to_string(),
            }]
        );
        assert!(parse_tool_calls("<tool_call>\n<function=write_file path=\"a.py\">\nprint(").is_err());
    }

    #[test]
    fn parses_edits_as_actions_in_every_form_the_model_uses() {
        let edit = AgentToolCall::EditFile {
            path: "a.py".into(),
            hunks: vec![(vec!["x = 1".to_string()], vec!["x = 2".to_string()])],
        };
        let block = "<edit path=\"a.py\">\n<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE\n</edit>";
        let xml = "<tool_call>\n<function=edit>\n<parameter=path>\na.py\n</parameter>\n<parameter=search>\nx = 1\n</parameter>\n<parameter=replace>\nx = 2\n</parameter>\n</function>\n</tool_call>";
        let listed = "<tool_call>\n<function=edit_file>\n<parameter=path>\na.py\n</parameter>\n<parameter=blocks>\n[{\"search\": \"x = 1\", \"replace\": \"x = 2\"}]\n</parameter>\n</function>\n</tool_call>";
        for reply in [block, xml, listed] {
            assert_eq!(parse_tool_calls(reply).unwrap(), vec![edit.clone()], "{reply}");
        }
        // A tag mentioned in prose is not an action; a cut-off block asks for the rest.
        assert_eq!(parse_tool_calls("Use an <edit path=\"a\"> block.").unwrap(), vec![]);
        assert!(parse_tool_calls("<edit path=\"a.py\">\n<<<<<<< SEARCH\nx").unwrap_err().starts_with("Incomplete"));
        assert_eq!(
            parse_tool_call("<tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n<parameter=start_line>\n120\n</parameter>\n</function>\n</tool_call>").unwrap(),
            Some(AgentToolCall::ReadFile { path: "a.py".into(), start_line: 120 })
        );
    }

    #[test]
    fn accepts_other_tag_shapes_captured_from_the_local_model() {
        // A file parameter closed with </write_file>, followed by chatter.
        let reply = "<tool_call>\n<function=write_file>\n<parameter=path>\nsnake.html\n</parameter>\n<parameter=content>\n<html>\n</html>\n</write_file></write_file>\nsnake.html written.</write_file>";
        assert_eq!(
            parse_tool_calls(reply).unwrap(),
            vec![AgentToolCall::CreateFile { path: "snake.html".into(), content: "<html>\n</html>\n".into() }]
        );
        assert_eq!(
            parse_tool_calls("<read_file path=\"inventory.py\" />").unwrap(),
            vec![AgentToolCall::ReadFile { path: "inventory.py".into(), start_line: 1 }]
        );
        assert_eq!(parse_tool_calls("<git_status/>").unwrap(), vec![AgentToolCall::GitStatus]);
        // HTML in prose is not a tool call, and the shorthand never deletes.
        assert_eq!(parse_tool_calls("Use <br /> and <read_file path> in docs.").unwrap(), vec![]);
        assert_eq!(parse_tool_calls("e.g. <delete_file path=\"a.py\" />").unwrap(), vec![]);
        // A self-closing call must not swallow the block after it.
        let reply = "<tool_call>\n<function=create_dir path=\"tests\" />\n<tool_call>\n<function=write_file path=\"fib.py\">\nx = 1\n</parameter>\n</function>\n</tool_call>";
        assert_eq!(
            parse_tool_calls(reply).unwrap(),
            vec![
                AgentToolCall::CreateDir { path: "tests".into() },
                AgentToolCall::CreateFile { path: "fib.py".into(), content: "x = 1\n".into() },
            ]
        );
    }

    #[test]
    fn split_reply_orders_prose_thought_actions_and_partial_block() {
        let parts = split_reply(
            "<think>plan</think>I'll write it.\n<write_file path=\"a.py\">\nprint(1)\n</write_file>\nDone.\n<edit path=\"b.py\">\n<<<<<<< SEARCH\nx\n=======\ny\nz\n>>>>>>> REPLACE\n</edit>\n<tool_call>{\"name\":\"create_file\",\"arguments\":{\"path\":\"c.js\",\"content\":\"let",
        );
        assert_eq!(parts[0], ReplyPart::Thought { text: "plan".to_string(), done: true });
        assert_eq!(parts[1], ReplyPart::Text("I'll write it.".to_string()));
        assert!(matches!(&parts[2], ReplyPart::Action(AgentToolCall::CreateFile { path, .. }) if path == "a.py"));
        assert_eq!(parts[3], ReplyPart::Text("Done.".to_string()));
        assert_eq!(parts[4], ReplyPart::Edit { path: "b.py".to_string(), added: 2, removed: 1 });
        assert!(matches!(&parts[5], ReplyPart::Partial { tool, path: Some(p), .. } if tool == "create_file" && p == "c.js"));
        // Unknown tools and placeholders stay prose; bare known JSON becomes an action.
        assert!(split_reply("{\"name\":\"tool\",\"arguments\":{}}").iter().all(|p| matches!(p, ReplyPart::Text(_))));
        let bare = split_reply("I'll rename it.\n{\"name\":\"rename_file\",\"arguments\":{\"from\":\"a\",\"to\":\"b\"}}");
        assert!(matches!(bare.last(), Some(ReplyPart::Action(AgentToolCall::RenameFile { .. }))));
        assert!(matches!(split_reply("<think>still going").last(), Some(ReplyPart::Thought { done: false, .. })));
    }

    #[test]
    fn tolerates_wrapper_around_file_block_and_truncated_tool_name() {
        // Exact reply captured in the IDE: stray <tool_call> wrapper, then `run_` for run_command.
        let resp = "<tool_call><write_file path=\"hello.py\">\nprint(1)\n</write_file> <tool_call>{\"name\":\"run_\",\"arguments\":{\"command\":\"python hello.py\"}}";
        assert_eq!(
            parse_tool_calls(resp).unwrap(),
            vec![
                AgentToolCall::CreateFile {
                    path: "hello.py".to_string(),
                    content: "print(1)\n".to_string()
                },
                AgentToolCall::RunCommand {
                    command: "python hello.py".to_string()
                },
            ]
        );
        // A bad block after a good one keeps the good one.
        let calls = parse_tool_calls(
            "<write_file path=\"a.txt\">\nx\n</write_file>\n<tool_call>{\"name\":\"zz_unknown\",\"arguments\":{}}</tool_call>",
        )
        .unwrap();
        assert_eq!(calls.len(), 1);
    }

    #[test]
    fn parses_every_file_block_in_one_reply() {
        let resp = "Here is the app.\n<write_file path=\"index.html\">\n<html></html>\n</write_file>\n<write_file path=\"style.css\">\nbody{}\n</write_file>\n<tool_call>{\"name\":\"create_file\",\"arguments\":{\"path\":\"app.js\",\"content\":\"let x=1;\"}}</tool_call>";
        let calls = parse_tool_calls(resp).unwrap();
        let paths: Vec<&str> = calls
            .iter()
            .map(|c| match c {
                AgentToolCall::CreateFile { path, .. } => path.as_str(),
                _ => "",
            })
            .collect();
        assert_eq!(paths, vec!["index.html", "style.css", "app.js"]);
        // A cut-off last block is reported so the IDE can ask the model to continue.
        assert!(parse_tool_calls("<write_file path=\"a.txt\">\nx\n</write_file>\n<write_file path=\"b.txt\">\ny").is_err());
    }

    #[test]
    fn ignores_tool_markers_inside_reasoning() {
        let resp = "<think>I could use <tool_call>{\"name\":\"git_status\",\"arguments\":{}}</tool_call> but no.</think>\n<write_file path=\"a.md\">\nhi\n</write_file>";
        assert_eq!(
            parse_tool_calls(resp).unwrap(),
            vec![AgentToolCall::CreateFile {
                path: "a.md".to_string(),
                content: "hi\n".to_string()
            }]
        );
        assert_eq!(strip_reasoning("plan...</think>\nanswer"), "\nanswer");
    }

    #[test]
    fn markdown_code_blocks_become_files_when_target_is_clear() {
        let reply = "Sure! Save this as **hello.py**:\n\n```python\nprint('hi')\n```\n\nRun it with:\n```bash\npython hello.py\n```";
        assert_eq!(
            fenced_files_from_reply("make a python script", reply),
            vec![AgentToolCall::CreateFile {
                path: "hello.py".to_string(),
                content: "print('hi')\n".to_string()
            }]
        );
        let multi = "```html\n<html></html>\n```\n```css\nbody{}\n```\n```javascript\nlet a;\n```";
        let files = fenced_files_from_reply("make a todo app with index.html, style.css and app.js", multi);
        assert_eq!(files.len(), 3);
        assert!(matches!(&files[2], AgentToolCall::CreateFile { path, .. } if path == "app.js"));
        // One unnamed block and no file in the task: default name by language.
        let one = fenced_files_from_reply("create a calculator web page", "```html\n<p>1</p>\n```");
        assert!(matches!(&one[0], AgentToolCall::CreateFile { path, .. } if path == "index.html"));
        // Never write a cut-off block.
        assert!(fenced_files_from_reply("make hello.py", "```python\nprint(").is_empty());
    }

    #[test]
    fn opening_tag_that_ends_the_reply_is_a_read_request() {
        // Captured from Qwen4: the model stops right after the opening tag to wait for the file.
        let reply = "The file was created, but I should verify it.\n\n<read_file path=\"index.html\" start_line=\"480\">";
        assert_eq!(
            parse_tool_calls(reply).unwrap(),
            vec![AgentToolCall::ReadFile { path: "index.html".into(), start_line: 480 }]
        );
        assert_eq!(parse_tool_calls("<read_file path=\"a.py\">\n</read_file>").unwrap().len(), 1);
        assert_eq!(parse_tool_calls("Checking.\n<git_status>").unwrap(), vec![AgentToolCall::GitStatus]);
        // In the middle of prose it is only a mention.
        assert!(parse_tool_calls("Use <read_file path=\"a.py\"> to read, then edit it.").unwrap().is_empty());
    }

    #[test]
    fn one_edit_block_may_hold_several_replacements() {
        let reply = "<edit path=\"a.py\">\n<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE\n<<<<<<< SEARCH\ny = 1\n=======\ny = 3\n>>>>>>> REPLACE\n</edit>";
        assert_eq!(
            parse_tool_calls(reply).unwrap(),
            vec![AgentToolCall::EditFile {
                path: "a.py".into(),
                hunks: vec![
                    (vec!["x = 1".to_string()], vec!["x = 2".to_string()]),
                    (vec!["y = 1".to_string()], vec!["y = 3".to_string()]),
                ],
            }]
        );
        assert!(matches!(
            split_reply(reply).as_slice(),
            [ReplyPart::Edit { added: 2, removed: 2, .. }]
        ));
    }

}
