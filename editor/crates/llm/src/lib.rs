//! LLM chat types, SSE stream parser, and HTTP clients for `wininfer-host` & OpenAI-compat servers.

use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".to_string(),
            content: content.into(),
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".to_string(),
            content: content.into(),
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".to_string(),
            content: content.into(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatRequest {
    pub model: String,
    pub session: String,
    pub messages: Vec<ChatMessage>,
    pub max_tokens: u32,
    pub temperature: f32,
    pub stream: bool,
    #[serde(default)]
    pub enable_thinking: bool,
    #[serde(default)]
    pub repeat_penalty: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub repeat_last_n: Option<u32>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UsageStats {
    pub prompt_tokens: u64,
    pub reused_tokens: u64,
    pub prefill_tokens: u64,
    pub completion_tokens: u64,
    pub ttft_ms: f64,
    pub decode_tok_s: f64,
    pub elapsed_ms: f64,
    #[serde(default)]
    pub truncated_by_context: bool,
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    Started {
        id: String,
        prompt_tokens: u64,
        reused_tokens: u64,
        prefill_tokens: u64,
    },
    PrefillProgress {
        id: String,
        done: u64,
        total: u64,
        tok_s: f64,
        eta_s: f64,
    },
    Token(String),
    Done {
        finish_reason: String,
        stats: UsageStats,
    },
    Error(String),
}

pub trait LlmBackend {
    fn chat_stream(
        &self,
        req: &ChatRequest,
        on_event: &mut dyn FnMut(StreamEvent),
    ) -> Result<(), String>;
}

/// Format messages using the Qwen chat template.
pub fn format_qwen_chat_prompt(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    for m in messages {
        out.push_str("<|im_start|>");
        out.push_str(&m.role);
        out.push('\n');
        out.push_str(&m.content);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

/// Parse a single SSE `data: ...` payload from an OpenAI-compatible or WinInfer host stream.
pub fn parse_sse_data_line(line: &str) -> Option<StreamEvent> {
    let trimmed = line.trim();
    let payload = trimmed.strip_prefix("data:")?.trim();
    if payload.is_empty() {
        return None;
    }
    if payload == "[DONE]" {
        return Some(StreamEvent::Done {
            finish_reason: "stop".to_string(),
            stats: UsageStats::default(),
        });
    }
    let val: serde_json::Value = serde_json::from_str(payload).ok()?;
    if let Some(ev) = val.get("wininfer").and_then(|v| v.as_object()) {
        if let Some("started") = ev.get("event").and_then(|v| v.as_str()) {
            return Some(StreamEvent::Started {
                id: ev
                    .get("id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                prompt_tokens: ev
                    .get("prompt_tokens")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0),
                reused_tokens: ev
                    .get("reused_tokens")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0),
                prefill_tokens: ev
                    .get("prefill_tokens")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0),
            });
        }
        if let Some("prefill_progress") = ev.get("event").and_then(|v| v.as_str()) {
            return Some(StreamEvent::PrefillProgress {
                id: ev
                    .get("id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                done: ev.get("done").and_then(|v| v.as_u64()).unwrap_or(0),
                total: ev.get("total").and_then(|v| v.as_u64()).unwrap_or(0),
                tok_s: ev.get("tok_s").and_then(|v| v.as_f64()).unwrap_or(0.0),
                eta_s: ev.get("eta_s").and_then(|v| v.as_f64()).unwrap_or(0.0),
            });
        }
        if let Some("done") = ev.get("event").and_then(|v| v.as_str()) {
            let stats = ev
                .get("stats")
                .and_then(|s| serde_json::from_value::<UsageStats>(s.clone()).ok())
                .unwrap_or_default();
            let finish_reason = ev
                .get("finish_reason")
                .and_then(|v| v.as_str())
                .unwrap_or("stop")
                .to_string();
            return Some(StreamEvent::Done {
                finish_reason,
                stats,
            });
        }
    }
    if let Some(err) = val
        .get("error")
        .and_then(|e| e.get("message"))
        .and_then(|v| v.as_str())
    {
        return Some(StreamEvent::Error(err.to_string()));
    }
    let delta = val
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("delta"))
        .and_then(|d| d.get("content"))
        .and_then(|v| v.as_str());
    delta.map(|t| StreamEvent::Token(t.to_string()))
}

#[derive(Debug, Clone)]
pub struct HostBackend {
    pub addr: String,
    pub bearer_token: Option<String>,
}

impl HostBackend {
    pub fn new(addr: impl Into<String>, bearer_token: Option<String>) -> Self {
        Self {
            addr: addr.into(),
            bearer_token,
        }
    }

    /// Ask the host to read `prompt` into the session cache without generating. Blocks until done.
    pub fn warm(&self, session: &str, prompt: &str) -> Result<(), String> {
        let body = serde_json::json!({ "session": session, "prompt": prompt }).to_string();
        let mut stream =
            TcpStream::connect(&self.addr).map_err(|e| format!("connect error: {e}"))?;
        let auth = self
            .bearer_token
            .as_deref()
            .map(|t| format!("Authorization: Bearer {t}\r\n"))
            .unwrap_or_default();
        let req = format!(
            "POST /v1/warm HTTP/1.1\r\nHost: {}\r\n{auth}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            self.addr,
            body.len()
        );
        stream
            .write_all(req.as_bytes())
            .map_err(|e| format!("write error: {e}"))?;
        let mut resp = String::new();
        stream
            .read_to_string(&mut resp)
            .map_err(|e| format!("read error: {e}"))?;
        let ok = resp.lines().next().is_some_and(|l| l.contains("200"));
        if ok && resp.contains("warm_done") {
            Ok(())
        } else {
            Err("warm-up failed".to_string())
        }
    }

    pub fn cancel(&self, id: &str) -> Result<(), String> {
        let mut stream =
            TcpStream::connect(&self.addr).map_err(|e| format!("connect error: {e}"))?;
        let auth = self
            .bearer_token
            .as_deref()
            .map(|t| format!("Authorization: Bearer {t}\r\n"))
            .unwrap_or_default();
        let req = format!(
            "POST /v1/cancel/{id} HTTP/1.1\r\nHost: {}\r\n{auth}Content-Length: 0\r\nConnection: close\r\n\r\n",
            self.addr
        );
        stream
            .write_all(req.as_bytes())
            .map_err(|e| format!("write error: {e}"))?;
        let mut resp = String::new();
        let _ = stream.read_to_string(&mut resp);
        Ok(())
    }
}

impl LlmBackend for HostBackend {
    fn chat_stream(
        &self,
        req: &ChatRequest,
        on_event: &mut dyn FnMut(StreamEvent),
    ) -> Result<(), String> {
        let body = serde_json::to_string(req).map_err(|e| e.to_string())?;
        let mut stream =
            TcpStream::connect(&self.addr).map_err(|e| format!("connect error: {e}"))?;
        let auth = self
            .bearer_token
            .as_deref()
            .map(|t| format!("Authorization: Bearer {t}\r\n"))
            .unwrap_or_default();
        let http = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\n{auth}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            self.addr,
            body.len()
        );
        stream
            .write_all(http.as_bytes())
            .map_err(|e| format!("write error: {e}"))?;
        stream.flush().map_err(|e| format!("flush error: {e}"))?;

        let mut reader = BufReader::new(stream);
        let mut status_line = String::new();
        reader
            .read_line(&mut status_line)
            .map_err(|e| format!("read status error: {e}"))?;
        if !status_line.contains("200") {
            let mut hdr = String::new();
            loop {
                hdr.clear();
                let n = reader.read_line(&mut hdr).unwrap_or(0);
                if n == 0 || hdr.trim().is_empty() {
                    break;
                }
            }
            let mut err_body = String::new();
            let _ = reader.read_to_string(&mut err_body);
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&err_body) {
                if let Some(msg) = v
                    .get("error")
                    .and_then(|e| e.get("message"))
                    .and_then(|m| m.as_str())
                {
                    return Err(msg.to_string());
                }
            }
            return Err(format!("HTTP error: {}", status_line.trim()));
        }
        loop {
            let mut hdr = String::new();
            let n = reader
                .read_line(&mut hdr)
                .map_err(|e| format!("read header error: {e}"))?;
            if n == 0 || hdr.trim().is_empty() {
                break;
            }
        }
        let mut line = String::new();
        let mut saw_done = false;
        while reader.read_line(&mut line).map_err(|e| e.to_string())? > 0 {
            if let Some(ev) = parse_sse_data_line(&line) {
                if matches!(ev, StreamEvent::Done { .. }) {
                    if saw_done {
                        line.clear();
                        continue;
                    }
                    saw_done = true;
                }
                on_event(ev);
            }
            line.clear();
        }
        Ok(())
    }
}

pub type OpenAiCompatBackend = HostBackend;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_sse_tokens_and_done() {
        let tok = parse_sse_data_line(r#"data: {"choices":[{"delta":{"content":"hi"}}]}"#);
        assert!(matches!(tok, Some(StreamEvent::Token(s)) if s == "hi"));

        let started = parse_sse_data_line(
            r#"data: {"wininfer":{"event":"started","id":"r1","prompt_tokens":10,"reused_tokens":6,"prefill_tokens":4}}"#,
        );
        assert!(matches!(
            started,
            Some(StreamEvent::Started {
                reused_tokens: 6,
                prefill_tokens: 4,
                ..
            })
        ));

        let done = parse_sse_data_line("data: [DONE]");
        assert!(matches!(done, Some(StreamEvent::Done { .. })));
    }

    #[test]
    fn qwen_chat_template_formatting() {
        let msgs = vec![ChatMessage::system("sys"), ChatMessage::user("hi")];
        let p = format_qwen_chat_prompt(&msgs);
        assert!(p.starts_with("<|im_start|>system\nsys<|im_end|>\n"));
        assert!(p.ends_with("<|im_start|>assistant\n"));
    }
}
