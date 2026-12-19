//! Local HTTP/SSE daemon supervising `wininfer_cli serve` over stdin/stdout NDJSON.

use llm::{format_qwen_chat_prompt, ChatRequest};
use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

struct EngineChild {
    _child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    model_name: String,
    mock: bool,
}

impl EngineChild {
    fn spawn(cli_path: &str, mock: bool, model_args: &[String]) -> Result<Self, String> {
        let mut cmd = Command::new(cli_path);
        cmd.arg("serve");
        if mock {
            cmd.arg("--mock");
        } else {
            for a in model_args {
                cmd.arg(a);
            }
        }
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to spawn {cli_path}: {e}"))?;
        let stdin = child.stdin.take().ok_or("missing child stdin")?;
        let stdout = child.stdout.take().ok_or("missing child stdout")?;
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        reader
            .read_line(&mut line)
            .map_err(|e| format!("failed reading ready event: {e}"))?;
        let val: Value = serde_json::from_str(line.trim())
            .map_err(|e| format!("bad ready JSON `{}`: {e}", line.trim()))?;
        let model_name = val
            .get("model")
            .and_then(|v| v.as_str())
            .unwrap_or("qwen4-35b-a3b")
            .to_string();
        let is_mock = val.get("mock").and_then(|v| v.as_bool()).unwrap_or(mock);
        Ok(Self {
            _child: child,
            stdin,
            stdout: reader,
            model_name,
            mock: is_mock,
        })
    }

    fn send_json(&mut self, v: &Value) -> Result<(), String> {
        let mut line = serde_json::to_string(v).map_err(|e| e.to_string())?;
        line.push('\n');
        self.stdin
            .write_all(line.as_bytes())
            .and_then(|_| self.stdin.flush())
            .map_err(|e| format!("child write error: {e}"))
    }

    fn read_json(&mut self) -> Result<Value, String> {
        let mut line = String::new();
        let n = self
            .stdout
            .read_line(&mut line)
            .map_err(|e| format!("child read error: {e}"))?;
        if n == 0 {
            return Err("child EOF".to_string());
        }
        serde_json::from_str(line.trim()).map_err(|e| format!("bad child JSON: {e}"))
    }
}

pub struct HostState {
    engine: Mutex<EngineChild>,
    token: String,
    req_seq: AtomicU64,
}

fn generate_token() -> String {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(42);
    format!("wininfer-{t:x}-{}", std::process::id())
}

fn parse_http_request(
    stream: &mut TcpStream,
) -> Result<(String, String, Option<String>, Vec<u8>), String> {
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).map_err(|e| e.to_string())? == 0 {
        return Err("empty request".into());
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Err("malformed request line".into());
    }
    let method = parts[0].to_string();
    let path = parts[1].to_string();
    let mut content_length = 0usize;
    let mut auth = None;
    loop {
        let mut hdr = String::new();
        let n = reader.read_line(&mut hdr).map_err(|e| e.to_string())?;
        if n == 0 || hdr.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = hdr.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let val = v.trim();
            if kl == "content-length" {
                content_length = val.parse::<usize>().unwrap_or(0);
            } else if kl == "authorization" {
                auth = Some(val.to_string());
            }
        }
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body).map_err(|e| e.to_string())?;
    }
    Ok((method, path, auth, body))
}

fn write_json_response(stream: &mut TcpStream, status: &str, body: &Value) {
    let text = serde_json::to_string(body).unwrap_or_else(|_| "{}".into());
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}",
        text.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn write_sse(stream: &mut TcpStream, payload: &str) -> bool {
    let chunk = format!("data: {payload}\n\n");
    stream.write_all(chunk.as_bytes()).is_ok() && stream.flush().is_ok()
}

fn handle_client(mut stream: TcpStream, state: Arc<HostState>) {
    let Ok((method, path, auth, body)) = parse_http_request(&mut stream) else {
        return;
    };

    if method == "GET" && path == "/health" {
        let (model, mock) = {
            let g = state.engine.lock().unwrap();
            (g.model_name.clone(), g.mock)
        };
        write_json_response(
            &mut stream,
            "200 OK",
            &json!({"ok": true, "model": model, "mock": mock}),
        );
        return;
    }

    let expected_auth = format!("Bearer {}", state.token);
    if auth.as_deref() != Some(expected_auth.as_str()) {
        write_json_response(
            &mut stream,
            "401 Unauthorized",
            &json!({"error": {"message": "missing or invalid bearer token"}}),
        );
        return;
    }

    if method == "GET" && path == "/v1/models" {
        let model = state.engine.lock().unwrap().model_name.clone();
        write_json_response(
            &mut stream,
            "200 OK",
            &json!({
                "object": "list",
                "data": [{"id": model, "object": "model", "owned_by": "wininfer"}]
            }),
        );
        return;
    }

    if method == "POST" && path.starts_with("/v1/cancel/") {
        let id = path.trim_start_matches("/v1/cancel/");
        let res = {
            let mut g = state.engine.lock().unwrap();
            g.send_json(&json!({"op": "cancel", "id": id}))
        };
        match res {
            Ok(()) => write_json_response(&mut stream, "200 OK", &json!({"ok": true, "id": id})),
            Err(e) => write_json_response(
                &mut stream,
                "500 Internal Server Error",
                &json!({"error": {"message": e}}),
            ),
        }
        return;
    }

    if method == "POST" && path == "/v1/warm" {
        let Ok(val) = serde_json::from_slice::<Value>(&body) else {
            write_json_response(
                &mut stream,
                "400 Bad Request",
                &json!({"error": {"message": "invalid warm JSON"}}),
            );
            return;
        };
        let session = val
            .get("session")
            .and_then(|v| v.as_str())
            .unwrap_or("default")
            .to_string();
        let prompt = val
            .get("prompt")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let req_id = format!("warm-{}", state.req_seq.fetch_add(1, Ordering::Relaxed) + 1);

        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        if stream.write_all(hdr.as_bytes()).is_err() {
            return;
        }
        let _ = stream.flush();

        let mut engine = state.engine.lock().unwrap();
        if engine
            .send_json(&json!({"op": "warm", "id": req_id, "session": session, "prompt": prompt}))
            .is_err()
        {
            let _ = write_sse(
                &mut stream,
                r#"{"error":{"message":"engine write failed"}}"#,
            );
            return;
        }
        loop {
            let Ok(ev) = engine.read_json() else {
                let _ = write_sse(&mut stream, r#"{"error":{"message":"engine read failed"}}"#);
                break;
            };
            let kind = ev.get("event").and_then(|v| v.as_str()).unwrap_or("");
            let _ = write_sse(&mut stream, &json!({"wininfer": ev}).to_string());
            if kind == "warm_done" || kind == "error" {
                let _ = write_sse(&mut stream, "[DONE]");
                break;
            }
        }
        return;
    }

    if method == "POST" && path == "/v1/chat/completions" {
        let Ok(req) = serde_json::from_slice::<ChatRequest>(&body) else {
            write_json_response(
                &mut stream,
                "400 Bad Request",
                &json!({"error": {"message": "invalid ChatRequest JSON"}}),
            );
            return;
        };
        let req_id = format!("req-{}", state.req_seq.fetch_add(1, Ordering::Relaxed) + 1);
        let prompt = format_qwen_chat_prompt(&req.messages);

        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        if stream.write_all(hdr.as_bytes()).is_err() {
            return;
        }
        let _ = stream.flush();

        let mut engine = state.engine.lock().unwrap();
        let gen_cmd = json!({
            "op": "generate",
            "id": req_id,
            "session": req.session,
            "prompt": prompt,
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
        });
        if engine.send_json(&gen_cmd).is_err() {
            let _ = write_sse(
                &mut stream,
                r#"{"error":{"message":"engine write failed"}}"#,
            );
            return;
        }

        loop {
            let Ok(ev) = engine.read_json() else {
                let _ = write_sse(&mut stream, r#"{"error":{"message":"engine read failed"}}"#);
                break;
            };
            let kind = ev.get("event").and_then(|v| v.as_str()).unwrap_or("");
            match kind {
                "started" | "prefill_progress" => {
                    let payload = json!({"wininfer": ev}).to_string();
                    if !write_sse(&mut stream, &payload) {
                        break;
                    }
                }
                "token" => {
                    let text = ev.get("text").and_then(|v| v.as_str()).unwrap_or("");
                    let chunk = json!({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {"content": text}}]
                    });
                    if !write_sse(&mut stream, &chunk.to_string()) {
                        break;
                    }
                }
                "done" => {
                    let payload = json!({"wininfer": ev}).to_string();
                    let _ = write_sse(&mut stream, &payload);
                    let _ = write_sse(&mut stream, "[DONE]");
                    break;
                }
                "error" => {
                    let msg = ev
                        .get("message")
                        .and_then(|v| v.as_str())
                        .unwrap_or("error");
                    let _ = write_sse(&mut stream, &json!({"error": {"message": msg}}).to_string());
                    break;
                }
                _ => {}
            }
        }
        return;
    }

    write_json_response(
        &mut stream,
        "404 Not Found",
        &json!({"error": {"message": "route not found"}}),
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut bind_addr = "127.0.0.1:8787".to_string();
    let mut cli_path = std::env::var("WININFER_CLI")
        .unwrap_or_else(|_| r"D:\WinInfer\build\release\wininfer_cli.exe".to_string());
    let mut token_file: Option<PathBuf> = None;
    let mut mock = false;
    let mut model_args = Vec::new();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--bind" if i + 1 < args.len() => {
                bind_addr = args[i + 1].clone();
                i += 2;
            }
            "--cli" if i + 1 < args.len() => {
                cli_path = args[i + 1].clone();
                i += 2;
            }
            "--token-file" if i + 1 < args.len() => {
                token_file = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--mock" => {
                mock = true;
                i += 1;
            }
            "--" => {
                model_args.extend_from_slice(&args[i + 1..]);
                break;
            }
            _ => {
                model_args.push(args[i].clone());
                i += 1;
            }
        }
    }

    let engine = match EngineChild::spawn(&cli_path, mock, &model_args) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("[wininfer-host] {e}");
            std::process::exit(1);
        }
    };

    let token = std::env::var("WININFER_HOST_TOKEN").unwrap_or_else(|_| generate_token());
    if let Some(ref tf) = token_file {
        if let Some(p) = tf.parent() {
            let _ = fs::create_dir_all(p);
        }
        let _ = fs::write(tf, &token);
    }

    let listener = match TcpListener::bind(&bind_addr) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("[wininfer-host] bind failed on {bind_addr}: {e}");
            std::process::exit(1);
        }
    };
    let actual_addr = listener
        .local_addr()
        .map(|a| a.to_string())
        .unwrap_or(bind_addr);
    eprintln!(
        "[wininfer-host] listening on http://{actual_addr} (mock={}, model={})",
        engine.mock, engine.model_name
    );

    let state = Arc::new(HostState {
        engine: Mutex::new(engine),
        token,
        req_seq: AtomicU64::new(0),
    });

    for incoming in listener.incoming().flatten() {
        let st = Arc::clone(&state);
        thread::spawn(move || handle_client(incoming, st));
    }
}
