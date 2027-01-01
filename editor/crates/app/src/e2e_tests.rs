//! Agent end-to-end tests that drive `AppState` without a window.
//!
//! `agent_tools_*` run in every `cargo test`: they feed tool calls straight to the executor.
//! `real_model_agent_tasks` needs a loaded model:
//! set `WININFER_E2E_ADDR` and `WININFER_E2E_TOKEN` to a running `wininfer-host`, then run
//! `cargo test -p app real_model -- --ignored --nocapture`.

use super::*;
use agent::AgentToolCall as Call;
use std::time::{Duration, Instant};

fn workspace(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wininfer_e2e_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    for args in [
        &["init", "-q"][..],
        &["config", "user.email", "e2e@example.invalid"],
        &["config", "user.name", "e2e"],
        &["config", "core.autocrlf", "false"],
    ] {
        git(&dir, args);
    }
    dir
}

fn git(dir: &Path, args: &[&str]) -> String {
    let out = Command::new("git").args(args).current_dir(dir).output().expect("git");
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn app_for(dir: &Path, addr: &str, token: &str) -> AppState {
    std::env::set_var("WININFER_NO_HOST_AUTOSTART", "1");
    // Keep tests away from the developer's settings, chats and logs.
    let home = std::env::temp_dir().join(format!("wininfer_e2e_home_{}", std::process::id()));
    std::env::set_var("WININFER_IDE_HOME", home);
    let mut app = AppState::new(dir.to_path_buf(), addr.to_string(), token.to_string());
    app.root = dir.to_path_buf();
    app.has_folder = true;
    app.refresh_workspace();
    app.agent_mode = AgentMode::Act;
    app.full_access = true;
    app.think_mode = false;
    app.context_budget = 8000;
    app.max_reply_tokens = 2048;
    app.hub.cfg_max_seq = 8192;
    app.hub.cfg_temperature = 0.0;
    app.hub.host_token = token.to_string();
    app.enabled_skills.clear();
    app
}

/// Pump the same polling the window does each frame until the agent is idle.
fn drive(app: &mut AppState, limit: Duration) -> bool {
    let start = Instant::now();
    while app.active_stream_rx.is_some() || app.active_cmd_rx.is_some() {
        app.poll_command();
        app.poll_chat();
        if start.elapsed() > limit {
            app.stop_command();
            return false;
        }
        thread::sleep(Duration::from_millis(15));
    }
    true
}

/// Run one tool call and return everything the agent was told back.
fn tool(app: &mut AppState, call: Call) -> String {
    app.chat_history.clear();
    app.handled_agent_mutations.clear();
    app.agent_tool_calls = 0;
    app.execute_agent_tool(call);
    assert!(drive(app, Duration::from_secs(60)), "tool timed out");
    app.chat_history.iter().map(|c| c.content.as_str()).collect::<Vec<_>>().join("\n")
}

/// A host address nothing listens on: tool results are recorded without calling a model.
fn offline_app(dir: &Path) -> AppState {
    let mut app = app_for(dir, "127.0.0.1:9", "none");
    app.hub.status.reachable = false;
    app
}

#[test]
fn agent_tools_create_read_search_rename_delete() {
    let dir = workspace("files");
    let mut app = offline_app(&dir);

    let out = tool(&mut app, Call::CreateFile { path: "src/hello.py".into(), content: "print('needle-77')\n".into() });
    assert!(out.contains("Created file"), "{out}");
    assert_eq!(fs::read_to_string(dir.join("src/hello.py")).unwrap(), "print('needle-77')\n");

    let out = tool(&mut app, Call::ReadFile { path: "src/hello.py".into(), start_line: 1 });
    assert!(out.contains("needle-77"), "{out}");

    let edit = |search: &str, replace: &str| Call::EditFile {
        path: "src/hello.py".into(),
        hunks: vec![(vec![search.into()], vec![replace.into()])],
    };
    let out = tool(&mut app, edit("print('needle-77')", "print('needle-78')"));
    assert!(out.contains("Applied edit"), "{out}");
    assert_eq!(fs::read_to_string(dir.join("src/hello.py")).unwrap(), "print('needle-78')\n");
    let out = tool(&mut app, edit("print('not there')", "x"));
    assert!(out.contains("Tool failed") && out.contains("Nothing was changed"), "{out}");
    tool(&mut app, edit("print('needle-78')", "print('needle-77')"));

    let out = tool(&mut app, Call::SearchWorkspace { query: "needle-77".into(), regex: false });
    assert!(out.contains("src/hello.py:1"), "{out}");

    tool(&mut app, Call::CreateDir { path: "docs".into() });
    assert!(dir.join("docs").is_dir());

    tool(&mut app, Call::RenameFile { from: "src/hello.py".into(), to: "docs/hi.py".into() });
    assert!(dir.join("docs/hi.py").is_file() && !dir.join("src/hello.py").exists());

    app.agent_workspace_changed = false;
    tool(&mut app, Call::DeleteFile { path: "docs/hi.py".into() });
    assert!(!dir.join("docs/hi.py").exists());
    // Otherwise the IDE tells the model it did nothing and makes it try again.
    assert!(app.agent_workspace_changed, "delete not counted as a workspace change");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn agent_tools_run_commands_and_use_git() {
    let dir = workspace("git");
    let mut app = offline_app(&dir);

    let out = tool(&mut app, Call::RunCommand { command: "Write-Output ('sum=' + (20 + 22))".into() });
    assert!(out.contains("exit code 0") && out.contains("sum=42"), "{out}");

    let out = tool(&mut app, Call::RunCommand { command: "exit 3".into() });
    assert!(out.contains("exit code 3"), "{out}");

    tool(&mut app, Call::CreateFile { path: "a.txt".into(), content: "one\n".into() });
    let out = tool(&mut app, Call::GitStatus);
    assert!(out.contains("a.txt"), "{out}");
    tool(&mut app, Call::GitStage { path: "a.txt".into() });
    tool(&mut app, Call::GitCommit { message: "add a".into() });
    assert!(git(&dir, &["log", "--oneline"]).contains("add a"));

    fs::write(dir.join("a.txt"), "two\n").unwrap();
    let out = tool(&mut app, Call::GitDiff { path: Some("a.txt".into()) });
    assert!(out.contains("+two"), "{out}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn stopping_a_command_also_stops_what_it_started() {
    let dir = workspace("stop");
    let mut app = offline_app(&dir);
    // PowerShell starts python, which inherits the output pipes.
    app.start_command("python -c \"import time; time.sleep(25)\"".to_string());
    thread::sleep(Duration::from_millis(2500));
    let stopped = Instant::now();
    app.stop_command();
    assert!(drive(&mut app, Duration::from_secs(40)), "command never finished");
    assert!(stopped.elapsed() < Duration::from_secs(10), "stop took {:?}", stopped.elapsed());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn agent_tools_stay_inside_workspace_and_respect_modes() {
    let dir = workspace("guard");
    let mut app = offline_app(&dir);
    let outside = dir.parent().unwrap().join(format!("wininfer_outside_{}.txt", std::process::id()));
    fs::write(&outside, "private").unwrap();
    let name = outside.file_name().unwrap().to_string_lossy().into_owned();

    for path in [format!("../{name}"), outside.to_string_lossy().into_owned()] {
        let out = tool(&mut app, Call::ReadFile { path: path.clone(), start_line: 1 });
        assert!(out.contains("Tool failed") && !out.contains("private"), "{path}: {out}");
        tool(&mut app, Call::DeleteFile { path });
        assert!(outside.exists());
    }

    app.agent_mode = AgentMode::Plan;
    let out = tool(&mut app, Call::CreateFile { path: "no.txt".into(), content: "x".into() });
    assert!(out.contains("Tool denied") && !dir.join("no.txt").exists(), "{out}");

    // Without full access, commands wait for the user instead of running.
    app.agent_mode = AgentMode::Act;
    app.full_access = false;
    app.auto_run_tests = false;
    tool(&mut app, Call::RunCommand { command: "Set-Content ran.txt x".into() });
    assert!(app.permission.is_some() && !dir.join("ran.txt").exists());
    let _ = fs::remove_file(&outside);
    let _ = fs::remove_dir_all(&dir);
}

/// Feeds a finished (or failed) model reply to the app as if it had streamed from the host.
fn stream_reply(app: &mut AppState, events: Vec<BgChatMsg>) {
    let (tx, rx) = mpsc::channel();
    for ev in events {
        tx.send(ev).unwrap();
    }
    app.active_stream_rx = Some(rx);
    app.stream_edits_collected = false;
    app.poll_chat();
}

fn done(reason: &str) -> BgChatMsg {
    BgChatMsg::Event(StreamEvent::Done { finish_reason: reason.to_string(), stats: UsageStats::default() })
}

#[test]
fn context_window_follows_the_loaded_engine() {
    let dir = workspace("window");
    let mut app = offline_app(&dir);
    // The setting says 32K but the engine was started with 8K: the engine wins.
    app.hub.cfg_max_seq = 32_768;
    app.context_budget = 32_000;
    app.max_reply_tokens = 0;
    app.hub.status.reachable = true;
    app.hub.status.state = "ready".to_string();
    app.hub.status.max_seq = 8_192;
    let (window, budget) = app.prompt_limits();
    assert_eq!(window, 8_192);
    assert!(budget <= 6_144, "prompt budget {budget} leaves no room for the reply");
    // Without a loaded engine the configured size applies.
    app.hub.status.state = "stopped".to_string();
    assert_eq!(app.prompt_limits().0, 32_768);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_prompt_that_overflows_is_sent_again_smaller() {
    let dir = workspace("overflow");
    let mut app = offline_app(&dir);
    app.agent_task = "make a game".to_string();
    app.chat_history.push(ChatEntry::new("user", "make a game"));
    app.chat_history.push(ChatEntry::new("assistant", ""));
    app.last_prompt_estimate = 30_000;
    app.last_send_continuing = false;
    stream_reply(
        &mut app,
        vec![BgChatMsg::Error("InvalidArgument: Prompt length 33681 tokens exceeds max_seq_len 32768".into())],
    );
    assert!(app.overflow_retry_used);
    assert!(app.token_scale > 1.1, "estimate not corrected: {}", app.token_scale);
    // The failed exchange was replaced by the retry (which, offline, reports that no model is loaded).
    let users: Vec<&str> = app.chat_history.iter().filter(|c| c.role == "user").map(|c| c.content.as_str()).collect();
    assert_eq!(users, ["make a game"]);
    assert!(!app.chat_history.iter().any(|c| c.content.contains("exceeds")));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_reply_lost_in_reasoning_is_asked_again_without_it() {
    let dir = workspace("think");
    let mut app = offline_app(&dir);
    app.agent_task = "create snake.py".to_string();
    app.think_mode = true;
    app.chat_history.push(ChatEntry::new("user", "create snake.py"));
    app.chat_history.push(ChatEntry::new("assistant", ""));
    stream_reply(
        &mut app,
        vec![BgChatMsg::Event(StreamEvent::Token("<think>Let me plan the game loop first...".into())), done("length")],
    );
    assert!(app.agent_no_think, "thinking stays on after it used up the reply");
    let last_user = app.chat_history.iter().rev().find(|c| c.role == "user").unwrap();
    assert!(last_user.content.starts_with("Your previous reply ran out of room while reasoning"), "{}", last_user.content);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn continue_finishes_a_cut_off_file_block() {
    let dir = workspace("continue");
    let mut app = offline_app(&dir);
    app.agent_task = "make big.html".to_string();
    app.chat_history.push(ChatEntry::new("user", "make big.html"));
    let mut cut = ChatEntry::new("assistant", "<write_file path=\"big.html\">\n<html><body>");
    cut.finish_reason = Some("length".into());
    app.chat_history.push(cut);
    app.continue_reply();
    assert_eq!(app.incomplete_agent_write_entry, Some(1));
    assert!(app.incomplete_agent_write.as_deref().is_some_and(|w| w.starts_with("<write_file")));
    let last_user = app.chat_history.iter().rev().find(|c| c.role == "user").unwrap();
    assert!(last_user.content.starts_with("Your previous reply was cut off"), "{}", last_user.content);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn files_the_agent_writes_open_with_workspace_relative_names() {
    let dir = workspace("tabs");
    let mut app = offline_app(&dir);
    tool(&mut app, Call::CreateFile { path: "src/app.js".into(), content: "let x = 1;\n".into() });
    let tab = app.active_tab.map(|i| &app.tabs[i]).expect("written file is open");
    assert_eq!(tab.rel_path, "src/app.js");
    assert!(!tab.path.to_string_lossy().starts_with(r"\\?\"), "{}", tab.path.display());
    // Writing it again updates the same tab instead of opening a second one.
    tool(&mut app, Call::CreateFile { path: "src/app.js".into(), content: "let x = 2;\n".into() });
    assert_eq!(app.tabs.iter().filter(|t| t.rel_path == "src/app.js").count(), 1);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_written_file_that_does_not_parse_is_sent_back_to_the_agent() {
    if !Command::new("python").arg("--version").output().is_ok_and(|o| o.status.success()) {
        return;
    }
    let dir = workspace("syntax");
    let mut app = offline_app(&dir);
    let write = |content: &str| Call::CreateFile { path: "game.py".into(), content: content.into() };

    let out = tool(&mut app, write("def f(:\n    pass\n"));
    assert!(out.contains("Created file") && out.contains("Syntax check failed") && out.contains("line 1"), "{out}");
    let result = out.split_once('\n').unwrap().1;
    assert!(!chat_view::result_ok(result), "the card must not show success: {result}");

    let out = tool(&mut app, write("def f():\n    pass\n"));
    assert!(out.contains("Created file") && !out.contains("Syntax check"), "{out}");

    // Repairs are limited, so a model that keeps breaking the file cannot loop.
    app.agent_syntax_fixes = MAX_SYNTAX_FIXES;
    let out = tool(&mut app, write("def g(:\n    pass\n"));
    assert!(out.contains("Do not try again"), "{out}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_reviewed_rewrite_of_an_existing_file_can_be_accepted() {
    let dir = workspace("review");
    fs::write(dir.join("a.txt"), "old one\nold two\n").unwrap();
    let mut app = offline_app(&dir);
    app.full_access = false;
    tool(&mut app, Call::CreateFile { path: "a.txt".into(), content: "new\n".into() });
    assert_eq!(fs::read_to_string(dir.join("a.txt")).unwrap(), "old one\nold two\n", "written before review");
    app.accept_all_hunks();
    assert!(app.pending_hunks.is_empty(), "{}", app.output_log);
    assert_eq!(fs::read_to_string(dir.join("a.txt")).unwrap(), "new\n");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_file_the_agent_overwrites_is_backed_up() {
    let dir = workspace("backup");
    fs::write(dir.join("game.txt"), "my old game\n").unwrap();
    let mut app = offline_app(&dir);
    let out = tool(&mut app, Call::CreateFile { path: "game.txt".into(), content: "something else\n".into() });
    let saved = out
        .lines()
        .find_map(|l| l.strip_prefix("The previous version is saved in "))
        .unwrap_or_else(|| panic!("no backup reported: {out}"));
    assert_eq!(fs::read_to_string(saved).unwrap(), "my old game\n");
    assert_eq!(fs::read_to_string(dir.join("game.txt")).unwrap(), "something else\n");
    // A new file has nothing to back up.
    let out = tool(&mut app, Call::CreateFile { path: "new.txt".into(), content: "x\n".into() });
    assert!(!out.contains("previous version"), "{out}");
    let _ = fs::remove_dir_all(&dir);
}

fn run_python(dir: &Path, args: &[&str]) -> String {
    match Command::new("python").args(args).current_dir(dir).output() {
        Ok(o) => format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr)),
        Err(e) => e.to_string(),
    }
}

#[test]
#[ignore = "needs a running wininfer-host with a loaded model"]
fn real_model_agent_tasks() {
    let addr = std::env::var("WININFER_E2E_ADDR").expect("WININFER_E2E_ADDR");
    let token = std::env::var("WININFER_E2E_TOKEN").expect("WININFER_E2E_TOKEN");
    let only = std::env::var("WININFER_E2E_ONLY").unwrap_or_default();
    let dir = workspace("model");
    fs::write(dir.join("facts.txt"), "Release notes.\nThe project codename is BLUE-HERON-42.\n").unwrap();
    fs::write(dir.join("stats.py"), "def average(xs):\n    return sum(xs) / (len(xs) + 1)\n").unwrap();
    fs::write(dir.join("notes.txt"), "remember the milk\n").unwrap();
    fs::write(dir.join("junk.tmp"), "junk\n").unwrap();
    fs::write(
        dir.join("report.py"),
        "PRICES = {\"apple\": 3, \"banana\": 2}\n\ndef total(cart):\n    return sum(PRICES[item] for item in cart)\n\nprint(\"total=\" + total([\"apple\", \"banana\", \"banana\"]))\n",
    )
    .unwrap();
    fs::write(
        dir.join("inventory.py"),
        "STOCK = {\"nut\": 4, \"bolt\": 9}\n\ndef count(name):\n    return STOCK.get(name, 0)\n\ndef names():\n    return sorted(STOCK)\n",
    )
    .unwrap();
    fs::create_dir_all(dir.join("src/billing")).unwrap();
    fs::write(dir.join("src/billing/tax.py"), "SALES_TAX_RATE = 0.0825\n\ndef with_tax(amount):\n    return round(amount * (1 + SALES_TAX_RATE), 2)\n").unwrap();
    // About 30 KB: far more than fits the context window in one read.
    let big: String = (1..=1500)
        .map(|i| if i == 1200 { "RETRY_LIMIT = 7319\n".to_string() } else { format!("OPTION_{i:04} = {i}\n") })
        .collect();
    fs::write(dir.join("settings_big.py"), big).unwrap();
    // The mistake a real reply made: the same `const` declared twice in one function.
    fs::write(
        dir.join("scene.html"),
        "<!DOCTYPE html>\n<html><body>\n<canvas id=\"c\" width=\"64\" height=\"64\"></canvas>\n<script>\nconst c = document.getElementById('c');\nfunction sky() {\n  const g = c.getContext('2d');\n  const g = g.createLinearGradient(0, 0, 0, 64);\n  g.addColorStop(0, '#102');\n  return g;\n}\nsky();\n</script>\n</body></html>\n",
    )
    .unwrap();
    git(&dir, &["add", "-A"]);
    git(&dir, &["commit", "-qm", "seed"]);

    type Check = fn(&Path, &str) -> Result<(), String>;
    fn expect(ok: bool, what: &str) -> Result<(), String> {
        if ok { Ok(()) } else { Err(what.to_string()) }
    }
    let tasks: [(&str, &str, Check); 16] = [
        ("read", "Read facts.txt and tell me the project codename.", |_, t| {
            expect(t.contains("BLUE-HERON-42"), "codename not in reply")
        }),
        ("create_run", "Create calc.py with functions add and multiply that prints add(2, 3) and multiply(4, 5) when run, then run it with python and tell me the output.", |d, t| {
            let out = run_python(d, &["calc.py"]);
            expect(out.split_whitespace().any(|w| w == "5") && out.contains("20"), &format!("calc.py output: {out}"))?;
            expect(t.contains("exit code 0"), "agent did not run the file")
        }),
        ("fix_bug", "The average function in stats.py is wrong. Read it and fix the bug.", |d, _| {
            let out = run_python(d, &["-c", "import stats; print(stats.average([2, 4, 6]))"]);
            expect(out.trim() == "4.0", &format!("average([2,4,6]) gave {out}"))
        }),
        ("web_page", "Create a folder named site containing index.html and style.css for a simple page with a blue heading that says Hello WinInfer.", |d, _| {
            let html = fs::read_to_string(d.join("site/index.html")).unwrap_or_default();
            expect(html.contains("Hello WinInfer") && html.contains("style.css"), "index.html missing or incomplete")?;
            expect(d.join("site/style.css").is_file(), "style.css missing")
        }),
        ("rename", "Rename notes.txt to archive/notes.md.", |d, _| {
            expect(d.join("archive/notes.md").is_file() && !d.join("notes.txt").exists(), "not renamed")
        }),
        ("delete", "Delete the file junk.tmp.", |d, _| expect(!d.join("junk.tmp").exists(), "junk.tmp still exists")),
        ("search", "Search the workspace for the word milk and tell me which file contains it.", |_, t| {
            expect(t.contains("notes."), "file not reported")
        }),
        ("unit_tests", "Create fib.py with a function fib(n) returning the n-th Fibonacci number (fib(0)=0, fib(1)=1), and test_fib.py with unittest tests for it. Run the tests.", |d, t| {
            let out = run_python(d, &["-c", "import fib; print(fib.fib(10), fib.fib(0))"]);
            expect(out.trim() == "55 0", &format!("fib gave {out}"))?;
            expect(run_python(d, &["-m", "unittest", "test_fib"]).contains("OK"), "unit tests fail")?;
            expect(t.contains("exit code 0"), "agent did not run the tests")
        }),
        ("game", "Create a playable snake game as a single file snake.html.", |d, _| {
            let html = fs::read_to_string(d.join("snake.html")).unwrap_or_default();
            expect(html.contains("<script") && html.trim_end().ends_with("</html>"), "snake.html missing or cut off")?;
            expect(html.contains("keydown") && !html.contains("</write_file") && !html.contains("</parameter>"), "no key handling or stray tags")
        }),
        ("git", "Commit all current changes with git using the commit message e2e-commit.", |d, _| {
            expect(git(d, &["log", "--oneline"]).contains("e2e-commit"), "no e2e-commit in git log")
        }),
        ("fix_and_run", "Run report.py with python. It crashes. Fix the bug, then run it again to confirm it prints the total.", |d, t| {
            let out = run_python(d, &["report.py"]);
            expect(out.trim() == "total=7", &format!("report.py output: {out}"))?;
            expect(t.contains("total=7"), "agent did not run the fixed script")
        }),
        ("edit_existing", "Add a function total_stock() to inventory.py that returns the sum of all stock counts. Keep the existing functions.", |d, _| {
            let out = run_python(d, &["-c", "import inventory as i; print(i.total_stock(), i.count('nut'), i.names())"]);
            expect(out.trim() == "13 4 ['bolt', 'nut']", &format!("inventory gave {out}"))
        }),
        ("explore", "What sales tax rate does this project use, and which file defines it?", |_, t| {
            expect(t.contains("0.0825") || t.contains("8.25"), "rate not reported")?;
            expect(t.contains("tax.py"), "file not reported")
        }),
        // Follow-up in the same chat: the agent must know what "it" refers to.
        ("followup", "Change it to 9 percent.", |d, _| {
            let out = run_python(d, &["-c", "import sys; sys.path.insert(0, 'src/billing'); import tax; print(tax.SALES_TAX_RATE, tax.with_tax(100))"]);
            expect(out.trim() == "0.09 109.0", &format!("tax.py gave {out}"))
        }),
        // The requested change is tiny; the IDE's parse check must make the model fix the rest.
        ("syntax_repair", "In scene.html change the canvas width from 64 to 128.", |d, t| {
            let html = fs::read_to_string(d.join("scene.html")).unwrap_or_default();
            expect(t.contains("Syntax check failed"), "the IDE did not report the error")?;
            expect(html.contains("width=\"128\""), "width not changed")?;
            expect(crate::checks::syntax_error(&d.join("scene.html")).is_none(), &format!("still broken:\n{html}"))
        }),
        ("large_file", "What value does RETRY_LIMIT have in settings_big.py?", |_, t| {
            expect(t.contains("7319"), "value not reported")
        }),
    ];

    let mut app = app_for(&dir, &addr, &token);
    let mut failures = Vec::new();
    for (name, prompt, check) in tasks {
        if !only.is_empty() && !only.split(',').any(|n| n == name) {
            continue;
        }
        if name != "followup" {
            app.chat_history.clear();
        }
        app.pending_hunks.clear();
        app.hub.status.reachable = true;
        app.hub.status.state = "ready".to_string();
        app.chat_input = prompt.to_string();
        // As in the window: the system prompt is pre-read while the first message is typed.
        app.tick_warm();
        let started = Instant::now();
        let first_new = app.chat_history.len();
        app.send_chat();
        let finished = drive(&mut app, Duration::from_secs(420));
        let turns = &app.chat_history[first_new..];
        let transcript: String = turns.iter().map(|c| format!("--- {}\n{}\n", c.role, c.content)).collect();
        let replies: String = turns.iter().skip(1).map(|c| c.content.as_str()).collect();
        let result = expect(finished, "timed out").and_then(|()| check(&dir, &replies));
        let stats: Vec<_> = turns.iter().filter_map(|c| c.stats.as_ref()).collect();
        let tokens: u64 = stats.iter().map(|s| s.completion_tokens).sum();
        println!(
            "\n=== {name}: {} in {:.0}s, {} tool call(s), {tokens} tokens, {} model turn(s), prompt read {} cached {}\n{transcript}",
            match &result { Ok(()) => "PASS".to_string(), Err(e) => format!("FAIL ({e})") },
            started.elapsed().as_secs_f64(),
            app.agent_tool_calls,
            stats.len(),
            stats.iter().map(|s| s.prefill_tokens).sum::<u64>(),
            stats.iter().map(|s| s.reused_tokens).sum::<u64>(),
        );
        if !finished {
            app.active_stream_rx = None;
        }
        if let Err(e) = result {
            failures.push(format!("{name}: {e}"));
        }
    }
    println!("workspace kept at {}", dir.display());
    assert!(failures.is_empty(), "{failures:#?}");
}
