//! Parse checks for files the agent just wrote, so it can fix what it broke before saying "done".
//! Only parsers run (`node`, Python's `compile`, JSON); the written code itself never executes.

use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The first syntax error in `path` as `line N: message` plus the offending line, or `None` when
/// the file parses or no checker is installed for its type.
pub fn syntax_error(path: &Path) -> Option<String> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "js" | "mjs" | "cjs" => {
            let code = fs::read_to_string(path).ok()?;
            let kind = match ext.as_str() {
                "cjs" => Script::CommonJs,
                "js" if !uses_modules(&code) => Script::Classic,
                _ => Script::Module,
            };
            check_javascript(&code, kind, 0)
        }
        "html" | "htm" => {
            let html = fs::read_to_string(path).ok()?;
            inline_scripts(&html)
                .into_iter()
                .find_map(|(offset, code, kind)| check_javascript(code, kind, offset))
        }
        "py" | "pyw" => check_python(path),
        "json" => check_json(path),
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Script {
    /// A browser `<script>`: no Node wrapper around it.
    Classic,
    Module,
    CommonJs,
}

fn uses_modules(code: &str) -> bool {
    code.lines().any(|l| {
        let l = l.trim_start();
        ["import ", "import{", "export ", "export{"].iter().any(|p| l.starts_with(p))
    })
}

/// Value of attribute `name` in the (lowercased) attributes of a tag.
fn attribute<'a>(attrs: &'a str, name: &str) -> Option<&'a str> {
    let at = attrs.find(&format!("{name}="))?;
    let rest = &attrs[at + name.len() + 1..];
    match rest.chars().next()? {
        quote @ ('"' | '\'') => rest[1..].split(quote).next(),
        _ => rest.split(|c: char| c.is_whitespace() || c == '/').next(),
    }
}

/// Inline JavaScript of an HTML page: (lines before the block, code, kind of script).
fn inline_scripts(html: &str) -> Vec<(usize, &str, Script)> {
    let lower = html.to_ascii_lowercase();
    let mut out = Vec::new();
    let mut pos = 0;
    while let Some(rel) = lower[pos..].find("<script") {
        let open = pos + rel;
        let Some(gt) = lower[open..].find('>') else {
            break;
        };
        let attrs = &lower[open + "<script".len()..open + gt];
        let start = open + gt + 1;
        let Some(len) = lower[start..].find("</script") else {
            break;
        };
        pos = start + len;
        if attribute(attrs, "src").is_some() {
            continue;
        }
        let kind = match attribute(attrs, "type") {
            Some("module") => Script::Module,
            None | Some("" | "text/javascript" | "application/javascript") => Script::Classic,
            // JSON data, import maps, shaders, templates, JSX...
            Some(_) => continue,
        };
        out.push((html[..start].matches('\n').count(), &html[start..start + len], kind));
    }
    out
}

/// `line 3: SyntaxError: ...` followed by the offending source line.
fn report(line: Option<usize>, message: &str, source: &str) -> String {
    let mut out = match line {
        Some(n) => format!("line {n}: {message}"),
        None => message.to_string(),
    };
    let source = source.trim();
    if !source.is_empty() {
        out.push_str("\n    ");
        out.extend(source.chars().take(160));
    }
    out
}

fn check_javascript(code: &str, kind: Script, line_offset: usize) -> Option<String> {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let ext = match kind {
        Script::Module => "mjs",
        Script::CommonJs => "cjs",
        Script::Classic => "js",
    };
    let file = std::env::temp_dir().join(format!(
        "wininfer_check_{}_{}.{ext}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed),
    ));
    fs::write(&file, code).ok()?;
    let mut node = crate::hidden(Command::new("node"));
    if kind == Script::Classic {
        // `vm.Script` only compiles, and unlike `--check` adds no CommonJS wrapper.
        node.args(["-e", "new (require('vm').Script)(require('fs').readFileSync(process.argv[1],'utf8'),{filename:process.argv[1]})"]);
    } else {
        node.arg("--check");
    }
    let out = node.arg(&file).output();
    let _ = fs::remove_file(&file);
    let out = out.ok()?;
    if out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stderr);
    let lines: Vec<&str> = text.lines().collect();
    let message = lines.iter().find(|l| l.starts_with("SyntaxError:"))?;
    // "<temp file>:36" comes first, then the source line.
    let location = lines.iter().position(|l| {
        l.rsplit_once(':')
            .is_some_and(|(head, n)| head.contains("wininfer_check_") && n.parse::<usize>().is_ok())
    });
    let line = location.and_then(|i| lines[i].rsplit_once(':')?.1.parse::<usize>().ok());
    let source = location.and_then(|i| lines.get(i + 1)).copied().unwrap_or("");
    Some(report(line.map(|n| n + line_offset), message, source))
}

fn check_python(path: &Path) -> Option<String> {
    const COMPILE: &str = "import sys; compile(open(sys.argv[1], 'rb').read(), sys.argv[1], 'exec')";
    let out = crate::hidden(Command::new("python")).arg("-c").arg(COMPILE).arg(path).output().ok()?;
    if out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stderr);
    let lines: Vec<&str> = text.lines().collect();
    let message = lines
        .iter()
        .rev()
        .find(|l| ["SyntaxError:", "IndentationError:", "TabError:"].iter().any(|p| l.starts_with(p)))?;
    // `  File "x.py", line 3` then the source line.
    let location = lines
        .iter()
        .rposition(|l| l.trim_start().starts_with("File \"") && l.contains(", line "));
    let line = location
        .and_then(|i| lines[i].rsplit_once(", line ")?.1.split(',').next()?.trim().parse::<usize>().ok());
    let source = location.and_then(|i| lines.get(i + 1)).copied().unwrap_or("");
    Some(report(line, message, source))
}

fn check_json(path: &Path) -> Option<String> {
    let name = path.file_name()?.to_str()?.to_ascii_lowercase();
    // These allow comments and trailing commas.
    if name.starts_with("tsconfig")
        || name.starts_with("jsconfig")
        || path.components().any(|c| c.as_os_str() == ".vscode")
    {
        return None;
    }
    let text = fs::read_to_string(path).ok()?;
    let error = serde_json::from_str::<serde_json::Value>(&text).err()?;
    Some(format!("line {}: invalid JSON: {error}", error.line()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn installed(program: &str) -> bool {
        Command::new(program).arg("--version").output().is_ok_and(|o| o.status.success())
    }

    fn check(name: &str, content: &str) -> Option<String> {
        let dir = std::env::temp_dir().join(format!("wininfer_checks_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);
        fs::write(&path, content).unwrap();
        let result = syntax_error(&path);
        let _ = fs::remove_file(&path);
        result
    }

    #[test]
    fn broken_files_are_reported_with_their_line() {
        if installed("node") {
            let html = "<!DOCTYPE html>\n<html>\n<body>\n<script>\nconst g = 1;\nconst g = 2;\n</script>\n</body></html>\n";
            let error = check("a.html", html).expect("duplicate declaration");
            assert!(error.starts_with("line 6: SyntaxError: Identifier 'g' has already been declared"), "{error}");
            assert!(error.contains("const g = 2;"), "{error}");
            let fine = "<script src=\"x.js\"></script><script type=\"application/json\">{,}</script><script type=\"module\">import a from './a.js';\nexport const b = a;</script>";
            assert_eq!(check("ok.html", fine), None);
            // Names Node's wrapper would reserve are fine in a browser script.
            assert_eq!(check("ok.js", "const module = 1; let exports = module;\n"), None);
            assert!(check("bad.js", "function f( {\n").is_some());
            assert!(check("esm.js", "import x from 'y';\nconst a = ;\n").is_some());
        }
        if installed("python") {
            let error = check("a.py", "def f():\nreturn 1\n").expect("indentation");
            assert!(error.starts_with("line 2: IndentationError"), "{error}");
            assert_eq!(check("ok.py", "print('hi')\n"), None);
        }
        assert!(check("a.json", "{\"a\": 1,}").is_some());
        assert_eq!(check("tsconfig.json", "{ // comment\n}"), None);
    }
}
