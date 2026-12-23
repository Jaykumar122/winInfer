//! VS Code snippet support: loads `contributes.snippets` from installed extensions plus a small
//! built-in set, and expands a prefix on Tab with tab-stop / placeholder / variable handling.

use crate::vscode_theme::parse_jsonc;
use serde_json::Value;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Snippet {
    pub name: String,
    pub prefix: String,
    pub body: String,
    pub description: String,
    pub source: String,
}

#[derive(Debug, Default, Clone)]
pub struct SnippetIndex {
    /// language id (VS Code id) -> snippets; key "*" applies to all languages.
    pub by_lang: HashMap<String, Vec<Snippet>>,
}

fn body_of(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Array(a) => Some(
            a.iter()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
                .join("\n"),
        ),
        _ => None,
    }
}

fn parse_snippet_file(raw: &str, source: &str) -> Vec<(Option<Vec<String>>, Snippet)> {
    let mut out = Vec::new();
    let Some(Value::Object(map)) = parse_jsonc(raw) else {
        return out;
    };
    for (name, s) in map {
        let Some(body) = s.get("body").and_then(body_of) else {
            continue;
        };
        let prefixes: Vec<String> = match s.get("prefix") {
            Some(Value::String(p)) => vec![p.clone()],
            Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).map(String::from).collect(),
            _ => Vec::new(),
        };
        let scope = s
            .get("scope")
            .and_then(Value::as_str)
            .map(|sc| sc.split(',').map(|x| x.trim().to_string()).collect());
        let description = s
            .get("description")
            .and_then(body_of)
            .unwrap_or_default();
        for p in prefixes {
            out.push((
                scope.clone(),
                Snippet {
                    name: name.clone(),
                    prefix: p,
                    body: body.clone(),
                    description: description.clone(),
                    source: source.to_string(),
                },
            ));
        }
    }
    out
}

impl SnippetIndex {
    pub fn load(vsx_root: &Path, workspace: &Path) -> Self {
        let mut idx = Self::default();
        idx.add_builtins();
        if let Ok(rd) = fs::read_dir(vsx_root) {
            for ent in rd.flatten() {
                let ext_dir = ent.path().join("extension");
                let Ok(raw) = fs::read_to_string(ext_dir.join("package.json")) else {
                    continue;
                };
                let Some(pkg) = parse_jsonc(&raw) else {
                    continue;
                };
                let src = pkg
                    .get("displayName")
                    .and_then(Value::as_str)
                    .filter(|s| !s.starts_with('%'))
                    .or_else(|| pkg.get("name").and_then(Value::as_str))
                    .unwrap_or("extension")
                    .to_string();
                let Some(list) = pkg.pointer("/contributes/snippets").and_then(Value::as_array) else {
                    continue;
                };
                for s in list {
                    let (Some(lang), Some(rel)) = (
                        s.get("language").and_then(Value::as_str),
                        s.get("path").and_then(Value::as_str),
                    ) else {
                        continue;
                    };
                    if let Ok(raw) = fs::read_to_string(ext_dir.join(rel.trim_start_matches("./"))) {
                        for (_, sn) in parse_snippet_file(&raw, &src) {
                            idx.by_lang.entry(normalize_lang(lang)).or_default().push(sn);
                        }
                    }
                }
            }
        }
        // Workspace `.vscode/*.code-snippets` (VS Code project snippets).
        if let Ok(rd) = fs::read_dir(workspace.join(".vscode")) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.extension().is_some_and(|e| e == "code-snippets") {
                    if let Ok(raw) = fs::read_to_string(&p) {
                        for (scope, sn) in parse_snippet_file(&raw, "workspace") {
                            match scope {
                                Some(langs) => {
                                    for l in langs {
                                        idx.by_lang.entry(normalize_lang(&l)).or_default().push(sn.clone());
                                    }
                                }
                                None => idx.by_lang.entry("*".into()).or_default().push(sn),
                            }
                        }
                    }
                }
            }
        }
        idx
    }

    fn add(&mut self, lang: &str, prefix: &str, name: &str, body: &str) {
        self.by_lang.entry(lang.into()).or_default().push(Snippet {
            name: name.into(),
            prefix: prefix.into(),
            body: body.into(),
            description: String::new(),
            source: "built-in".into(),
        });
    }

    fn add_builtins(&mut self) {
        self.add("rust", "fn", "Function", "fn ${1:name}(${2}) {\n\t$0\n}");
        self.add("rust", "test", "Test", "#[test]\nfn ${1:it_works}() {\n\t$0\n}");
        self.add("rust", "main", "Main", "fn main() {\n\t$0\n}");
        self.add("rust", "for", "For loop", "for ${1:item} in ${2:iter} {\n\t$0\n}");
        self.add("python", "def", "Function", "def ${1:name}(${2}):\n\t${0:pass}");
        self.add("python", "ifmain", "if __name__", "if __name__ == \"__main__\":\n\t${0:main()}");
        self.add("python", "for", "For loop", "for ${1:item} in ${2:items}:\n\t${0:pass}");
        for l in ["javascript", "typescript"] {
            self.add(l, "log", "console.log", "console.log($0);");
            self.add(l, "fn", "Function", "function ${1:name}(${2}) {\n\t$0\n}");
            self.add(l, "af", "Arrow function", "const ${1:name} = (${2}) => {\n\t$0\n};");
            self.add(l, "for", "For loop", "for (let ${1:i} = 0; $1 < ${2:n}; $1++) {\n\t$0\n}");
        }
        self.add("html", "html5", "HTML5 document", "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n\t<meta charset=\"UTF-8\">\n\t<meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">\n\t<title>${1:Document}</title>\n</head>\n<body>\n\t$0\n</body>\n</html>");
        self.add("cpp", "main", "Main", "int main(int argc, char** argv) {\n\t$0\n\treturn 0;\n}");
        self.add("go", "main", "Main", "package main\n\nfunc main() {\n\t$0\n}");
        self.add("java", "main", "Main", "public static void main(String[] args) {\n\t$0\n}");
    }

    pub fn for_lang(&self, lang_id: &str) -> Vec<&Snippet> {
        let mut v: Vec<&Snippet> = self
            .by_lang
            .get(lang_id)
            .map(|x| x.iter().collect())
            .unwrap_or_default();
        // JS snippets also apply to TS/React files.
        if matches!(lang_id, "typescript" | "typescriptreact" | "javascriptreact") {
            if let Some(js) = self.by_lang.get("javascript") {
                v.extend(js.iter());
            }
        }
        if let Some(all) = self.by_lang.get("*") {
            v.extend(all.iter());
        }
        v
    }

    pub fn find(&self, lang_id: &str, prefix: &str) -> Option<&Snippet> {
        self.for_lang(lang_id).into_iter().rev().find(|s| s.prefix == prefix)
    }

    pub fn count(&self) -> usize {
        self.by_lang.values().map(Vec::len).sum()
    }
}

fn normalize_lang(l: &str) -> String {
    match l {
        "shellscript" | "bash" | "sh" => "shellscript".into(),
        "c" => "cpp".into(),
        other => other.to_ascii_lowercase(),
    }
}

/// Expands a snippet body. Returns (text, caret_offset_in_chars, selection_len_in_chars) where the
/// caret lands on the first tab stop (`$1`), or `$0`, or the end. `indent` is applied to every
/// line after the first, and `\t` becomes `unit`.
pub fn expand(body: &str, indent: &str, unit: &str, file_name: &str) -> (String, usize, usize) {
    let mut out = String::new();
    let chars: Vec<char> = body.chars().collect();
    let mut i = 0;
    let mut stops: Vec<(u32, usize, usize)> = Vec::new(); // (index, char_pos, len)
    let mut placeholder_vals: HashMap<u32, String> = HashMap::new();
    let push_str = |out: &mut String, s: &str| {
        for ch in s.chars() {
            match ch {
                '\n' => {
                    out.push('\n');
                    out.push_str(indent);
                }
                '\t' => out.push_str(unit),
                c => out.push(c),
            }
        }
    };
    let var_value = |name: &str| -> Option<String> {
        let base = file_name.rsplit_once('.').map(|x| x.0).unwrap_or(file_name);
        Some(match name {
            "TM_FILENAME" => file_name.to_string(),
            "TM_FILENAME_BASE" => base.to_string(),
            "CURRENT_YEAR" => "2026".to_string(),
            "TM_SELECTED_TEXT" | "CLIPBOARD" | "TM_CURRENT_LINE" => String::new(),
            "UUID" => "00000000-0000-0000-0000-000000000000".to_string(),
            _ => return None,
        })
    };
    while i < chars.len() {
        let c = chars[i];
        if c == '\\' && i + 1 < chars.len() && matches!(chars[i + 1], '$' | '}' | '\\') {
            out.push(chars[i + 1]);
            i += 2;
            continue;
        }
        if c == '$' && i + 1 < chars.len() {
            let n = chars[i + 1];
            if n.is_ascii_digit() {
                let mut j = i + 1;
                let mut num = 0u32;
                while j < chars.len() && chars[j].is_ascii_digit() {
                    num = num * 10 + chars[j].to_digit(10).unwrap_or(0);
                    j += 1;
                }
                let pos = out.chars().count();
                let val = placeholder_vals.get(&num).cloned().unwrap_or_default();
                push_str(&mut out, &val);
                stops.push((num, pos, val.chars().count()));
                i = j;
                continue;
            }
            if n == '{' {
                // ${N:default} | ${N|a,b|} | ${VAR} | ${VAR:default}
                let mut depth = 1;
                let mut j = i + 2;
                while j < chars.len() && depth > 0 {
                    if chars[j] == '\\' {
                        j += 2;
                        continue;
                    }
                    if chars[j] == '{' {
                        depth += 1;
                    } else if chars[j] == '}' {
                        depth -= 1;
                    }
                    j += 1;
                }
                let inner: String = chars[i + 2..j.saturating_sub(1).max(i + 2)].iter().collect();
                let (head, default) = match inner.find([':', '|']) {
                    Some(p) => (&inner[..p], Some(&inner[p..])),
                    None => (inner.as_str(), None),
                };
                let default_text = match default {
                    Some(d) if d.starts_with(':') => {
                        let (t, _, _) = expand(&d[1..], "", unit, file_name);
                        t
                    }
                    Some(d) if d.starts_with('|') => d
                        .trim_matches('|')
                        .split(',')
                        .next()
                        .unwrap_or("")
                        .to_string(),
                    _ => String::new(),
                };
                if let Ok(num) = head.parse::<u32>() {
                    let val = if default_text.is_empty() {
                        placeholder_vals.get(&num).cloned().unwrap_or_default()
                    } else {
                        placeholder_vals.insert(num, default_text.clone());
                        default_text
                    };
                    let pos = out.chars().count();
                    push_str(&mut out, &val);
                    stops.push((num, pos, val.chars().count()));
                } else {
                    let v = var_value(head).unwrap_or(default_text);
                    push_str(&mut out, &v);
                }
                i = j;
                continue;
            }
            if n.is_ascii_alphabetic() || n == '_' {
                let mut j = i + 1;
                while j < chars.len() && (chars[j].is_ascii_alphanumeric() || chars[j] == '_') {
                    j += 1;
                }
                let name: String = chars[i + 1..j].iter().collect();
                if let Some(v) = var_value(&name) {
                    push_str(&mut out, &v);
                    i = j;
                    continue;
                }
            }
        }
        let mut buf = [0u8; 4];
        push_str(&mut out, c.encode_utf8(&mut buf));
        i += 1;
    }
    let first = stops
        .iter()
        .filter(|s| s.0 > 0)
        .min_by_key(|s| (s.0, s.1))
        .or_else(|| stops.iter().find(|s| s.0 == 0))
        .copied();
    match first {
        Some((_, pos, len)) => (out, pos, len),
        None => {
            let n = out.chars().count();
            (out, n, 0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expands_placeholders_and_indents() {
        let (t, pos, len) = expand("fn ${1:name}() {\n\t$0\n}", "    ", "    ", "a.rs");
        assert_eq!(t, "fn name() {\n        \n    }");
        assert_eq!((pos, len), (3, 4));
    }

    #[test]
    fn mirrors_and_choices_and_vars() {
        let (t, _, _) = expand("for (let ${1:i} = 0; $1 < n; $1++) ${2|a,b|} $TM_FILENAME_BASE", "", "  ", "main.ts");
        assert_eq!(t, "for (let i = 0; i < n; i++) a main");
    }

    #[test]
    fn parses_vscode_snippet_json() {
        let raw = r#"{ "Print": { "prefix": ["log", "cl"], "body": ["console.log($1);", "$0"], "description": "Log" }, }"#;
        let v = parse_snippet_file(raw, "x");
        assert_eq!(v.len(), 2);
        assert_eq!(v[0].1.body, "console.log($1);\n$0");
    }
}
