//! Fast incremental line-based syntax highlighter for Rust, C/C++, Python, TOML, JSON, Markdown.

use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Language {
    Rust,
    Cpp,
    Python,
    Toml,
    Json,
    Markdown,
    Plain,
}

impl Language {
    pub fn from_path(path: &Path) -> Self {
        match path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .as_deref()
        {
            Some("rs") => Self::Rust,
            Some("c" | "cc" | "cpp" | "cxx" | "h" | "hpp" | "hxx" | "cu" | "cuh") => Self::Cpp,
            Some("py" | "pyi") => Self::Python,
            Some("toml") => Self::Toml,
            Some("json" | "jsonl") => Self::Json,
            Some("md" | "markdown") => Self::Markdown,
            _ => Self::Plain,
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Rust => "Rust",
            Self::Cpp => "C/C++",
            Self::Python => "Python",
            Self::Toml => "TOML",
            Self::Json => "JSON",
            Self::Markdown => "Markdown",
            Self::Plain => "Plain Text",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenKind {
    Plain,
    Keyword,
    Type,
    String,
    Number,
    Comment,
    Punctuation,
    Heading,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HighlightSpan {
    pub start: usize,
    pub end: usize,
    pub kind: TokenKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LineState {
    pub block_comment_depth: u32,
    pub in_triple_quote: bool,
}

fn is_ident_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_'
}

fn is_ident_cont(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

fn is_keyword(lang: Language, word: &str) -> bool {
    match lang {
        Language::Rust => matches!(
            word,
            "fn" | "let"
                | "mut"
                | "pub"
                | "struct"
                | "enum"
                | "impl"
                | "trait"
                | "use"
                | "mod"
                | "if"
                | "else"
                | "match"
                | "for"
                | "while"
                | "loop"
                | "return"
                | "break"
                | "continue"
                | "async"
                | "await"
                | "where"
                | "const"
                | "static"
                | "type"
                | "true"
                | "false"
                | "unsafe"
                | "ref"
                | "move"
                | "self"
                | "Self"
                | "super"
                | "crate"
                | "in"
                | "as"
        ),
        Language::Cpp => matches!(
            word,
            "int"
                | "float"
                | "double"
                | "char"
                | "bool"
                | "void"
                | "auto"
                | "const"
                | "constexpr"
                | "static"
                | "struct"
                | "class"
                | "enum"
                | "namespace"
                | "template"
                | "typename"
                | "using"
                | "if"
                | "else"
                | "for"
                | "while"
                | "switch"
                | "case"
                | "return"
                | "break"
                | "continue"
                | "true"
                | "false"
                | "nullptr"
                | "public"
                | "private"
                | "protected"
                | "virtual"
                | "override"
                | "noexcept"
        ),
        Language::Python => matches!(
            word,
            "def"
                | "class"
                | "import"
                | "from"
                | "as"
                | "if"
                | "elif"
                | "else"
                | "for"
                | "while"
                | "return"
                | "yield"
                | "with"
                | "try"
                | "except"
                | "finally"
                | "raise"
                | "pass"
                | "break"
                | "continue"
                | "and"
                | "or"
                | "not"
                | "in"
                | "is"
                | "True"
                | "False"
                | "None"
                | "lambda"
                | "async"
                | "await"
        ),
        Language::Toml | Language::Json => matches!(word, "true" | "false" | "null"),
        Language::Markdown | Language::Plain => false,
    }
}

fn is_type_name(lang: Language, word: &str) -> bool {
    match lang {
        Language::Rust => {
            matches!(
                word,
                "u8" | "u16"
                    | "u32"
                    | "u64"
                    | "usize"
                    | "i8"
                    | "i16"
                    | "i32"
                    | "i64"
                    | "isize"
                    | "f32"
                    | "f64"
                    | "bool"
                    | "char"
                    | "str"
                    | "String"
                    | "Vec"
                    | "Option"
                    | "Result"
                    | "Box"
                    | "Arc"
            )
        }
        Language::Cpp => word.ends_with("_t") || matches!(word, "string" | "vector" | "size_t"),
        _ => false,
    }
}

pub fn highlight_line(
    lang: Language,
    line: &str,
    mut state: LineState,
) -> (Vec<HighlightSpan>, LineState) {
    let mut spans = Vec::new();
    if lang == Language::Plain || line.is_empty() {
        return (spans, state);
    }

    if lang == Language::Markdown && line.trim_start().starts_with('#') {
        spans.push(HighlightSpan {
            start: 0,
            end: line.len(),
            kind: TokenKind::Heading,
        });
        return (spans, state);
    }

    let bytes = line.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        if state.in_triple_quote {
            if let Some(rel) = line[i..].find("\"\"\"") {
                let end = i + rel + 3;
                spans.push(HighlightSpan {
                    start: i,
                    end,
                    kind: TokenKind::String,
                });
                state.in_triple_quote = false;
                i = end;
            } else {
                spans.push(HighlightSpan {
                    start: i,
                    end: line.len(),
                    kind: TokenKind::String,
                });
                break;
            }
            continue;
        }

        if state.block_comment_depth > 0 {
            if matches!(lang, Language::Rust)
                && i + 1 < bytes.len()
                && bytes[i] == b'/'
                && bytes[i + 1] == b'*'
            {
                state.block_comment_depth += 1;
                spans.push(HighlightSpan {
                    start: i,
                    end: i + 2,
                    kind: TokenKind::Comment,
                });
                i += 2;
                continue;
            }
            if let Some(rel) = line[i..].find("*/") {
                let end = i + rel + 2;
                spans.push(HighlightSpan {
                    start: i,
                    end,
                    kind: TokenKind::Comment,
                });
                state.block_comment_depth = state.block_comment_depth.saturating_sub(1);
                i = end;
            } else {
                spans.push(HighlightSpan {
                    start: i,
                    end: line.len(),
                    kind: TokenKind::Comment,
                });
                break;
            }
            continue;
        }

        let b = bytes[i];
        // Line comments
        if matches!(lang, Language::Rust | Language::Cpp)
            && b == b'/'
            && i + 1 < bytes.len()
            && bytes[i + 1] == b'/'
        {
            spans.push(HighlightSpan {
                start: i,
                end: line.len(),
                kind: TokenKind::Comment,
            });
            break;
        }
        if matches!(lang, Language::Rust | Language::Cpp)
            && b == b'/'
            && i + 1 < bytes.len()
            && bytes[i + 1] == b'*'
        {
            let start = i;
            i += 2;
            state.block_comment_depth += 1;
            while i < bytes.len() && state.block_comment_depth > 0 {
                if lang == Language::Rust
                    && i + 1 < bytes.len()
                    && bytes[i] == b'/'
                    && bytes[i + 1] == b'*'
                {
                    state.block_comment_depth += 1;
                    i += 2;
                } else if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    state.block_comment_depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            spans.push(HighlightSpan {
                start,
                end: i,
                kind: TokenKind::Comment,
            });
            continue;
        }
        if lang == Language::Python && line[i..].starts_with("\"\"\"") {
            if let Some(rel) = line[i + 3..].find("\"\"\"") {
                let end = i + 3 + rel + 3;
                spans.push(HighlightSpan {
                    start: i,
                    end,
                    kind: TokenKind::String,
                });
                i = end;
                continue;
            } else {
                spans.push(HighlightSpan {
                    start: i,
                    end: line.len(),
                    kind: TokenKind::String,
                });
                state.in_triple_quote = true;
                break;
            }
        }
        if matches!(lang, Language::Python | Language::Toml) && b == b'#' {
            spans.push(HighlightSpan {
                start: i,
                end: line.len(),
                kind: TokenKind::Comment,
            });
            break;
        }

        // Strings
        if b == b'"' || (lang == Language::Python && b == b'\'') {
            let quote = b;
            let start = i;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if bytes[i] == quote {
                    i += 1;
                    break;
                }
                i += 1;
            }
            spans.push(HighlightSpan {
                start,
                end: i,
                kind: TokenKind::String,
            });
            continue;
        }

        // Numbers
        if b.is_ascii_digit() {
            let start = i;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'.' || bytes[i] == b'_')
            {
                i += 1;
            }
            spans.push(HighlightSpan {
                start,
                end: i,
                kind: TokenKind::Number,
            });
            continue;
        }

        // Identifiers / keywords
        let ch = line[i..].chars().next().unwrap_or(' ');
        if is_ident_start(ch) {
            let start = i;
            i += ch.len_utf8();
            while i < line.len() {
                let nc = line[i..].chars().next().unwrap_or(' ');
                if is_ident_cont(nc) {
                    i += nc.len_utf8();
                } else {
                    break;
                }
            }
            let word = &line[start..i];
            if is_keyword(lang, word) {
                spans.push(HighlightSpan {
                    start,
                    end: i,
                    kind: TokenKind::Keyword,
                });
            } else if is_type_name(lang, word) {
                spans.push(HighlightSpan {
                    start,
                    end: i,
                    kind: TokenKind::Type,
                });
            }
            continue;
        }

        i += ch.len_utf8();
    }

    (spans, state)
}

pub fn highlight_document(lang: Language, text: &str) -> Vec<Vec<HighlightSpan>> {
    let mut state = LineState::default();
    text.split('\n')
        .map(|line| {
            let (spans, next) = highlight_line(lang, line, state);
            state = next;
            spans
        })
        .collect()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymbolItem {
    pub kind: &'static str,
    pub name: String,
    pub line: usize, // 1-based
}

/// Fast outline symbol extractor (`fn`, `struct`, `enum`, `impl`, `trait`, `class`, `def`).
pub fn extract_symbols(lang: Language, text: &str) -> Vec<SymbolItem> {
    let mut out = Vec::new();
    for (idx, raw) in text.lines().enumerate() {
        let t = raw.trim_start();
        let line = idx + 1;
        let hit = match lang {
            Language::Rust => {
                let stripped = t
                    .strip_prefix("pub(crate) ")
                    .or_else(|| t.strip_prefix("pub "))
                    .unwrap_or(t);
                if let Some(rest) = stripped
                    .strip_prefix("async fn ")
                    .or_else(|| stripped.strip_prefix("fn "))
                {
                    rest.split(['(', '<', ' ']).next().map(|n| ("fn", n))
                } else if let Some(rest) = stripped.strip_prefix("struct ") {
                    rest.split(['{', '(', '<', ';', ' '])
                        .next()
                        .map(|n| ("struct", n))
                } else if let Some(rest) = stripped.strip_prefix("enum ") {
                    rest.split(['{', '<', ' ']).next().map(|n| ("enum", n))
                } else if let Some(rest) = stripped.strip_prefix("trait ") {
                    rest.split(['{', '<', ':', ' '])
                        .next()
                        .map(|n| ("trait", n))
                } else if let Some(rest) = stripped.strip_prefix("impl ") {
                    rest.split(['{', ' ']).next().map(|n| ("impl", n))
                } else {
                    None
                }
            }
            Language::Python => {
                if let Some(rest) = t
                    .strip_prefix("async def ")
                    .or_else(|| t.strip_prefix("def "))
                {
                    rest.split(['(', ' ']).next().map(|n| ("def", n))
                } else if let Some(rest) = t.strip_prefix("class ") {
                    rest.split(['(', ':', ' ']).next().map(|n| ("class", n))
                } else {
                    None
                }
            }
            Language::Cpp => {
                if let Some(rest) = t.strip_prefix("class ") {
                    rest.split(['{', ':', ';', ' '])
                        .next()
                        .map(|n| ("class", n))
                } else if let Some(rest) = t.strip_prefix("struct ") {
                    rest.split(['{', ':', ';', ' '])
                        .next()
                        .map(|n| ("struct", n))
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some((kind, name)) = hit {
            if !name.is_empty() {
                out.push(SymbolItem {
                    kind,
                    name: name.to_string(),
                    line,
                });
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_detection() {
        assert_eq!(Language::from_path(Path::new("main.rs")), Language::Rust);
        assert_eq!(Language::from_path(Path::new("ops.cpp")), Language::Cpp);
        assert_eq!(Language::from_path(Path::new("app.py")), Language::Python);
        assert_eq!(Language::from_path(Path::new("Cargo.toml")), Language::Toml);
        assert_eq!(Language::from_path(Path::new("cfg.json")), Language::Json);
        assert_eq!(
            Language::from_path(Path::new("README.md")),
            Language::Markdown
        );
        assert_eq!(Language::from_path(Path::new("notes.xyz")), Language::Plain);
    }

    #[test]
    fn rust_multiline_comment_state() {
        let lines = highlight_document(Language::Rust, "/* start\nend */ fn main() {}");
        assert_eq!(lines[0][0].kind, TokenKind::Comment);
        assert_eq!(lines[1][0].kind, TokenKind::Comment);
        assert_eq!(lines[1][1].kind, TokenKind::Keyword);
    }

    #[test]
    fn python_and_json_highlight() {
        let (spans, _) = highlight_line(
            Language::Python,
            "def f(): return \"hi\" # c",
            LineState::default(),
        );
        assert!(spans.iter().any(|s| s.kind == TokenKind::Keyword));
        assert!(spans.iter().any(|s| s.kind == TokenKind::String));
        assert!(spans.iter().any(|s| s.kind == TokenKind::Comment));

        let (jspans, _) = highlight_line(
            Language::Json,
            "{\"ok\": true, \"n\": 42}",
            LineState::default(),
        );
        assert!(jspans.iter().any(|s| s.kind == TokenKind::Keyword));
        assert!(jspans.iter().any(|s| s.kind == TokenKind::Number));
    }

    #[test]
    fn nested_block_comments_and_python_triple_quotes() {
        let rust = highlight_document(Language::Rust, "/* outer /* inner */ still\nend */ fn ok()");
        assert_eq!(rust[0][0].kind, TokenKind::Comment);
        assert_eq!(rust[1][0].kind, TokenKind::Comment);

        let py = highlight_document(
            Language::Python,
            "x = \"\"\"hello\nworld\"\"\"\ndef f(): pass",
        );
        assert!(py[0].iter().any(|s| s.kind == TokenKind::String));
        assert!(py[1].iter().any(|s| s.kind == TokenKind::String));
        assert!(py[2].iter().any(|s| s.kind == TokenKind::Keyword));
    }

    #[test]
    fn extract_rust_and_python_symbols() {
        let rs = "pub struct Engine {}\npub fn load() {}\nimpl Engine {}\n";
        let syms = extract_symbols(Language::Rust, rs);
        assert_eq!(syms.len(), 3);
        assert_eq!(syms[0].name, "Engine");
        assert_eq!(syms[1].name, "load");

        let py = "class Model:\n    def run(self): pass\n";
        let pys = extract_symbols(Language::Python, py);
        assert_eq!(pys.len(), 2);
        assert_eq!(pys[0].kind, "class");
        assert_eq!(pys[1].name, "run");
    }
}
