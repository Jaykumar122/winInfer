//! Fast incremental line-based syntax highlighter. Each language is described by a small
//! [`Spec`] (comments, quotes, keywords, types) so new languages are cheap to add.

use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Language {
    Rust,
    Cpp,
    Python,
    Toml,
    Json,
    Markdown,
    JavaScript,
    TypeScript,
    Java,
    CSharp,
    Go,
    Kotlin,
    Swift,
    Php,
    Ruby,
    Lua,
    Dart,
    Shell,
    PowerShell,
    Batch,
    Sql,
    Html,
    Css,
    Yaml,
    Plain,
}

impl Language {
    pub fn from_path(path: &Path) -> Self {
        let file = path
            .file_name()
            .and_then(|f| f.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match file.as_str() {
            "dockerfile" | "makefile" | ".bashrc" | ".zshrc" | ".profile" => return Self::Shell,
            ".gitignore" | ".dockerignore" | ".env" => return Self::Shell,
            _ => {}
        }
        match path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .as_deref()
        {
            Some("rs") => Self::Rust,
            Some("c" | "cc" | "cpp" | "cxx" | "h" | "hpp" | "hxx" | "cu" | "cuh" | "ino" | "m" | "mm") => {
                Self::Cpp
            }
            Some("py" | "pyi" | "pyw") => Self::Python,
            Some("toml" | "ini" | "cfg" | "conf") => Self::Toml,
            Some("json" | "jsonl" | "jsonc" | "json5" | "code-workspace") => Self::Json,
            Some("md" | "markdown" | "mdx") => Self::Markdown,
            Some("js" | "mjs" | "cjs" | "jsx") => Self::JavaScript,
            Some("ts" | "mts" | "cts" | "tsx") => Self::TypeScript,
            Some("java") => Self::Java,
            Some("cs" | "csx") => Self::CSharp,
            Some("go") => Self::Go,
            Some("kt" | "kts") => Self::Kotlin,
            Some("swift") => Self::Swift,
            Some("php") => Self::Php,
            Some("rb" | "rake" | "gemspec") => Self::Ruby,
            Some("lua") => Self::Lua,
            Some("dart") => Self::Dart,
            Some("sh" | "bash" | "zsh" | "fish") => Self::Shell,
            Some("ps1" | "psm1" | "psd1") => Self::PowerShell,
            Some("bat" | "cmd") => Self::Batch,
            Some("sql") => Self::Sql,
            Some("html" | "htm" | "xhtml" | "xml" | "svg" | "vue" | "svelte" | "xaml" | "csproj" | "props") => {
                Self::Html
            }
            Some("css" | "scss" | "sass" | "less") => Self::Css,
            Some("yml" | "yaml") => Self::Yaml,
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
            Self::JavaScript => "JavaScript",
            Self::TypeScript => "TypeScript",
            Self::Java => "Java",
            Self::CSharp => "C#",
            Self::Go => "Go",
            Self::Kotlin => "Kotlin",
            Self::Swift => "Swift",
            Self::Php => "PHP",
            Self::Ruby => "Ruby",
            Self::Lua => "Lua",
            Self::Dart => "Dart",
            Self::Shell => "Shell",
            Self::PowerShell => "PowerShell",
            Self::Batch => "Batch",
            Self::Sql => "SQL",
            Self::Html => "HTML/XML",
            Self::Css => "CSS",
            Self::Yaml => "YAML",
            Self::Plain => "Plain Text",
        }
    }

    /// VS Code language identifier (used to match extension snippets and language contributions).
    pub fn vscode_id(self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::Cpp => "cpp",
            Self::Python => "python",
            Self::Toml => "toml",
            Self::Json => "json",
            Self::Markdown => "markdown",
            Self::JavaScript => "javascript",
            Self::TypeScript => "typescript",
            Self::Java => "java",
            Self::CSharp => "csharp",
            Self::Go => "go",
            Self::Kotlin => "kotlin",
            Self::Swift => "swift",
            Self::Php => "php",
            Self::Ruby => "ruby",
            Self::Lua => "lua",
            Self::Dart => "dart",
            Self::Shell => "shellscript",
            Self::PowerShell => "powershell",
            Self::Batch => "bat",
            Self::Sql => "sql",
            Self::Html => "html",
            Self::Css => "css",
            Self::Yaml => "yaml",
            Self::Plain => "plaintext",
        }
    }

    /// Line comment token used by "Toggle Line Comment" (None when the language has none).
    pub fn line_comment(self) -> Option<&'static str> {
        spec(self).line.first().copied()
    }

    /// Block comment delimiters used by "Toggle Block Comment".
    pub fn block_comment(self) -> Option<(&'static str, &'static str)> {
        spec(self).block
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

/// Declarative description of one language's lexical rules.
struct Spec {
    line: &'static [&'static str],
    block: Option<(&'static str, &'static str)>,
    nested_block: bool,
    quotes: &'static [u8],
    triple_quote: bool,
    keywords: &'static [&'static str],
    types: &'static [&'static str],
    case_insensitive: bool,
    /// Identifier may contain/start with `$` (PHP/PowerShell/Shell variables, JS).
    dollar_ident: bool,
    /// Capitalized identifiers are treated as type names (Java/C#/TS/Go/...).
    caps_are_types: bool,
}

const C_LIKE_TYPES: &[&str] = &[
    "int", "long", "short", "float", "double", "char", "bool", "byte", "void", "string", "object",
];

fn spec(lang: Language) -> &'static Spec {
    use Language as L;
    static RUST: Spec = Spec {
        line: &["//"],
        block: Some(("/*", "*/")),
        nested_block: true,
        quotes: b"\"",
        triple_quote: false,
        keywords: &[
            "fn", "let", "mut", "pub", "struct", "enum", "impl", "trait", "use", "mod", "if", "else",
            "match", "for", "while", "loop", "return", "break", "continue", "async", "await",
            "where", "const", "static", "type", "true", "false", "unsafe", "ref", "move", "self",
            "Self", "super", "crate", "in", "as", "dyn", "extern",
        ],
        types: &[
            "u8", "u16", "u32", "u64", "u128", "usize", "i8", "i16", "i32", "i64", "i128", "isize",
            "f32", "f64", "bool", "char", "str", "String", "Vec", "Option", "Result", "Box", "Arc",
            "Rc", "HashMap", "HashSet",
        ],
        case_insensitive: false,
        dollar_ident: false,
        caps_are_types: false,
    };
    static CPP: Spec = Spec {
        line: &["//"],
        block: Some(("/*", "*/")),
        nested_block: false,
        quotes: b"\"",
        triple_quote: false,
        keywords: &[
            "int", "float", "double", "char", "bool", "void", "auto", "const", "constexpr",
            "static", "struct", "class", "enum", "namespace", "template", "typename", "using",
            "if", "else", "for", "while", "switch", "case", "return", "break", "continue", "true",
            "false", "nullptr", "public", "private", "protected", "virtual", "override",
            "noexcept", "do", "default", "new", "delete", "this", "operator", "typedef", "inline",
            "extern", "unsigned", "signed", "long", "short", "sizeof", "#include", "#define",
            "#pragma", "#if", "#ifdef", "#ifndef", "#endif", "#else",
        ],
        types: &["string", "vector", "size_t", "map", "unique_ptr", "shared_ptr"],
        case_insensitive: false,
        dollar_ident: false,
        caps_are_types: false,
    };
    static PYTHON: Spec = Spec {
        line: &["#"],
        block: None,
        nested_block: false,
        quotes: b"\"'",
        triple_quote: true,
        keywords: &[
            "def", "class", "import", "from", "as", "if", "elif", "else", "for", "while",
            "return", "yield", "with", "try", "except", "finally", "raise", "pass", "break",
            "continue", "and", "or", "not", "in", "is", "True", "False", "None", "lambda",
            "async", "await", "global", "nonlocal", "del", "assert", "match", "case", "self",
        ],
        types: &["int", "float", "str", "bool", "list", "dict", "set", "tuple", "bytes", "object"],
        case_insensitive: false,
        dollar_ident: false,
        caps_are_types: false,
    };
    static TOML: Spec = Spec {
        line: &["#", ";"],
        block: None,
        nested_block: false,
        quotes: b"\"",
        triple_quote: false,
        keywords: &["true", "false", "null"],
        types: &[],
        case_insensitive: false,
        dollar_ident: false,
        caps_are_types: false,
    };
    static JSON: Spec = Spec {
        line: &[],
        block: None,
        nested_block: false,
        quotes: b"\"",
        triple_quote: false,
        keywords: &["true", "false", "null"],
        types: &[],
        case_insensitive: false,
        dollar_ident: false,
        caps_are_types: false,
    };
    static JSTS: Spec = Spec {
        line: &["//"],
        block: Some(("/*", "*/")),
        nested_block: false,
        quotes: b"\"'`",
        triple_quote: false,
        keywords: &[
            "break", "case", "catch", "class", "const", "continue", "debugger", "default",
            "delete", "do", "else", "export", "extends", "finally", "for", "function", "if",
            "import", "in", "instanceof", "let", "new", "return", "super", "switch", "this",
            "throw", "try", "typeof", "var", "void", "while", "with", "yield", "async", "await",
            "of", "static", "get", "set", "true", "false", "null", "undefined", "interface",
            "type", "enum", "implements", "private", "public", "protected", "readonly",
            "declare", "namespace", "abstract", "as", "from", "keyof", "satisfies",
        ],
        types: &[
            "string", "number", "boolean", "any", "unknown", "never", "object", "bigint", "symbol",
        ],
        case_insensitive: false,
        dollar_ident: true,
        caps_are_types: true,
    };
    static JAVA: Spec = Spec {
        line: &["//"],
        block: Some(("/*", "*/")),
        nested_block: false,
        quotes: b"\"'",
        triple_quote: false,
        keywords: &[
            "abstract", "assert", "break", "case", "catch", "class", "const", "continue",
            "default", "do", "else", "enum", "extends", "final", "finally", "for", "if",
            "implements", "import", "instanceof", "interface", "native", "new", "package",
            "private", "protected", "public", "return", "static", "super", "switch",
            "synchronized", "this", "throw", "throws", "transient", "try", "volatile", "while",
            "true", "false", "null", "var", "record", "sealed", "permits", "yield",
        ],
        types: C_LIKE_TYPES,
        case_insensitive: false,
        dollar_ident: false,
        caps_are_types: true,
    };
    static CSHARP: Spec = Spec {
        line: &["//"],
        block: Some(("/*", "*/")),
        nested_block: false,
        quotes: b"\"'",
        triple_quote: false,
        keywords: &[
            "abstract", "as", "base", "break", "case", "catch", "checked", "class", "const",
            "continue", "default", "delegate", "do", "else", "enum", "event", "explicit",
            "extern", "false", "finally", "fixed", "for", "foreach", "goto", "if", "implicit",
            "in", "interface", "internal", "is", "lock", "namespace", "new", "null", "operator",
            "out", "override", "params", "private", "protected", "public", "readonly", "ref",
            "return", "sealed", "sizeof", "static", "struct", "switch", "this", "throw", "true",
            "try", "typeof", "unchecked", "unsafe", "using", "virtual", "volatile", "while",
            "var", "async", "await", "record", "get", "set", "init", "where", "yield",
        ],
        types: &[
            "int", "long", "short", "float", "double", "decimal", "char", "bool", "byte", "sbyte",
            "uint", "ulong", "ushort", "void", "string", "object", "dynamic",
        ],
        case_insensitive: false,
        dollar_ident: false,
        caps_are_types: true,
    };
    static GO: Spec = Spec {
        line: &["//"],
        block: Some(("/*", "*/")),
        nested_block: false,
        quotes: b"\"'`",
        triple_quote: false,
        keywords: &[
            "break", "case", "chan", "const", "continue", "default", "defer", "else",
            "fallthrough", "for", "func", "go", "goto", "if", "import", "interface", "map",
            "package", "range", "return", "select", "struct", "switch", "type", "var", "true",
            "false", "nil", "iota",
        ],
        types: &[
            "int", "int8", "int16", "int32", "int64", "uint", "uint8", "uint16", "uint32",
            "uint64", "uintptr", "float32", "float64", "complex64", "complex128", "string",
            "bool", "byte", "rune", "error", "any",
        ],
        case_insensitive: false,
        dollar_ident: false,
        caps_are_types: false,
    };
    static KOTLIN: Spec = Spec {
        line: &["//"],
        block: Some(("/*", "*/")),
        nested_block: true,
        quotes: b"\"'",
        triple_quote: false,
        keywords: &[
            "fun", "val", "var", "class", "object", "interface", "if", "else", "when", "for",
            "while", "do", "return", "break", "continue", "import", "package", "is", "in", "as",
            "null", "true", "false", "this", "super", "override", "open", "data", "sealed",
            "private", "public", "internal", "protected", "companion", "suspend", "try", "catch",
            "finally", "throw", "enum", "abstract", "lateinit", "init", "typealias",
        ],
        types: &["Int", "Long", "Double", "Float", "Boolean", "String", "Unit", "Any", "List", "Map"],
        case_insensitive: false,
        dollar_ident: false,
        caps_are_types: true,
    };
    static SWIFT: Spec = Spec {
        line: &["//"],
        block: Some(("/*", "*/")),
        nested_block: true,
        quotes: b"\"",
        triple_quote: true,
        keywords: &[
            "func", "let", "var", "class", "struct", "enum", "protocol", "extension", "if",
            "else", "guard", "switch", "case", "default", "for", "while", "repeat", "return",
            "break", "continue", "import", "in", "is", "as", "nil", "true", "false", "self",
            "Self", "init", "deinit", "public", "private", "internal", "fileprivate", "open",
            "static", "override", "mutating", "throws", "throw", "try", "catch", "do", "async",
            "await", "where", "some", "any",
        ],
        types: &["Int", "Double", "Float", "Bool", "String", "Character", "Array", "Dictionary"],
        case_insensitive: false,
        dollar_ident: false,
        caps_are_types: true,
    };
    static PHP: Spec = Spec {
        line: &["//", "#"],
        block: Some(("/*", "*/")),
        nested_block: false,
        quotes: b"\"'",
        triple_quote: false,
        keywords: &[
            "function", "class", "public", "private", "protected", "static", "return", "if",
            "else", "elseif", "foreach", "for", "while", "do", "echo", "new", "use", "namespace",
            "extends", "implements", "true", "false", "null", "array", "fn", "match", "as",
            "try", "catch", "finally", "throw", "interface", "trait", "abstract", "final",
            "const", "require", "require_once", "include", "include_once", "print", "isset",
            "unset", "empty", "switch", "case", "break", "continue", "default", "global",
        ],
        types: &["int", "float", "string", "bool", "array", "object", "void", "mixed"],
        case_insensitive: true,
        dollar_ident: true,
        caps_are_types: true,
    };
    static RUBY: Spec = Spec {
        line: &["#"],
        block: None,
        nested_block: false,
        quotes: b"\"'",
        triple_quote: false,
        keywords: &[
            "def", "end", "class", "module", "if", "elsif", "else", "unless", "while", "until",
            "for", "in", "do", "return", "yield", "begin", "rescue", "ensure", "raise",
            "require", "require_relative", "true", "false", "nil", "self", "then", "case",
            "when", "and", "or", "not", "attr_accessor", "attr_reader", "private", "puts",
            "lambda", "proc", "next", "break", "super",
        ],
        types: &[],
        case_insensitive: false,
        dollar_ident: false,
        caps_are_types: true,
    };
    static LUA: Spec = Spec {
        line: &["--"],
        block: None,
        nested_block: false,
        quotes: b"\"'",
        triple_quote: false,
        keywords: &[
            "and", "break", "do", "else", "elseif", "end", "false", "for", "function", "goto",
            "if", "in", "local", "nil", "not", "or", "repeat", "return", "then", "true", "until",
            "while", "self",
        ],
        types: &[],
        case_insensitive: false,
        dollar_ident: false,
        caps_are_types: false,
    };
    static DART: Spec = Spec {
        line: &["//"],
        block: Some(("/*", "*/")),
        nested_block: false,
        quotes: b"\"'",
        triple_quote: false,
        keywords: &[
            "abstract", "as", "assert", "async", "await", "break", "case", "catch", "class",
            "const", "continue", "default", "do", "else", "enum", "export", "extends", "final",
            "finally", "for", "if", "import", "in", "is", "late", "new", "null", "required",
            "return", "static", "super", "switch", "this", "throw", "true", "false", "try",
            "var", "void", "while", "with", "yield", "mixin", "get", "set", "factory",
        ],
        types: &["int", "double", "num", "bool", "String", "List", "Map", "dynamic", "Future"],
        case_insensitive: false,
        dollar_ident: false,
        caps_are_types: true,
    };
    static SHELL: Spec = Spec {
        line: &["#"],
        block: None,
        nested_block: false,
        quotes: b"\"'`",
        triple_quote: false,
        keywords: &[
            "if", "then", "else", "elif", "fi", "for", "while", "until", "do", "done", "case",
            "esac", "function", "return", "in", "export", "local", "echo", "exit", "source",
            "alias", "unset", "readonly", "shift", "set", "cd", "true", "false", "FROM", "RUN",
            "COPY", "WORKDIR", "CMD", "ENTRYPOINT", "ENV", "ARG", "EXPOSE", "ADD",
        ],
        types: &[],
        case_insensitive: false,
        dollar_ident: true,
        caps_are_types: false,
    };
    static POWERSHELL: Spec = Spec {
        line: &["#"],
        block: Some(("<#", "#>")),
        nested_block: false,
        quotes: b"\"'",
        triple_quote: false,
        keywords: &[
            "function", "param", "if", "else", "elseif", "foreach", "for", "while", "do",
            "until", "switch", "return", "break", "continue", "try", "catch", "finally",
            "throw", "begin", "process", "end", "in", "filter", "class", "enum", "using",
            "$true", "$false", "$null", "-eq", "-ne", "-gt", "-lt", "-ge", "-le", "-and", "-or",
            "-not", "-match", "-like",
        ],
        types: &[],
        case_insensitive: true,
        dollar_ident: true,
        caps_are_types: false,
    };
    static BATCH: Spec = Spec {
        line: &["rem ", "::"],
        block: None,
        nested_block: false,
        quotes: b"\"",
        triple_quote: false,
        keywords: &[
            "echo", "set", "if", "else", "for", "in", "do", "goto", "call", "exit", "not",
            "exist", "defined", "setlocal", "endlocal", "pause", "cd", "off", "on",
        ],
        types: &[],
        case_insensitive: true,
        dollar_ident: false,
        caps_are_types: false,
    };
    static SQL: Spec = Spec {
        line: &["--"],
        block: Some(("/*", "*/")),
        nested_block: false,
        quotes: b"'\"",
        triple_quote: false,
        keywords: &[
            "select", "from", "where", "insert", "into", "values", "update", "set", "delete",
            "create", "table", "drop", "alter", "join", "inner", "left", "right", "outer", "on",
            "group", "by", "order", "having", "limit", "as", "and", "or", "not", "null", "is",
            "in", "like", "distinct", "union", "all", "case", "when", "then", "else", "end",
            "primary", "key", "foreign", "references", "index", "view", "with", "exists",
            "default", "begin", "commit", "rollback", "offset", "asc", "desc", "count", "sum",
        ],
        types: &[
            "int", "integer", "bigint", "varchar", "text", "char", "date", "datetime",
            "timestamp", "boolean", "float", "real", "decimal", "numeric", "blob", "serial",
        ],
        case_insensitive: true,
        dollar_ident: false,
        caps_are_types: false,
    };
    static HTML: Spec = Spec {
        line: &[],
        block: Some(("<!--", "-->")),
        nested_block: false,
        quotes: b"\"'",
        triple_quote: false,
        keywords: &[],
        types: &[],
        case_insensitive: false,
        dollar_ident: false,
        caps_are_types: false,
    };
    static CSS: Spec = Spec {
        line: &[],
        block: Some(("/*", "*/")),
        nested_block: false,
        quotes: b"\"'",
        triple_quote: false,
        keywords: &["important", "inherit", "initial", "none", "auto"],
        types: &[],
        case_insensitive: false,
        dollar_ident: true,
        caps_are_types: false,
    };
    static YAML: Spec = Spec {
        line: &["#"],
        block: None,
        nested_block: false,
        quotes: b"\"'",
        triple_quote: false,
        keywords: &["true", "false", "null", "yes", "no", "on", "off"],
        types: &[],
        case_insensitive: false,
        dollar_ident: false,
        caps_are_types: false,
    };
    static MARKDOWN: Spec = Spec {
        line: &[],
        block: Some(("<!--", "-->")),
        nested_block: false,
        quotes: b"`",
        triple_quote: false,
        keywords: &[],
        types: &[],
        case_insensitive: false,
        dollar_ident: false,
        caps_are_types: false,
    };
    static PLAIN: Spec = Spec {
        line: &[],
        block: None,
        nested_block: false,
        quotes: b"",
        triple_quote: false,
        keywords: &[],
        types: &[],
        case_insensitive: false,
        dollar_ident: false,
        caps_are_types: false,
    };
    match lang {
        L::Rust => &RUST,
        L::Cpp => &CPP,
        L::Python => &PYTHON,
        L::Toml => &TOML,
        L::Json => &JSON,
        L::Markdown => &MARKDOWN,
        L::JavaScript | L::TypeScript => &JSTS,
        L::Java => &JAVA,
        L::CSharp => &CSHARP,
        L::Go => &GO,
        L::Kotlin => &KOTLIN,
        L::Swift => &SWIFT,
        L::Php => &PHP,
        L::Ruby => &RUBY,
        L::Lua => &LUA,
        L::Dart => &DART,
        L::Shell => &SHELL,
        L::PowerShell => &POWERSHELL,
        L::Batch => &BATCH,
        L::Sql => &SQL,
        L::Html => &HTML,
        L::Css => &CSS,
        L::Yaml => &YAML,
        L::Plain => &PLAIN,
    }
}

fn is_ident_start(c: char, sp: &Spec) -> bool {
    c.is_alphabetic() || c == '_' || (sp.dollar_ident && c == '$')
}

fn is_ident_cont(c: char, sp: &Spec) -> bool {
    c.is_alphanumeric() || c == '_' || (sp.dollar_ident && c == '$')
}

fn word_in(list: &[&str], word: &str, ci: bool) -> bool {
    if ci {
        list.iter().any(|k| k.eq_ignore_ascii_case(word))
    } else {
        list.contains(&word)
    }
}

fn push(spans: &mut Vec<HighlightSpan>, start: usize, end: usize, kind: TokenKind) {
    if end > start {
        spans.push(HighlightSpan { start, end, kind });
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
    let sp = spec(lang);

    if lang == Language::Markdown {
        let t = line.trim_start();
        if t.starts_with('#') {
            push(&mut spans, 0, line.len(), TokenKind::Heading);
            return (spans, state);
        }
        if t.starts_with("```") || t.starts_with("> ") {
            push(&mut spans, 0, line.len(), TokenKind::Comment);
            return (spans, state);
        }
    }

    let bytes = line.as_bytes();
    let mut i = 0;
    // HTML/XML: identifiers right after `<` / `</` are tag names; `name=` are attributes.
    let mut after_lt = false;

    while i < bytes.len() {
        if state.in_triple_quote {
            if let Some(rel) = line[i..].find("\"\"\"") {
                let end = i + rel + 3;
                push(&mut spans, i, end, TokenKind::String);
                state.in_triple_quote = false;
                i = end;
            } else {
                push(&mut spans, i, line.len(), TokenKind::String);
                break;
            }
            continue;
        }

        if state.block_comment_depth > 0 {
            let (open, close) = sp.block.unwrap_or(("/*", "*/"));
            let mut j = i;
            while j < bytes.len() && state.block_comment_depth > 0 {
                if sp.nested_block && line[j..].starts_with(open) {
                    state.block_comment_depth += 1;
                    j += open.len();
                } else if line[j..].starts_with(close) {
                    state.block_comment_depth -= 1;
                    j += close.len();
                } else {
                    j += line[j..].chars().next().map_or(1, char::len_utf8);
                }
            }
            push(&mut spans, i, j, TokenKind::Comment);
            i = j;
            continue;
        }

        let rest = &line[i..];
        // Line comments
        if sp
            .line
            .iter()
            .any(|p| if sp.case_insensitive { rest.len() >= p.len() && rest.is_char_boundary(p.len()) && rest[..p.len()].eq_ignore_ascii_case(p) } else { rest.starts_with(p) })
            && (lang != Language::Shell || i == 0 || bytes[i - 1].is_ascii_whitespace())
            && (lang != Language::Batch || line[..i].trim().is_empty())
        {
            push(&mut spans, i, line.len(), TokenKind::Comment);
            break;
        }
        // Block comments
        if let Some((open, _)) = sp.block {
            if rest.starts_with(open) {
                state.block_comment_depth = 1;
                let start = i;
                i += open.len();
                let (open, close) = sp.block.unwrap_or(("/*", "*/"));
                while i < bytes.len() && state.block_comment_depth > 0 {
                    if sp.nested_block && line[i..].starts_with(open) {
                        state.block_comment_depth += 1;
                        i += open.len();
                    } else if line[i..].starts_with(close) {
                        state.block_comment_depth -= 1;
                        i += close.len();
                    } else {
                        i += line[i..].chars().next().map_or(1, char::len_utf8);
                    }
                }
                push(&mut spans, start, i, TokenKind::Comment);
                continue;
            }
        }
        if sp.triple_quote && rest.starts_with("\"\"\"") {
            if let Some(rel) = line[i + 3..].find("\"\"\"") {
                let end = i + 3 + rel + 3;
                push(&mut spans, i, end, TokenKind::String);
                i = end;
                continue;
            }
            push(&mut spans, i, line.len(), TokenKind::String);
            state.in_triple_quote = true;
            break;
        }

        let b = bytes[i];
        // Strings
        if sp.quotes.contains(&b) {
            // A lone apostrophe inside prose-like text (Markdown/YAML) should not start a string.
            let quote = b;
            let start = i;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() && lang != Language::Batch {
                    i += 2;
                    continue;
                }
                if bytes[i] == quote {
                    i += 1;
                    break;
                }
                i += 1;
            }
            while i < bytes.len() && !line.is_char_boundary(i) {
                i += 1;
            }
            push(&mut spans, start, i.min(line.len()), TokenKind::String);
            continue;
        }

        if lang == Language::Html {
            if b == b'<' {
                after_lt = true;
                i += 1;
                if i < bytes.len() && (bytes[i] == b'/' || bytes[i] == b'!' || bytes[i] == b'?') {
                    i += 1;
                }
                continue;
            }
            if b == b'>' {
                after_lt = false;
            }
        }

        // Numbers
        if b.is_ascii_digit() {
            let start = i;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'.' || bytes[i] == b'_')
            {
                i += 1;
            }
            push(&mut spans, start, i, TokenKind::Number);
            continue;
        }

        // Identifiers / keywords
        let ch = rest.chars().next().unwrap_or(' ');
        let starts_word = is_ident_start(ch, sp)
            || (lang == Language::Cpp && ch == '#')
            || (lang == Language::PowerShell && ch == '-' && rest.len() > 1 && rest.as_bytes()[1].is_ascii_alphabetic() && (i == 0 || bytes[i - 1] == b' '))
            || (lang == Language::Css && (ch == '@' || ch == '-'));
        if starts_word {
            let start = i;
            i += ch.len_utf8();
            while i < line.len() {
                let nc = line[i..].chars().next().unwrap_or(' ');
                if is_ident_cont(nc, sp) || (matches!(lang, Language::Html | Language::Css | Language::Yaml) && nc == '-') {
                    i += nc.len_utf8();
                } else {
                    break;
                }
            }
            let word = &line[start..i];
            let next_non_ws = line[i..].trim_start().chars().next();
            let kind = match lang {
                Language::Html => {
                    if after_lt && line[..start].trim_end().ends_with(['<', '/', '!', '?']) {
                        Some(TokenKind::Keyword)
                    } else if after_lt && next_non_ws == Some('=') {
                        Some(TokenKind::Type)
                    } else {
                        None
                    }
                }
                Language::Css => {
                    if word.starts_with('@') {
                        Some(TokenKind::Keyword)
                    } else if next_non_ws == Some(':') {
                        Some(TokenKind::Type)
                    } else if word_in(sp.keywords, word, false) {
                        Some(TokenKind::Keyword)
                    } else {
                        None
                    }
                }
                Language::Yaml | Language::Toml if next_non_ws == Some(':') || (lang == Language::Toml && next_non_ws == Some('=')) => {
                    if line[..start].trim().is_empty() || line[..start].trim_end().ends_with('-') {
                        Some(TokenKind::Type)
                    } else if word_in(sp.keywords, word, false) {
                        Some(TokenKind::Keyword)
                    } else {
                        None
                    }
                }
                _ => {
                    if word_in(sp.keywords, word, sp.case_insensitive) {
                        Some(TokenKind::Keyword)
                    } else if word_in(sp.types, word, sp.case_insensitive)
                        || (sp.caps_are_types
                            && word.chars().next().is_some_and(char::is_uppercase)
                            && word.chars().any(char::is_lowercase))
                        || (word.starts_with('$')
                            && matches!(lang, Language::PowerShell | Language::Shell | Language::Php))
                    {
                        Some(TokenKind::Type)
                    } else if next_non_ws == Some('(') && !matches!(lang, Language::Toml | Language::Json | Language::Markdown) {
                        Some(TokenKind::Heading)
                    } else {
                        None
                    }
                }
            };
            if let Some(k) = kind {
                push(&mut spans, start, i, k);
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
            _ => {
                let s = t
                    .trim_start_matches("export ")
                    .trim_start_matches("default ")
                    .trim_start_matches("public ")
                    .trim_start_matches("private ")
                    .trim_start_matches("protected ")
                    .trim_start_matches("internal ")
                    .trim_start_matches("static ")
                    .trim_start_matches("abstract ")
                    .trim_start_matches("final ")
                    .trim_start_matches("sealed ")
                    .trim_start_matches("data ")
                    .trim_start_matches("open ")
                    .trim_start_matches("async ");
                let kinds: [(&str, &'static str); 10] = [
                    ("function ", "fn"),
                    ("func ", "fn"),
                    ("fun ", "fn"),
                    ("def ", "def"),
                    ("class ", "class"),
                    ("interface ", "interface"),
                    ("struct ", "struct"),
                    ("enum ", "enum"),
                    ("type ", "type"),
                    ("record ", "record"),
                ];
                kinds.iter().find_map(|(kw, kind)| {
                    let rest = s.strip_prefix(kw)?;
                    // Go methods: `func (r *T) Name(`
                    let rest = if *kw == "func " && rest.starts_with('(') {
                        rest.split_once(") ").map(|x| x.1).unwrap_or(rest)
                    } else {
                        rest
                    };
                    let name = rest
                        .trim_start_matches('*')
                        .split(|c: char| !(c.is_alphanumeric() || c == '_' || c == '$'))
                        .next()?;
                    (!name.is_empty()).then_some((*kind, name))
                })
            }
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
mod new_language_tests {
    use super::*;

    fn kinds(lang: Language, line: &str) -> Vec<(String, TokenKind)> {
        highlight_line(lang, line, LineState::default())
            .0
            .into_iter()
            .map(|s| (line[s.start..s.end].to_string(), s.kind))
            .collect()
    }

    #[test]
    fn detects_web_and_script_languages() {
        assert_eq!(Language::from_path(Path::new("a.tsx")), Language::TypeScript);
        assert_eq!(Language::from_path(Path::new("a.ps1")), Language::PowerShell);
        assert_eq!(Language::from_path(Path::new("index.html")), Language::Html);
        assert_eq!(Language::from_path(Path::new("Dockerfile")), Language::Shell);
        assert_eq!(Language::JavaScript.line_comment(), Some("//"));
        assert_eq!(Language::Html.block_comment(), Some(("<!--", "-->")));
    }

    #[test]
    fn highlights_js_html_and_sql() {
        let js = kinds(Language::JavaScript, "const s = `hi`; // note");
        assert!(js.contains(&("const".into(), TokenKind::Keyword)));
        assert!(js.contains(&("`hi`".into(), TokenKind::String)));
        assert!(js.iter().any(|(t, k)| t.starts_with("//") && *k == TokenKind::Comment));
        let html = kinds(Language::Html, r#"<div class="x">"#);
        assert!(html.contains(&("div".into(), TokenKind::Keyword)));
        assert!(html.contains(&("class".into(), TokenKind::Type)));
        let sql = kinds(Language::Sql, "SELECT id FROM t -- c");
        assert!(sql.contains(&("SELECT".into(), TokenKind::Keyword)));
        assert!(sql.iter().any(|(_, k)| *k == TokenKind::Comment));
    }

    #[test]
    fn generic_symbols_for_js_and_go() {
        let js = extract_symbols(Language::JavaScript, "export function run() {}\nclass App {}\n");
        assert_eq!(js.len(), 2);
        let go = extract_symbols(Language::Go, "func (s *Srv) Start() {}\n");
        assert_eq!(go[0].name, "Start");
    }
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
